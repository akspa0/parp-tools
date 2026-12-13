"""Paste atlas (Spec 316 A6): find repeated macro terrain patterns.

A *paste* is a rectangular block of chunks whose MCVT shape, MCNR normals and
MCLY texture-id tuple repeat elsewhere in the corpus. Level designers painted
and sculpted with a single 3D brush, so the same block appears many times. This
module groups identical chunk patterns and grows contiguous blocks into paste
instances, writing a queryable atlas under ``<archive>/pastes/``.

The atlas is derived data: it never rewrites a signal and never opens a client
archive. Every row carries the canonical address of the chunk it describes.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import CHUNKS_PER_TILE, SCHEMA_VERSION
from .correlate import _read_signal, _revision_build_id, _tiles_in_revision

#: MCVT heights are quantised to 0.01 yd before hashing so float noise does not
#: split a pattern that a designer authored once.
MCVT_QUANT = 100.0

PATTERN_SCHEMA = pa.schema(
    [
        ("pattern_id", pa.string()),
        ("chunk_count", pa.int64()),
        ("tile_count", pa.int64()),
        ("mcvt_sha256", pa.string()),
        ("mcnr_sha256", pa.string()),
        ("mcly_tuple", pa.list_(pa.int32())),
        ("first_address", pa.string()),
    ]
)

INSTANCE_SCHEMA = pa.schema(
    [
        ("pattern_id", pa.string()),
        ("block_id", pa.string()),
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("chunk", pa.int32()),
        ("block_width", pa.int32()),
        ("block_height", pa.int32()),
        ("address", pa.string()),
    ]
)


def chunk_pattern_key(
    mcvt: np.ndarray | None,
    mcnr: np.ndarray | None,
    mcly: np.ndarray | None,
) -> str:
    """A stable key for one chunk's sculpt + paint signature."""
    if mcvt is None:
        return ""
    heights = np.asarray(mcvt, dtype=np.float64).reshape(-1)
    quantized = np.round(heights * MCVT_QUANT).astype(np.int32).tobytes()
    normals = (
        np.asarray(mcnr, dtype=np.uint8).reshape(-1).tobytes()
        if mcnr is not None
        else b""
    )
    layers = (
        np.asarray(mcly, dtype=np.int32).reshape(-1).tobytes()
        if mcly is not None
        else b""
    )
    return hashlib.sha256(quantized + normals + layers).hexdigest()[:16]


def chunk_key_grid(
    mcvt: np.ndarray,
    mcnr: np.ndarray | None,
    mcly: np.ndarray | None,
) -> list[str]:
    """Per-chunk pattern keys for one tile, in MCNK order."""
    keys: list[str] = []
    for chunk in range(CHUNKS_PER_TILE):
        row, col = divmod(chunk, 16)
        keys.append(
            chunk_pattern_key(
                mcvt[chunk],
                mcnr[chunk] if mcnr is not None else None,
                mcly[row, col] if mcly is not None else None,
            )
        )
    return keys


def grow_blocks(keys: list[str], min_block_chunks: int = 2) -> list[dict[str, Any]]:
    """Grow 4-connected blocks of equal keys within one tile."""
    blocks: list[dict[str, Any]] = []
    visited = [False] * CHUNKS_PER_TILE
    for start in range(CHUNKS_PER_TILE):
        if visited[start]:
            continue
        key = keys[start]
        stack = [start]
        visited[start] = True
        members: list[int] = []
        while stack:
            chunk = stack.pop()
            members.append(chunk)
            row, col = divmod(chunk, 16)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = row + dr, col + dc
                if 0 <= nr < 16 and 0 <= nc < 16:
                    neighbour = nr * 16 + nc
                    if not visited[neighbour] and keys[neighbour] == key:
                        visited[neighbour] = True
                        stack.append(neighbour)
        if len(members) < min_block_chunks:
            continue
        rows = [m // 16 for m in members]
        cols = [m % 16 for m in members]
        blocks.append(
            {
                "pattern_id": key,
                "chunks": sorted(members),
                "row_min": min(rows),
                "row_max": max(rows),
                "col_min": min(cols),
                "col_max": max(cols),
                "width": max(cols) - min(cols) + 1,
                "height": max(rows) - min(rows) + 1,
            }
        )
    return blocks


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def build_paste_atlas(
    archive: Path | str,
    rev_id: str,
    *,
    maps: set[str] | None = None,
    min_block_chunks: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Group repeated chunk patterns and grow paste blocks across the revision."""
    root = Path(archive)
    build_id = _revision_build_id(root, rev_id)
    tiles = _tiles_in_revision(root, rev_id, maps)

    pattern_instances: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
    pattern_meta: dict[str, dict[str, Any]] = {}
    block_rows: list[dict[str, Any]] = []

    for map_name, tile_x, tile_y in tiles:
        mcvt = _read_signal(root, rev_id, map_name, "mcvt", tile_x, tile_y)
        if mcvt is None:
            continue
        mcnr = _read_signal(root, rev_id, map_name, "mcnr", tile_x, tile_y)
        mcly = _read_signal(root, rev_id, map_name, "mcly_texture_ids", tile_x, tile_y)
        keys = chunk_key_grid(mcvt, mcnr, mcly)

        for chunk, key in enumerate(keys):
            if not key:
                continue
            pattern_instances[key].append((map_name, tile_x, tile_y, chunk))
            if key not in pattern_meta:
                row, col = divmod(chunk, 16)
                pattern_meta[key] = {
                    "mcvt_sha256": hashlib.sha256(
                        np.round(np.asarray(mcvt[chunk], dtype=np.float64) * MCVT_QUANT)
                        .astype(np.int32)
                        .tobytes()
                    ).hexdigest(),
                    "mcnr_sha256": (
                        hashlib.sha256(
                            np.asarray(mcnr[chunk], dtype=np.uint8).tobytes()
                        ).hexdigest()
                        if mcnr is not None
                        else ""
                    ),
                    "mcly_tuple": (
                        [int(v) for v in np.asarray(mcly[row, col]).reshape(-1)]
                        if mcly is not None
                        else []
                    ),
                }

        for block in grow_blocks(keys, min_block_chunks):
            block_id = hashlib.sha256(
                (
                    f"{block['pattern_id']}|{map_name}|{tile_x}_{tile_y}|"
                    f"{block['row_min']}_{block['col_min']}_"
                    f"{block['width']}x{block['height']}"
                ).encode()
            ).hexdigest()[:16]
            for chunk in block["chunks"]:
                block_rows.append(
                    {
                        "pattern_id": block["pattern_id"],
                        "block_id": block_id,
                        "build_id": build_id,
                        "map": map_name,
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "chunk": chunk,
                        "block_width": block["width"],
                        "block_height": block["height"],
                        "address": f"{build_id}/{map_name}/{tile_x}_{tile_y}/{chunk}/mcvt",
                    }
                )

    pattern_rows: list[dict[str, Any]] = []
    for key, instances in pattern_instances.items():
        if len(instances) < 2:
            continue
        meta = pattern_meta[key]
        first = instances[0]
        pattern_rows.append(
            {
                "pattern_id": key,
                "chunk_count": len(instances),
                "tile_count": len({(m, x, y) for m, x, y, _ in instances}),
                "mcvt_sha256": meta["mcvt_sha256"],
                "mcnr_sha256": meta["mcnr_sha256"],
                "mcly_tuple": meta["mcly_tuple"],
                "first_address": f"{build_id}/{first[0]}/{first[1]}_{first[2]}/{first[3]}/mcvt",
            }
        )
    pattern_rows.sort(key=lambda row: (-row["chunk_count"], row["pattern_id"]))

    summary = {
        "rev_id": rev_id,
        "build_id": build_id,
        "tiles": len(tiles),
        "patterns": len(pattern_rows),
        "instances": sum(row["chunk_count"] for row in pattern_rows),
        "blocks": len({row["block_id"] for row in block_rows}),
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
    }
    if not dry_run:
        out = root / "pastes"
        _write_parquet(out / "patterns.parquet", pattern_rows, PATTERN_SCHEMA)
        _write_parquet(out / "instances.parquet", block_rows, INSTANCE_SCHEMA)
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary
