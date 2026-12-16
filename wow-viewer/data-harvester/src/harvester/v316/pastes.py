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
RECORDS_PER_CHUNK = 145
#: Alpha masks are quantised to 0.25 before hashing; a chunk whose alpha never
#: exceeds 0.05 carries no paint and is skipped.
ALPHA_QUANT = 4.0
ALPHA_EMPTY_THRESHOLD = 0.05


def _packed_local(index: int) -> tuple[int, int]:
    """Inverse of the 9/8 alternating packed MCVT row walk."""
    remaining = int(index)
    for ly in range(17):
        width = 9 if ly % 2 == 0 else 8
        if remaining < width:
            return 2 * remaining + (ly % 2), ly
        remaining -= width
    raise AssertionError("unreachable packed index")


def _chunk_vertices(chunk_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense (gx, gy) coordinates of the 145 packed records of one MCNK chunk."""
    cx, cy = chunk_index % 16, chunk_index // 16
    local = np.asarray([_packed_local(v) for v in range(RECORDS_PER_CHUNK)], dtype=np.int64)
    return 16 * cx + local[:, 0], 16 * cy + local[:, 1]


def _chunk_arrays_from_dense(
    height: np.ndarray, normal: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample the 145 chunk vertices from the dense 257x257 height/normal fields.

    The zarr archive stores ``height_257``/``normal_xyz`` (dense 257x257) rather
    than the v316 ``mcvt``/``mcnr`` chunk arrays. This bridges the two so the
    paste atlas can be built from the zarr archive.
    """
    field = np.asarray(height, dtype=np.float32)
    if field.shape != (257, 257):
        raise ValueError(f"height_257 must have shape (257, 257), got {field.shape}")
    mcvt = np.empty((CHUNKS_PER_TILE, RECORDS_PER_CHUNK), dtype=np.float32)
    mcnr = None
    if normal is not None:
        normals = np.asarray(normal, dtype=np.float32)
        if normals.shape != (257, 257, 3):
            raise ValueError(f"normal_xyz must have shape (257, 257, 3), got {normals.shape}")
        mcnr = np.empty((CHUNKS_PER_TILE, RECORDS_PER_CHUNK, 3), dtype=np.int8)
    for chunk in range(CHUNKS_PER_TILE):
        gx, gy = _chunk_vertices(chunk)
        mcvt[chunk] = field[gy, gx]
        if mcnr is not None:
            mcnr[chunk] = np.clip(np.rint(normals[gy, gx] * 127.0), -127, 127).astype(np.int8)
    return mcvt, mcnr

def chunk_alpha_signature(alpha: np.ndarray, chunk: int) -> str:
    """A stable key for one chunk's 16x16x4 alpha-mask paint.

    The alpha mask is the operator's per-chunk guidance: the same painted
    sub-block repeated across the corpus is the same paste. Empty chunks (no
    alpha above ``ALPHA_EMPTY_THRESHOLD``) return ``""`` and are skipped.
    """
    field = np.asarray(alpha, dtype=np.float32)
    if field.shape != (256, 256, 4):
        raise ValueError(f"alpha_256 must have shape (256, 256, 4), got {field.shape}")
    row, col = divmod(chunk, 16)
    block = field[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
    if float(block.max()) < ALPHA_EMPTY_THRESHOLD:
        return ""
    quant = np.round(block * ALPHA_QUANT).astype(np.uint8)
    return hashlib.sha256(quant.tobytes()).hexdigest()[:16]


def alpha_key_grid(alpha: np.ndarray) -> list[str]:
    """Per-chunk alpha-mask pattern keys for one tile, in MCNK order."""
    return [chunk_alpha_signature(alpha, chunk) for chunk in range(CHUNKS_PER_TILE)]


PATTERN_SCHEMA = pa.schema(
    [
        ("pattern_id", pa.string()),
        ("signal", pa.string()),
        ("chunk_count", pa.int64()),
        ("tile_count", pa.int64()),
        ("mcvt_sha256", pa.string()),
        ("mcnr_sha256", pa.string()),
        ("alpha_sha256", pa.string()),
        ("mcly_tuple", pa.list_(pa.int32())),
        ("first_address", pa.string()),
    ]
)

INSTANCE_SCHEMA = pa.schema(
    [
        ("pattern_id", pa.string()),
        ("signal", pa.string()),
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

BLOCK_SCHEMA = pa.schema(
    [
        ("block_id", pa.string()),
        ("pattern_id", pa.string()),
        ("signal", pa.string()),
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("row_min", pa.int32()),
        ("col_min", pa.int32()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("chunk_count", pa.int32()),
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
    out: Path | str | None = None,
    signal: str = "mcvt",
) -> dict[str, Any]:
    """Group repeated chunk patterns and grow paste blocks across the revision.

    ``signal="mcvt"`` keys on the sculpted mesh (MCVT+MCNR+MCLY); ``signal="alpha"``
    keys on the 16x16x4 alpha-mask paint per chunk (the operator's per-chunk
    guidance). Both write the same atlas layout; the ``signal`` column records
    which one was used.
    """
    if signal not in {"mcvt", "alpha"}:
        raise ValueError(f"signal must be 'mcvt' or 'alpha', got {signal!r}")
    root = Path(archive)
    build_id = _revision_build_id(root, rev_id)
    tiles = _tiles_in_revision(root, rev_id, maps)

    pattern_instances: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
    pattern_meta: dict[str, dict[str, Any]] = {}
    block_rows: list[dict[str, Any]] = []
    block_summary_rows: list[dict[str, Any]] = []

    for map_name, tile_x, tile_y in tiles:
        if signal == "alpha":
            alpha = _read_signal(root, rev_id, map_name, "alpha_256", tile_x, tile_y)
            if alpha is None:
                continue
            keys = alpha_key_grid(alpha)
            mcly = _read_signal(root, rev_id, map_name, "mcly_layer_mask", tile_x, tile_y)
            mcvt = mcnr = None
        else:
            mcvt = _read_signal(root, rev_id, map_name, "mcvt", tile_x, tile_y)
            if mcvt is None:
                height = _read_signal(root, rev_id, map_name, "height_257", tile_x, tile_y)
                if height is None:
                    continue
                normal = _read_signal(root, rev_id, map_name, "normal_xyz", tile_x, tile_y)
                mcvt, mcnr = _chunk_arrays_from_dense(height, normal)
            else:
                mcnr = _read_signal(root, rev_id, map_name, "mcnr", tile_x, tile_y)
            mcly = _read_signal(root, rev_id, map_name, "mcly_texture_ids", tile_x, tile_y)
            keys = chunk_key_grid(mcvt, mcnr, mcly)

        for chunk, key in enumerate(keys):
            if not key:
                continue
            pattern_instances[key].append((map_name, tile_x, tile_y, chunk))
            if key not in pattern_meta:
                row, col = divmod(chunk, 16)
                if signal == "alpha":
                    block = np.asarray(alpha, dtype=np.float32)[
                        row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :
                    ]
                    quant = np.round(block * ALPHA_QUANT).astype(np.uint8)
                    pattern_meta[key] = {
                        "mcvt_sha256": "",
                        "mcnr_sha256": "",
                        "alpha_sha256": hashlib.sha256(quant.tobytes()).hexdigest(),
                        "mcly_tuple": (
                            [int(v) for v in np.asarray(mcly[row, col]).reshape(-1)]
                            if mcly is not None
                            else []
                        ),
                    }
                else:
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
                        "alpha_sha256": "",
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
            block_summary_rows.append(
                {
                    "block_id": block_id,
                    "pattern_id": block["pattern_id"],
                    "signal": signal,
                    "build_id": build_id,
                    "map": map_name,
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "row_min": block["row_min"],
                    "col_min": block["col_min"],
                    "width": block["width"],
                    "height": block["height"],
                    "chunk_count": len(block["chunks"]),
                }
            )
            for chunk in block["chunks"]:
                block_rows.append(
                    {
                        "pattern_id": block["pattern_id"],
                        "signal": signal,
                        "block_id": block_id,
                        "build_id": build_id,
                        "map": map_name,
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "chunk": chunk,
                        "block_width": block["width"],
                        "block_height": block["height"],
                        "address": f"{build_id}/{map_name}/{tile_x}_{tile_y}/{chunk}/{signal}",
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
                "signal": signal,
                "chunk_count": len(instances),
                "tile_count": len({(m, x, y) for m, x, y, _ in instances}),
                "mcvt_sha256": meta["mcvt_sha256"],
                "mcnr_sha256": meta["mcnr_sha256"],
                "alpha_sha256": meta["alpha_sha256"],
                "mcly_tuple": meta["mcly_tuple"],
                "first_address": f"{build_id}/{first[0]}/{first[1]}_{first[2]}/{first[3]}/{signal}",
            }
        )
    pattern_rows.sort(key=lambda row: (-row["chunk_count"], row["pattern_id"]))
    block_summary_rows.sort(key=lambda row: (-row["chunk_count"], row["block_id"]))

    summary = {
        "rev_id": rev_id,
        "build_id": build_id,
        "signal": signal,
        "tiles": len(tiles),
        "patterns": len(pattern_rows),
        "instances": sum(row["chunk_count"] for row in pattern_rows),
        "blocks": len({row["block_id"] for row in block_rows}),
        "macro_blocks": sum(1 for row in block_summary_rows if row["chunk_count"] >= 4),
        "largest_block_chunks": max(
            (row["chunk_count"] for row in block_summary_rows), default=0
        ),
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
    }
    if not dry_run:
        out_dir = Path(out) if out is not None else root / "pastes"
        _write_parquet(out_dir / "patterns.parquet", pattern_rows, PATTERN_SCHEMA)
        _write_parquet(out_dir / "instances.parquet", block_rows, INSTANCE_SCHEMA)
        _write_parquet(out_dir / "blocks.parquet", block_summary_rows, BLOCK_SCHEMA)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary


def merge_paste_atlases(
    archive: Path | str,
    rev_ids: list[str],
    *,
    out: Path | str | None = None,
    dry_run: bool = False,
    atlas_dirs: list[Path | str] | None = None,
) -> dict[str, Any]:
    """Merge per-revision paste atlases into one cross-era rosetta atlas.

    A pattern is keyed by its signal signature, so the same paste authored in two
    eras collapses to one pattern with instances in both. The block id is keyed by
    pattern + map + tile + block rect (not build), so the same paste block across
    eras also collapses. ``atlas_dirs`` reads explicit per-revision atlas folders
    (e.g. ``pastes-alpha-0_5_3``) instead of ``revisions/<rev>/pastes``.
    """
    root = Path(archive)
    pattern_rows: dict[str, dict[str, Any]] = {}
    instance_rows: list[dict[str, Any]] = []
    block_rows: dict[str, dict[str, Any]] = {}
    if atlas_dirs is not None:
        dirs = [Path(d) for d in atlas_dirs]
    else:
        dirs = [root / "revisions" / rev_id / "pastes" for rev_id in rev_ids]
    for rev_dir in dirs:
        patterns_path = rev_dir / "patterns.parquet"
        instances_path = rev_dir / "instances.parquet"
        if not patterns_path.exists() or not instances_path.exists():
            continue
        for row in pq.read_table(patterns_path).to_pylist():
            row.setdefault("signal", "mcvt")
            row.setdefault("alpha_sha256", "")
            key = row["pattern_id"]
            if key in pattern_rows:
                pattern_rows[key]["chunk_count"] += row["chunk_count"]
                pattern_rows[key]["tile_count"] += row["tile_count"]
            else:
                pattern_rows[key] = dict(row)
        for row in pq.read_table(instances_path).to_pylist():
            row.setdefault("signal", "mcvt")
            instance_rows.append(row)
        blocks_path = rev_dir / "blocks.parquet"
        if blocks_path.exists():
            for row in pq.read_table(blocks_path).to_pylist():
                row.setdefault("signal", "mcvt")
                block_rows.setdefault(row["block_id"], dict(row))
    merged_patterns = sorted(
        pattern_rows.values(), key=lambda row: (-row["chunk_count"], row["pattern_id"])
    )
    merged_blocks = sorted(
        block_rows.values(), key=lambda row: (-row["chunk_count"], row["block_id"])
    )
    summary = {
        "rev_ids": list(rev_ids),
        "patterns": len(merged_patterns),
        "instances": sum(row["chunk_count"] for row in merged_patterns),
        "blocks": len({row["block_id"] for row in instance_rows}),
        "macro_blocks": sum(1 for row in merged_blocks if row["chunk_count"] >= 4),
        "largest_block_chunks": max(
            (row["chunk_count"] for row in merged_blocks), default=0
        ),
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
    }
    if not dry_run:
        out_dir = Path(out) if out is not None else root / "pastes"
        _write_parquet(out_dir / "patterns.parquet", merged_patterns, PATTERN_SCHEMA)
        _write_parquet(out_dir / "instances.parquet", instance_rows, INSTANCE_SCHEMA)
        _write_parquet(out_dir / "blocks.parquet", merged_blocks, BLOCK_SCHEMA)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary
