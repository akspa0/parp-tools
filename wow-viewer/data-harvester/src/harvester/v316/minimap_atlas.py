"""Minimap tileset atlas (Spec 316 A7).

Treats every map's minimap tiles as a 3D art atlas: each tile gets a dominant
tileset id (from MCLY), a mean overhead colour and a stable signature. Tiles
that share a signature are grouped into a ``tileset_id`` so a zone's texture
set can be recognised from overhead without opening a client archive.

Derived data only; every row carries the canonical tile address.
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

from .contracts import SCHEMA_VERSION
from .correlate import _read_signal, _revision_build_id, _tiles_in_revision

TILE_SCHEMA = pa.schema(
    [
        ("tileset_id", pa.string()),
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("dominant_texture_id", pa.int32()),
        ("mean_r", pa.float64()),
        ("mean_g", pa.float64()),
        ("mean_b", pa.float64()),
        ("address", pa.string()),
    ]
)

TILESET_SCHEMA = pa.schema(
    [
        ("tileset_id", pa.string()),
        ("tile_count", pa.int64()),
        ("map_count", pa.int64()),
        ("dominant_texture_id", pa.int32()),
        ("mean_r", pa.float64()),
        ("mean_g", pa.float64()),
        ("mean_b", pa.float64()),
    ]
)


def dominant_texture_id(mcly: np.ndarray | None) -> int:
    """The most frequent non-zero MCLY texture id on a tile, or -1."""
    if mcly is None:
        return -1
    values = np.asarray(mcly, dtype=np.int64).reshape(-1)
    values = values[values > 0]
    if values.size == 0:
        return -1
    counts = np.bincount(values)
    return int(np.argmax(counts))


def tile_signature(minimap: np.ndarray, mcly: np.ndarray | None) -> str:
    """A stable overhead signature: quantised mean colour + dominant tileset."""
    rgb = np.asarray(minimap, dtype=np.float64).reshape(-1, 3)
    mean = rgb.mean(axis=0)
    quantized = np.round(mean / 8.0).astype(np.int32)
    dominant = np.int32(dominant_texture_id(mcly))
    return hashlib.sha256(quantized.tobytes() + dominant.tobytes()).hexdigest()[:16]


def build_minimap_atlas(
    archive: Path | str,
    rev_id: str,
    *,
    maps: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write per-tile overhead signatures and group them into tilesets."""
    root = Path(archive)
    build_id = _revision_build_id(root, rev_id)
    tiles = _tiles_in_revision(root, rev_id, maps)

    tile_rows: list[dict[str, Any]] = []
    for map_name, tile_x, tile_y in tiles:
        minimap = _read_signal(root, rev_id, map_name, "minimap_rgb", tile_x, tile_y)
        if minimap is None:
            continue
        mcly = _read_signal(root, rev_id, map_name, "mcly_texture_ids", tile_x, tile_y)
        rgb = np.asarray(minimap, dtype=np.float64).reshape(-1, 3)
        mean = rgb.mean(axis=0)
        tile_rows.append(
            {
                "tileset_id": tile_signature(minimap, mcly),
                "build_id": build_id,
                "map": map_name,
                "tile_x": tile_x,
                "tile_y": tile_y,
                "dominant_texture_id": dominant_texture_id(mcly),
                "mean_r": float(mean[0]),
                "mean_g": float(mean[1]),
                "mean_b": float(mean[2]),
                "address": f"{build_id}/{map_name}/{tile_x}_{tile_y}/-/minimap_rgb",
            }
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tile_rows:
        grouped[row["tileset_id"]].append(row)

    tileset_rows: list[dict[str, Any]] = []
    for tileset_id, rows in grouped.items():
        tileset_rows.append(
            {
                "tileset_id": tileset_id,
                "tile_count": len(rows),
                "map_count": len({row["map"] for row in rows}),
                "dominant_texture_id": rows[0]["dominant_texture_id"],
                "mean_r": float(np.mean([row["mean_r"] for row in rows])),
                "mean_g": float(np.mean([row["mean_g"] for row in rows])),
                "mean_b": float(np.mean([row["mean_b"] for row in rows])),
            }
        )
    tileset_rows.sort(key=lambda row: (-row["tile_count"], row["tileset_id"]))

    summary = {
        "rev_id": rev_id,
        "build_id": build_id,
        "tiles": len(tile_rows),
        "tilesets": len(tileset_rows),
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
    }
    if not dry_run:
        out = root / "atlas"
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(tile_rows, schema=TILE_SCHEMA), out / "minimap_tiles.parquet")
        pq.write_table(
            pa.Table.from_pylist(tileset_rows, schema=TILESET_SCHEMA),
            out / "minimap_tilesets.parquet",
        )
        (out / "minimap_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary
