"""Derived object masks (Spec 316 T048, FR07 object-mask kinds).

The archive stores placements as ragged ``mddf``/``modf`` rows. This lane turns
them into the 257x257 object masks the ML consumers expect, in the **derived**
layer (``derived/object_masks/<rev_id>/<map>/``), never as source data.

Placement frame: the exporter writes ``17066.666 - X`` at row +8 and
``17066.666 - Y`` at row +16 (the ADT placement frame), so the inverse is
``X = 17066.666 - stored8`` and ``Y = 17066.666 - stored16``. Tile-local grid
coordinates follow the measured MCNK position formula
``posX = (32 - tileY) * 533.333 - row * 33.333``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION, TILE_WORLD_SIZE_YD

MAP_ORIGIN_YD = 17066.666
GRID = 257
CELL_YD = TILE_WORLD_SIZE_YD / 256.0
MDDF_ROW_BYTES = 36
MODF_ROW_BYTES = 64
DEFAULT_RADIUS_CELLS = 2

OBJECT_MASK_INDEX_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("rev_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("mddf_rows", pa.int32()),
        ("modf_rows", pa.int32()),
        ("mddf_cells", pa.int32()),
        ("modf_cells", pa.int32()),
        ("object_cells", pa.int32()),
        ("derivation", pa.string()),
        ("path", pa.string()),
    ]
)


def _read_ragged(path: Path) -> list[bytes]:
    data = path.read_bytes()
    if len(data) < 8:
        return []
    row_count, row_bytes = struct.unpack_from("<II", data, 0)
    rows: list[bytes] = []
    offset = 8
    if row_bytes:
        for _ in range(row_count):
            rows.append(data[offset : offset + row_bytes])
            offset += row_bytes
    else:
        for _ in range(row_count):
            if offset + 4 > len(data):
                break
            length = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            rows.append(data[offset : offset + length])
            offset += length
    return rows


def _placement_xy(row: bytes) -> tuple[float, float] | None:
    if len(row) < 20:
        return None
    stored_y = struct.unpack_from("<f", row, 8)[0]
    stored_x = struct.unpack_from("<f", row, 16)[0]
    x = MAP_ORIGIN_YD - stored_y
    y = MAP_ORIGIN_YD - stored_x
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y


def _grid_cell(x: float, y: float, tile_x: int, tile_y: int) -> tuple[int, int] | None:
    origin_x = (32 - tile_y) * TILE_WORLD_SIZE_YD
    origin_y = (32 - tile_x) * TILE_WORLD_SIZE_YD
    gx = int(round((origin_x - x) / CELL_YD))
    gy = int(round((origin_y - y) / CELL_YD))
    if not (0 <= gx < GRID and 0 <= gy < GRID):
        return None
    return gx, gy


def _rasterize(
    placements: list[tuple[float, float]],
    tile_x: int,
    tile_y: int,
    radius: int,
) -> np.ndarray:
    mask = np.zeros((GRID, GRID), dtype=np.float32)
    for x, y in placements:
        cell = _grid_cell(x, y, tile_x, tile_y)
        if cell is None:
            continue
        gx, gy = cell
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                px, py = gx + dx, gy + dy
                if 0 <= px < GRID and 0 <= py < GRID:
                    mask[py, px] = 1.0
    return mask


def _tile_rows(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> dict[str, dict[str, Any]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(catalog).to_pylist():
        if (
            row["rev_id"] == rev_id
            and row["map"] == map_name
            and int(row["tile_x"]) == tile_x
            and int(row["tile_y"]) == tile_y
            and bool(row["present"])
            and row["kind"] in ("mddf", "modf")
        ):
            rows[row["kind"]] = row
    return rows


def build_object_masks(
    archive: Path | str,
    rev_id: str,
    *,
    maps: set[str] | None = None,
    radius: int = DEFAULT_RADIUS_CELLS,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Rasterize ``mddf``/``modf`` placements into the derived object masks."""
    root = Path(archive)
    catalog = root / "catalog.parquet"
    if not catalog.exists():
        raise ValueError(f"{catalog} is missing; the archive has no catalog")
    rows = pq.read_table(catalog).to_pylist()
    build_id = ""
    tiles: set[tuple[str, int, int]] = set()
    for row in rows:
        if row["rev_id"] != rev_id or not bool(row["present"]):
            continue
        if row["kind"] not in ("mddf", "modf"):
            continue
        if maps is not None and row["map"] not in maps:
            continue
        build_id = str(row["build_id"])
        tiles.add((str(row["map"]), int(row["tile_x"]), int(row["tile_y"])))
    if not build_id:
        raise ValueError(f"unknown revision {rev_id!r}")

    target = root / "derived" / "object_masks" / rev_id
    index_rows: list[dict[str, Any]] = []
    written = 0
    for map_name, tile_x, tile_y in sorted(tiles):
        kinds = _tile_rows(root, rev_id, map_name, tile_x, tile_y)
        mddf_rows: list[bytes] = []
        modf_rows: list[bytes] = []
        if "mddf" in kinds:
            path = (
                root / "revisions" / rev_id / "signals" / map_name / "mddf"
                / "tiles" / f"{tile_y}_{tile_x}.bin"
            )
            if path.exists():
                mddf_rows = _read_ragged(path)
        if "modf" in kinds:
            path = (
                root / "revisions" / rev_id / "signals" / map_name / "modf"
                / "tiles" / f"{tile_y}_{tile_x}.bin"
            )
            if path.exists():
                modf_rows = _read_ragged(path)

        mddf_xy = [xy for row in mddf_rows if (xy := _placement_xy(row)) is not None]
        modf_xy = [xy for row in modf_rows if (xy := _placement_xy(row)) is not None]
        mddf_mask = _rasterize(mddf_xy, tile_x, tile_y, radius)
        modf_mask = _rasterize(modf_xy, tile_x, tile_y, radius)
        object_mask = np.maximum(mddf_mask, modf_mask)

        entry = {
            "build_id": build_id,
            "rev_id": rev_id,
            "map": map_name,
            "tile_x": tile_x,
            "tile_y": tile_y,
            "mddf_rows": len(mddf_rows),
            "modf_rows": len(modf_rows),
            "mddf_cells": int(mddf_mask.sum()),
            "modf_cells": int(modf_mask.sum()),
            "object_cells": int(object_mask.sum()),
            "derivation": "derived:object-masks",
            "path": f"derived/object_masks/{rev_id}/{map_name}/{tile_x}_{tile_y}.npz",
        }
        index_rows.append(entry)
        if dry_run:
            continue
        tile_dir = target / map_name
        tile_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            tile_dir / f"{tile_x}_{tile_y}.npz",
            mddf_mask=mddf_mask,
            modf_mask=modf_mask,
            object_mask=object_mask,
        )
        written += 1

    if not dry_run and index_rows:
        pq.write_table(
            pa.Table.from_pylist(index_rows, schema=OBJECT_MASK_INDEX_SCHEMA),
            target / "index.parquet",
        )

    return {
        "rev_id": rev_id,
        "build_id": build_id,
        "tiles": len(index_rows),
        "written": written,
        "dry_run": dry_run,
        "mddf_rows": sum(row["mddf_rows"] for row in index_rows),
        "modf_rows": sum(row["modf_rows"] for row in index_rows),
        "object_cells": sum(row["object_cells"] for row in index_rows),
        "derivation": "derived:object-masks",
        "schema_version": SCHEMA_VERSION,
    }


def load_object_mask_index(archive: Path | str, rev_id: str) -> list[dict[str, Any]]:
    path = Path(archive) / "derived" / "object_masks" / rev_id / "index.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def load_object_mask(
    archive: Path | str, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> dict[str, np.ndarray]:
    path = (
        Path(archive) / "derived" / "object_masks" / rev_id / map_name
        / f"{tile_x}_{tile_y}.npz"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def object_mask_summary(archive: Path | str, rev_id: str) -> dict[str, Any]:
    rows = load_object_mask_index(archive, rev_id)
    return {
        "rev_id": rev_id,
        "tiles": len(rows),
        "mddf_rows": sum(int(row["mddf_rows"]) for row in rows),
        "modf_rows": sum(int(row["modf_rows"]) for row in rows),
        "object_cells": sum(int(row["object_cells"]) for row in rows),
        "schema_version": SCHEMA_VERSION,
    }


def write_object_mask_manifest(archive: Path | str, rev_id: str) -> Path:
    """Write a small JSON manifest beside the index for operator inspection."""
    target = Path(archive) / "derived" / "object_masks" / rev_id / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(object_mask_summary(archive, rev_id), indent=2), encoding="utf-8"
    )
    return target
