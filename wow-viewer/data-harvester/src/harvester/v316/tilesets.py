"""Derived ``mcly_tileset_ids`` lane (Spec 316 T049, FR08).

``mcly_texture_ids`` are indices into the tile's MTEX string table, not DBC ids.
Resolving them to a tileset id needs a path→tileset mapping, which is a DBC
product (``TextureFileData``/``ManifestInterfaceData``). This lane consumes an
operator/DBC-supplied ``metadata/<build_id>/tileset_map.parquet`` and writes the
resolved grid into the **derived** layer.

Fail-closed: when the mapping table is absent the lane writes nothing and
returns ``status="absent"`` with ``reason="tileset_map_missing"``. It never
invents a tileset id.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import CHUNK_GRID, SCHEMA_VERSION
from .plainfile import PlainZarrArray

TILESET_MAP_SCHEMA = pa.schema(
    [
        ("texture_path", pa.string()),
        ("tileset_id", pa.int32()),
    ]
)

TILESET_INDEX_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("rev_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("layers", pa.int32()),
        ("resolved_layers", pa.int32()),
        ("unresolved_layers", pa.int32()),
        ("derivation", pa.string()),
        ("path", pa.string()),
    ]
)


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").strip().lstrip("/").lower()


def load_tileset_map(archive: Path | str, build_id: str) -> dict[str, int]:
    path = Path(archive) / "metadata" / build_id / "tileset_map.parquet"
    if not path.exists():
        return {}
    mapping: dict[str, int] = {}
    for row in pq.read_table(path).to_pylist():
        name = _normalize_path(str(row.get("texture_path", "")))
        if name:
            mapping[name] = int(row.get("tileset_id", -1))
    return mapping


def _read_mtex_rows(path: Path) -> list[str]:
    data = path.read_bytes()
    if len(data) < 8:
        return []
    row_count, row_bytes = struct.unpack_from("<II", data, 0)
    rows: list[str] = []
    offset = 8
    if row_bytes:
        for _ in range(row_count):
            rows.append(data[offset : offset + row_bytes].decode("utf-8", errors="replace"))
            offset += row_bytes
    else:
        for _ in range(row_count):
            if offset + 4 > len(data):
                break
            length = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            rows.append(data[offset : offset + length].decode("utf-8", errors="replace"))
            offset += length
    return rows


def _tiles(archive: Path, rev_id: str, maps: set[str] | None) -> tuple[str, set[tuple[str, int, int]]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        raise ValueError(f"{catalog} is missing; the archive has no catalog")
    build_id = ""
    tiles: set[tuple[str, int, int]] = set()
    for row in pq.read_table(catalog).to_pylist():
        if row["rev_id"] != rev_id or not bool(row["present"]):
            continue
        if row["kind"] not in ("mtex_texture_paths", "mcly_texture_ids"):
            continue
        if maps is not None and row["map"] not in maps:
            continue
        build_id = str(row["build_id"])
        tiles.add((str(row["map"]), int(row["tile_x"]), int(row["tile_y"])))
    if not build_id:
        raise ValueError(f"unknown revision {rev_id!r}")
    return build_id, tiles


def build_tileset_ids(
    archive: Path | str,
    rev_id: str,
    *,
    maps: set[str] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Resolve ``mcly_texture_ids`` to tileset ids in the derived layer."""
    root = Path(archive)
    build_id, tiles = _tiles(root, rev_id, maps)
    mapping = load_tileset_map(root, build_id)
    if not mapping:
        return {
            "rev_id": rev_id,
            "build_id": build_id,
            "status": "absent",
            "reason": "tileset_map_missing",
            "tiles": len(tiles),
            "written": 0,
            "derivation": "derived:tileset-ids",
            "schema_version": SCHEMA_VERSION,
        }

    target = root / "derived" / "tileset_ids" / rev_id
    index_rows: list[dict[str, Any]] = []
    written = 0
    for map_name, tile_x, tile_y in sorted(tiles):
        mtex_path = (
            root / "revisions" / rev_id / "signals" / map_name / "mtex_texture_paths"
            / "tiles" / f"{tile_y}_{tile_x}.bin"
        )
        mcly_path = (
            root / "revisions" / rev_id / "signals" / map_name / "mcly_texture_ids"
        )
        if not mtex_path.exists() or not mcly_path.exists():
            continue
        names = _read_mtex_rows(mtex_path)
        ids = np.asarray(
            PlainZarrArray(mcly_path).read_prefix((tile_y, tile_x)), dtype=np.int32
        ).reshape(CHUNK_GRID, CHUNK_GRID, 4)
        resolved = np.full((CHUNK_GRID, CHUNK_GRID, 4), -1, dtype=np.int32)
        layers = 0
        resolved_layers = 0
        for row in range(CHUNK_GRID):
            for col in range(CHUNK_GRID):
                for layer in range(4):
                    texture_index = int(ids[row, col, layer])
                    if texture_index < 0:
                        continue
                    layers += 1
                    if texture_index >= len(names):
                        continue
                    tileset = mapping.get(_normalize_path(names[texture_index]))
                    if tileset is None:
                        continue
                    resolved[row, col, layer] = tileset
                    resolved_layers += 1

        entry = {
            "build_id": build_id,
            "rev_id": rev_id,
            "map": map_name,
            "tile_x": tile_x,
            "tile_y": tile_y,
            "layers": layers,
            "resolved_layers": resolved_layers,
            "unresolved_layers": layers - resolved_layers,
            "derivation": "derived:tileset-ids",
            "path": f"derived/tileset_ids/{rev_id}/{map_name}/{tile_x}_{tile_y}.npz",
        }
        index_rows.append(entry)
        if dry_run:
            continue
        tile_dir = target / map_name
        tile_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tile_dir / f"{tile_x}_{tile_y}.npz", tileset_ids=resolved)
        written += 1

    if not dry_run and index_rows:
        pq.write_table(
            pa.Table.from_pylist(index_rows, schema=TILESET_INDEX_SCHEMA),
            target / "index.parquet",
        )

    return {
        "rev_id": rev_id,
        "build_id": build_id,
        "status": "ok",
        "tiles": len(index_rows),
        "written": written,
        "dry_run": dry_run,
        "layers": sum(row["layers"] for row in index_rows),
        "resolved_layers": sum(row["resolved_layers"] for row in index_rows),
        "unresolved_layers": sum(row["unresolved_layers"] for row in index_rows),
        "derivation": "derived:tileset-ids",
        "schema_version": SCHEMA_VERSION,
    }


def load_tileset_index(archive: Path | str, rev_id: str) -> list[dict[str, Any]]:
    path = Path(archive) / "derived" / "tileset_ids" / rev_id / "index.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def load_tileset_ids(
    archive: Path | str, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> np.ndarray:
    path = (
        Path(archive) / "derived" / "tileset_ids" / rev_id / map_name
        / f"{tile_x}_{tile_y}.npz"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return np.asarray(data["tileset_ids"], dtype=np.int32)
