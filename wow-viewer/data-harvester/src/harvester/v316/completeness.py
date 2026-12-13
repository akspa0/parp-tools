"""Complete-tile audit (Spec 316 T037, 315 A2).

Checks that a reconstructed tile carries terrain, MCCV, texture layers and
placements. Missing fields are named; the audit never treats a terrain-only tile
as complete.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION

#: A2 completeness groups. A group is satisfied when at least one kind is present.
REQUIRED_GROUPS: dict[str, tuple[str, ...]] = {
    "terrain": ("mcvt", "height_257"),
    "mccv": ("mccv_rgb",),
    "textures": ("mcly_texture_ids", "alpha_256"),
    "placements": ("mddf", "modf"),
}


def _tile_rows(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> list[dict[str, Any]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"no catalog.parquet under {archive}")
    return [
        row
        for row in pq.read_table(catalog).to_pylist()
        if row["rev_id"] == rev_id
        and row["map"] == map_name
        and int(row["tile_x"]) == tile_x
        and int(row["tile_y"]) == tile_y
        and bool(row["present"])
    ]


def audit_tile(
    archive: Path | str,
    rev_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> dict[str, Any]:
    root = Path(archive)
    rows = _tile_rows(root, rev_id, map_name, tile_x, tile_y)
    present = {row["kind"] for row in rows}
    fields: dict[str, dict[str, str]] = {}
    missing: list[str] = []
    for group, kinds in REQUIRED_GROUPS.items():
        fields[group] = {
            kind: ("present" if kind in present else "missing") for kind in kinds
        }
        if not any(kind in present for kind in kinds):
            missing.append(group)
    return {
        "rev_id": rev_id,
        "map": map_name,
        "tile": f"{tile_x}_{tile_y}",
        "fields": fields,
        "missing_groups": missing,
        "complete": not missing,
        "schema_version": SCHEMA_VERSION,
    }


def audit_map(
    archive: Path | str, rev_id: str, map_name: str
) -> dict[str, Any]:
    root = Path(archive)
    catalog = root / "catalog.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"no catalog.parquet under {root}")
    tiles = sorted(
        {
            (int(row["tile_x"]), int(row["tile_y"]))
            for row in pq.read_table(catalog).to_pylist()
            if row["rev_id"] == rev_id and row["map"] == map_name and bool(row["present"])
        }
    )
    reports = [audit_tile(root, rev_id, map_name, x, y) for x, y in tiles]
    return {
        "rev_id": rev_id,
        "map": map_name,
        "tiles": len(reports),
        "complete": sum(1 for report in reports if report["complete"]),
        "incomplete": sum(1 for report in reports if not report["complete"]),
        "reports": reports,
        "schema_version": SCHEMA_VERSION,
    }
