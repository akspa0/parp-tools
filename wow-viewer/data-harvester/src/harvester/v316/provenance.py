"""PM4/MPRR provenance table (Spec 316 T036, 315 A3).

Records the PM4 source digest and decode status per tile so a PM4-sourced tile
can be distinguished from an ADT-sourced one. The recovery lane itself consumes
the C# `Pm4TerrainRecoverySupport`; this table is the provenance half.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION

PM4_PROVENANCE_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("source_path", pa.string()),
        ("source_sha256", pa.string()),
        ("decode_status", pa.string()),
        ("mprr_rows", pa.int32()),
        ("mprl_rows", pa.int32()),
        ("notes", pa.string()),
    ]
)


def record_pm4_provenance(
    archive: Path | str,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    *,
    source_path: str,
    source_sha256: str,
    decode_status: str = "decoded",
    mprr_rows: int = 0,
    mprl_rows: int = 0,
    notes: str = "",
) -> dict[str, Any]:
    """Upsert one tile's PM4 provenance row."""
    target = Path(archive) / "pm4" / build_id
    target.mkdir(parents=True, exist_ok=True)
    path = target / "provenance.parquet"
    row = {
        "build_id": build_id,
        "map": map_name,
        "tile_x": int(tile_x),
        "tile_y": int(tile_y),
        "source_path": source_path,
        "source_sha256": source_sha256,
        "decode_status": decode_status,
        "mprr_rows": int(mprr_rows),
        "mprl_rows": int(mprl_rows),
        "notes": notes,
    }
    if path.exists():
        existing = [
            r
            for r in pq.read_table(path).to_pylist()
            if not (
                r["map"] == map_name
                and int(r["tile_x"]) == tile_x
                and int(r["tile_y"]) == tile_y
            )
        ]
        table = pa.Table.from_pylist(existing + [row], schema=PM4_PROVENANCE_SCHEMA)
    else:
        table = pa.Table.from_pylist([row], schema=PM4_PROVENANCE_SCHEMA)
    pq.write_table(table, path)
    return {**row, "schema_version": SCHEMA_VERSION}


def load_pm4_provenance(archive: Path | str, build_id: str) -> list[dict[str, Any]]:
    path = Path(archive) / "pm4" / build_id / "provenance.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def record_pm4_provenance_from_transfer(
    archive: Path | str,
    build_id: str,
    summary_path: Path | str,
) -> dict[str, Any]:
    """Record the PM4 provenance block emitted by ``donor-archive-transfer``.

    The C# transfer writes a summary JSON with a ``pm4`` block when the tile's
    terrain came from the PM4/MPRR recovery lane (T036). This closes the loop:
    the tile's provenance lands in the archive's ``pm4/<build>/provenance.parquet``
    instead of only in a sidecar file.
    """
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    block = summary.get("pm4")
    if not block:
        raise ValueError(f"{summary_path}: no pm4 block (tile was not PM4-sourced)")

    tile = str(summary.get("tile", ""))
    parts = tile.split("_")
    if len(parts) != 2:
        raise ValueError(f"{summary_path}: tile must be x_y, got {tile!r}")
    tile_x, tile_y = int(parts[0]), int(parts[1])

    return record_pm4_provenance(
        archive,
        build_id,
        str(summary["map"]),
        tile_x,
        tile_y,
        source_path=str(block.get("source_path", "")),
        source_sha256=str(block.get("source_sha256", "")),
        decode_status=str(block.get("decode_status", "decoded")),
        mprr_rows=int(block.get("mprr_rows", 0)),
        mprl_rows=int(block.get("mprl_rows", 0)),
        notes=str(block.get("terrain_adt") or ""),
    )
