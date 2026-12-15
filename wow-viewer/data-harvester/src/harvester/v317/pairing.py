"""Pairing ledger for Spec 317 (T012).

Pairs every development minimap with its real ADT tile and records the measured terrain span and the
WDL anchors. The ADT/WDL facts come from the C# ``development-tile-inventory`` verb so no format code
is duplicated in Python.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

MIN_REAL_TERRAIN_SPAN_YD = 1.0
MINIMAP_PATTERN = re.compile(r"^development_(\d+)_(\d+)\.png$", re.IGNORECASE)

PAIRED = "paired"
MINIMAP_ONLY = "minimap_only"
ADT_ONLY = "adt_only"


class PairingError(ValueError):
    """A pairing input or row violates the Spec 317 contract."""


@dataclass(frozen=True)
class PairingRow:
    tile_x: int
    tile_y: int
    minimap_path: str | None
    minimap_sha256: str | None
    adt_path: str | None
    adt_sha256: str | None
    has_real_terrain: bool
    terrain_span_yd: float
    wdl_outer_17: list[float] | None
    wdl_inner_16: list[float] | None
    status: str
    reason: str | None

    @property
    def pairing_id(self) -> str:
        return f"development/{self.tile_x}_{self.tile_y}"

    def to_row(self) -> dict[str, Any]:
        return {
            "pairing_id": self.pairing_id,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "minimap_path": self.minimap_path,
            "minimap_sha256": self.minimap_sha256,
            "adt_path": self.adt_path,
            "adt_sha256": self.adt_sha256,
            "has_real_terrain": self.has_real_terrain,
            "terrain_span_yd": self.terrain_span_yd,
            "wdl_outer_17": self.wdl_outer_17,
            "wdl_inner_16": self.wdl_inner_16,
            "status": self.status,
            "reason": self.reason,
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inventory(path: str | Path) -> dict[tuple[int, int], dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tiles = payload.get("tiles")
    if not isinstance(tiles, list):
        raise PairingError("inventory has no 'tiles' list")
    inventory: dict[tuple[int, int], dict[str, Any]] = {}
    for tile in tiles:
        key = (int(tile["tileX"]), int(tile["tileY"]))
        if key in inventory:
            raise PairingError(f"duplicate inventory tile: {key[0]}_{key[1]}")
        inventory[key] = tile
    return inventory


def _minimaps(minimap_dir: str | Path) -> dict[tuple[int, int], Path]:
    root = Path(minimap_dir)
    if not root.is_dir():
        raise PairingError(f"not a directory: {root}")
    found: dict[tuple[int, int], Path] = {}
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        match = MINIMAP_PATTERN.match(path.name)
        if not match:
            continue
        key = (int(match.group(1)), int(match.group(2)))
        if key in found:
            raise PairingError(f"duplicate minimap tile: {key[0]}_{key[1]}")
        found[key] = path
    return found


def build_pairing(
    minimap_dir: str | Path,
    inventory_path: str | Path,
    out_dir: str | Path,
    *,
    apply: bool,
) -> dict[str, Any]:
    """Build the pairing ledger and return the summary."""
    minimaps = _minimaps(minimap_dir)
    inventory = load_inventory(inventory_path)
    rows: list[PairingRow] = []

    for key in sorted(set(minimaps) | set(inventory), key=lambda item: (item[1], item[0])):
        tile_x, tile_y = key
        minimap = minimaps.get(key)
        adt = inventory.get(key)
        adt_present = adt is not None and bool(adt.get("adtPath"))
        minimap_sha = file_sha256(minimap) if minimap is not None else None
        span = float(adt["terrainSpanYd"]) if adt is not None else 0.0
        has_real = adt_present and span >= MIN_REAL_TERRAIN_SPAN_YD
        if minimap is not None and adt_present:
            status, reason = PAIRED, None
        elif minimap is not None:
            status, reason = MINIMAP_ONLY, "no_adt"
        else:
            status, reason = ADT_ONLY, "no_minimap"
        rows.append(
            PairingRow(
                tile_x=tile_x,
                tile_y=tile_y,
                minimap_path=minimap.name if minimap is not None else None,
                minimap_sha256=minimap_sha,
                adt_path=str(adt["adtPath"]) if adt_present else None,
                adt_sha256=str(adt["adtSha256"]) if adt_present else None,
                has_real_terrain=has_real,
                terrain_span_yd=span,
                wdl_outer_17=list(adt["wdlOuter17"]) if adt and adt.get("wdlOuter17") else None,
                wdl_inner_16=list(adt["wdlInner16"]) if adt and adt.get("wdlInner16") else None,
                status=status,
                reason=reason,
            )
        )

    summary = {
        "minimaps": len(minimaps),
        "adts": len(inventory),
        "paired": sum(1 for row in rows if row.status == PAIRED),
        "minimap_only": sum(1 for row in rows if row.status == MINIMAP_ONLY),
        "adt_only": sum(1 for row in rows if row.status == ADT_ONLY),
        "real_terrain": sum(1 for row in rows if row.has_real_terrain),
        "flat_or_blank": sum(1 for row in rows if not row.has_real_terrain),
        "unmatched_reasons": _reason_counts(rows),
        "dry_run": not apply,
    }

    if apply:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        write_pairing(target / "pairing.parquet", rows)
        (target / "pairing-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    return summary


def _reason_counts(rows: Iterable[PairingRow]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if row.reason:
            counts[row.reason] = counts.get(row.reason, 0) + 1
    return counts


def _pairing_schema() -> pa.Schema:
    return pa.schema(
        [
            ("pairing_id", pa.string()),
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("minimap_path", pa.string()),
            ("minimap_sha256", pa.string()),
            ("adt_path", pa.string()),
            ("adt_sha256", pa.string()),
            ("has_real_terrain", pa.bool_()),
            ("terrain_span_yd", pa.float32()),
            ("wdl_outer_17", pa.list_(pa.float32())),
            ("wdl_inner_16", pa.list_(pa.float32())),
            ("status", pa.string()),
            ("reason", pa.string()),
        ]
    )


def write_pairing(path: str | Path, rows: Iterable[PairingRow]) -> None:
    ordered = sorted(rows, key=lambda row: (row.tile_y, row.tile_x))
    table = pa.Table.from_pylist([row.to_row() for row in ordered], schema=_pairing_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_pairing(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()
