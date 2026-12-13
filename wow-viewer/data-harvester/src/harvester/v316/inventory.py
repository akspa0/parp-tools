"""Exporter inventory (Spec 316 T011, data-model §4/§11).

Enumerates every map, WDT, root/split ADT, WDL, minimap and PM4 companion under a
loose client root and emits the accounting ledger. Missing coverage is recorded
absent with a reason — silence is never used to mean absent (FR03).

MPQ/CASC clients are enumerated by the C# exporter (T012); this module owns the
loose-root path and the shared ledger schema so both sides produce identical rows.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import EraProfile, resolve_era_profile, validate_build_id

_ADT_RE = re.compile(
    r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})"
    r"(?P<suffix>_obj0|_obj1|_tex0|_tex1)?\.adt$",
    re.IGNORECASE,
)
_MINIMAP_RE = re.compile(
    r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})\.blp$", re.IGNORECASE
)
_PM4_RE = re.compile(
    r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})\.pm4$", re.IGNORECASE
)

_ADT_SUFFIX_KIND = {
    "": "adt_root",
    "_obj0": "adt_obj0",
    "_obj1": "adt_obj1",
    "_tex0": "adt_tex0",
    "_tex1": "adt_tex1",
}

INVENTORY_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("kind", pa.string()),
        ("source_path", pa.string()),
        ("size", pa.int64()),
        ("sha256", pa.string()),
        ("status", pa.string()),
        ("absent_reason", pa.string()),
    ]
)


@dataclass(frozen=True)
class InventoryEntry:
    build_id: str
    map: str
    tile_x: int
    tile_y: int
    kind: str
    source_path: str
    size: int
    sha256: str
    status: str
    absent_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "map": self.map,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "kind": self.kind,
            "source_path": self.source_path,
            "size": self.size,
            "sha256": self.sha256,
            "status": self.status,
            "absent_reason": self.absent_reason,
        }


@dataclass
class InventoryLedger:
    build_id: str
    era_profile: EraProfile
    rows: list[InventoryEntry]

    def summary(self) -> dict[str, Any]:
        present = [r for r in self.rows if r.status == "present"]
        absent = [r for r in self.rows if r.status == "absent"]
        by_kind: dict[str, dict[str, int]] = {}
        for row in self.rows:
            bucket = by_kind.setdefault(row.kind, {"present": 0, "absent": 0})
            bucket[row.status] += 1
        return {
            "build_id": self.build_id,
            "era_profile": self.era_profile.value,
            "maps": len({r.map for r in self.rows}),
            "present": len(present),
            "absent": len(absent),
            "by_kind": by_kind,
            "absent_reasons": sorted({r.absent_reason for r in absent if r.absent_reason}),
        }

    def write_parquet(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist([r.as_dict() for r in self.rows], schema=INVENTORY_SCHEMA)
        tmp = target.with_name(target.name + ".tmp")
        pq.write_table(table, tmp)
        tmp.replace(target)
        return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _classify(name: str) -> tuple[str, int, int, str] | None:
    """Return ``(kind, tile_x, tile_y, map)`` for a recognised map file."""
    lower = name.lower()
    if lower.endswith(".wdt"):
        return ("wdt", -1, -1, name[:-4])
    if lower.endswith(".wdl"):
        return ("wdl", -1, -1, name[:-4])
    match = _ADT_RE.match(name)
    if match:
        suffix = (match.group("suffix") or "").lower()
        return (
            _ADT_SUFFIX_KIND[suffix],
            int(match.group("x")),
            int(match.group("y")),
            match.group("map"),
        )
    match = _MINIMAP_RE.match(name)
    if match:
        return ("minimap", int(match.group("x")), int(match.group("y")), match.group("map"))
    match = _PM4_RE.match(name)
    if match:
        return ("pm4", int(match.group("x")), int(match.group("y")), match.group("map"))
    return None


def _iter_map_dirs(maps_dir: Path, maps: set[str] | None) -> Iterable[Path]:
    if not maps_dir.is_dir():
        return []
    wanted = {m.casefold() for m in maps} if maps else None
    return sorted(
        entry
        for entry in maps_dir.iterdir()
        if entry.is_dir() and (wanted is None or entry.name.casefold() in wanted)
    )


def build_inventory(
    client_root: Path | str,
    build_id: str,
    *,
    maps: set[str] | None = None,
    tiles: set[tuple[int, int]] | None = None,
    hash_files: bool = True,
) -> InventoryLedger:
    """Enumerate a loose client root into an accounting ledger."""
    validate_build_id(build_id)
    era = resolve_era_profile(build_id)
    root = Path(client_root)
    maps_dir = root / "World" / "Maps"
    minimaps_dir = root / "World" / "Minimaps"
    if not maps_dir.is_dir():
        raise FileNotFoundError(f"no World/Maps under {root}")

    rows: list[InventoryEntry] = []
    for map_dir in _iter_map_dirs(maps_dir, maps):
        map_name = map_dir.name
        found: dict[str, list[InventoryEntry]] = {}
        for file_path in sorted(map_dir.iterdir()):
            if not file_path.is_file():
                continue
            classified = _classify(file_path.name)
            if classified is None:
                continue
            kind, tile_x, tile_y, _ = classified
            if tiles is not None and tile_x >= 0 and (tile_x, tile_y) not in tiles:
                continue
            entry = InventoryEntry(
                build_id=build_id,
                map=map_name,
                tile_x=tile_x,
                tile_y=tile_y,
                kind=kind,
                source_path=file_path.relative_to(root).as_posix().lower(),
                size=file_path.stat().st_size,
                sha256=_sha256_file(file_path) if hash_files else "",
                status="present",
            )
            rows.append(entry)
            found.setdefault(kind, []).append(entry)

        minimap_dir = minimaps_dir / map_name
        if minimap_dir.is_dir():
            for file_path in sorted(minimap_dir.iterdir()):
                classified = _classify(file_path.name)
                if classified is None or classified[0] != "minimap":
                    continue
                _, tile_x, tile_y, _ = classified
                if tiles is not None and (tile_x, tile_y) not in tiles:
                    continue
                entry = InventoryEntry(
                    build_id=build_id,
                    map=map_name,
                    tile_x=tile_x,
                    tile_y=tile_y,
                    kind="minimap",
                    source_path=file_path.relative_to(root).as_posix().lower(),
                    size=file_path.stat().st_size,
                    sha256=_sha256_file(file_path) if hash_files else "",
                    status="present",
                )
                rows.append(entry)
                found.setdefault("minimap", []).append(entry)

        if "wdt" not in found:
            rows.append(_absent(build_id, map_name, "wdt", "wdt_missing"))
        if "wdl" not in found:
            rows.append(_absent(build_id, map_name, "wdl", "wdl_missing"))
        if "minimap" not in found:
            rows.append(_absent(build_id, map_name, "minimap", "minimap_missing"))

        root_tiles = {(r.tile_x, r.tile_y) for r in found.get("adt_root", [])}
        companion_tiles = {
            (r.tile_x, r.tile_y)
            for kind in ("adt_obj0", "adt_obj1", "adt_tex0", "adt_tex1")
            for r in found.get(kind, [])
        }
        for tile_x, tile_y in sorted(companion_tiles - root_tiles):
            rows.append(
                _absent(
                    build_id,
                    map_name,
                    "adt_root",
                    "root_missing",
                    tile_x=tile_x,
                    tile_y=tile_y,
                )
            )

    return InventoryLedger(build_id=build_id, era_profile=era, rows=rows)


def _absent(
    build_id: str,
    map_name: str,
    kind: str,
    reason: str,
    *,
    tile_x: int = -1,
    tile_y: int = -1,
) -> InventoryEntry:
    return InventoryEntry(
        build_id=build_id,
        map=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        kind=kind,
        source_path="",
        size=0,
        sha256="",
        status="absent",
        absent_reason=reason,
    )
