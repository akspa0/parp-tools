"""Read-only enumerator for the development map's own paired tiles (Spec 325 US1).

Reads the loose files under ``test_data/original_development`` directly: root ADTs,
matching minimap PNGs, optional ``_tex0.adt`` alpha splats, and optional ``_obj0.adt``
placements. No datastore, no MPQ, no writes.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from harvester.v60.development_ground_truth import (
    DevelopmentGroundTruthExtractor,
    DevelopmentTileData,
)

ROOT_ADT_RE = re.compile(r"^development_(\d+)_(\d+)\.adt$")
FLAT_HEIGHT_STD = 1e-3


@dataclass(frozen=True)
class DevelopmentTileEntry:
    """One root ADT and its companion paths (companions may be absent)."""

    tile_x: int
    tile_y: int
    adt_path: Path
    minimap_path: Path | None
    tex0_path: Path | None
    obj0_path: Path | None

    @property
    def has_minimap(self) -> bool:
        return self.minimap_path is not None

    @property
    def has_alpha(self) -> bool:
        return self.tex0_path is not None

    @property
    def has_objects(self) -> bool:
        return self.obj0_path is not None


@dataclass(frozen=True)
class DevelopmentTileEnumeration:
    """Deterministic enumeration of loose development root ADTs with named skip counts."""

    entries: tuple[DevelopmentTileEntry, ...]
    minimap_png_count: int
    skipped: dict[str, int]

    @property
    def with_minimap(self) -> int:
        return sum(1 for e in self.entries if e.has_minimap)

    @property
    def with_alpha(self) -> int:
        return sum(1 for e in self.entries if e.has_alpha)

    @property
    def with_objects(self) -> int:
        return sum(1 for e in self.entries if e.has_objects)


def default_minimap_dir(maps_dir: Path | str) -> Path:
    """Resolve the sibling ``World/Textures/Minimap`` directory for a maps directory."""
    maps = Path(maps_dir)
    cand = maps.parent.parent / "Textures" / "Minimap"
    return cand if cand.is_dir() else maps


def enumerate_development_tiles(
    maps_dir: Path | str,
    textures_dir: Path | str | None = None,
) -> DevelopmentTileEnumeration:
    """Enumerate root ADTs and companions without reading chunk payloads."""
    maps = Path(maps_dir)
    minimaps = Path(textures_dir) if textures_dir is not None else default_minimap_dir(maps)
    skipped: dict[str, int] = {"companion": 0, "invalid_stem": 0, "empty_adt": 0}
    entries: list[DevelopmentTileEntry] = []

    if maps.is_dir():
        for adt in sorted(maps.glob("development_*.adt")):
            if adt.stem.endswith(("_tex0", "_obj0")):
                skipped["companion"] += 1
                continue
            match = ROOT_ADT_RE.match(adt.name)
            if match is None:
                skipped["invalid_stem"] += 1
                continue
            if adt.stat().st_size == 0:
                skipped["empty_adt"] += 1
                continue
            tx, ty = int(match.group(1)), int(match.group(2))
            stem = f"development_{tx}_{ty}"
            minimap = minimaps / f"{stem}.png"
            tex0 = maps / f"{stem}_tex0.adt"
            obj0 = maps / f"{stem}_obj0.adt"
            entries.append(
                DevelopmentTileEntry(
                    tile_x=tx,
                    tile_y=ty,
                    adt_path=adt,
                    minimap_path=minimap if minimap.is_file() else None,
                    tex0_path=tex0 if tex0.is_file() else None,
                    obj0_path=obj0 if obj0.is_file() else None,
                )
            )

    minimap_png_count = (
        sum(1 for p in minimaps.glob("development_*.png") if p.is_file())
        if minimaps.is_dir()
        else 0
    )
    entries.sort(key=lambda e: (e.tile_x, e.tile_y))
    return DevelopmentTileEnumeration(tuple(entries), minimap_png_count, skipped)


def load_development_tile(
    entry: DevelopmentTileEntry,
    extractor: DevelopmentGroundTruthExtractor | None = None,
) -> DevelopmentTileData | None:
    """Load one enumerated tile's height, minimap, alpha mask, and building mask."""
    if not entry.adt_path.is_file():
        return None
    if extractor is None:
        extractor = DevelopmentGroundTruthExtractor(
            entry.adt_path.parent,
            entry.minimap_path.parent if entry.minimap_path is not None else None,
        )
    return extractor.load_tile(entry.tile_x, entry.tile_y)


def summarize_enumeration(
    enumeration: DevelopmentTileEnumeration,
    extractor: DevelopmentGroundTruthExtractor | None = None,
) -> dict[str, Any]:
    """Report paired-set counts and the non-flat subset using height only (read-only)."""
    if extractor is None and enumeration.entries:
        first = enumeration.entries[0]
        extractor = DevelopmentGroundTruthExtractor(
            first.adt_path.parent,
            first.minimap_path.parent if first.minimap_path is not None else None,
        )

    paired = [e for e in enumeration.entries if e.has_minimap]
    non_flat = 0
    flat = 0
    load_failed = 0
    for entry in paired:
        if extractor is None:
            load_failed += 1
            continue
        try:
            height, _ = extractor.extract_height_257(entry.adt_path)
        except (OSError, ValueError, struct.error):
            load_failed += 1
            continue
        if height.shape != (257, 257) or not np.isfinite(height).all():
            load_failed += 1
            continue
        if float(height.std()) < FLAT_HEIGHT_STD:
            flat += 1
        else:
            non_flat += 1

    return {
        "root_adts": len(enumeration.entries),
        "with_minimap": len(paired),
        "with_alpha": enumeration.with_alpha,
        "with_objects": enumeration.with_objects,
        "minimap_png_count": enumeration.minimap_png_count,
        "non_flat": non_flat,
        "flat": flat,
        "load_failed": load_failed,
        "skipped": dict(enumeration.skipped),
    }
