"""Focused tests for the read-only development tile enumerator (Spec 325 T003)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from harvester.v60.development_tile_loader import (
    enumerate_development_tiles,
    load_development_tile,
    summarize_enumeration,
)


class _StubExtractor:
    def __init__(self, height: np.ndarray) -> None:
        self.height = height

    def extract_height_257(self, _path: Path) -> tuple[np.ndarray, bool]:
        return self.height, True


def _make_tile(maps: Path, minimaps: Path, x: int, y: int, *, tex0: bool, obj0: bool, png: bool) -> None:
    (maps / f"development_{x}_{y}.adt").write_bytes(b"MCNK\x00\x00\x00\x00")
    if tex0:
        (maps / f"development_{x}_{y}_tex0.adt").write_bytes(b"MCNK\x00\x00\x00\x00")
    if obj0:
        (maps / f"development_{x}_{y}_obj0.adt").write_bytes(b"MCNK\x00\x00\x00\x00")
    if png:
        (minimaps / f"development_{x}_{y}.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def test_enumerator_with_and_without_tex0(tmp_path: Path) -> None:
    maps = tmp_path / "World" / "Maps" / "development"
    minimaps = tmp_path / "World" / "Textures" / "Minimap"
    maps.mkdir(parents=True)
    minimaps.mkdir(parents=True)

    _make_tile(maps, minimaps, 1, 2, tex0=True, obj0=True, png=True)
    _make_tile(maps, minimaps, 3, 4, tex0=False, obj0=False, png=True)
    _make_tile(maps, minimaps, 5, 6, tex0=False, obj0=False, png=False)
    (maps / "development_7_7.adt").write_bytes(b"")
    (maps / "development_notes.adt").write_bytes(b"MCNK\x00\x00\x00\x00")
    (minimaps / "development_99_99.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    result = enumerate_development_tiles(maps, minimaps)

    assert len(result.entries) == 3
    assert [(e.tile_x, e.tile_y) for e in result.entries] == [(1, 2), (3, 4), (5, 6)]
    assert result.entries[0].has_minimap and result.entries[0].has_alpha and result.entries[0].has_objects
    assert result.entries[1].has_minimap and not result.entries[1].has_alpha
    assert not result.entries[2].has_minimap
    assert result.with_minimap == 2
    assert result.with_alpha == 1
    assert result.with_objects == 1
    assert result.minimap_png_count == 3
    assert result.skipped == {"companion": 2, "invalid_stem": 1, "empty_adt": 1}


def test_load_and_summarize_non_flat_subset(tmp_path: Path) -> None:
    maps = tmp_path / "World" / "Maps" / "development"
    minimaps = tmp_path / "World" / "Textures" / "Minimap"
    maps.mkdir(parents=True)
    minimaps.mkdir(parents=True)
    _make_tile(maps, minimaps, 0, 0, tex0=True, obj0=False, png=True)
    _make_tile(maps, minimaps, 0, 1, tex0=False, obj0=False, png=True)

    result = enumerate_development_tiles(maps, minimaps)
    flat = np.zeros((257, 257), dtype=np.float32)
    non_flat = np.linspace(0.0, 100.0, 257 * 257, dtype=np.float32).reshape(257, 257)

    class _HeightByTile(_StubExtractor):
        def extract_height_257(self, path: Path) -> tuple[np.ndarray, bool]:
            return (non_flat if path.stem.endswith("_0_0") else flat), True

    summary = summarize_enumeration(result, _HeightByTile(flat))
    assert summary["root_adts"] == 2
    assert summary["with_minimap"] == 2
    assert summary["with_alpha"] == 1
    assert summary["non_flat"] == 1
    assert summary["flat"] == 1
    assert summary["load_failed"] == 0

    # load_development_tile returns None when the ADT is absent.
    missing = result.entries[0].__class__(
        tile_x=9,
        tile_y=9,
        adt_path=maps / "development_9_9.adt",
        minimap_path=None,
        tex0_path=None,
        obj0_path=None,
    )
    assert load_development_tile(missing) is None
