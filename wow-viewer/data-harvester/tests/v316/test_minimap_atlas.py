"""Minimap tileset atlas tests (Spec 316 A7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from harvester.v316.minimap_atlas import (
    build_minimap_atlas,
    dominant_texture_id,
    tile_signature,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for


def test_dominant_texture_id_picks_most_frequent() -> None:
    mcly = np.zeros((16, 16, 4), dtype=np.int32)
    mcly[:, :, 0] = 100
    mcly[0, 0, 1] = 200
    assert dominant_texture_id(mcly) == 100
    assert dominant_texture_id(None) == -1


def test_tile_signature_is_stable_and_colour_sensitive() -> None:
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[..., 0] = 128
    mcly = np.zeros((16, 16, 4), dtype=np.int32)
    mcly[:, :, 0] = 100
    first = tile_signature(rgb, mcly)
    assert first == tile_signature(rgb.copy(), mcly)
    rgb[..., 0] = 200
    assert first != tile_signature(rgb, mcly)


def _write_tile(store, rev, map_name: str, red: int) -> None:
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[..., 0] = red
    header, payload = frame_for(
        "minimap_rgb",
        rgb.tobytes(),
        map_name=map_name,
        dtype="uint8",
        shape=(256, 256, 3),
    )
    store.write_frame(rev, Frame(header, payload))
    mcly = np.zeros((16, 16, 4), dtype=np.int32)
    mcly[:, :, 0] = 100
    header, payload = frame_for(
        "mcly_texture_ids",
        mcly.tobytes(),
        map_name=map_name,
        dtype="int32",
        shape=(16, 16, 4),
    )
    store.write_frame(rev, Frame(header, payload))


def test_build_minimap_atlas_groups_identical_tiles(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    _write_tile(store, rev, "MapA", red=128)
    _write_tile(store, rev, "MapB", red=128)
    _write_tile(store, rev, "MapC", red=200)
    store.finalize(rev)

    summary = build_minimap_atlas(archive_root, rev.rev_id, maps={"MapA", "MapB", "MapC"})
    assert summary["tiles"] == 3
    assert summary["tilesets"] == 2
    assert (archive_root / "atlas" / "minimap_tiles.parquet").exists()
    assert (archive_root / "atlas" / "minimap_tilesets.parquet").exists()
    assert (archive_root / "atlas" / "minimap_summary.json").exists()
