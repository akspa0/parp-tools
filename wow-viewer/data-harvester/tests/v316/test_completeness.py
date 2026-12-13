"""Complete-tile audit tests (T037)."""

from __future__ import annotations

from pathlib import Path

from harvester.v316.completeness import audit_map, audit_tile
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for, synthetic_height_257, synthetic_mcvt


def _build_archive(archive_root: Path, allowed_roots: tuple[Path, ...]):
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    store.write_frame(rev, Frame(header, payload))
    height = synthetic_height_257(0).tobytes()
    header, height = frame_for("height_257", height, shape=(257, 257))
    store.write_frame(rev, Frame(header, height))
    store.finalize(rev)
    return rev


def test_terrain_only_tile_is_incomplete(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev = _build_archive(archive_root, allowed_roots)
    report = audit_tile(archive_root, rev.rev_id, "Northrend", 12, 28)
    assert report["fields"]["terrain"]["mcvt"] == "present"
    assert report["fields"]["mccv"]["mccv_rgb"] == "missing"
    assert report["fields"]["textures"]["mcly_texture_ids"] == "missing"
    assert report["fields"]["placements"]["mddf"] == "missing"
    assert report["complete"] is False
    assert set(report["missing_groups"]) == {"mccv", "textures", "placements"}


def test_audit_map_counts(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    rev = _build_archive(archive_root, allowed_roots)
    report = audit_map(archive_root, rev.rev_id, "Northrend")
    assert report["tiles"] == 1
    assert report["complete"] == 0
    assert report["incomplete"] == 1
    assert report["reports"][0]["tile"] == "12_28"
