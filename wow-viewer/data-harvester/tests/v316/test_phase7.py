"""Phase 7 tests: coverage, DBC, textures, minimaps, control corpus, masks."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from PIL import Image

from harvester.v316.contracts import (
    DEFERRED_KINDS,
    DERIVED_OPTIONAL_KINDS,
    REQUIRED_KINDS,
)
from harvester.v316.control import build_control_corpus
from harvester.v316.coverage import FR07_BASELINE, coverage_report
from harvester.v316.dbc import build_dbc_tables, read_table
from harvester.v316.masks import liquid_mask_from_instances, rasterize_object_mask
from harvester.v316.minimaps import store_synthesized_minimap, synthesize_minimap
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from harvester.v316.textures import load_texture_index, store_texture
from tests.v316.fixtures import (
    frame_for,
    synthetic_height_257,
    synthetic_mcvt,
)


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


def test_coverage_report(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    rev = _build_archive(archive_root, allowed_roots)
    report = coverage_report(archive_root, rev.rev_id)
    assert report["kinds"]["mcvt"]["status"] == "present"
    assert report["kinds"]["height_257"]["status"] == "present"
    assert report["kinds"]["mcnr"]["status"] == "not-harvested"
    assert report["totals"]["baseline"] == len(FR07_BASELINE)
    assert report["totals"]["present"] == 2


def test_coverage_a12_tiers(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    """A deferred kind is not a gap; only a required kind with no rows is."""
    rev = _build_archive(archive_root, allowed_roots)
    report = coverage_report(archive_root, rev.rev_id)
    kinds = report["kinds"]

    for kind in sorted(DEFERRED_KINDS):
        assert kinds[kind]["status"] == "deferred", kind
        assert kinds[kind]["tier"] == "deferred"
        assert kinds[kind]["is_gap"] is False
    for kind in sorted(DERIVED_OPTIONAL_KINDS):
        assert kinds[kind]["status"] == "derived-optional", kind
        assert kinds[kind]["tier"] == "derived-optional"
        assert kinds[kind]["is_gap"] is False

    assert kinds["mcnr"]["status"] == "not-harvested"
    assert kinds["mcnr"]["tier"] == "required"
    assert kinds["mcnr"]["is_gap"] is True

    assert report["totals"]["deferred"] == len(DEFERRED_KINDS)
    assert report["totals"]["derived_optional"] == len(DERIVED_OPTIONAL_KINDS)
    assert report["totals"]["baseline"] == len(REQUIRED_KINDS)
    assert report["totals"]["required_gaps"] >= 1
    assert report["totals"]["registered"] == len(kinds)


def _write_wdbc(path: Path) -> None:
    strings = b"\x00Icecrown\x00Northrend\x00"
    records = [
        struct.pack("<III", 1, 1, 0),
        struct.pack("<III", 2, 10, 1),
    ]
    payload = b"".join(records)
    header = b"WDBC" + struct.pack("<IIII", len(records), 3, 12, len(strings))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload + strings)


def test_dbc_read_and_build(tmp_path: Path) -> None:
    client = tmp_path / "client"
    _write_wdbc(client / "DBFilesClient" / "AreaTable.dbc")
    table = read_table(client / "DBFilesClient" / "AreaTable.dbc", "AreaTable")
    assert [row["name"] for row in table.rows] == ["Icecrown", "Northrend"]
    assert table.rows[1]["parent_id"] == 1

    archive = tmp_path / "archive"
    summary = build_dbc_tables(client, "3_0_1_8303", archive)
    assert summary["written"] == ["AreaTable"]
    assert "Map" in summary["missing"]
    rows = pq.read_table(archive / "dbc" / "3_0_1_8303" / "AreaTable.parquet").to_pylist()
    assert len(rows) == 2
    assert rows[0]["resolver"] == "WDBC"


def test_texture_store_measures_alpha(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    image = Image.new("RGBA", (8, 4), (10, 20, 30, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    row = store_texture(
        archive,
        "3_0_1_8303",
        buffer.getvalue(),
        texture_id=42,
        scope="tileset",
        source_blp_path="tilesets/foo.blp",
        source_blp_sha256="a" * 64,
    )
    assert row["width"] == 8 and row["height"] == 4
    assert row["has_alpha"] is True
    assert (archive / "textures" / "3_0_1_8303" / f"{row['png_sha256']}.png").exists()
    index = load_texture_index(archive, "3_0_1_8303")
    assert len(index) == 1
    assert index[0]["texture_id"] == 42


def test_minimap_synthesis_and_store(tmp_path: Path) -> None:
    height = synthetic_height_257(0)
    rgb = synthesize_minimap(height)
    assert rgb.shape == (256, 256, 3)
    assert rgb.max() > 0
    archive = tmp_path / "archive"
    row = store_synthesized_minimap(
        archive, "3_0_1_8303", "Northrend", 12, 28, rgb
    )
    assert row["derivation"] == "derived:synthesized-minimap"
    assert row["generator"] == "hillshade-v1"
    assert (archive / "derived" / "minimaps" / "3_0_1_8303" / "Northrend" / "12_28.png").exists()
    index = pq.read_table(
        archive / "derived" / "minimaps" / "3_0_1_8303" / "Northrend" / "index.parquet"
    ).to_pylist()
    assert len(index) == 1


def test_control_corpus(tmp_path: Path) -> None:
    manifest = build_control_corpus(tmp_path / "control", count=2)
    assert len(manifest["entries"]) == 2
    assert manifest["label"] == "control"
    for entry in manifest["entries"]:
        entry_dir = tmp_path / "control" / entry["id"]
        assert (entry_dir / "height_257.npy").exists()
        assert (entry_dir / "minimap.png").exists()
    saved = json.loads((tmp_path / "control" / "manifest.json").read_text(encoding="utf-8"))
    assert saved["derivation"] == "derived:control-corpus"


def test_object_mask() -> None:
    mask = rasterize_object_mask([{"x": 0.5, "y": 0.5, "radius": 0.02}])
    assert mask.shape == (257, 257)
    assert mask.sum() > 0
    assert mask[128, 128] == pytest.approx(1.0)


def test_liquid_mask() -> None:
    mask = liquid_mask_from_instances(
        [{"chunk_row": 0, "chunk_col": 0, "x_offset": 0, "y_offset": 0, "width": 16, "height": 16}]
    )
    assert mask.shape == (257, 257)
    assert mask[0, 0] == pytest.approx(1.0)
    assert mask[15, 15] == pytest.approx(1.0)
    assert mask[200, 200] == pytest.approx(0.0)
