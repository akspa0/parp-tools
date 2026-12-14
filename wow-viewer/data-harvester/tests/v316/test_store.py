"""TensorStore archive writer tests (T006/T013/T014)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from harvester.v316.plainfile import PlainZarrArray
from harvester.v316.store import (
    ArchiveContainmentError,
    DonorArchiveStore,
    RevisionStateError,
)
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for, synthetic_height_257, synthetic_mcvt


def _store(archive_root: Path, allowed_roots: tuple[Path, ...], **kwargs) -> DonorArchiveStore:
    return DonorArchiveStore(archive_root, allowed_roots=allowed_roots, **kwargs)


def _mcvt_frame(chunk_row: int = 3, chunk_col: int = 5):
    payload = synthetic_mcvt(0, chunk_row, chunk_col, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=chunk_row, chunk_col=chunk_col)
    return Frame(header, payload)


def test_containment_refused(tmp_path: Path) -> None:
    with pytest.raises(ArchiveContainmentError):
        DonorArchiveStore(tmp_path / "elsewhere", allowed_roots=(tmp_path / "allowed",))


def test_write_finalize_and_catalog(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision(
        "3_0_1_8303", patch_identity="3.0.1.8303", source_fingerprint="fp"
    )
    result = store.write_frame(rev, _mcvt_frame())
    assert result.status == "written"
    summary = store.finalize(rev)
    assert summary["state"] == "complete"
    assert summary["objects_written"] == 1
    assert summary["tile_count"] == 1
    assert summary["chunk_count"] == 1

    rows = pq.read_table(archive_root / "catalog.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["present"] is True
    assert rows[0]["chunk"] == 53
    assert rows[0]["kind"] == "mcvt"

    presence = PlainZarrArray(
        archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "present_mcvt"
    )
    assert int(presence.read((28, 12, 53))) == 1

    revisions = pq.read_table(archive_root / "revisions.parquet").to_pylist()
    assert revisions[0]["state"] == "complete"
    assert revisions[0]["revision"] == 1
    assert (archive_root / "revisions" / rev.rev_id / "COMPLETE.json").exists()


def test_unchanged_frame_is_skipped(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    assert store.write_frame(rev, _mcvt_frame()).status == "written"
    assert store.write_frame(rev, _mcvt_frame()).status == "skipped"
    assert rev.counters.objects_skipped_unchanged == 1


def test_grid_kind_written(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_height_257(0).tobytes()
    header, payload = frame_for("height_257", payload, shape=(257, 257))
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    array = PlainZarrArray(
        archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "height_257"
    )
    assert array.shape == (64, 64, 257, 257)
    assert array.read_prefix((28, 12)).shape == (257, 257)


def test_dry_run_writes_nothing(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = _store(archive_root, allowed_roots, dry_run=True)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    result = store.write_frame(rev, _mcvt_frame())
    assert result.status == "written" and result.dry_run
    summary = store.finalize(rev)
    assert summary["dry_run"] is True
    assert not archive_root.exists()


def test_complete_revision_is_immutable(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    store.write_frame(rev, _mcvt_frame())
    store.finalize(rev)
    with pytest.raises(RevisionStateError):
        store.open_revision("3_0_1_8303", rev_id=rev.rev_id)


def test_absent_frame_recorded(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    header, payload = frame_for(
        "mcvt",
        synthetic_mcvt(0, 3, 5, 0.0).tobytes(),
        chunk_row=3,
        chunk_col=5,
        absent_reason="era_unavailable",
    )
    result = store.write_frame(rev, Frame(header, payload))
    assert result.status == "absent"
    store.finalize(rev)
    rows = pq.read_table(archive_root / "catalog.parquet").to_pylist()
    assert rows[0]["present"] is False
    assert rows[0]["absent_reason"] == "era_unavailable"
    assert rev.counters.unavailable["mcvt"] == "era_unavailable"


def test_resume_preserves_counts_and_rows(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    assert store.write_frame(rev, _mcvt_frame()).status == "written"
    store.flush(rev)

    resumed = store.open_revision("3_0_1_8303", rev_id=rev.rev_id)
    assert resumed.counters.objects_written == 1
    assert len(resumed.rows) == 1
    assert store.write_frame(resumed, _mcvt_frame()).status == "skipped"

    summary = store.finalize(resumed)
    assert summary["objects_written"] == 1
    assert summary["chunk_count"] == 1
    rows = pq.read_table(archive_root / "catalog.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["present"] is True


def test_second_pass_rewrites_zero(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    assert store.write_frame(rev, _mcvt_frame()).status == "written"
    assert store.write_frame(rev, _mcvt_frame()).status == "skipped"
    assert rev.counters.objects_written == 1
    assert rev.counters.objects_skipped_unchanged == 1


def test_manifest_ledgers_and_verification_report(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    store.write_frame(rev, _mcvt_frame())
    height = synthetic_height_257(0).tobytes()
    header, height = frame_for("height_257", height, shape=(257, 257))
    store.write_frame(rev, Frame(header, height))
    store.finalize(rev)

    manifest = archive_root / "revisions" / rev.rev_id / "manifest"
    assert (manifest / "sources.parquet").exists()
    assert (manifest / "tiles.parquet").exists()
    assert (manifest / "chunks.parquet").exists()
    assert (manifest / "verification-report.json").exists()
    assert (manifest / "verification-report.parquet").exists()

    tiles = pq.read_table(manifest / "tiles.parquet").to_pylist()
    assert len(tiles) == 1
    assert tiles[0]["chunk_count"] == 1
    assert tiles[0]["status"] == "partial"

    chunks = pq.read_table(manifest / "chunks.parquet").to_pylist()
    assert len(chunks) == 1
    assert chunks[0]["chunk"] == 53
    assert chunks[0]["status"] == "complete"

    report = json.loads((manifest / "verification-report.json").read_text(encoding="utf-8"))
    assert report["kinds"]["mcvt"]["verified"] == 1
    assert report["kinds"]["height_257"]["verified"] == 1
    assert report["totals"]["rejected"] == 0


@pytest.mark.parametrize("compression", [None, "gzip", "zstd"])
def test_codec_round_trip(
    archive_root: Path,
    allowed_roots: tuple[Path, ...],
    compression: str | None,
) -> None:
    """All three codecs write a readable array; zstd is the default."""
    store = _store(archive_root, allowed_roots, compression=compression)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    array_dir = archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "mcvt"
    metadata = json.loads((array_dir / "zarr.json").read_text(encoding="utf-8"))
    names = [codec["name"] for codec in metadata["codecs"]]
    expected = {"gzip": ["bytes", "gzip"], "zstd": ["bytes", "zstd"]}.get(
        compression or "", ["bytes"]
    )
    assert names == expected

    reader = PlainZarrArray(array_dir)
    assert reader.compression == compression
    assert np.asarray(reader.read_prefix((28, 12, 53)), dtype=np.float32).tobytes() == payload


def test_default_codec_is_zstd(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    """A store constructed without an explicit codec writes zstd level 3."""
    store = _store(archive_root, allowed_roots)
    assert store.compression == "zstd"
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    array_dir = archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "mcvt"
    metadata = json.loads((array_dir / "zarr.json").read_text(encoding="utf-8"))
    zstd = next(codec for codec in metadata["codecs"] if codec["name"] == "zstd")
    assert zstd["configuration"]["level"] == 3
    assert PlainZarrArray(array_dir).compression == "zstd"


def test_batched_writes_are_drained(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    """close() drains pending TensorStore futures; all frames are readable."""
    store = _store(archive_root, allowed_roots)
    store._write_batch = 2
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    for row, col in ((0, 0), (0, 1), (1, 0)):
        payload = synthetic_mcvt(0, row, col, 0.0).tobytes()
        header, payload = frame_for("mcvt", payload, chunk_row=row, chunk_col=col)
        assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()
    assert store._pending_writes == []

    array = PlainZarrArray(
        archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "mcvt"
    )
    for row, col in ((0, 0), (0, 1), (1, 0)):
        expected = synthetic_mcvt(0, row, col, 0.0).tobytes()
        actual = np.asarray(array.read_prefix((28, 12, row * 16 + col)), dtype=np.float32).tobytes()
        assert actual == expected
