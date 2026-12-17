"""A2 verification gate tests (T007) + archive verify tests (Epic 323 T008)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from harvester.v316.verify import (
    check_mccv_raw_size,
    check_mcly_layer_count,
    check_mcnr_unit_normals,
    check_mcvt_wdl_anchors,
    verify_archive,
    verify_frame,
)
from tests.v316.fixtures import (
    frame_for,
    synthetic_height_257,
    synthetic_mcly,
    synthetic_mcnr,
    synthetic_mcvt,
    synthetic_wdl_outer,
)


def test_valid_mcvt_passes() -> None:
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    result = verify_frame(header, payload)
    assert result.verified, result.reason
    assert result.failing_check is None


def test_denormal_rejected_with_named_check() -> None:
    payload = bytearray(synthetic_mcvt(0, 3, 5, 0.0).tobytes())
    struct.pack_into("<f", payload, 0, 1e-40)
    header, payload = frame_for("mcvt", bytes(payload), chunk_row=3, chunk_col=5)
    result = verify_frame(header, payload)
    assert not result.verified
    assert result.failing_check == "plausibility.denormal"
    assert "denormal" in result.reason


def test_nan_rejected() -> None:
    payload = bytearray(synthetic_mcvt(0, 3, 5, 0.0).tobytes())
    struct.pack_into("<f", payload, 0, float("nan"))
    header, payload = frame_for("mcvt", bytes(payload), chunk_row=3, chunk_col=5)
    result = verify_frame(header, payload)
    assert result.failing_check == "plausibility.finite"


def test_wrong_shape_rejected() -> None:
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5, shape=(144,))
    result = verify_frame(header, payload)
    assert result.failing_check == "structural.shape"


def test_wrong_position_rejected() -> None:
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for(
        "mcvt", payload, chunk_row=3, chunk_col=5, pos_x=0.0, pos_y=0.0
    )
    result = verify_frame(header, payload)
    assert result.failing_check == "plausibility.position"


def test_correct_position_passes() -> None:
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    chunk = 533.3333333333334 / 16.0
    header, payload = frame_for(
        "mcvt",
        payload,
        chunk_row=3,
        chunk_col=5,
        pos_x=((32 - 28) * 533.3333333333334) - (3 * chunk),
        pos_y=((32 - 12) * 533.3333333333334) - (5 * chunk),
        pos_z=0.0,
    )
    result = verify_frame(header, payload)
    assert result.verified, result.reason


def test_tile_origin_position_rejected_for_offset_chunk() -> None:
    """A chunk's posX/posY are offset from the tile origin by its row/column."""
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for(
        "mcvt",
        payload,
        chunk_row=3,
        chunk_col=5,
        pos_x=(32 - 28) * 533.3333333333334,
        pos_y=(32 - 12) * 533.3333333333334,
        pos_z=0.0,
    )
    result = verify_frame(header, payload)
    assert result.failing_check == "plausibility.position"


def test_height_257_passes() -> None:
    payload = synthetic_height_257(0).tobytes()
    header, payload = frame_for("height_257", payload, shape=(257, 257))
    result = verify_frame(header, payload)
    assert result.verified, result.reason


def test_mcnr_unit_normals() -> None:
    assert check_mcnr_unit_normals(synthetic_mcnr()) is None
    bad = bytearray(synthetic_mcnr())
    bad[0] = 127
    bad[1] = 127
    bad[2] = 127
    assert check_mcnr_unit_normals(bytes(bad)) is not None


def test_mcly_layer_count() -> None:
    assert check_mcly_layer_count(1, synthetic_mcly(1)) is None
    assert check_mcly_layer_count(2, synthetic_mcly(1)) is not None


def test_mccv_raw_size() -> None:
    assert check_mccv_raw_size(b"\x00" * 580) is None
    assert check_mccv_raw_size(b"\x00" * 579) is not None


def test_mcvt_wdl_anchors() -> None:
    wdl = synthetic_wdl_outer(0)
    mcvt = synthetic_mcvt(0, 3, 5, 0.0)
    assert check_mcvt_wdl_anchors(mcvt, wdl, 3, 5) is None
    shifted = mcvt + np.float32(100.0)
    assert check_mcvt_wdl_anchors(shifted, wdl, 3, 5) is not None


def test_unsupported_kind_fails_closed() -> None:
    header, payload = frame_for("raw_chunk", b"\x00" * 8, dtype="bytes", shape=(8,))
    result = verify_frame(header, payload)
    assert not result.verified
    assert result.failing_check == "structural.kind"


# --- Epic 323 T008: the archive verify path catches incomplete/corrupt revisions ---


def _mcvt_frame() -> Frame:
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    return Frame(header, payload)


def _finalized_archive(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> tuple[DonorArchiveStore, str]:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    assert store.write_frame(rev, _mcvt_frame()).status == "written"
    store.finalize(rev)
    return store, rev.rev_id


def test_verify_archive_ok(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store, rev_id = _finalized_archive(archive_root, allowed_roots)
    store.close()
    result = verify_archive(archive_root, rev_id)
    assert result["ok"] is True, result["failures"]
    assert result["checked"] == 1
    assert result["source_reads"] == 0


def test_verify_archive_catches_corrupt_chunk(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store, rev_id = _finalized_archive(archive_root, allowed_roots)
    store.close()
    chunk_path = (
        archive_root / "revisions" / rev_id / "signals" / "Northrend" / "mcvt"
        / "c" / "28" / "12" / "0" / "0"
    )
    assert chunk_path.exists()
    chunk_path.write_bytes(b"not-a-valid-zstd-chunk")
    result = verify_archive(archive_root, rev_id)
    assert result["ok"] is False
    assert result["failures"]
    assert result["failures"][0]["check"] in ("read_error", "payload_sha256")


def test_verify_archive_catches_incomplete_revision(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    assert store.write_frame(rev, _mcvt_frame()).status == "written"
    store.flush(rev)  # catalog written, revision still staging (no COMPLETE.json)
    store.close()
    result = verify_archive(archive_root, rev.rev_id)
    assert result["ok"] is False
    assert result["checked"] == 0
    assert result["failures"][0]["check"] == "revision_state"


def test_verify_archive_catches_missing_revision(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store, _ = _finalized_archive(archive_root, allowed_roots)
    store.close()
    result = verify_archive(archive_root, "NO_SUCH_REVISION")
    assert result["ok"] is False
    assert result["failures"][0]["check"] == "revision_state"
