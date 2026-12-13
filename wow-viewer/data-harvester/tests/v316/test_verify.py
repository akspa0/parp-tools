"""A2 verification gate tests (T007)."""

from __future__ import annotations

import struct

import numpy as np

from harvester.v316.verify import (
    check_mccv_raw_size,
    check_mcly_layer_count,
    check_mcnr_unit_normals,
    check_mcvt_wdl_anchors,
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
    header, payload = frame_for("liquid_instances", b"\x00" * 8, dtype="bytes", shape=(8,))
    result = verify_frame(header, payload)
    assert not result.verified
    assert result.failing_check == "structural.kind"
