"""``donor-stream-v1`` frame tests (T005)."""

from __future__ import annotations

import io

import pytest

from harvester.v316.stream import (
    MAGIC,
    SENTINEL,
    StreamProtocolError,
    encode_frame,
    frames_from_bytes,
    make_header,
    read_frame,
    read_frames,
    write_frame,
    write_sentinel,
)
from tests.v316.fixtures import FIXED_SHA, synthetic_mcvt


def _mcvt_frame(chunk_row: int = 3, chunk_col: int = 5):
    payload = synthetic_mcvt(0, chunk_row, chunk_col, 0.0).tobytes()
    header = make_header(
        build_id="3_0_1_8303",
        map_name="Northrend",
        tile_x=12,
        tile_y=28,
        kind="mcvt",
        dtype="float32",
        shape=(145,),
        payload=payload,
        source_path="world/maps/northrend/northrend_12_28.adt",
        source_sha256=FIXED_SHA,
        era_profile="lk-monolithic",
        chunk_row=chunk_row,
        chunk_col=chunk_col,
    )
    return header, payload


def test_round_trip() -> None:
    header, payload = _mcvt_frame()
    data = encode_frame(header, payload) + SENTINEL
    frames = list(frames_from_bytes(data))
    assert len(frames) == 1
    assert frames[0].header == header
    assert frames[0].payload == payload
    assert frames[0].chunk == 53


def test_sentinel_stops_reading() -> None:
    header, payload = _mcvt_frame()
    stream = io.BytesIO(encode_frame(header, payload) + SENTINEL + b"garbage")
    frames = list(read_frames(stream))
    assert len(frames) == 1


def test_clean_eof_returns_none() -> None:
    assert read_frame(io.BytesIO(b"")) is None


def test_sha_mismatch_rejected() -> None:
    header, payload = _mcvt_frame()
    header = dict(header)
    header["payload_sha256"] = "f" * 64
    with pytest.raises(StreamProtocolError, match="payload_sha256 mismatch"):
        read_frame(io.BytesIO(encode_frame(header, payload)))


def test_truncated_frame_rejected() -> None:
    header, payload = _mcvt_frame()
    data = encode_frame(header, payload)
    with pytest.raises(StreamProtocolError, match="truncated"):
        read_frame(io.BytesIO(data[:-10]))


def test_bad_magic_rejected() -> None:
    with pytest.raises(StreamProtocolError, match="bad frame magic"):
        read_frame(io.BytesIO(b"XXXX" + b"\x00" * 8))


def test_shape_contract_enforced() -> None:
    header, payload = _mcvt_frame()
    header = dict(header)
    header["shape"] = [144]
    with pytest.raises(StreamProtocolError, match="shape"):
        read_frame(io.BytesIO(encode_frame(header, payload)))


def test_writer_helpers() -> None:
    header, payload = _mcvt_frame()
    stream = io.BytesIO()
    write_frame(stream, header, payload)
    write_sentinel(stream)
    data = stream.getvalue()
    assert data.startswith(MAGIC)
    assert data.endswith(SENTINEL)


@pytest.mark.parametrize("kind", ["raw_wdl", "pm4_provenance"])
def test_absent_non_dense_frame_round_trip(kind: str) -> None:
    """A12: BLOB/TABLE absent frames carry [0] and a named reason, not a dense shape."""
    header = make_header(
        build_id="3_3_5",
        map_name="Kalimdor",
        tile_x=0,
        tile_y=0,
        kind=kind,
        dtype="bytes",
        shape=(0,),
        payload=b"",
        source_path="world/maps/kalimdor/kalimdor_0_0.adt",
        source_sha256=FIXED_SHA,
        era_profile="lk-monolithic",
        absent_reason="custody_opt_in",
    )
    frames = list(frames_from_bytes(encode_frame(header, b"") + SENTINEL))
    assert len(frames) == 1
    assert frames[0].is_absent
    assert frames[0].header["absent_reason"] == "custody_opt_in"


def test_map_level_raw_frame_allows_minus_one_tiles() -> None:
    """raw_wdt/raw_wdl are map-level blobs with tile_x = tile_y = -1."""
    payload = b"MPHD"
    header = make_header(
        build_id="3_3_5",
        map_name="Kalimdor",
        tile_x=-1,
        tile_y=-1,
        kind="raw_wdt",
        dtype="bytes",
        shape=(4,),
        payload=payload,
        source_path="world/maps/kalimdor/kalimdor.wdt",
        source_sha256=FIXED_SHA,
        era_profile="lk-monolithic",
        raw=True,
    )
    frames = list(frames_from_bytes(encode_frame(header, payload) + SENTINEL))
    assert len(frames) == 1
    assert frames[0].tile_x == -1 and frames[0].tile_y == -1
    assert frames[0].kind == "raw_wdt"
