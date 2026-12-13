"""A12 T053: real authored-minimap import lane tests."""

from __future__ import annotations

import io

import numpy as np
import pytest

from harvester.v316.minimap_real import real_minimap_frame, write_real_minimap_stream
from harvester.v316.stream import read_frames


def _rgb() -> np.ndarray:
    # Deterministic non-flat authored pixels (not a synthesized hillshade).
    yy, xx = np.mgrid[0:256, 0:256]
    return np.stack([(xx % 256).astype(np.uint8), (yy % 256).astype(np.uint8),
                     ((xx + yy) % 256).astype(np.uint8)], axis=-1)


def test_real_minimap_frame_round_trip() -> None:
    rgb = _rgb()
    header, payload = real_minimap_frame(
        build_id="3_3_5_12340",
        map_name="Northrend",
        tile_x=20,
        tile_y=20,
        rgb=rgb,
        source_blp_path="textures/minimap/northrend/map20_20.blp",
        source_blp_sha256="b" * 64,
    )
    assert header["kind"] == "minimap_rgb"
    assert header["shape"] == [256, 256, 3]
    assert header["dtype"] == "uint8"
    assert header["source_path"] == "textures/minimap/northrend/map20_20.blp"
    assert header["source_sha256"] == "b" * 64
    assert header["derivation"] == "harvested:authored-minimap-blp"
    assert payload == rgb.tobytes()


def test_real_minimap_stream_reads_back() -> None:
    rgb = _rgb()
    stream = io.BytesIO()
    header = write_real_minimap_stream(
        stream,
        build_id="3_3_5_12340",
        map_name="Northrend",
        tile_x=20,
        tile_y=20,
        rgb=rgb,
        source_blp_path="textures/minimap/northrend/map20_20.blp",
        source_blp_sha256="b" * 64,
    )
    stream.seek(0)
    frames = list(read_frames(stream))
    assert len(frames) == 1
    frame = frames[0]
    assert frame.kind == "minimap_rgb"
    assert frame.header == header
    assert frame.payload == rgb.tobytes()
    assert not frame.is_absent


def test_real_minimap_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="minimap_rgb must be"):
        real_minimap_frame(
            build_id="3_3_5_12340",
            map_name="Northrend",
            tile_x=0,
            tile_y=0,
            rgb=np.zeros((128, 128, 3), dtype=np.uint8),
            source_blp_path="x.blp",
            source_blp_sha256="b" * 64,
        )
