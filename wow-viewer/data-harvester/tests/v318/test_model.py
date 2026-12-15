"""Tests for the v318 refiner model (T016)."""

from __future__ import annotations

import numpy as np

from harvester.v318.model import (
    IN_CHANNELS,
    RefinerConfig,
    RefinerUNet,
    build_input,
    predict_residual,
    restore_anchors,
    validate_height_field,
)


def _sample() -> dict[str, np.ndarray]:
    return {
        "signal_wdl_outer_17": np.zeros((17, 17), np.float32),
        "signal_wdl_inner_16": np.zeros((16, 16), np.float32),
        "signal_minimap_rgb": np.zeros((256, 256, 3), np.uint8),
        "signal_normal_xyz": np.dstack([
            np.zeros((257, 257), np.float32), np.zeros((257, 257), np.float32),
            np.ones((257, 257), np.float32),
        ]),
        "signal_liquid_present": np.zeros((256, 81), np.uint8),
    }


def test_build_input_shape() -> None:
    x = build_input(_sample())
    assert x.shape == (IN_CHANNELS, 256, 256)
    assert np.isfinite(x).all()


def test_predict_residual_shapes_and_anchors() -> None:
    model = RefinerUNet(RefinerConfig(base=8))
    height, confidence, residual = predict_residual(model, _sample())
    assert height.shape == (257, 257) and confidence.shape == (257, 257) and residual.shape == (257, 257)
    assert np.isfinite(height).all()
    outer = _sample()["signal_wdl_outer_17"]
    inner = _sample()["signal_wdl_inner_16"]
    assert np.allclose(restore_anchors(height, outer, inner), height, atol=1e-5)


def test_validate_height_field_rejects_spikes() -> None:
    outer = np.zeros((17, 17), np.float32)
    inner = np.zeros((16, 16), np.float32)
    clean = np.zeros((257, 257), np.float32)
    assert validate_height_field(clean, outer, inner) is None
    spiky = clean.copy()
    spiky[129, 129] = 100.0  # non-anchor cell
    assert validate_height_field(spiky, outer, inner) == "spike_laplacian"
