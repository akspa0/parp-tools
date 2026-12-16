"""Tests for deterministic photometric inversion (amendment 2026-12-15)."""

from __future__ import annotations

import numpy as np

from harvester.v318.inversion import clean_minimap_luma, invert_shading
from harvester.v318.model import GRID, Inner, Outer


def test_clean_minimap_luma_masks_objects() -> None:
    rgb = np.full((256, 256, 3), 128, np.float32)
    rgb[100:110, 100:110] = 255
    mask = np.zeros((256, 256), bool)
    mask[100:110, 100:110] = True
    luma = clean_minimap_luma(rgb, object_mask=mask)
    assert luma.shape == (256, 256)
    assert luma[105, 105] < 0.9  # bright roof replaced by local median
    assert 0.0 <= luma.min() <= luma.max() <= 1.0


def test_invert_shading_recovers_synthetic_height() -> None:
    outer = np.linspace(-10, 10, Outer * Outer, dtype=np.float32).reshape(Outer, Outer)
    inner = np.linspace(-8, 8, Inner * Inner, dtype=np.float32).reshape(Inner, Inner)
    # A smooth synthetic target luma; the test is convergence + anchor exactness,
    # not exact height recovery (the inverse problem is underdetermined).
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    target = (0.5 + 0.15 * np.sin(xx / 32.0) * np.cos(yy / 40.0)).astype(np.float32)
    result = invert_shading(target, outer, inner, iterations=20, device="cpu")
    assert result.height_257.shape == (GRID, GRID)
    assert np.isfinite(result.height_257).all()
    assert result.iterations == 20
    assert 0.0 <= result.photometric_mae <= 1.0
    for gy in range(Outer):
        for gx in range(Outer):
            assert abs(result.height_257[gy * 16, gx * 16] - outer[gy, gx]) < 1e-4
