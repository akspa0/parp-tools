"""T013 Phase 2b fused-estimator tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.depth_model import (
    anchor_points,
    depth_prior_257,
    fuse_height,
    minimap_normals_257,
)
from harvester.v317.heightio import GRID


def _anchors() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((17, 17), dtype=np.float64)
    outer = 100.0 + 2.0 * y + 1.5 * x
    inner = 100.0 + 2.0 * (np.indices((16, 16))[0] + 0.5) + 1.5 * (np.indices((16, 16))[1] + 0.5)
    return outer, inner


def test_depth_prior_resamples_to_the_lattice():
    prior = depth_prior_257(np.random.default_rng(2).random((256, 256)))
    assert prior.shape == (GRID, GRID)
    assert np.isfinite(prior).all()
    already = np.zeros((GRID, GRID), dtype=np.float32)
    assert depth_prior_257(already).shape == (GRID, GRID)


def test_minimap_normals_are_unit_length_on_the_lattice():
    rgb = np.random.default_rng(3).random((256, 256, 3))
    normals = minimap_normals_257(rgb)
    assert normals.shape == (GRID, GRID, 3)
    length = np.linalg.norm(normals, axis=-1)
    assert np.allclose(length, 1.0, atol=1e-6)


def test_anchor_points_cover_545_samples():
    outer, inner = _anchors()
    points = anchor_points(outer, inner)
    assert len(points) == 545
    assert points[0] == (0, 0, pytest.approx(outer[0, 0]))
    assert points[-1][0] == 15 * 16 + 8
    assert points[-1][1] == 15 * 16 + 8


def test_fuse_height_keeps_the_anchors_exact():
    outer, inner = _anchors()
    normals = np.zeros((GRID, GRID, 3), dtype=np.float64)
    normals[..., 2] = 1.0
    prior = np.zeros((GRID, GRID), dtype=np.float64)
    fused = fuse_height(normals, prior, outer, inner)
    assert fused.height_257.shape == (GRID, GRID)
    assert np.isfinite(fused.height_257).all()
    assert fused.anchor_max_error_yd == pytest.approx(0.0, abs=1e-6)
    assert float(fused.confidence_257.min()) >= 0.0
    assert float(fused.confidence_257.max()) <= 1.0
    assert fused.calibration["kind"] == "anchors"
