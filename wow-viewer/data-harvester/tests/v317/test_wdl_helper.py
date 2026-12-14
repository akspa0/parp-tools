"""T013 Phase 2a WDL-helper tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.wdl_helper import (
    OUTER,
    WdlHelperError,
    downsample_to_grid,
    estimate_wdl,
    fit_affine,
    score_wdl,
)


def _anchors() -> np.ndarray:
    y, x = np.indices((OUTER, OUTER), dtype=np.float64)
    return 100.0 + 3.0 * y + 2.0 * x


def test_downsample_to_grid_is_block_mean():
    values = np.full((256, 256), 7.0)
    grid = downsample_to_grid(values, OUTER)
    assert grid.shape == (OUTER, OUTER)
    assert np.allclose(grid, 7.0)


def test_downsample_rejects_a_too_small_input():
    with pytest.raises(WdlHelperError, match="cannot downsample"):
        downsample_to_grid(np.zeros((8, 8)), OUTER)


def test_fit_affine_recovers_a_known_line():
    depth = np.linspace(0.0, 1.0, OUTER * OUTER).reshape(OUTER, OUTER)
    target = 2.0 * depth + 5.0
    a, b = fit_affine(depth, target)
    assert a == pytest.approx(2.0, abs=1e-6)
    assert b == pytest.approx(5.0, abs=1e-6)


def test_fit_affine_handles_a_flat_depth_grid():
    depth = np.zeros((OUTER, OUTER))
    a, b = fit_affine(depth, np.full((OUTER, OUTER), 42.0))
    assert a == 0.0
    assert b == pytest.approx(42.0)


def test_estimate_wdl_recovers_an_affine_depth_map():
    anchors = _anchors()
    depth = (anchors - 5.0) / 2.0
    estimate = estimate_wdl(depth, anchors)
    assert estimate.kind == "anchors"
    assert estimate.mae_yd == pytest.approx(0.0, abs=1e-6)
    assert estimate.a == pytest.approx(2.0, abs=1e-6)
    assert estimate.b == pytest.approx(5.0, abs=1e-6)


def test_flat_anchors_use_the_profile_path():
    anchors = np.full((OUTER, OUTER), 12.0)
    estimate = estimate_wdl(np.random.default_rng(1).random((256, 256)), anchors)
    assert estimate.kind == "profile"
    assert estimate.mae_yd == 0.0
    assert np.allclose(estimate.outer_17, 12.0)


def test_score_wdl_is_mean_absolute_error():
    assert score_wdl(np.zeros((OUTER, OUTER)), np.ones((OUTER, OUTER))) == pytest.approx(1.0)
