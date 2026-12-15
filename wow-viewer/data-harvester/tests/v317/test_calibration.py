"""T014 per-tile affine calibration tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.calibration import (
    Calibration,
    CalibrationError,
    anchor_coords,
    anchor_values,
    fit_calibration,
)
from harvester.v317.heightio import GRID


def _anchors() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((17, 17), dtype=np.float64)
    outer = 100.0 + 2.0 * y + 1.5 * x
    yi, xi = np.indices((16, 16), dtype=np.float64)
    inner = 100.0 + 2.0 * (yi + 0.5) + 1.5 * (xi + 0.5)
    return outer, inner


def test_anchor_coords_cover_545_samples():
    gy, gx = anchor_coords()
    assert len(gy) == 545
    assert (int(gy[0]), int(gx[0])) == (0, 0)
    assert (int(gy[-1]), int(gx[-1])) == (15 * 16 + 8, 15 * 16 + 8)


def test_anchor_values_order_matches_coords():
    outer, inner = _anchors()
    values = anchor_values(outer, inner)
    assert values.shape == (545,)
    assert values[0] == pytest.approx(outer[0, 0])
    assert values[-1] == pytest.approx(inner[-1, -1])


def test_fit_recovers_a_known_affine_depth():
    outer, inner = _anchors()
    a_true, b_true = 3.0, 7.0
    gy, gx = anchor_coords()
    values = anchor_values(outer, inner)
    depth = np.zeros((GRID, GRID), dtype=np.float64)
    depth[gy, gx] = (values - b_true) / a_true

    calibration = fit_calibration(depth, outer, inner)

    assert calibration.kind == "anchors"
    assert calibration.a == pytest.approx(a_true, rel=1e-6)
    assert calibration.b == pytest.approx(b_true, abs=1e-6)
    assert calibration.fit_mae_yd == pytest.approx(0.0, abs=1e-6)


def test_flat_anchors_use_the_profile_fallback():
    outer = np.full((17, 17), 12.0)
    inner = np.full((16, 16), 12.0)
    calibration = fit_calibration(np.random.default_rng(1).random((GRID, GRID)), outer, inner)
    assert calibration.kind == "profile"
    assert calibration.a == 0.0
    assert calibration.b == pytest.approx(12.0)


def test_flat_depth_uses_the_profile_fallback():
    outer, inner = _anchors()
    calibration = fit_calibration(np.zeros((GRID, GRID)), outer, inner)
    assert calibration.kind == "profile"


def test_apply_maps_depth_to_yards():
    calibration = Calibration("anchors", 2.0, 5.0, 0.0)
    mapped = calibration.apply(np.array([[0.0, 1.0]]))
    assert np.allclose(mapped, [[5.0, 7.0]])


def test_shape_errors_are_rejected():
    outer, inner = _anchors()
    with pytest.raises(CalibrationError):
        fit_calibration(np.zeros((10, 10)), outer, inner)
    with pytest.raises(CalibrationError):
        anchor_values(np.zeros((3, 3)), inner)
