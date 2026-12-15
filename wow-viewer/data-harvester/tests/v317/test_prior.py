"""T015 prior-fusion tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.heightio import GRID
from harvester.v317.prior import PriorError, anchor_max_error, build_prior


def _anchors() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((17, 17), dtype=np.float64)
    outer = 100.0 + 2.0 * y + 1.5 * x
    yi, xi = np.indices((16, 16), dtype=np.float64)
    inner = 100.0 + 2.0 * (yi + 0.5) + 1.5 * (xi + 0.5)
    return outer, inner


def test_fan_prior_restores_the_anchors_exactly():
    outer, inner = _anchors()
    result = build_prior(outer, inner)
    assert result.source == "fan"
    assert result.height_257.shape == (GRID, GRID)
    assert result.anchor_max_error_yd == pytest.approx(0.0, abs=1e-6)
    assert anchor_max_error(result.height_257, outer, inner) == pytest.approx(0.0, abs=1e-6)


def test_donor_residual_keeps_the_target_anchors():
    outer, inner = _anchors()
    donor_outer = outer + 5.0
    donor_inner = inner + 5.0
    donor_height = np.full((GRID, GRID), 105.0)
    result = build_prior(
        outer,
        inner,
        donor_height=donor_height,
        donor_outer=donor_outer,
        donor_inner=donor_inner,
    )
    assert result.source == "donor_residual"
    assert result.anchor_max_error_yd == pytest.approx(0.0, abs=1e-6)


def test_donor_without_its_anchors_is_rejected():
    outer, inner = _anchors()
    with pytest.raises(PriorError, match="donor_outer"):
        build_prior(outer, inner, donor_height=np.zeros((GRID, GRID)))


def test_bad_taper_shape_is_rejected():
    outer, inner = _anchors()
    with pytest.raises(PriorError, match="taper"):
        build_prior(
            outer,
            inner,
            donor_height=np.zeros((GRID, GRID)),
            donor_outer=outer,
            donor_inner=inner,
            taper=np.ones((3, 3)),
        )
