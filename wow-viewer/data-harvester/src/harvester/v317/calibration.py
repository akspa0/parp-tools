"""Per-tile affine calibration for Spec 317 (T014).

The ComfyUI depth map is *relative*, so every tile needs a per-tile affine map
``z = a * d + b`` from depth units to world yards. The fit is least-squares
against the 545 WDL anchors (289 outer + 256 inner) sampled at their dense
coordinates. When the anchors are flat (span < 1 yd) the tile cannot constrain a
slope, so a per-build profile fallback is used and the tile is flagged
``kind: "profile"`` (contracts/height-estimate.md §3.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .heightio import GRID

OUTER = 17
INNER = 16
CELL = 16
HALF_CELL = 8
FLAT_SPAN_YD = 1.0


class CalibrationError(ValueError):
    """A calibration input violates the Spec 317 contract."""


@dataclass(frozen=True)
class Calibration:
    """``z = a * d + b`` plus the fit residual and the fallback kind."""

    kind: str
    a: float
    b: float
    fit_mae_yd: float

    def apply(self, depth: Any) -> np.ndarray:
        """Map a depth field to yards with this affine calibration."""
        values = np.asarray(depth, dtype=np.float64)
        return values * self.a + self.b

    def to_dict(self) -> dict[str, Any]:
        """The calibration record written into ``height/<x>_<y>.npz``.

        ``anchor_max_error`` is added by the prior stage after ``restore_anchors``;
        it is not a property of the fit itself.
        """
        return {
            "kind": self.kind,
            "a": float(self.a),
            "b": float(self.b),
            "fit_mae_yd": float(self.fit_mae_yd),
        }


def anchor_coords() -> tuple[np.ndarray, np.ndarray]:
    """Dense ``(gy, gx)`` coordinates of the 545 WDL anchors, in anchor order."""
    gy: list[int] = []
    gx: list[int] = []
    for y in range(OUTER):
        for x in range(OUTER):
            gy.append(y * CELL)
            gx.append(x * CELL)
    for y in range(INNER):
        for x in range(INNER):
            gy.append(y * CELL + HALF_CELL)
            gx.append(x * CELL + HALF_CELL)
    return np.asarray(gy, dtype=np.int64), np.asarray(gx, dtype=np.int64)


def anchor_values(outer: Any, inner: Any) -> np.ndarray:
    """The 545 anchor heights in the same order as :func:`anchor_coords`."""
    outer_grid = np.asarray(outer, dtype=np.float64)
    inner_grid = np.asarray(inner, dtype=np.float64)
    if outer_grid.shape != (OUTER, OUTER):
        raise CalibrationError(f"outer must be ({OUTER}, {OUTER}), got {outer_grid.shape}")
    if inner_grid.shape != (INNER, INNER):
        raise CalibrationError(f"inner must be ({INNER}, {INNER}), got {inner_grid.shape}")
    if not np.isfinite(outer_grid).all() or not np.isfinite(inner_grid).all():
        raise CalibrationError("WDL anchors must be finite")
    return np.concatenate([outer_grid.reshape(-1), inner_grid.reshape(-1)])


def fit_calibration(depth_257: Any, outer: Any, inner: Any) -> Calibration:
    """Least-squares ``z = a * d + b`` against the 545 WDL anchors.

    A flat anchor span (< 1 yd) or a flat depth field cannot constrain a slope, so
    the profile fallback returns ``a = 0`` and ``b = mean(anchors)``.
    """
    depth = np.asarray(depth_257, dtype=np.float64)
    if depth.shape != (GRID, GRID):
        raise CalibrationError(f"depth must be ({GRID}, {GRID}), got {depth.shape}")
    if not np.isfinite(depth).all():
        raise CalibrationError("non_finite_depth")

    values = anchor_values(outer, inner)
    gy, gx = anchor_coords()
    samples = depth[gy, gx]

    span = float(values.max() - values.min())
    if span < FLAT_SPAN_YD:
        return Calibration("profile", 0.0, float(values.mean()), 0.0)
    if float(samples.std()) < 1e-9:
        b = float(values.mean())
        return Calibration("profile", 0.0, b, float(np.abs(values - b).mean()))

    a, b = np.polyfit(samples, values, 1)
    estimate = a * samples + b
    mae = float(np.abs(estimate - values).mean())
    return Calibration("anchors", float(a), float(b), mae)
