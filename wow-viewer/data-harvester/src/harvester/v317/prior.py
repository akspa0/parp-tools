"""Prior fusion for Spec 317 (T015).

The prior is the WDL lattice itself: ``refine_heightmap`` densifies the 545
anchors to 257x257, an optional donor residual is composed on top, and the 545
anchors are hard-restored last so ``anchor_max_error`` is exactly ``0.0``
(research R3, contracts/height-estimate.md §3.5). The donor path reuses the
Spec 314 ``wdl_mesh_refiner`` math rather than re-deriving it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from harvester.v60.wdl_mesh_refiner import compose_transfer, donor_residual, restore_anchors
from harvester.v60.wdl_refiner import DEFAULT_METHOD, refine_heightmap

from .heightio import GRID

OUTER = 17
INNER = 16
CELL = 16
HALF_CELL = 8


class PriorError(ValueError):
    """A prior input violates the Spec 317 contract."""


@dataclass(frozen=True)
class PriorResult:
    """A 257x257 prior height field with its anchor error and source label."""

    height_257: np.ndarray
    anchor_max_error_yd: float
    source: str


def anchor_max_error(height: Any, outer: Any, inner: Any) -> float:
    """Max absolute error at the 545 WDL anchors (0.0 after ``restore_anchors``)."""
    field = np.asarray(height, dtype=np.float64)
    if field.shape != (GRID, GRID):
        raise PriorError(f"height must be ({GRID}, {GRID}), got {field.shape}")
    outer_grid = np.asarray(outer, dtype=np.float64)
    inner_grid = np.asarray(inner, dtype=np.float64)
    if outer_grid.shape != (OUTER, OUTER):
        raise PriorError(f"outer must be ({OUTER}, {OUTER}), got {outer_grid.shape}")
    if inner_grid.shape != (INNER, INNER):
        raise PriorError(f"inner must be ({INNER}, {INNER}), got {inner_grid.shape}")
    outer_error = float(np.abs(field[::CELL, ::CELL] - outer_grid).max())
    inner_error = float(np.abs(field[HALF_CELL::CELL, HALF_CELL::CELL] - inner_grid).max())
    return max(outer_error, inner_error)


def build_prior(
    outer: Any,
    inner: Any,
    *,
    donor_height: Any | None = None,
    donor_outer: Any | None = None,
    donor_inner: Any | None = None,
    taper: Any | None = None,
    method: str = DEFAULT_METHOD,
) -> PriorResult:
    """``refine_heightmap`` -> optional donor residual -> ``restore_anchors``.

    Without a donor the prior is the plain WDL fan. With a donor the residual
    ``H_D - fan(W_D)`` is composed onto the target fan, weighted by ``taper``
    (all ones when omitted), then the target anchors are restored exactly.
    """
    fan = refine_heightmap(outer, inner, method).astype(np.float64)
    if donor_height is not None:
        if donor_outer is None or donor_inner is None:
            raise PriorError("donor_outer and donor_inner are required with donor_height")
        residual = donor_residual(donor_height, donor_outer, donor_inner, method)
        weight = np.ones((GRID, GRID), dtype=np.float64) if taper is None else np.asarray(
            taper, dtype=np.float64
        )
        if weight.shape != (GRID, GRID):
            raise PriorError(f"taper must be ({GRID}, {GRID}), got {weight.shape}")
        height = compose_transfer(outer, inner, residual, weight, method)
        source = "donor_residual"
    else:
        height = fan
        source = "fan"

    restored = restore_anchors(height, outer, inner)
    return PriorResult(
        np.ascontiguousarray(restored, dtype=np.float32),
        anchor_max_error(restored, outer, inner),
        source,
    )
