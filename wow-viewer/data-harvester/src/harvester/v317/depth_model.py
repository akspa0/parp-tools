"""Phase 2b: fused height estimator (T013).

Analytic shape-from-shading normals from the minimap are the primary signal; the ComfyUI depth map is
the low-frequency prior. The WDL anchors are hard constraints, so the fused field is always consistent
with the lattice (ADR 317 D9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from harvester.v60.wdl_normal_refiner import (
    minimap_luminance_gradient_normals,
    minimap_proxy_to_grid,
    solve_native_height,
)
from harvester.v60.wdl_refiner import refine_heightmap

from .calibration import fit_calibration
from .heightio import GRID

DEPTH_PRIOR_WEIGHT = 0.25
DEPTH_PRIOR_SIGMA = 32.0
CELL = 16
HALF_CELL = 8


class EstimatorError(ValueError):
    """The estimator input violates the Spec 317 contract."""


@dataclass(frozen=True)
class FusedHeight:
    height_257: np.ndarray
    confidence_257: np.ndarray
    anchor_max_error_yd: float
    calibration: dict[str, Any]


def depth_prior_257(depth_map: Any) -> np.ndarray:
    """Bilinear-resample a depth map to the 257x257 lattice."""
    values = np.asarray(depth_map, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2:
        raise EstimatorError(f"depth map must be 2-D, got {values.shape}")
    if values.shape == (GRID, GRID):
        return np.ascontiguousarray(values, dtype=np.float32)
    factors = (GRID / values.shape[0], GRID / values.shape[1])
    resampled = zoom(values, factors, order=1)
    if resampled.shape != (GRID, GRID):
        resampled = resampled[:GRID, :GRID]
    return np.ascontiguousarray(resampled, dtype=np.float32)


def minimap_normals_257(rgb: Any) -> np.ndarray:
    """Grid-frame normals from the minimap luminance gradient (v60 proxy)."""
    values = np.asarray(rgb, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] < 3:
        raise EstimatorError(f"minimap must be HxWx3, got {values.shape}")
    if values.shape[:2] != (256, 256):
        factors = (256 / values.shape[0], 256 / values.shape[1], 1.0)
        values = zoom(values, factors, order=1)[:256, :256, :3]
    proxy = minimap_luminance_gradient_normals(values[..., :3])
    return np.ascontiguousarray(minimap_proxy_to_grid(proxy), dtype=np.float64)


def anchor_points(outer: Any, inner: Any) -> list[tuple[int, int, float]]:
    """The 545 WDL samples as ``(gy, gx, value)`` dense coordinates."""
    outer_grid = np.asarray(outer, dtype=np.float64)
    inner_grid = np.asarray(inner, dtype=np.float64)
    if outer_grid.shape != (17, 17) or inner_grid.shape != (16, 16):
        raise EstimatorError("anchors must be 17x17 outer and 16x16 inner")
    points: list[tuple[int, int, float]] = []
    for gy in range(17):
        for gx in range(17):
            points.append((gy * CELL, gx * CELL, float(outer_grid[gy, gx])))
    for gy in range(16):
        for gx in range(16):
            points.append((gy * CELL + HALF_CELL, gx * CELL + HALF_CELL, float(inner_grid[gy, gx])))
    return points


def fuse_height(
    normals: Any,
    depth_prior: Any,
    outer: Any,
    inner: Any,
    *,
    calibration: dict[str, Any] | None = None,
) -> FusedHeight:
    """Fuse analytic normals with the depth prior and solve the anchored height field.

    ``depth_prior`` is already in yards (the caller applies the per-tile affine
    calibration first). ``calibration`` is the record to carry into the output;
    its ``anchor_max_error`` is overwritten with the solved value.
    """
    normal_field = np.asarray(normals, dtype=np.float64)
    if normal_field.shape != (GRID, GRID, 3):
        raise EstimatorError(f"normals must be ({GRID}, {GRID}, 3), got {normal_field.shape}")
    prior = np.asarray(depth_prior, dtype=np.float64)
    if prior.shape != (GRID, GRID):
        raise EstimatorError(f"depth prior must be ({GRID}, {GRID}), got {prior.shape}")

    fan = refine_heightmap(outer, inner).astype(np.float64)
    low = gaussian_filter(prior, sigma=DEPTH_PRIOR_SIGMA)
    low = low - float(low.mean())
    fan = fan + DEPTH_PRIOR_WEIGHT * low

    mask = np.ones((GRID, GRID), dtype=np.float64)
    result = solve_native_height(
        normal_field,
        mask,
        fan,
        normal_frame="standard-xyz",
        stored_frame="grid",
        anchors=anchor_points(outer, inner),
    )
    height = np.ascontiguousarray(result.height, dtype=np.float32)
    relief = float(fan.max() - fan.min())
    residual = np.abs(height.astype(np.float64) - fan)
    confidence = np.clip(1.0 - residual / (relief + 1e-6), 0.0, 1.0).astype(np.float32)
    record = dict(calibration) if calibration else {"kind": "anchors", "a": 1.0, "b": 0.0}
    record["anchor_max_error"] = float(result.anchor_max_error_yd)
    return FusedHeight(height, confidence, float(result.anchor_max_error_yd), record)


def estimate_tile(
    minimap_rgb: Any,
    depth_map: Any,
    outer: Any,
    inner: Any,
) -> FusedHeight:
    """Full Phase 2b estimate for one tile.

    The relative depth map is calibrated to yards against the 545 WDL anchors
    before it becomes the low-frequency prior (contracts/height-estimate.md §3.4).
    Object-mask inpainting happens upstream in ``run_height_stage`` so the depth
    map is estimated from the cleaned minimap.
    """
    normals = minimap_normals_257(minimap_rgb)
    prior = depth_prior_257(depth_map)
    calibration = fit_calibration(prior, outer, inner)
    calibrated = calibration.apply(prior)
    return fuse_height(normals, calibrated, outer, inner, calibration=calibration.to_dict())
