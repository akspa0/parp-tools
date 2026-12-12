"""Deterministic interpolation from the native WDL lattice to dense heights."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
from numpy.typing import ArrayLike

from harvester.v24.lattice import FULL_DIM, INNER_DIM, OUTER_DIM, upsample_prior_257

METHOD_IDS = ("bilinear-v1", "quincunx-v1", "fan-v1", "smooth-v1")
DEFAULT_METHOD = "fan-v1"

_HEIGHT_DTYPE = np.dtype("<f4")
_HEIGHT_LIMIT = float(np.finfo(_HEIGHT_DTYPE).max)
_CELL_SIZE = (FULL_DIM - 1) // INNER_DIM
_DENSE_SHAPE = (FULL_DIM, FULL_DIM)


def refine_heightmap(
    outer: ArrayLike, inner: ArrayLike | None, method: str = DEFAULT_METHOD
) -> np.ndarray:
    """Evaluate versioned WDL interpolation on a row-major 257×257 grid in yards.

    Outer knots lie on the multiples of 16. The inner knots lie 8 samples
    from each cell origin and are required by every method except bilinear.
    """
    if method not in METHOD_IDS:
        raise ValueError(f"unknown WDL refinement method {method!r}. Choose from {METHOD_IDS}.")

    outer_heights = _height_array(outer, (OUTER_DIM, OUTER_DIM), "outer")
    if inner is None and method != "bilinear-v1":
        raise ValueError(f"inner heights are required for {method}")
    inner_heights = None if inner is None else _height_array(inner, (INNER_DIM, INNER_DIM), "inner")

    if method == "quincunx-v1":
        assert inner_heights is not None
        height = _quincunx(outer_heights, inner_heights)
    else:
        height = _interpolate_cells(outer_heights, inner_heights, method)

    result = np.ascontiguousarray(height, dtype=_HEIGHT_DTYPE)
    # Agreement at an interpolated zero cannot depend on off-edge sample signs.
    result[result == 0.0] = 0.0
    result[::_CELL_SIZE, ::_CELL_SIZE] = outer_heights
    if inner_heights is not None and method != "bilinear-v1":
        half_cell = _CELL_SIZE // 2
        result[half_cell::_CELL_SIZE, half_cell::_CELL_SIZE] = inner_heights
    return result


def height_digest(height: ArrayLike) -> str:
    """Hash the canonical little-endian float32 height bytes in row-major order."""
    canonical = _height_array(height, _DENSE_SHAPE, "height")
    return sha256(canonical.tobytes()).hexdigest()


def _height_array(values: ArrayLike, shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} heights must have shape {shape}. Got {array.shape}.")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} heights must be real numeric values. Got {array.dtype}.")

    with np.errstate(over="ignore"):
        canonical = np.ascontiguousarray(array, dtype=_HEIGHT_DTYPE)
    if not np.isfinite(canonical).all():
        raise ValueError(f"{name} heights must be finite in float32")
    return canonical


def _quincunx(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    # The v24 midpoint calculation sums four float32 values before averaging.
    peak = max(float(np.abs(outer).max()), float(np.abs(inner).max()))
    if peak > _HEIGHT_LIMIT / 4.0:
        scaled = upsample_prior_257(outer * 0.25, inner * 0.25).astype(np.float64)
        return np.clip(scaled * 4.0, -peak, peak)
    return upsample_prior_257(outer, inner)


def _interpolate_cells(outer: np.ndarray, inner: np.ndarray | None, method: str) -> np.ndarray:
    dense = np.arange(FULL_DIM, dtype=np.int32)
    cell = np.minimum(dense // _CELL_SIZE, INNER_DIM - 1)
    offset = dense - cell * _CELL_SIZE
    rows, cols = cell[:, None], cell[None, :]
    y, x = offset[:, None], offset[None, :]

    # Accumulate in double precision and round once at the dense output.
    outer = outer.astype(np.float64)
    top_left = outer[rows, cols]
    top_right = outer[rows, cols + 1]
    bottom_left = outer[rows + 1, cols]
    bottom_right = outer[rows + 1, cols + 1]

    if method == "fan-v1":
        assert inner is not None
        center = inner[rows, cols].astype(np.float64)
        return _triangle_fan(x, y, top_left, top_right, bottom_left, bottom_right, center)

    u, v = x / _CELL_SIZE, y / _CELL_SIZE
    top = (1.0 - u) * top_left + u * top_right
    bottom = (1.0 - u) * bottom_left + u * bottom_right
    bilinear = (1.0 - v) * top + v * bottom
    if method == "bilinear-v1":
        return bilinear

    assert inner is not None
    center = inner[rows, cols].astype(np.float64)
    middle = (top_left + top_right + bottom_left + bottom_right) * 0.25
    # The center correction and its first derivatives vanish on every cell edge.
    weight_x = 16.0 * u**2 * (1.0 - u) ** 2
    weight_y = 16.0 * v**2 * (1.0 - v) ** 2
    corrected = bilinear + (center - middle) * weight_x * weight_y
    samples = (top_left, top_right, bottom_left, bottom_right, center)
    return np.clip(corrected, np.minimum.reduce(samples), np.maximum.reduce(samples))


def _triangle_fan(
    x: np.ndarray,
    y: np.ndarray,
    top_left: np.ndarray,
    top_right: np.ndarray,
    bottom_left: np.ndarray,
    bottom_right: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    distances = np.broadcast_arrays(y, _CELL_SIZE - x, _CELL_SIZE - y, x)
    side = np.argmin(distances, axis=0)
    inward = np.choose(side, distances)
    along = np.choose(side, (x, y, x, y))
    start = np.choose(side, (top_left, top_right, bottom_left, top_left))
    end = np.choose(side, (top_right, bottom_right, bottom_right, bottom_left))
    # The nearest side selects a native WDL triangle. Along its diagonal tie
    # with the next triangle the nonshared corner weight is zero.
    weighted = (_CELL_SIZE - along - inward) * start + (along - inward) * end + 2 * inward * center
    return weighted / _CELL_SIZE
