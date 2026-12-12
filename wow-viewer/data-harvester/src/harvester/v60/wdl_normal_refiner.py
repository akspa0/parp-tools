"""Normal-guided height integration on the native MCNK vertex graph (Spec 314 T010).

The native MCNK vertices are the same-parity dense nodes ``(gx & 1) == (gy & 1)``
of the 257x257 interchange grid: 129x129 even/even nodes plus 128x128 odd/odd
nodes, 33,025 unique per tile.  This module solves a height field on that graph
by CPU least squares from a raster-frame normal field, anchored by the 545 WDL
samples and the tile perimeter, then densifies the native graph back to the
257x257 interchange with the same triangle-fan formula Stage 1 uses.

Gradient model
--------------
For a height field ``z = h(x, y)`` the surface normal is proportional to
``(-dh/dx, -dh/dy, 1)``, so the gradient constraints are::

    p = dh/dx = -nx / nz        q = dh/dy = -ny / nz     (world yd per world yd)

The Alpha v50.1 store's ``normal_xyz`` is in ADT grid axes with channel 2 up, so
the ``normal_frame`` attribute governs only raw-byte round-trips there.
``alpha-xzy`` raw bytes are ``(X, Z, Y)`` with up ``b1``; ``standard-xyz`` raw
bytes are ``(X, Y, Z)`` with up ``b2``.  Both decode to the same grid frame.

The legacy Wrath v16 store is different: its ``normal_xyz`` is the renderer-frame
normal ``(-ny, -nx, nz)``, measured by correlation against the donor height
gradients (``p_n ~ -q_h`` and ``q_n ~ -p_h``, up to 0.98).  Pass
``stored_frame="renderer"`` for that store; the solver converts it back to the
grid frame before computing gradients.  This is a measured property of the
stored array, not of the raw MCNR byte order.

Native edges
------------
Native vertices are two dense cells apart along an axis, so an axial native edge
spans ``2 * DENSE_STEP_YD``.  A diagonal native edge spans ``(DENSE_STEP_YD,
DENSE_STEP_YD)``.  The least-squares rows are therefore::

    h[b] - h[a] = p[a] * 2 * DENSE_STEP_YD          (+x axial)
    h[b] - h[a] = q[a] * 2 * DENSE_STEP_YD          (+y axial)
    h[b] - h[a] = (p[a] + q[a]) * DENSE_STEP_YD     (+x+y diagonal)
    h[b] - h[a] = (q[a] - p[a]) * DENSE_STEP_YD     (-x+y diagonal)

Valid normals supply ``p, q``; missing or unusable normals (mask false, or
``|nz|`` below ``MIN_NZ``) contribute the fan gradient instead.  The 545 WDL
anchors and the tile perimeter are hard constraints, which fixes the additive
datum that normals alone cannot (the bas-relief ambiguity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from harvester.v24.lattice import FULL_DIM, INNER_DIM, OUTER_DIM
from harvester.v60.wdl_refiner import DEFAULT_METHOD, refine_heightmap

GRID = FULL_DIM  # 257
NATIVE_OUTER_DIM = (GRID + 1) // 2  # 129 even/even nodes
NATIVE_INNER_DIM = GRID // 2  # 128 odd/odd nodes
NATIVE_VERTEX_COUNT = NATIVE_OUTER_DIM**2 + NATIVE_INNER_DIM**2  # 33,025
TILE_WORLD_SIZE_YD = 533.33333
DENSE_STEP_YD = TILE_WORLD_SIZE_YD / 256.0  # 2.0833 yd per dense cell
NORMAL_FRAMES = ("alpha-xzy", "standard-xyz")
STORED_FRAMES = ("grid", "renderer")
# |nz| below this floor is treated as a vertical face and falls back to the fan.
MIN_NZ = 0.05
# Cap the world gradient so a near-vertical vertex cannot inject an infinity.
MAX_GRADIENT = 8.0
# Fan-fallback rows are down-weighted so valid normals dominate the fit.
FALLBACK_WEIGHT = 0.25
_HEIGHT_DTYPE = np.dtype("<f4")


@dataclass(frozen=True)
class NormalRefineResult:
    """Dense interchange field plus the diagnostics the receipt needs."""

    height: np.ndarray  # (257, 257) float32 dense interchange
    native_height: np.ndarray  # (257, 257) float64, NaN at mixed-parity cells
    iterations: int
    istop: int
    residual_norm: float
    valid_normal_fraction: float
    anchor_max_error_yd: float
    perimeter_max_error_yd: float


# ---------------------------------------------------------------------------
# Native graph geometry
# ---------------------------------------------------------------------------


def native_vertex_mask() -> np.ndarray:
    """Boolean (257, 257) mask of the same-parity native MCNK vertices."""
    parity = np.arange(GRID) % 2
    return np.equal.outer(parity, parity)


def native_vertex_index() -> np.ndarray:
    """(257, 257) int64 map from dense coordinate to native node index (-1 elsewhere)."""
    mask = native_vertex_mask()
    index = np.full((GRID, GRID), -1, dtype=np.int64)
    index[mask] = np.arange(int(mask.sum()), dtype=np.int64)
    return index


def native_vertex_coordinates() -> np.ndarray:
    """(33,025, 2) row-major (gy, gx) coordinates matching ``native_vertex_index``."""
    return np.argwhere(native_vertex_mask())


def wdl_anchor_points(outer: ArrayLike, inner: ArrayLike) -> list[tuple[int, int, float]]:
    """The 545 WDL samples as ``(gy, gx, value)`` dense coordinates."""
    outer = np.asarray(outer, dtype=np.float64)
    inner = np.asarray(inner, dtype=np.float64)
    if outer.shape != (OUTER_DIM, OUTER_DIM):
        raise ValueError(f"outer must have shape {(OUTER_DIM, OUTER_DIM)}, got {outer.shape}")
    if inner.shape != (INNER_DIM, INNER_DIM):
        raise ValueError(f"inner must have shape {(INNER_DIM, INNER_DIM)}, got {inner.shape}")
    if not np.isfinite(outer).all() or not np.isfinite(inner).all():
        raise ValueError("WDL anchors must be finite")
    points: list[tuple[int, int, float]] = []
    for i in range(OUTER_DIM):
        for j in range(OUTER_DIM):
            points.append((16 * i, 16 * j, float(outer[i, j])))
    for p in range(INNER_DIM):
        for q in range(INNER_DIM):
            points.append((16 * p + 8, 16 * q + 8, float(inner[p, q])))
    return points


# ---------------------------------------------------------------------------
# Normal frames and gradients
# ---------------------------------------------------------------------------


def _check_frame(normal_frame: str) -> str:
    if normal_frame not in NORMAL_FRAMES:
        raise ValueError(f"unknown normal_frame {normal_frame!r}. Choose from {NORMAL_FRAMES}.")
    return normal_frame


def decode_raw_normals(raw: ArrayLike, normal_frame: str) -> np.ndarray:
    """Map raw MCNR bytes to the ADT grid frame with channel 2 up.

    ``alpha-xzy`` raw bytes are ``(X, Z, Y)`` with up ``b1``; ``standard-xyz``
    raw bytes are ``(X, Y, Z)`` with up ``b2``.  The permutation is its own
    inverse, so ``encode_raw_normals`` is the same mapping.
    """
    _check_frame(normal_frame)
    values = np.asarray(raw, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError(f"raw normals must end in 3 channels, got {values.shape}")
    if normal_frame == "alpha-xzy":
        return values[..., [0, 2, 1]]
    return values.copy()


def encode_raw_normals(normals: ArrayLike, normal_frame: str) -> np.ndarray:
    """Map grid-frame normals back to raw MCNR byte order for a build."""
    return decode_raw_normals(normals, normal_frame)


def to_grid_frame(normals: ArrayLike, stored_frame: str = "grid") -> np.ndarray:
    """Convert a stored normal field to the ADT grid frame with channel 2 up.

    ``grid`` is the Alpha v50.1 layout ``(nx, ny, nz)``.  ``renderer`` is the
    legacy Wrath v16 layout ``(-ny, -nx, nz)``; its inverse is ``(-ry, -rx, rz)``.
    """
    if stored_frame not in STORED_FRAMES:
        raise ValueError(f"unknown stored_frame {stored_frame!r}. Choose from {STORED_FRAMES}.")
    values = np.asarray(normals, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError(f"normals must end in 3 channels, got {values.shape}")
    if stored_frame == "grid":
        return values.copy()
    return values[..., [1, 0, 2]] * np.array([-1.0, -1.0, 1.0])


def fan_gradients(height: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference world gradients of a dense height field (yd per yd)."""
    field = np.asarray(height, dtype=np.float64)
    if field.shape != (GRID, GRID):
        raise ValueError(f"height must have shape {(GRID, GRID)}, got {field.shape}")
    p = np.zeros_like(field)
    q = np.zeros_like(field)
    p[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * 0.5 / DENSE_STEP_YD
    p[:, 0] = (field[:, 1] - field[:, 0]) / DENSE_STEP_YD
    p[:, -1] = (field[:, -1] - field[:, -2]) / DENSE_STEP_YD
    q[1:-1, :] = (field[2:, :] - field[:-2, :]) * 0.5 / DENSE_STEP_YD
    q[0, :] = (field[1, :] - field[0, :]) / DENSE_STEP_YD
    q[-1, :] = (field[-1, :] - field[-2, :]) / DENSE_STEP_YD
    return p, q


def gradients_from_normals(
    normal_xyz: ArrayLike,
    normal_mask: ArrayLike,
    fan_height: ArrayLike,
    *,
    stored_frame: str = "grid",
    min_nz: float = MIN_NZ,
    max_gradient: float = MAX_GRADIENT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(p, q, usable)`` on the dense grid, falling back to fan gradients."""
    normals = to_grid_frame(normal_xyz, stored_frame)
    mask = np.asarray(normal_mask, dtype=bool)
    if normals.shape != (GRID, GRID, 3):
        raise ValueError(f"normal_xyz must have shape {(GRID, GRID, 3)}, got {normals.shape}")
    if mask.shape != (GRID, GRID):
        raise ValueError(f"normal_mask must have shape {(GRID, GRID)}, got {mask.shape}")
    if not 0.0 < min_nz < 1.0:
        raise ValueError("min_nz must be in (0, 1)")
    if max_gradient <= 0.0:
        raise ValueError("max_gradient must be positive")

    nx = normals[..., 0]
    ny = normals[..., 1]
    nz = normals[..., 2]
    usable = mask & np.isfinite(normals).all(axis=-1) & (np.abs(nz) >= min_nz)

    safe_nz = np.where(np.abs(nz) < min_nz, np.sign(nz) * min_nz, nz)
    safe_nz = np.where(safe_nz == 0.0, min_nz, safe_nz)
    p = np.clip(-nx / safe_nz, -max_gradient, max_gradient)
    q = np.clip(-ny / safe_nz, -max_gradient, max_gradient)

    p_fan, q_fan = fan_gradients(fan_height)
    p = np.where(usable, p, p_fan)
    q = np.where(usable, q, q_fan)
    return p, q, usable


# ---------------------------------------------------------------------------
# Least-squares solve
# ---------------------------------------------------------------------------


def _fixed_values(
    fan: np.ndarray, anchors: list[tuple[int, int, float]] | None
) -> dict[int, float]:
    """Hard constraints: the tile perimeter, then the 545 WDL anchors."""
    index = native_vertex_index()
    native = native_vertex_mask()
    fixed: dict[int, float] = {}

    border = np.zeros((GRID, GRID), dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    for gy, gx in np.argwhere(border & native):
        fixed[int(index[gy, gx])] = float(fan[gy, gx])

    if anchors is None:
        for gy in range(0, GRID, 16):
            for gx in range(0, GRID, 16):
                fixed[int(index[gy, gx])] = float(fan[gy, gx])
        for gy in range(8, GRID, 16):
            for gx in range(8, GRID, 16):
                fixed[int(index[gy, gx])] = float(fan[gy, gx])
    else:
        for gy, gx, value in anchors:
            if not (0 <= gy < GRID and 0 <= gx < GRID):
                raise ValueError(f"anchor ({gy}, {gx}) is outside the dense grid")
            if not native[gy, gx]:
                raise ValueError(f"anchor ({gy}, {gx}) is not a native MCNK vertex")
            fixed[int(index[gy, gx])] = float(value)
    return fixed


def _build_system(
    p: np.ndarray,
    q: np.ndarray,
    usable: np.ndarray,
    fixed: dict[int, float],
    *,
    fallback_weight: float,
) -> tuple[coo_matrix, np.ndarray, list[int], np.ndarray]:
    """Assemble the sparse least-squares rows with fixed values eliminated."""
    index = native_vertex_index()
    native = native_vertex_mask()
    coords = native_vertex_coordinates()
    n_native = len(coords)
    free_nodes = [node for node in range(n_native) if node not in fixed]
    free_pos = {node: pos for pos, node in enumerate(free_nodes)}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    row = 0

    # (dy, dx, gradient offset in world yards)
    offsets = (
        (0, 2, 2.0 * DENSE_STEP_YD),
        (2, 0, 2.0 * DENSE_STEP_YD),
        (1, 1, DENSE_STEP_YD),
        (1, -1, DENSE_STEP_YD),
    )
    for gy in range(GRID):
        for gx in range(GRID):
            if not native[gy, gx]:
                continue
            a = int(index[gy, gx])
            pa, qa = float(p[gy, gx]), float(q[gy, gx])
            weight = 1.0 if usable[gy, gx] else fallback_weight
            for dy, dx, step in offsets:
                by, bx = gy + dy, gx + dx
                if not (0 <= by < GRID and 0 <= bx < GRID) or not native[by, bx]:
                    continue
                b = int(index[by, bx])
                # Trapezoidal rule: average the endpoint gradients so the
                # leading O(step^2) curvature error cancels along the edge.
                pb, qb = float(p[by, bx]), float(q[by, bx])
                if dy == 0:
                    target = 0.5 * (pa + pb) * step
                elif dx == 0:
                    target = 0.5 * (qa + qb) * step
                elif dx > 0:
                    target = 0.5 * ((pa + qa) + (pb + qb)) * step
                else:
                    target = 0.5 * ((qa - pa) + (qb - pb)) * step

                a_free = a in free_pos
                b_free = b in free_pos
                if not a_free and not b_free:
                    continue
                if a_free and b_free:
                    rows.extend((row, row))
                    cols.extend((free_pos[b], free_pos[a]))
                    vals.extend((weight, -weight))
                    rhs.append(weight * target)
                elif b_free:
                    rows.append(row)
                    cols.append(free_pos[b])
                    vals.append(weight)
                    rhs.append(weight * (target + fixed[a]))
                else:
                    rows.append(row)
                    cols.append(free_pos[a])
                    vals.append(-weight)
                    rhs.append(weight * (target - fixed[b]))
                row += 1

    matrix = coo_matrix((vals, (rows, cols)), shape=(row, len(free_nodes))).tocsr()
    return matrix, np.asarray(rhs, dtype=np.float64), free_nodes, coords


def _fan_densify(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Triangle-fan densification of the native graph (Stage 1 formula, cell size 2).

    ``outer`` is the 129x129 even/even grid and ``inner`` the 128x128 odd/odd
    grid.  This is the same four-triangle fan as ``wdl_refiner._triangle_fan``
    with a cell size of two dense steps, so every native vertex is reproduced
    exactly and the mixed-parity cells are interpolated.
    """
    outer = np.asarray(outer, dtype=np.float64)
    inner = np.asarray(inner, dtype=np.float64)
    if outer.shape != (NATIVE_OUTER_DIM, NATIVE_OUTER_DIM):
        raise ValueError(f"outer must have shape {(NATIVE_OUTER_DIM, NATIVE_OUTER_DIM)}")
    if inner.shape != (NATIVE_INNER_DIM, NATIVE_INNER_DIM):
        raise ValueError(f"inner must have shape {(NATIVE_INNER_DIM, NATIVE_INNER_DIM)}")

    cell_size = 2
    dense = np.arange(GRID, dtype=np.int32)
    cell = np.minimum(dense // cell_size, NATIVE_INNER_DIM - 1)
    offset = dense - cell * cell_size
    rows, cols = cell[:, None], cell[None, :]
    y, x = offset[:, None], offset[None, :]

    top_left = outer[rows, cols]
    top_right = outer[rows, cols + 1]
    bottom_left = outer[rows + 1, cols]
    bottom_right = outer[rows + 1, cols + 1]
    center = inner[rows, cols]

    distances = np.broadcast_arrays(y, cell_size - x, cell_size - y, x)
    side = np.argmin(distances, axis=0)
    inward = np.choose(side, distances)
    along = np.choose(side, (x, y, x, y))
    start = np.choose(side, (top_left, top_right, bottom_left, top_left))
    end = np.choose(side, (top_right, bottom_right, bottom_right, bottom_left))
    weighted = (cell_size - along - inward) * start + (along - inward) * end + 2 * inward * center
    return weighted / cell_size


def solve_native_height(
    normal_xyz: ArrayLike,
    normal_mask: ArrayLike,
    fan_height: ArrayLike,
    *,
    normal_frame: str = "standard-xyz",
    stored_frame: str = "grid",
    anchors: list[tuple[int, int, float]] | None = None,
    min_nz: float = MIN_NZ,
    max_gradient: float = MAX_GRADIENT,
    fallback_weight: float = FALLBACK_WEIGHT,
    iter_lim: int = 5000,
    atol: float = 1e-10,
    btol: float = 1e-10,
) -> NormalRefineResult:
    """Solve the native-vertex height field and densify it to 257x257.

    ``normal_xyz`` is the stored normal field.  ``normal_frame`` records the raw
    MCNR byte order for provenance.  ``stored_frame`` says whether the stored
    array is already grid-frame (``grid``, Alpha v50.1) or renderer-frame
    (``renderer``, legacy Wrath v16); the solver converts it to grid frame.
    """
    _check_frame(normal_frame)
    fan = np.asarray(fan_height, dtype=np.float64)
    if fan.shape != (GRID, GRID):
        raise ValueError(f"fan_height must have shape {(GRID, GRID)}, got {fan.shape}")
    if not np.isfinite(fan).all():
        raise ValueError("fan_height must be finite")
    if not 0.0 < fallback_weight <= 1.0:
        raise ValueError("fallback_weight must be in (0, 1]")

    p, q, usable = gradients_from_normals(
        normal_xyz,
        normal_mask,
        fan,
        stored_frame=stored_frame,
        min_nz=min_nz,
        max_gradient=max_gradient,
    )
    fixed = _fixed_values(fan, anchors)
    matrix, rhs, free_nodes, coords = _build_system(
        p, q, usable, fixed, fallback_weight=fallback_weight
    )
    solution = lsqr(matrix, rhs, iter_lim=iter_lim, atol=atol, btol=btol)

    native_height = np.full((GRID, GRID), np.nan, dtype=np.float64)
    for node, value in fixed.items():
        gy, gx = coords[node]
        native_height[gy, gx] = value
    for pos, node in enumerate(free_nodes):
        gy, gx = coords[node]
        native_height[gy, gx] = solution[0][pos]

    dense = _fan_densify(native_height[::2, ::2], native_height[1::2, 1::2])
    height = np.ascontiguousarray(dense, dtype=_HEIGHT_DTYPE)

    native = native_vertex_mask()
    anchor_error = 0.0
    if anchors is not None:
        for gy, gx, value in anchors:
            anchor_error = max(anchor_error, abs(float(native_height[gy, gx]) - value))
    else:
        for gy in range(0, GRID, 16):
            for gx in range(0, GRID, 16):
                anchor_error = max(anchor_error, abs(float(native_height[gy, gx]) - fan[gy, gx]))
        for gy in range(8, GRID, 16):
            for gx in range(8, GRID, 16):
                anchor_error = max(anchor_error, abs(float(native_height[gy, gx]) - fan[gy, gx]))

    border = np.zeros((GRID, GRID), dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    perimeter_error = float(np.max(np.abs(native_height[border & native] - fan[border & native])))

    return NormalRefineResult(
        height=height,
        native_height=native_height,
        iterations=int(solution[2]),
        istop=int(solution[1]),
        residual_norm=float(solution[3]),
        valid_normal_fraction=float(usable[native].mean()),
        anchor_max_error_yd=float(anchor_error),
        perimeter_max_error_yd=perimeter_error,
    )


def refine_native_height(
    outer: ArrayLike,
    inner: ArrayLike,
    normal_xyz: ArrayLike,
    normal_mask: ArrayLike,
    *,
    normal_frame: str = "standard-xyz",
    stored_frame: str = "grid",
    method: str = DEFAULT_METHOD,
    **kwargs,
) -> NormalRefineResult:
    """Build the fan baseline from WDL anchors, then solve the native graph."""
    fan = refine_heightmap(outer, inner, method)
    anchors = wdl_anchor_points(outer, inner)
    return solve_native_height(
        normal_xyz,
        normal_mask,
        fan,
        normal_frame=normal_frame,
        stored_frame=stored_frame,
        anchors=anchors,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Fixed minimap luminance-gradient proxy (separate input lane)
# ---------------------------------------------------------------------------


def minimap_luminance_gradient_normals(rgb: ArrayLike, *, slant: float = 4.0) -> np.ndarray:
    """Fixed luminance-gradient normal proxy, mirroring the Spec 268 model.

    This is the deterministic ``_prepare_features`` derivation in
    ``minimap_to_wdl_model``: luminance ``0.299R + 0.587G + 0.114B``, Sobel
    gradients divided by 8, ``nx = -gx * slant``, ``ny = -gy * slant``, then
    normalised with an up component of one.  It is a separate input lane, not
    MCNR, and is reported separately.
    """
    from scipy.ndimage import sobel

    image = np.asarray(rgb, dtype=np.float64)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"rgb must be (H, W, >=3), got {image.shape}")
    if slant <= 0.0:
        raise ValueError("slant must be positive")
    luma = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    gx = sobel(luma, axis=1, mode="nearest") / 8.0
    gy = sobel(luma, axis=0, mode="nearest") / 8.0
    nx = -gx * slant
    ny = -gy * slant
    norm = np.sqrt(nx * nx + ny * ny + 1.0)
    return np.stack((nx / norm, ny / norm, 1.0 / norm), axis=-1)


def minimap_proxy_to_grid(normals: ArrayLike) -> np.ndarray:
    """Place a 256x256 minimap proxy on the 257x257 dense grid by edge replication."""
    values = np.asarray(normals, dtype=np.float64)
    if values.shape != (256, 256, 3):
        raise ValueError(f"minimap normals must be (256, 256, 3), got {values.shape}")
    grid = np.empty((GRID, GRID, 3), dtype=np.float64)
    grid[:256, :256] = values
    grid[256, :256] = values[255, :]
    grid[:256, 256] = values[:, 255]
    grid[256, 256] = values[255, 255]
    return grid
