"""Stage 3B normal-to-height Neumann Poisson integrator, WDL extractor, and multi-tile stitcher."""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import spsolve

WOW_TILE_SIZE_YARDS: float = 533.33333
_PREVIEW_PANEL_SIZE = 256
_PREVIEW_HEADER_HEIGHT = 28
_PREVIEW_SUBHEADER_HEIGHT = 22
_STD_EPS = 1e-8

# Smooth 6-stop terrain colormap (deep navy -> teal -> sage -> ochre -> tan -> snow)
_TERRAIN_STOPS = np.array(
    [
        [0.00, 18.0, 42.0, 86.0],
        [0.20, 36.0, 108.0, 134.0],
        [0.42, 74.0, 152.0, 96.0],
        [0.65, 190.0, 178.0, 92.0],
        [0.84, 158.0, 104.0, 74.0],
        [1.00, 245.0, 245.0, 248.0],
    ],
    dtype=np.float64,
)

# Smooth 5-stop error heatmap (black -> deep purple -> crimson -> orange -> bright yellow)
_ERROR_STOPS = np.array(
    [
        [0.00, 12.0, 12.0, 20.0],
        [0.25, 96.0, 24.0, 110.0],
        [0.55, 204.0, 48.0, 52.0],
        [0.80, 245.0, 146.0, 24.0],
        [1.00, 255.0, 248.0, 168.0],
    ],
    dtype=np.float64,
)


def _apply_colormap(norm_hw: np.ndarray, stops: np.ndarray) -> np.ndarray:
    t = np.clip(norm_hw.astype(np.float64, copy=False), 0.0, 1.0)
    pos = stops[:, 0]
    channels = [
        np.interp(t, pos, stops[:, ch + 1])
        for ch in range(3)
    ]
    rgb = np.stack(channels, axis=-1)
    return np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)


def _normalize_normals_hw3(normals_hw3: np.ndarray) -> np.ndarray:
    """Validate and convert `(H, W, 3)` or `(3, H, W)` normals to unit-length `(H, W, 3)` float64."""
    arr = np.asarray(normals_hw3, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D normal array (H, W, 3) or (3, H, W), got shape {arr.shape}")

    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.shape[-1] != 3:
        raise ValueError(f"Expected normal channel size 3, got shape {arr.shape}")

    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Normal spatial dimensions must be >= 2x2, got {arr.shape[:2]}")

    arr = np.where(np.isfinite(arr), arr, 0.0)

    # Support direct vertex-grid 257x257 ADT normal input by pixel-center averaging to 256x256.
    if arr.shape[0] == 257 and arr.shape[1] == 257:
        arr = 0.25 * (arr[:-1, :-1] + arr[:-1, 1:] + arr[1:, :-1] + arr[1:, 1:])

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    valid = norms > 1e-6
    safe_norms = np.where(valid, norms, 1.0)
    unit = arr / safe_norms
    fallback = np.zeros_like(unit)
    fallback[..., 2] = 1.0
    return np.where(valid, unit, fallback)


def _resample_centers_to_vertices(grid_hw: np.ndarray) -> np.ndarray:
    """Resample `(H, W)` pixel-center scalar grid to `(H+1, W+1)` vertex grid.

    Interior vertices equal the exact average of the 4 surrounding cell centers;
    boundary edges and corners use separable linear extrapolation.
    """
    h_dim, w_dim = grid_hw.shape
    v0 = np.empty((h_dim + 1, w_dim), dtype=np.float64)
    v0[1:-1, :] = 0.5 * (grid_hw[:-1, :] + grid_hw[1:, :])
    v0[0, :] = 1.5 * grid_hw[0, :] - 0.5 * grid_hw[1, :]
    v0[-1, :] = 1.5 * grid_hw[-1, :] - 0.5 * grid_hw[-2, :]

    v1 = np.empty((h_dim + 1, w_dim + 1), dtype=np.float64)
    v1[:, 1:-1] = 0.5 * (v0[:, :-1] + v0[:, 1:])
    v1[:, 0] = 1.5 * v0[:, 0] - 0.5 * v0[:, 1]
    v1[:, -1] = 1.5 * v0[:, -1] - 0.5 * v0[:, -2]
    return v1


def resample_normals_256_to_257(normals_hw3: np.ndarray) -> np.ndarray:
    """Resample pixel-center `(256, 256, 3)` or `(3, 256, 256)` normals to `(257, 257, 3)` unit float32."""
    unit = _normalize_normals_hw3(normals_hw3)
    resampled = np.stack(
        [_resample_centers_to_vertices(unit[..., ch]) for ch in range(3)],
        axis=-1,
    )
    norms = np.linalg.norm(resampled, axis=-1, keepdims=True)
    valid = norms > 1e-6
    safe_norms = np.where(valid, norms, 1.0)
    out = resampled / safe_norms
    fallback = np.zeros_like(out)
    fallback[..., 2] = 1.0
    out = np.where(valid, out, fallback)
    return out.astype(np.float32)


def integrate_normals_poisson(
    normals_hw3: np.ndarray,
    tile_size_yards: float = WOW_TILE_SIZE_YARDS,
    min_nz: float = 0.15,
) -> np.ndarray:
    """Integrate pixel-center ADT MCNR normals into a zero-mean `(H+1, W+1)` float32 heightmap.

    For a standard `(256, 256, 3)` or `(3, 256, 256)` ADT normal map `(nx, ny, nz)` with `nz > 0`:
      - `dh/dcol = +(ny / max(nz, min_nz))`
      - `dh/drow = +(nx / max(nz, min_nz))`
    Solved via 2D DCT-II Neumann Poisson solver and resampled cleanly to the `(257, 257)` vertex grid.
    """
    if tile_size_yards <= 0.0:
        raise ValueError(f"tile_size_yards must be positive, got {tile_size_yards}")
    if min_nz <= 0.0:
        raise ValueError(f"min_nz must be positive, got {min_nz}")

    normals = _normalize_normals_hw3(normals_hw3)
    h_dim, w_dim = normals.shape[:2]

    dx = float(tile_size_yards) / float(w_dim)
    dy = float(tile_size_yards) / float(h_dim)

    nz_safe = np.maximum(normals[..., 2], float(min_nz))
    gx = (normals[..., 1] / nz_safe) * dx
    gy = (normals[..., 0] / nz_safe) * dy

    # Midpoint gradient steps between adjacent pixel centers (eliminates 0.5 px phase lag
    # and uses all border pixels cleanly while preserving exact zero-sum Neumann compatibility).
    gx_mid = 0.5 * (gx[:, :-1] + gx[:, 1:])
    gy_mid = 0.5 * (gy[:-1, :] + gy[1:, :])

    div = np.zeros((h_dim, w_dim), dtype=np.float64)
    div[:, 0] = gx_mid[:, 0]
    if w_dim > 2:
        div[:, 1:-1] = gx_mid[:, 1:] - gx_mid[:, :-1]
    div[:, -1] = -gx_mid[:, -1]

    div[0, :] += gy_mid[0, :]
    if h_dim > 2:
        div[1:-1, :] += gy_mid[1:, :] - gy_mid[:-1, :]
    div[-1, :] += -gy_mid[-1, :]

    div_dct = dctn(div, type=2, norm="ortho")
    ky = np.arange(h_dim, dtype=np.float64)[:, None]
    kx = np.arange(w_dim, dtype=np.float64)[None, :]
    denom = (2.0 * np.cos(math.pi * ky / float(h_dim)) - 2.0) + (
        2.0 * np.cos(math.pi * kx / float(w_dim)) - 2.0
    )
    denom[0, 0] = 1.0

    h_dct = div_dct / denom
    h_dct[0, 0] = 0.0
    h_centers = idctn(h_dct, type=2, norm="ortho")

    h_vertices = _resample_centers_to_vertices(h_centers)
    h_vertices -= float(np.mean(h_vertices))
    return h_vertices.astype(np.float32)


def extract_wdl_grids(height_257: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract WoW WDL `(17, 17)` outer and `(16, 16)` inner `int16` height grids from `(257, 257)`."""
    arr = np.asarray(height_257, dtype=np.float32)
    if arr.shape != (257, 257):
        raise ValueError(f"Expected (257, 257) heightmap for WDL extraction, got shape {arr.shape}")

    clean = np.nan_to_num(arr, nan=0.0, posinf=32767.0, neginf=-32768.0)
    outer_17 = np.clip(np.rint(clean[::16, ::16]), -32768, 32767).astype(np.int16)
    inner_16 = np.clip(np.rint(clean[8::16, 8::16]), -32768, 32767).astype(np.int16)
    return outer_17, inner_16


def stitch_tile_heights(
    heights_by_coord: dict[tuple[int, int], np.ndarray],
    anchor_offsets: dict[tuple[int, int], float] | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Solve per-tile scalar offsets minimizing shared border height mismatches across adjacent tiles.

    Adjacent tile edges:
      - Horizontal `(x, y)` vs `(x + 1, y)`: right column `[:, -1]` vs left column `[:, 0]`
      - Vertical `(x, y)` vs `(x, y + 1)`: bottom row `[-1, :]` vs top row `[0, :]`

    Each connected component's global DC offset is pinned by any matching entries in `anchor_offsets`
    (as additive per-tile scalar offsets `c_{x,y}`), or else by setting the lexicographically first
    tile in that component to zero mean (`c = -mean(h_first)`).
    """
    if not heights_by_coord:
        return {}

    coords = sorted(heights_by_coord.keys())
    coord_to_idx = {coord: idx for idx, coord in enumerate(coords)}
    arrays: list[np.ndarray] = []
    for coord in coords:
        arr = np.asarray(heights_by_coord[coord], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Tile {coord} heightmap must be non-empty 2D, got shape {arr.shape}")
        arrays.append(arr)

    num_tiles = len(coords)
    adjacency: list[list[int]] = [[] for _ in range(num_tiles)]

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    eq_idx = 0

    for idx, (x, y) in enumerate(coords):
        right_coord = (x + 1, y)
        if right_coord in coord_to_idx:
            j = coord_to_idx[right_coord]
            adjacency[idx].append(j)
            adjacency[j].append(idx)
            # Minimize ||(h_i[:, -1] + c_i) - (h_j[:, 0] + c_j)||^2  <=>  c_j - c_i = mean(h_i[:, -1] - h_j[:, 0])
            diff = float(np.mean(arrays[idx][:, -1] - arrays[j][:, 0]))
            rows.extend([eq_idx, eq_idx])
            cols.extend([idx, j])
            vals.extend([-1.0, 1.0])
            rhs.append(diff)
            eq_idx += 1

        down_coord = (x, y + 1)
        if down_coord in coord_to_idx:
            j = coord_to_idx[down_coord]
            adjacency[idx].append(j)
            adjacency[j].append(idx)
            # Minimize ||(h_i[-1, :] + c_i) - (h_j[0, :] + c_j)||^2  <=>  c_j - c_i = mean(h_i[-1, :] - h_j[0, :])
            diff = float(np.mean(arrays[idx][-1, :] - arrays[j][0, :]))
            rows.extend([eq_idx, eq_idx])
            cols.extend([idx, j])
            vals.extend([-1.0, 1.0])
            rhs.append(diff)
            eq_idx += 1

    # Connected components for DC pinning
    visited = [False] * num_tiles
    for start in range(num_tiles):
        if visited[start]:
            continue
        comp_indices: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp_indices.append(u)
            for v in adjacency[u]:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        comp_indices.sort()

        anchored_in_comp: list[tuple[int, float]] = []
        if anchor_offsets:
            for tile_idx in comp_indices:
                coord = coords[tile_idx]
                if coord in anchor_offsets:
                    anchored_in_comp.append((tile_idx, float(anchor_offsets[coord])))

        if anchored_in_comp:
            for tile_idx, offset_val in anchored_in_comp:
                rows.append(eq_idx)
                cols.append(tile_idx)
                vals.append(1.0)
                rhs.append(offset_val)
                eq_idx += 1
        else:
            first_idx = comp_indices[0]
            first_mean = float(np.mean(arrays[first_idx]))
            rows.append(eq_idx)
            cols.append(first_idx)
            vals.append(1.0)
            rhs.append(-first_mean)
            eq_idx += 1

    if num_tiles == 1:
        offsets = np.array([rhs[0]], dtype=np.float64)
    else:
        a_mat = sparse.coo_matrix(
            (np.asarray(vals, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
            shape=(eq_idx, num_tiles),
        ).tocsc()
        b_vec = np.asarray(rhs, dtype=np.float64)
        ata = (a_mat.T @ a_mat).tocsc()
        atb = a_mat.T @ b_vec
        offsets = np.asarray(spsolve(ata, atb), dtype=np.float64).reshape(num_tiles)

    return {
        coord: (arrays[idx] + float(offsets[idx])).astype(np.float32)
        for idx, coord in enumerate(coords)
    }


def _cosine_ramp(width: int) -> np.ndarray:
    """Return a smooth C^1 cosine ramp from 1.0 at distance 0 to 0.0 at distance `width`."""
    if width <= 0:
        return np.array([1.0], dtype=np.float64)
    d = np.arange(width + 1, dtype=np.float64)
    ramp = 0.5 * (1.0 + np.cos(math.pi * d / float(width)))
    ramp[0] = 1.0
    ramp[-1] = 0.0
    return ramp


def feather_tile_seams(
    heights_by_coord: dict[tuple[int, int], np.ndarray],
    blend_width: int = 8,
) -> dict[tuple[int, int], np.ndarray]:
    """Smoothly feather adjacent tile borders and shared corners so stitched meshes are crack-free.

    1. Averages every global grid corner shared by 2, 3, or 4 adjacent tiles first, applying a
       smooth 2D cosine ramp over `blend_width` pixels inside each touching tile.
    2. Computes exact averaged shared border profiles across every horizontal neighbor pair
       `(x, y)[:, -1]` vs `(x + 1, y)[:, 0]` and every vertical neighbor pair
       `(x, y)[-1, :]` vs `(x, y + 1)[0, :]`, feathering the correction smoothly from `1.0` at
       the border to `0.0` at `blend_width` pixels inside each tile.
    3. Pins shared edge columns/rows and corners in float32 so adjacent borders match bitwise
       (`max abs diff == 0.0`).
    """
    if blend_width < 0:
        raise ValueError(f"blend_width must be >= 0, got {blend_width}")
    if not heights_by_coord:
        return {}

    coords = sorted(heights_by_coord.keys())
    work: dict[tuple[int, int], np.ndarray] = {}
    for coord in coords:
        arr = np.asarray(heights_by_coord[coord], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Tile {coord} heightmap must be non-empty 2D, got shape {arr.shape}")
        work[coord] = arr.copy()

    # Validate adjacent edge dimension compatibility before modifying arrays.
    for x, y in coords:
        h_dim, w_dim = work[(x, y)].shape
        if (x + 1, y) in work and work[(x + 1, y)].shape[0] != h_dim:
            raise ValueError(
                f"Horizontal neighbor height mismatch between {(x, y)} {work[(x, y)].shape} "
                f"and {(x + 1, y)} {work[(x + 1, y)].shape}"
            )
        if (x, y + 1) in work and work[(x, y + 1)].shape[1] != w_dim:
            raise ValueError(
                f"Vertical neighbor width mismatch between {(x, y)} {work[(x, y)].shape} "
                f"and {(x, y + 1)} {work[(x, y + 1)].shape}"
            )

    # Step 1: Collect and average all global grid corners touched by 2, 3, or 4 tiles.
    # Tile (x, y) touches global grid corners:
    #   TL=(x, y) at (0, 0), TR=(x+1, y) at (0, -1),
    #   BL=(x, y+1) at (-1, 0), BR=(x+1, y+1) at (-1, -1).
    corner_touchers: dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]] = {}
    for x, y in coords:
        corner_touchers.setdefault((x, y), []).append(((x, y), 0, 0))
        corner_touchers.setdefault((x + 1, y), []).append(((x, y), 0, -1))
        corner_touchers.setdefault((x, y + 1), []).append(((x, y), -1, 0))
        corner_touchers.setdefault((x + 1, y + 1), []).append(((x, y), -1, -1))

    shared_corner_avgs: dict[tuple[int, int], float] = {}
    for gcorner, entries in corner_touchers.items():
        if len(entries) >= 2:
            shared_corner_avgs[gcorner] = float(
                np.mean([work[coord][r_idx, c_idx] for coord, r_idx, c_idx in entries])
            )

    # Apply smooth 2D corner corrections to each tile before edge averaging.
    for x, y in coords:
        arr = work[(x, y)]
        h_dim, w_dim = arr.shape
        bw_r = min(blend_width, h_dim - 1)
        bw_c = min(blend_width, w_dim - 1)
        ramp_r = _cosine_ramp(bw_r)
        ramp_c = _cosine_ramp(bw_c)

        tile_corners = (
            ((x, y), 0, 0),
            ((x + 1, y), 0, -1),
            ((x, y + 1), -1, 0),
            ((x + 1, y + 1), -1, -1),
        )
        corner_corr = np.zeros_like(arr)
        has_corner_corr = False
        for gcorner, r_idx, c_idx in tile_corners:
            if gcorner not in shared_corner_avgs:
                continue
            delta = shared_corner_avgs[gcorner] - arr[r_idx, c_idx]
            if delta == 0.0:
                continue
            has_corner_corr = True
            if bw_r == 0 and bw_c == 0:
                corner_corr[r_idx, c_idx] += delta
                continue

            r_slice = slice(0, bw_r + 1) if r_idx == 0 else slice(h_dim - bw_r - 1, h_dim)
            c_slice = slice(0, bw_c + 1) if c_idx == 0 else slice(w_dim - bw_c - 1, w_dim)
            wr = ramp_r if r_idx == 0 else ramp_r[::-1]
            wc = ramp_c if c_idx == 0 else ramp_c[::-1]
            corner_corr[r_slice, c_slice] += delta * (wr[:, None] * wc[None, :])

        if has_corner_corr:
            arr += corner_corr
        # Pin shared corners exactly in float64 so Step 2 sees zero endpoint delta.
        for gcorner, r_idx, c_idx in tile_corners:
            if gcorner in shared_corner_avgs:
                arr[r_idx, c_idx] = shared_corner_avgs[gcorner]

    # Step 2: Compute exact averaged shared edge profiles from corner-consistent tiles.
    horiz_targets: dict[tuple[int, int], np.ndarray] = {}
    vert_targets: dict[tuple[int, int], np.ndarray] = {}
    for x, y in coords:
        if (x + 1, y) in work:
            horiz_targets[(x, y)] = 0.5 * (work[(x, y)][:, -1] + work[(x + 1, y)][:, 0])
        if (x, y + 1) in work:
            vert_targets[(x, y)] = 0.5 * (work[(x, y)][-1, :] + work[(x, y + 1)][0, :])

    # Accumulate smooth 1D edge corrections per tile (endpoints are 0.0 at shared corners,
    # so orthogonal shared edges never disturb each other).
    for x, y in coords:
        arr = work[(x, y)]
        h_dim, w_dim = arr.shape
        bw_r = min(blend_width, h_dim - 1)
        bw_c = min(blend_width, w_dim - 1)
        ramp_r = _cosine_ramp(bw_r)
        ramp_c = _cosine_ramp(bw_c)

        edge_corr = np.zeros_like(arr)
        has_edge_corr = False

        if (x - 1, y) in horiz_targets:
            delta_left = horiz_targets[(x - 1, y)] - arr[:, 0]
            has_edge_corr = True
            edge_corr[:, : bw_c + 1] += delta_left[:, None] * ramp_c[None, :]

        if (x, y) in horiz_targets:
            delta_right = horiz_targets[(x, y)] - arr[:, -1]
            has_edge_corr = True
            edge_corr[:, w_dim - bw_c - 1 :] += delta_right[:, None] * ramp_c[::-1][None, :]

        if (x, y - 1) in vert_targets:
            delta_top = vert_targets[(x, y - 1)] - arr[0, :]
            has_edge_corr = True
            edge_corr[: bw_r + 1, :] += ramp_r[:, None] * delta_top[None, :]

        if (x, y) in vert_targets:
            delta_bottom = vert_targets[(x, y)] - arr[-1, :]
            has_edge_corr = True
            edge_corr[h_dim - bw_r - 1 :, :] += ramp_r[::-1][:, None] * delta_bottom[None, :]

        if has_edge_corr:
            arr += edge_corr

    # Step 3: Cast to float32 and pin every shared edge and corner bitwise identically.
    out: dict[tuple[int, int], np.ndarray] = {
        coord: work[coord].astype(np.float32) for coord in coords
    }

    for (x, y), target_col in horiz_targets.items():
        col_f32 = target_col.astype(np.float32)
        out[(x, y)][:, -1] = col_f32
        out[(x + 1, y)][:, 0] = col_f32

    for (x, y), target_row in vert_targets.items():
        row_f32 = target_row.astype(np.float32)
        out[(x, y)][-1, :] = row_f32
        out[(x, y + 1)][0, :] = row_f32

    for gcorner, avg_val in shared_corner_avgs.items():
        val_f32 = np.float32(avg_val)
        for coord, r_idx, c_idx in corner_touchers[gcorner]:
            out[coord][r_idx, c_idx] = val_f32

    return out


def evaluate_height_recovery(pred_257: np.ndarray, gt_257: np.ndarray) -> dict[str, float]:
    """Compute zero-mean height recovery accuracy metrics in WoW yards."""
    pred = np.asarray(pred_257, dtype=np.float64)
    gt = np.asarray(gt_257, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    gt = np.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)

    pred_zm = pred - float(np.mean(pred))
    gt_zm = gt - float(np.mean(gt))
    diff = pred_zm - gt_zm

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    gt_range = float(np.max(gt) - np.min(gt))
    pred_range = float(np.max(pred) - np.min(pred))

    gt_std = float(np.sqrt(np.mean(gt_zm * gt_zm)))
    pred_std = float(np.sqrt(np.mean(pred_zm * pred_zm)))

    if gt_std <= _STD_EPS or pred_std <= _STD_EPS:
        corr = 0.0
    else:
        corr = float(np.clip(np.mean(gt_zm * pred_zm) / (gt_std * pred_std), -1.0, 1.0))

    scale_ratio = float(pred_std / gt_std) if gt_std > _STD_EPS else 0.0

    return {
        "height_corr": corr,
        "height_mae_yd": mae,
        "height_rmse_yd": rmse,
        "gt_range_yd": gt_range,
        "pred_range_yd": pred_range,
        "scale_ratio": scale_ratio,
    }


def _to_rgb_image(input_rgb_hw3: Any) -> Image.Image:
    if hasattr(input_rgb_hw3, "detach"):
        arr = input_rgb_hw3.detach().float().cpu().numpy()
    else:
        arr = np.asarray(input_rgb_hw3)

    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3) or (3, H, W), got shape {arr.shape}")

    if arr.dtype == np.uint8:
        u8 = arr
    else:
        f = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
        if float(np.max(f)) > 1.5:
            u8 = np.clip(f + 0.5, 0.0, 255.0).astype(np.uint8)
        else:
            u8 = np.clip(f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(u8, mode="RGB")
    if img.size != (_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE):
        img = img.resize((_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _height_panel(
    height_hw: np.ndarray,
    vmin: float,
    vmax: float,
    stops: np.ndarray,
) -> Image.Image:
    span = max(float(vmax - vmin), 1e-6)
    norm = (height_hw.astype(np.float64, copy=False) - float(vmin)) / span
    rgb = _apply_colormap(norm, stops)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE):
        img = img.resize((_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def save_height_preview(
    input_rgb_hw3: Any,
    gt_height_257: np.ndarray | None,
    pred_height_257: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Save a visual height comparison strip PNG (4-panel with GT, or 2-panel without GT)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    inp_img = _to_rgb_image(input_rgb_hw3)
    pred = np.nan_to_num(np.asarray(pred_height_257, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pred_zm = pred - float(np.mean(pred))

    if gt_height_257 is not None:
        gt = np.nan_to_num(np.asarray(gt_height_257, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        gt_zm = gt - float(np.mean(gt))
        metrics = evaluate_height_recovery(pred, gt)

        vmin = float(np.min(gt_zm))
        vmax = float(np.max(gt_zm))
        if vmax - vmin <= 1e-6:
            vmin = float(np.min(pred_zm))
            vmax = float(np.max(pred_zm))

        err_abs = np.abs(pred_zm - gt_zm)
        err_max = max(float(np.percentile(err_abs, 99.0)), float(np.max(err_abs)) * 0.25, 1.0)

        titles = (
            "Input",
            "GT Height (normalized)",
            "Pred Height (normalized)",
            "|Error| Heatmap",
        )
        panels = (
            inp_img,
            _height_panel(gt_zm, vmin, vmax, _TERRAIN_STOPS),
            _height_panel(pred_zm, vmin, vmax, _TERRAIN_STOPS),
            _height_panel(err_abs, 0.0, err_max, _ERROR_STOPS),
        )
        subtitle = (
            f"corr={metrics['height_corr']:.4f}  |  MAE={metrics['height_mae_yd']:.2f} yd  |  "
            f"RMSE={metrics['height_rmse_yd']:.2f} yd  |  range GT={metrics['gt_range_yd']:.1f} / "
            f"Pred={metrics['pred_range_yd']:.1f} yd  |  scale={metrics['scale_ratio']:.3f}"
        )
    else:
        vmin = float(np.min(pred_zm))
        vmax = float(np.max(pred_zm))
        titles = ("Input", "Pred Height")
        panels = (
            inp_img,
            _height_panel(pred_zm, vmin, vmax, _TERRAIN_STOPS),
        )
        pred_range = float(np.max(pred) - np.min(pred))
        subtitle = f"GT unavailable  |  Pred range={pred_range:.1f} yd"

    num_cols = len(panels)
    width = num_cols * _PREVIEW_PANEL_SIZE
    header_total = _PREVIEW_HEADER_HEIGHT + _PREVIEW_SUBHEADER_HEIGHT
    height = header_total + _PREVIEW_PANEL_SIZE

    canvas = Image.new("RGB", (width, height), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.rectangle([0, 0, width, _PREVIEW_HEADER_HEIGHT], fill=(28, 32, 40))
    for col_idx, title in enumerate(titles):
        x0 = col_idx * _PREVIEW_PANEL_SIZE
        draw.text((x0 + 8, 8), title, fill=(235, 240, 248), font=font)
        if col_idx > 0:
            draw.line([(x0, 0), (x0, height)], fill=(45, 50, 60), width=1)

    draw.rectangle([0, _PREVIEW_HEADER_HEIGHT, width, header_total], fill=(22, 25, 32))
    draw.text((8, _PREVIEW_HEADER_HEIGHT + 5), subtitle, fill=(210, 220, 236), font=font)

    for col_idx, panel in enumerate(panels):
        canvas.paste(panel, (col_idx * _PREVIEW_PANEL_SIZE, header_total))

    tmp_path = dest.with_name(dest.name + ".tmp")
    canvas.save(tmp_path, format="PNG")
    os.replace(tmp_path, dest)
    return dest
