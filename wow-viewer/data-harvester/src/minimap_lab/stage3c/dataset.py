"""Stage 3C multi-signal dataset (13 channels), WDL diamond expansion, and D4 augmentation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as nnf
from PIL import Image
from torch.utils.data import Dataset

from minimap_lab.dataset import (
    TILE_SIZE,
    CurationFilter,
    evaluate_meta_curation,
    load_coreset_manifest,
    split_tiles,
)
from minimap_lab.height_recovery import WOW_TILE_SIZE_YARDS, extract_wdl_grids

IN_CHANNELS: int = 13
CHANNEL_NAMES: tuple[str, ...] = (
    "rgb_r",
    "rgb_g",
    "rgb_b",
    "wdl_height_norm",
    "wdl_grad_row",
    "wdl_grad_col",
    "wdl_mask",
    "mprr_steep",
    "mprr_walkable",
    "liquid_mask",
    "object_mask",
    "donor_height_norm",
    "donor_mask",
)

_STEEP_NZ_THRESHOLD = 0.6018
_COORD_RE = re.compile(r"(\d+)_(\d+)$")
_WDL_GRAD_CLAMP = 4.0
_HEIGHT_NORM_CLAMP = 10.0


def _build_wdl_expand_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Precompute exact 4-triangle barycentric WDL expansion index/weight tables for 257x257."""
    ys = np.arange(257, dtype=np.int32)[:, None]
    xs = np.arange(257, dtype=np.int32)[None, :]

    cy = np.minimum(ys // 16, 15)
    cx = np.minimum(xs // 16, 15)
    dy = ys - (cy * 16) - 8
    dx = xs - (cx * 16) - 8
    abs_dy = np.abs(dy)
    abs_dx = np.abs(dx)

    horiz = abs_dy >= abs_dx
    ex = cx + ((~horiz) & (dx > 0)).astype(np.int32)
    ey = cy + (horiz & (dy > 0)).astype(np.int32)
    bx = ex + horiz.astype(np.int32)
    by = ey + (~horiz).astype(np.int32)

    distance = np.where(horiz, abs_dy, abs_dx)
    along = np.where(horiz, dx, dy)
    wa = ((distance - along) / 16.0).astype(np.float32)
    wb = ((distance + along) / 16.0).astype(np.float32)
    wc = ((16 - 2 * distance) / 16.0).astype(np.float32)

    cy_b, cx_b = np.broadcast_arrays(cy, cx)
    return ey, ex, by, bx, cy_b, cx_b, wa, wb, wc


_WDL_TABLES = _build_wdl_expand_tables()


def expand_wdl_float(outer_17: np.ndarray, inner_16: np.ndarray) -> np.ndarray:
    """Exact 4-triangle diamond barycentric WDL expansion matching C# OriginalWdlTerrain.Expand."""
    o17 = np.asarray(outer_17, dtype=np.float32)
    i16 = np.asarray(inner_16, dtype=np.float32)
    if o17.shape != (17, 17):
        raise ValueError(f"outer_17 must have shape (17, 17), got {o17.shape}")
    if i16.shape != (16, 16):
        raise ValueError(f"inner_16 must have shape (16, 16), got {i16.shape}")

    ey, ex, by, bx, cy, cx, wa, wb, wc = _WDL_TABLES
    a = o17[ey, ex]
    b = o17[by, bx]
    c = i16[cy, cx]
    return (wa * a + wb * b + wc * c).astype(np.float32)


def smooth_wdl_grid(grid_2d: np.ndarray, passes: int = 2) -> np.ndarray:
    """Apply light separable 5-tap binomial smoothing (`[1, 4, 6, 4, 1]/16`) to remove diamond creases."""
    arr = np.asarray(grid_2d, dtype=np.float32)
    for _ in range(max(int(passes), 0)):
        # Horizontal pass
        p = np.pad(arr, ((0, 0), (2, 2)), mode="edge")
        arr = (
            p[:, :-4] + 4.0 * p[:, 1:-3] + 6.0 * p[:, 2:-2] + 4.0 * p[:, 3:-1] + p[:, 4:]
        ) * (1.0 / 16.0)
        # Vertical pass
        p = np.pad(arr, ((2, 2), (0, 0)), mode="edge")
        arr = (
            p[:-4, :] + 4.0 * p[1:-3, :] + 6.0 * p[2:-2, :] + 4.0 * p[3:-1, :] + p[4:, :]
        ) * (1.0 / 16.0)
    return arr.astype(np.float32, copy=False)


def resample_257_to_256_align_corners(grid_257: np.ndarray) -> np.ndarray:
    """Resample `(257, 257)` height grid to `(256, 256)` with `align_corners=True`."""
    t = torch.from_numpy(np.ascontiguousarray(grid_257, dtype=np.float32))[None, None, :, :]
    out = nnf.interpolate(t, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=True)
    return out[0, 0].numpy()


def compute_height_gradients_2d(
    height_2d: np.ndarray,
    pixel_spacing_yards: float = WOW_TILE_SIZE_YARDS / float(TILE_SIZE - 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless `(dh/drow, dh/dcol)` slope arrays via central differences."""
    arr = np.asarray(height_2d, dtype=np.float32)
    h, w = arr.shape
    inv_ds = 1.0 / float(pixel_spacing_yards)

    grad_r = np.empty((h, w), dtype=np.float32)
    grad_r[1:-1, :] = (arr[2:, :] - arr[:-2, :]) * (0.5 * inv_ds)
    grad_r[0, :] = (arr[1, :] - arr[0, :]) * inv_ds
    grad_r[-1, :] = (arr[-1, :] - arr[-2, :]) * inv_ds

    grad_c = np.empty((h, w), dtype=np.float32)
    grad_c[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) * (0.5 * inv_ds)
    grad_c[:, 0] = (arr[:, 1] - arr[:, 0]) * inv_ds
    grad_c[:, -1] = (arr[:, -1] - arr[:, -2]) * inv_ds
    return grad_r, grad_c


def compute_central_diff_normals_257(
    height_257: np.ndarray,
    tile_size_yards: float = WOW_TILE_SIZE_YARDS,
) -> np.ndarray:
    """Compute unit ADT MCNR normals `(nx, ny, nz)` of shape `(257, 257, 3)` from `(257, 257)` height."""
    arr = np.nan_to_num(np.asarray(height_257, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ds = float(tile_size_yards) / 256.0
    dh_dr, dh_dc = compute_height_gradients_2d(arr, pixel_spacing_yards=ds)
    nz = np.ones_like(dh_dr, dtype=np.float32)
    stacked = np.stack([dh_dr, dh_dc, nz], axis=-1)
    norms = np.linalg.norm(stacked, axis=-1, keepdims=True)
    return (stacked / np.maximum(norms, 1e-6)).astype(np.float32)


@dataclass(frozen=True)
class Stage3CTileRecord:
    """Metadata and optional multi-signal file paths for one Stage 3C tile."""

    tile_id: str
    map_name: str
    tile_x: int
    tile_y: int
    tile_dir: Path
    height_path: Path
    real_input_path: Path | None
    clean_input_path: Path | None
    normal_path: Path | None
    wdl_path: Path | None
    mprr_masks_path: Path | None
    wl_height_path: Path | None
    water_mask_path: Path | None
    obj_mask_path: Path | None
    donor_height_path: Path | None
    donor_mask_path: Path | None
    meta_path: Path


def _parse_map_and_coords(meta: dict[str, Any], tile_dir: Path, root: Path) -> tuple[str, int, int]:
    map_name = meta.get("map")
    tile_x = meta.get("tile_x")
    tile_y = meta.get("tile_y")
    if (
        isinstance(map_name, str)
        and map_name.strip()
        and isinstance(tile_x, int)
        and isinstance(tile_y, int)
    ):
        return map_name.strip(), int(tile_x), int(tile_y)

    match = _COORD_RE.search(tile_dir.name)
    if match:
        parsed_x = int(match.group(1))
        parsed_y = int(match.group(2))
        fallback_map = (
            map_name.strip()
            if isinstance(map_name, str) and map_name.strip()
            else tile_dir.parent.name
        )
        return fallback_map or "unknown", parsed_x, parsed_y

    try:
        rel = tile_dir.resolve().relative_to(root.resolve()).parts
        fallback_map = rel[0] if len(rel) >= 2 else tile_dir.parent.name
    except ValueError:
        fallback_map = tile_dir.parent.name
    return fallback_map or "unknown", 0, 0


def _height_range_from_meta_or_file(meta: dict[str, Any], height_path: Path) -> float | None:
    hs = meta.get("height_stats")
    if isinstance(hs, dict):
        hmin = hs.get("min")
        hmax = hs.get("max")
        if (
            isinstance(hmin, (int, float))
            and isinstance(hmax, (int, float))
            and math.isfinite(float(hmin))
            and math.isfinite(float(hmax))
        ):
            return float(hmax) - float(hmin)
    try:
        arr = np.load(height_path, mmap_mode="r")
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return 0.0
        return float(np.max(finite) - np.min(finite))
    except (OSError, ValueError):
        return None


def _evaluate_real_minimap_curation(img_path: Path) -> list[str]:
    """Always inspect the actual minimap image (even when meta.json says curation.accepted=true).

    Drops solid-blue hidden-island oceans (e.g. Northrend/15_12), solid-black Outland voids
    (e.g. Expansion01/12_30), whiteplates, and tiles with <15% visual texture or >80% uniform color.
    """
    reasons: list[str] = []
    try:
        with Image.open(img_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        white_frac = float(np.mean(rgb.min(axis=-1) > 0.94))
        black_frac = float(np.mean(rgb.max(axis=-1) < 0.08))
        if white_frac > 0.70:
            reasons.append("whiteplate")
        if black_frac > 0.70:
            reasons.append("blackplate")

        spatial_std = float(np.std(rgb, axis=(0, 1)).max())
        gx = np.abs(np.diff(rgb, axis=1)).mean(axis=-1)
        gy = np.abs(np.diff(rgb, axis=0)).mean(axis=-1)
        grad = 0.5 * (gx[:-1, :] + gy[:, :-1])
        textured_frac = float(np.mean(grad > 0.004))

        q = np.clip((rgb * 31.0).astype(np.int32), 0, 31)
        codes = q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]
        _, counts = np.unique(codes, return_counts=True)
        dom_frac = float(counts.max() / max(codes.size, 1))

        if spatial_std < 0.015 or textured_frac < 0.15 or dom_frac > 0.80:
            reasons.append("blank_minimap")
    except OSError:
        reasons.append("blank_minimap")
    return reasons


def _evaluate_loose_tile_curation(
    height_path: Path,
    meta: dict[str, Any],
    curation: CurationFilter,
) -> list[str]:
    """Fast height-only curation for loose exports lacking a precomputed curation block."""
    reasons: list[str] = []
    hrange = _height_range_from_meta_or_file(meta, height_path)
    if hrange is not None and hrange < curation.min_height_range:
        reasons.append("flat")

    if "flat" not in reasons:
        try:
            h_arr = np.load(height_path, mmap_mode="r")
            if h_arr.ndim == 2 and h_arr.shape[0] >= 3 and h_arr.shape[1] >= 3:
                outer = np.asarray(h_arr[::2, ::2], dtype=np.float32)
                tl = outer[:-1, :-1]
                tr = outer[:-1, 1:]
                bl = outer[1:, :-1]
                br = outer[1:, 1:]
                cell_max = np.maximum(np.maximum(tl, tr), np.maximum(bl, br))
                cell_min = np.minimum(np.minimum(tl, tr), np.minimum(bl, br))
                dead_flat_frac = float(np.mean((cell_max - cell_min) < 0.01))
                if dead_flat_frac > 0.85:
                    reasons.append("flat")
        except (OSError, ValueError):
            pass

    return reasons


def discover_stage3c_tiles(
    data_roots: Sequence[str | Path],
    curation: CurationFilter | None = None,
    curation_stats: dict[str, int] | None = None,
    map_filter: Sequence[str] | None = None,
) -> list[Stage3CTileRecord]:
    """Discover all valid Stage 3C tiles across one or more roots (`curated-301`, `dev-real-factors`, etc.)."""
    allowed_maps = {m.strip().lower() for m in map_filter if m.strip()} if map_filter else None
    records: list[Stage3CTileRecord] = []
    seen_dirs: set[Path] = set()
    stats = {
        "total": 0,
        "kept": 0,
        "dropped": 0,
        "ocean": 0,
        "whiteplate": 0,
        "blackplate": 0,
        "blank_minimap": 0,
        "flat": 0,
    }

    for root_raw in data_roots:
        root = Path(root_raw)
        if not root.exists():
            raise FileNotFoundError(f"Data root does not exist: {root}")

        for meta_path in sorted(root.rglob("meta.json")):
            tile_dir = meta_path.parent
            resolved = tile_dir.resolve()
            if resolved in seen_dirs:
                continue

            height_path = tile_dir / "h_mcvt.npy"
            real_path = tile_dir / "i_real.png"
            clean_path = tile_dir / "i_clean.png"
            if not height_path.is_file():
                continue
            if not (real_path.is_file() or clean_path.is_file()):
                continue

            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict):
                continue

            map_name, tile_x, tile_y = _parse_map_and_coords(meta, tile_dir, root)
            if allowed_maps is not None and map_name.lower() not in allowed_maps:
                continue

            seen_dirs.add(resolved)
            stats["total"] += 1

            if curation is not None and curation.enabled:
                if isinstance(meta.get("curation"), dict):
                    reasons = list(evaluate_meta_curation(meta, curation))
                else:
                    reasons = _evaluate_loose_tile_curation(height_path, meta, curation)

                # Always inspect the actual minimap image (catches hidden solid-blue ocean islands
                # and solid-black voids even when ADT-derived meta.curation says accepted=true).
                img_for_check = real_path if real_path.is_file() else clean_path
                for r in _evaluate_real_minimap_curation(img_for_check):
                    if r not in reasons:
                        reasons.append(r)

                if reasons:
                    stats["dropped"] += 1
                    for reason in reasons:
                        if reason in stats:
                            stats[reason] += 1
                    continue

            stats["kept"] += 1
            tile_id = f"{map_name}/{tile_x}_{tile_y}"

            def _opt(name: str, td: Path = tile_dir) -> Path | None:
                p = td / name
                return p if p.is_file() else None

            records.append(
                Stage3CTileRecord(
                    tile_id=tile_id,
                    map_name=map_name,
                    tile_x=tile_x,
                    tile_y=tile_y,
                    tile_dir=tile_dir,
                    height_path=height_path,
                    real_input_path=real_path if real_path.is_file() else None,
                    clean_input_path=clean_path if clean_path.is_file() else None,
                    normal_path=_opt("n_mcnr.npy"),
                    wdl_path=_opt("h_wdl_257.npy"),
                    mprr_masks_path=_opt("mprr_masks_256.npy"),
                    wl_height_path=_opt("wl_height_256.npy"),
                    water_mask_path=_opt("m_water.png"),
                    obj_mask_path=_opt("m_obj.png"),
                    donor_height_path=_opt("donor_height_257.npy"),
                    donor_mask_path=_opt("donor_mask_256.npy"),
                    meta_path=meta_path,
                )
            )

    if curation_stats is not None:
        curation_stats.clear()
        curation_stats.update(stats)

    records.sort(key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    return records


def _build_stage3c_record_from_dir(tile_dir: Path) -> Stage3CTileRecord:
    """Build a Stage3CTileRecord directly from one manifest tile directory."""
    if not tile_dir.is_dir():
        raise FileNotFoundError(f"Stage 3C manifest tile directory does not exist: {tile_dir}")

    height_path = tile_dir / "h_mcvt.npy"
    real_path = tile_dir / "i_real.png"
    clean_path = tile_dir / "i_clean.png"
    if not height_path.is_file():
        raise FileNotFoundError(f"Stage 3C manifest tile missing required h_mcvt.npy: {height_path}")
    if not (real_path.is_file() or clean_path.is_file()):
        raise FileNotFoundError(
            f"Stage 3C manifest tile missing required i_real.png or i_clean.png in: {tile_dir}"
        )

    meta_path = tile_dir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            meta = parsed

    map_name, tile_x, tile_y = _parse_map_and_coords(meta, tile_dir, tile_dir.parent)
    tile_id = f"{map_name}/{tile_x}_{tile_y}"

    def _opt(name: str) -> Path | None:
        p = tile_dir / name
        return p if p.is_file() else None

    return Stage3CTileRecord(
        tile_id=tile_id,
        map_name=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        tile_dir=tile_dir,
        height_path=height_path,
        real_input_path=real_path if real_path.is_file() else None,
        clean_input_path=clean_path if clean_path.is_file() else None,
        normal_path=_opt("n_mcnr.npy"),
        wdl_path=_opt("h_wdl_257.npy"),
        mprr_masks_path=_opt("mprr_masks_256.npy"),
        wl_height_path=_opt("wl_height_256.npy"),
        water_mask_path=_opt("m_water.png"),
        obj_mask_path=_opt("m_obj.png"),
        donor_height_path=_opt("donor_height_257.npy"),
        donor_mask_path=_opt("donor_mask_256.npy"),
        meta_path=meta_path,
    )


def load_stage3c_manifest_splits(
    manifest_path: str | Path,
) -> tuple[list[Stage3CTileRecord], list[Stage3CTileRecord], dict[str, Any]]:
    """Load exact Stage 3C `(train, val, manifest_meta)` splits from a C# `coreset-manifest.json`."""
    train_dirs, val_dirs, manifest_meta = load_coreset_manifest(manifest_path)
    train_records = [_build_stage3c_record_from_dir(td) for td in train_dirs]
    val_records = [_build_stage3c_record_from_dir(td) for td in val_dirs]
    return train_records, val_records, manifest_meta


def split_stage3c_tiles(
    tiles: Sequence[Stage3CTileRecord],
    val_fraction: float = 0.1,
    seed: int = 42,
    block_size: int = 4,
    overfit_n: int = 0,
) -> tuple[list[Stage3CTileRecord], list[Stage3CTileRecord]]:
    """Deterministic map-stratified leak-free spatial-block split (`block_size x block_size` per map)."""
    ordered = sorted(tiles, key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    if not ordered:
        return [], []
    if overfit_n > 0:
        subset = ordered[:overfit_n]
        return list(subset), list(subset)
    if len(ordered) == 1:
        return list(ordered), list(ordered)

    val_fraction = float(np.clip(val_fraction, 0.0, 1.0))
    if val_fraction <= 0.0:
        return list(ordered), []

    by_map: dict[str, list[Stage3CTileRecord]] = {}
    for tile in ordered:
        by_map.setdefault(tile.map_name.lower(), []).append(tile)

    train_tiles: list[Stage3CTileRecord] = []
    val_tiles: list[Stage3CTileRecord] = []

    for map_key in sorted(by_map.keys()):
        group = by_map[map_key]
        if len(group) == 1:
            train_tiles.append(group[0])
            continue
        g_train, g_val = split_tiles(
            group,
            val_fraction=val_fraction,
            seed=seed,
            block_size=block_size,
        )
        train_tiles.extend(g_train)
        val_tiles.extend(g_val)

    if not val_tiles and val_fraction > 0.0:
        return split_tiles(ordered, val_fraction=val_fraction, seed=seed, block_size=block_size)
    if not train_tiles:
        return split_tiles(ordered, val_fraction=val_fraction, seed=seed, block_size=block_size)

    train_tiles.sort(key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    val_tiles.sort(key=lambda r: (r.tile_id, r.tile_dir.as_posix()))
    return train_tiles, val_tiles


def _load_rgb_hw3(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def _load_mask_hw(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)[..., 0] / 255.0


def _load_normal_256_chw(path: Path | None, height_257: np.ndarray) -> np.ndarray:
    if path is not None:
        arr = np.load(path).astype(np.float32, copy=False)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.where(np.isfinite(arr), arr, 0.0)
        else:
            arr = compute_central_diff_normals_257(height_257)
    else:
        arr = compute_central_diff_normals_257(height_257)

    if arr.shape[:2] == (TILE_SIZE + 1, TILE_SIZE + 1):
        arr = 0.25 * (arr[:-1, :-1] + arr[:-1, 1:] + arr[1:, :-1] + arr[1:, 1:])
    elif arr.shape[:2] != (TILE_SIZE, TILE_SIZE):
        t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
        t = nnf.interpolate(t, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)
        arr = t.squeeze(0).permute(1, 2, 0).numpy()

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    valid = norms > 1e-6
    safe_norms = np.where(valid, norms, 1.0)
    unit = arr / safe_norms
    fallback = np.zeros_like(unit)
    fallback[..., 2] = 1.0
    unit = np.where(valid, unit, fallback).astype(np.float32, copy=False)
    return np.ascontiguousarray(unit.transpose(2, 0, 1))


def _load_mprr_4ch(
    mprr_path: Path | None,
    normal_256_chw: np.ndarray,
    water_mask_path: Path | None,
    obj_mask_path: Path | None,
    wl_height_path: Path | None,
) -> np.ndarray:
    """Load or synthesize 4-channel `(4, 256, 256)` masks: `(steep, walkable, liquid, object)`."""
    if mprr_path is not None and mprr_path.is_file():
        raw = np.load(mprr_path).astype(np.float32, copy=False)
        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0)
        if raw.ndim == 3 and raw.shape == (TILE_SIZE, TILE_SIZE, 4):
            masks = np.ascontiguousarray(raw.transpose(2, 0, 1))
        elif raw.ndim == 3 and raw.shape == (4, TILE_SIZE, TILE_SIZE):
            masks = np.ascontiguousarray(raw)
        elif raw.ndim == 3 and raw.shape[-1] == 4:
            t = torch.from_numpy(np.ascontiguousarray(raw.transpose(2, 0, 1))).unsqueeze(0)
            t = nnf.interpolate(t, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)
            masks = t.squeeze(0).numpy()
        else:
            masks = np.zeros((4, TILE_SIZE, TILE_SIZE), dtype=np.float32)
        masks = np.clip(masks, 0.0, 1.0)
    else:
        nz = normal_256_chw[2]
        steep = (nz < _STEEP_NZ_THRESHOLD).astype(np.float32)
        walkable = (nz >= _STEEP_NZ_THRESHOLD).astype(np.float32)
        liquid = _load_mask_hw(water_mask_path)
        obj = _load_mask_hw(obj_mask_path)
        masks = np.stack([steep, walkable, liquid, obj], axis=0)

    if wl_height_path is not None and wl_height_path.is_file():
        wl = np.load(wl_height_path).astype(np.float32, copy=False)
        if wl.shape == (TILE_SIZE, TILE_SIZE):
            wl_valid = np.isfinite(wl) & (np.abs(wl) > 1e-4)
            masks[2] = np.maximum(masks[2], wl_valid.astype(np.float32))

    return masks.astype(np.float32, copy=False)


def _transform_2d_vector_d4(
    v_row: torch.Tensor,
    v_col: torch.Tensor,
    flip_c: bool,
    rot_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform `(dH/drow, dH/dcol)` vector components under horizontal flip then `rot_k` CCW 90°."""
    vr = v_row.clone()
    vc = -v_col if flip_c else v_col.clone()
    k = rot_k % 4
    if k == 1:
        vr, vc = -vc, vr
    elif k == 2:
        vr, vc = -vr, -vc
    elif k == 3:
        vr, vc = vc, -vr
    return vr, vc


def _spatial_d4(tensor: torch.Tensor, flip_c: bool, rot_k: int) -> torch.Tensor:
    out = torch.flip(tensor, dims=(-1,)) if flip_c else tensor
    k = rot_k % 4
    if k > 0:
        out = torch.rot90(out, k=k, dims=(-2, -1))
    return out.contiguous()


def apply_d4_to_sample(
    sample: dict[str, Any],
    flip_c: bool,
    rot_k: int,
) -> dict[str, Any]:
    """Apply exact 8-way D4 dihedral symmetry to all spatial tensors, WDL gradients, and ADT normals."""
    out = dict(sample)
    spatial_keys = (
        "input",
        "gt_outer_129",
        "gt_inner_dev_128",
        "gt_height_257",
        "gt_normal_256",
        "gt_wdl_outer_17",
        "gt_steep_128",
        "gt_walkable_128",
    )
    for key in spatial_keys:
        if key in out and isinstance(out[key], torch.Tensor):
            out[key] = _spatial_d4(out[key], flip_c=flip_c, rot_k=rot_k)

    if "input" in out and isinstance(out["input"], torch.Tensor):
        inp = out["input"].clone()
        gr, gc = _transform_2d_vector_d4(inp[4], inp[5], flip_c=flip_c, rot_k=rot_k)
        inp[4] = gr
        inp[5] = gc
        out["input"] = inp

    if "gt_normal_256" in out and isinstance(out["gt_normal_256"], torch.Tensor):
        norm = out["gt_normal_256"].clone()
        nx, ny = _transform_2d_vector_d4(norm[0], norm[1], flip_c=flip_c, rot_k=rot_k)
        norm[0] = nx
        norm[1] = ny
        out["gt_normal_256"] = norm

    return out


_DONOR_FEATHER_PX = 4
_DONOR_SIM_REGIMES: tuple[str, ...] = ("2x2", "4x4", "half_quadrant", "whole_tile")


def _make_raised_cosine_patch_weight(
    top: int,
    left: int,
    patch_h: int,
    patch_w: int,
    tile_size: int = TILE_SIZE,
    feather_px: int = _DONOR_FEATHER_PX,
) -> np.ndarray:
    """Build `(patch_h, patch_w)` raised-cosine weight with internal-only border feathering."""
    wy = np.ones((patch_h,), dtype=np.float32)
    wx = np.ones((patch_w,), dtype=np.float32)
    f_h = min(int(feather_px), patch_h // 2)
    f_w = min(int(feather_px), patch_w // 2)

    if f_h > 0:
        ramp_h = (
            0.5
            * (1.0 - np.cos(np.pi * np.arange(1, f_h + 1, dtype=np.float32) / float(f_h + 1)))
        ).astype(np.float32)
        if top > 0:
            wy[:f_h] = np.minimum(wy[:f_h], ramp_h)
        if top + patch_h < tile_size:
            wy[-f_h:] = np.minimum(wy[-f_h:], ramp_h[::-1])

    if f_w > 0:
        ramp_w = (
            0.5
            * (1.0 - np.cos(np.pi * np.arange(1, f_w + 1, dtype=np.float32) / float(f_w + 1)))
        ).astype(np.float32)
        if left > 0:
            wx[:f_w] = np.minimum(wx[:f_w], ramp_w)
        if left + patch_w < tile_size:
            wx[-f_w:] = np.minimum(wx[-f_w:], ramp_w[::-1])

    return (wy[:, None] * wx[None, :]).astype(np.float32)


def simulate_donor_patches(
    h_rel_256: np.ndarray,
    height_norm_yards: float,
    regime: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic multi-scale Blizzard donor patches matching `match-donors --granularity multi`.

    Regimes:
      - `2x2` (35%): 2..8 scattered 32x32 patches aligned to 16-px chunk boundaries
      - `4x4` (30%): 1..4 scattered 64x64 patches aligned to 32-px boundaries
      - `half_quadrant` (20%): 128x128, 128x256, or 256x128 donor region
      - `whole_tile` (15%): full 256x256 donor with realistic Z-offset, scale jitter, and smooth noise
    """
    if regime is None:
        u = float(torch.rand(1).item())
        if u < 0.35:
            chosen = "2x2"
        elif u < 0.65:
            chosen = "4x4"
        elif u < 0.85:
            chosen = "half_quadrant"
        else:
            chosen = "whole_tile"
    else:
        if regime not in _DONOR_SIM_REGIMES:
            raise ValueError(f"Unknown donor simulation regime {regime!r}; expected one of {_DONOR_SIM_REGIMES}")
        chosen = regime

    h_sz, w_sz = h_rel_256.shape
    if chosen == "whole_tile":
        conf = 0.70 + 0.30 * float(torch.rand(1).item())
        bias_yd = (float(torch.rand(1).item()) * 2.0 - 1.0) * 2.5
        scale_jitter = 0.96 + 0.08 * float(torch.rand(1).item())
        noise_std = 0.10 + 0.30 * float(torch.rand(1).item())
        raw_noise = torch.randn((h_sz, w_sz), dtype=torch.float32).numpy()
        smooth_noise = smooth_wdl_grid(raw_noise, passes=2)
        sn_std = float(np.std(smooth_noise))
        if sn_std > 1e-6:
            smooth_noise = smooth_noise * (noise_std / sn_std)
        donor_h_rel = h_rel_256 * scale_jitter + bias_yd + smooth_noise
        donor_mask = np.full((h_sz, w_sz), conf, dtype=np.float32)
        donor_h_norm = np.clip(
            donor_h_rel / float(height_norm_yards), -_HEIGHT_NORM_CLAMP, _HEIGHT_NORM_CLAMP
        ).astype(np.float32)
        return donor_h_norm, donor_mask

    weight_sum = np.zeros((h_sz, w_sz), dtype=np.float32)
    height_weighted_sum = np.zeros((h_sz, w_sz), dtype=np.float32)
    donor_mask = np.zeros((h_sz, w_sz), dtype=np.float32)

    patches: list[tuple[int, int, int, int, float]] = []
    if chosen == "2x2":
        n_patches = int(torch.randint(2, 9, (1,)).item())
        max_step_y = (h_sz - 32) // 16
        max_step_x = (w_sz - 32) // 16
        for _ in range(n_patches):
            top = int(torch.randint(0, max_step_y + 1, (1,)).item()) * 16
            left = int(torch.randint(0, max_step_x + 1, (1,)).item()) * 16
            conf = 0.45 + 0.55 * float(torch.rand(1).item())
            patches.append((top, left, 32, 32, conf))
    elif chosen == "4x4":
        n_patches = int(torch.randint(1, 5, (1,)).item())
        max_step_y = (h_sz - 64) // 32
        max_step_x = (w_sz - 64) // 32
        for _ in range(n_patches):
            top = int(torch.randint(0, max_step_y + 1, (1,)).item()) * 32
            left = int(torch.randint(0, max_step_x + 1, (1,)).item()) * 32
            conf = 0.55 + 0.45 * float(torch.rand(1).item())
            patches.append((top, left, 64, 64, conf))
    else:  # half_quadrant
        shape_choices = ((128, 128), (128, 256), (256, 128))
        ph, pw = shape_choices[int(torch.randint(0, len(shape_choices), (1,)).item())]
        top = int(torch.randint(0, 2, (1,)).item()) * 128 if ph < h_sz else 0
        left = int(torch.randint(0, 2, (1,)).item()) * 128 if pw < w_sz else 0
        conf = 0.75 + 0.25 * float(torch.rand(1).item())
        patches.append((top, left, ph, pw, conf))

    for top, left, ph, pw, conf in patches:
        patch_w = (
            _make_raised_cosine_patch_weight(
                top, left, ph, pw, tile_size=h_sz, feather_px=_DONOR_FEATHER_PX
            )
            * float(conf)
        )
        bias_yd = (float(torch.rand(1).item()) * 2.0 - 1.0) * 1.5
        noise_std = 0.05 + 0.30 * float(torch.rand(1).item())
        noise = torch.randn((ph, pw), dtype=torch.float32).numpy() * noise_std
        patch_h = h_rel_256[top : top + ph, left : left + pw] + bias_yd + noise

        sl_r = slice(top, top + ph)
        sl_c = slice(left, left + pw)
        weight_sum[sl_r, sl_c] += patch_w
        height_weighted_sum[sl_r, sl_c] += patch_w * patch_h
        donor_mask[sl_r, sl_c] = np.maximum(donor_mask[sl_r, sl_c], patch_w)

    covered = weight_sum > 1e-4
    donor_h_rel = np.zeros((h_sz, w_sz), dtype=np.float32)
    donor_h_rel[covered] = height_weighted_sum[covered] / weight_sum[covered]
    donor_h_norm = np.where(
        covered,
        np.clip(donor_h_rel / float(height_norm_yards), -_HEIGHT_NORM_CLAMP, _HEIGHT_NORM_CLAMP),
        0.0,
    ).astype(np.float32)
    donor_mask = np.clip(donor_mask, 0.0, 1.0).astype(np.float32)
    return donor_h_norm, donor_mask


class Stage3CDataset(Dataset[dict[str, Any]]):
    """Multi-signal 13-channel dataset with modality dropout, donor simulation, and D4 augmentation."""

    def __init__(
        self,
        tiles: Sequence[Stage3CTileRecord],
        is_train: bool = False,
        height_norm_yards: float = 100.0,
        wdl_drop_prob: float = 0.35,
        mprr_drop_prob: float = 0.40,
        donor_drop_prob: float = 0.35,
        d4_augment: bool = True,
        real_minimap_prob: float = 0.80,
    ) -> None:
        self.tiles = list(tiles)
        self.is_train = bool(is_train)
        self.height_norm_yards = float(height_norm_yards)
        self.wdl_drop_prob = float(wdl_drop_prob)
        self.mprr_drop_prob = float(mprr_drop_prob)
        self.donor_drop_prob = float(donor_drop_prob)
        self.d4_augment = bool(d4_augment)
        self.real_minimap_prob = float(real_minimap_prob)

    def __len__(self) -> int:
        return len(self.tiles)

    def _select_minimap_rgb(self, tile: Stage3CTileRecord) -> np.ndarray:
        if self.is_train and tile.real_input_path is not None and tile.clean_input_path is not None:
            use_real = float(torch.rand(1).item()) < self.real_minimap_prob
            path = tile.real_input_path if use_real else tile.clean_input_path
        else:
            path = tile.real_input_path if tile.real_input_path is not None else tile.clean_input_path
        assert path is not None
        return _load_rgb_hw3(path)

    def __getitem__(self, index: int) -> dict[str, Any]:
        tile = self.tiles[index]

        # 1. Ground truth 257x257 heightfield & outer/inner decomposition
        h_raw = np.load(tile.height_path).astype(np.float32, copy=False)
        if h_raw.shape != (257, 257):
            raise ValueError(f"Expected (257, 257) height in {tile.height_path}, got {h_raw.shape}")
        h_clean = np.nan_to_num(h_raw, nan=0.0, posinf=0.0, neginf=0.0)
        z_ref = float(np.mean(h_clean))
        h_rel = (h_clean - z_ref).astype(np.float32)

        gt_outer_129 = h_rel[::2, ::2].copy()
        gt_inner_abs = h_rel[1::2, 1::2]
        avg4 = 0.25 * (
            gt_outer_129[:-1, :-1]
            + gt_outer_129[:-1, 1:]
            + gt_outer_129[1:, :-1]
            + gt_outer_129[1:, 1:]
        )
        gt_inner_dev_128 = (gt_inner_abs - avg4).astype(np.float32)

        # 2. Minimap RGB (3, 256, 256)
        rgb_hw3 = self._select_minimap_rgb(tile)
        rgb_chw = np.ascontiguousarray(rgb_hw3.transpose(2, 0, 1))

        # 3. Ground truth normals (3, 256, 256)
        gt_normal_256 = _load_normal_256_chw(tile.normal_path, h_clean)

        # 4. WDL macro prior (4 channels: height_norm, grad_row, grad_col, mask)
        if tile.wdl_path is not None and tile.wdl_path.is_file():
            wdl_257_raw = np.load(tile.wdl_path).astype(np.float32, copy=False)
            if wdl_257_raw.shape != (257, 257):
                outer_17_i16, inner_16_i16 = extract_wdl_grids(h_clean)
                wdl_257_raw = expand_wdl_float(outer_17_i16, inner_16_i16)
            wdl_257_clean = np.nan_to_num(wdl_257_raw, nan=z_ref, posinf=z_ref, neginf=z_ref)
            gt_wdl_outer_17 = (wdl_257_clean[::16, ::16] - z_ref).astype(np.float32)
        else:
            outer_17_i16, inner_16_i16 = extract_wdl_grids(h_clean)
            gt_wdl_outer_17 = (outer_17_i16.astype(np.float32) - z_ref).astype(np.float32)
            wdl_257_clean = expand_wdl_float(outer_17_i16, inner_16_i16)

        wdl_smooth_rel = smooth_wdl_grid((wdl_257_clean - z_ref).astype(np.float32), passes=2)
        wdl_256_rel = resample_257_to_256_align_corners(wdl_smooth_rel)
        wdl_norm = np.clip(
            wdl_256_rel / self.height_norm_yards, -_HEIGHT_NORM_CLAMP, _HEIGHT_NORM_CLAMP
        )
        wdl_grad_r, wdl_grad_c = compute_height_gradients_2d(wdl_256_rel)
        wdl_grad_r = np.clip(wdl_grad_r, -_WDL_GRAD_CLAMP, _WDL_GRAD_CLAMP)
        wdl_grad_c = np.clip(wdl_grad_c, -_WDL_GRAD_CLAMP, _WDL_GRAD_CLAMP)
        has_wdl = 1.0

        # 5. MPRR + liquid + object masks (4, 256, 256)
        mprr_4ch = _load_mprr_4ch(
            tile.mprr_masks_path,
            gt_normal_256,
            tile.water_mask_path,
            tile.obj_mask_path,
            tile.wl_height_path,
        )
        # Cell-level steep / walkable GT masks (128, 128) for physical steepness hinge loss
        steep_128 = (mprr_4ch[0].reshape(128, 2, 128, 2).mean(axis=(1, 3)) >= 0.5).astype(np.float32)
        walk_128 = (
            (mprr_4ch[1].reshape(128, 2, 128, 2).mean(axis=(1, 3)) >= 0.5) & (steep_128 < 0.5)
        ).astype(np.float32)

        # 6. Donor height + confidence mask (2, 256, 256)
        donor_h_norm = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)
        donor_mask = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32)

        if (
            tile.donor_height_path is not None
            and tile.donor_mask_path is not None
            and tile.donor_height_path.is_file()
            and tile.donor_mask_path.is_file()
        ):
            dh_raw = np.load(tile.donor_height_path).astype(np.float32, copy=False)
            dm_raw = np.load(tile.donor_mask_path).astype(np.float32, copy=False)
            if dh_raw.shape == (257, 257):
                dh_256 = resample_257_to_256_align_corners(dh_raw - z_ref)
            else:
                dh_256 = dh_raw[:TILE_SIZE, :TILE_SIZE] - z_ref
            if dm_raw.shape == (TILE_SIZE, TILE_SIZE):
                donor_mask = np.clip(np.nan_to_num(dm_raw, nan=0.0), 0.0, 1.0)
                donor_h_norm = np.where(
                    donor_mask > 1e-4,
                    np.clip(
                        np.nan_to_num(dh_256, nan=0.0) / self.height_norm_yards,
                        -_HEIGHT_NORM_CLAMP,
                        _HEIGHT_NORM_CLAMP,
                    ),
                    0.0,
                ).astype(np.float32)
        elif self.is_train and float(torch.rand(1).item()) >= self.donor_drop_prob:
            # Simulate realistic multi-scale Blizzard donor patches (2x2, 4x4, half/quadrant, whole-tile)
            h_rel_256 = resample_257_to_256_align_corners(h_rel)
            donor_h_norm, donor_mask = simulate_donor_patches(
                h_rel_256, height_norm_yards=self.height_norm_yards
            )

        # 7. Modality dropout during training
        if self.is_train:
            if float(torch.rand(1).item()) < self.wdl_drop_prob:
                wdl_norm.fill(0.0)
                wdl_grad_r.fill(0.0)
                wdl_grad_c.fill(0.0)
                has_wdl = 0.0
            if float(torch.rand(1).item()) < self.mprr_drop_prob:
                mprr_4ch = np.zeros_like(mprr_4ch)

        wdl_mask = np.full((TILE_SIZE, TILE_SIZE), has_wdl, dtype=np.float32)
        input_13 = np.concatenate(
            [
                rgb_chw,
                wdl_norm[None, :, :],
                wdl_grad_r[None, :, :],
                wdl_grad_c[None, :, :],
                wdl_mask[None, :, :],
                mprr_4ch,
                donor_h_norm[None, :, :],
                donor_mask[None, :, :],
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        sample: dict[str, Any] = {
            "input": torch.from_numpy(np.ascontiguousarray(input_13)),
            "gt_outer_129": torch.from_numpy(np.ascontiguousarray(gt_outer_129[None, :, :])),
            "gt_inner_dev_128": torch.from_numpy(
                np.ascontiguousarray(gt_inner_dev_128[None, :, :])
            ),
            "gt_height_257": torch.from_numpy(np.ascontiguousarray(h_rel[None, :, :])),
            "gt_normal_256": torch.from_numpy(np.ascontiguousarray(gt_normal_256)),
            "gt_wdl_outer_17": torch.from_numpy(np.ascontiguousarray(gt_wdl_outer_17[None, :, :])),
            "gt_steep_128": torch.from_numpy(np.ascontiguousarray(steep_128[None, :, :])),
            "gt_walkable_128": torch.from_numpy(np.ascontiguousarray(walk_128[None, :, :])),
            "has_wdl": torch.tensor([has_wdl], dtype=torch.float32),
            "z_ref": torch.tensor([z_ref], dtype=torch.float32),
            "tile_id": tile.tile_id,
        }

        if self.is_train and self.d4_augment:
            flip_c = bool(int(torch.randint(0, 2, (1,)).item()))
            rot_k = int(torch.randint(0, 4, (1,)).item())
            sample = apply_d4_to_sample(sample, flip_c=flip_c, rot_k=rot_k)

        return sample
