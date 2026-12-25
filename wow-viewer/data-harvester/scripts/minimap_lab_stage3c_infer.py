"""Seamless 8-neighbor halo inference CLI for Stage 3C TerrainRefinerUNet (drop-in for C# build-map)."""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from PIL import Image

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from minimap_lab.checkpoint import atomic_json_save, resolve_amp, resolve_device  # noqa: E402
from minimap_lab.dataset import TILE_SIZE  # noqa: E402
from minimap_lab.height_recovery import (  # noqa: E402
    WOW_TILE_SIZE_YARDS,
    evaluate_height_recovery,
    extract_wdl_grids,
    feather_tile_seams,
    save_height_preview,
    stitch_tile_heights,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet  # noqa: E402
from minimap_lab.stage3c.dataset import (  # noqa: E402
    compute_central_diff_normals_257,
    compute_height_gradients_2d,
    resample_257_to_256_align_corners,
    smooth_wdl_grid,
)
from minimap_lab.stage3c.model import (  # noqa: E402
    TerrainRefinerConfig,
    TerrainRefinerUNet,
    assemble_height_257,
)

_COORD_RE = re.compile(r"(\d+)_(\d+)$")
_MINIMAP_NAMED_RE = re.compile(r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)
_MINIMAP_BARE_RE = re.compile(r"^(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)
_WDL_GRAD_CLAMP = 4.0
_HEIGHT_NORM_CLAMP = 10.0


@dataclass(frozen=True)
class GuidePackTile:
    """Single tile discovered from a C# export-loose-factors guide pack or minimap directory."""

    tile_id: str
    map_name: str
    tile_x: int
    tile_y: int
    tile_dir: Path
    input_path: Path
    wdl_path: Path | None = None
    mprr_masks_path: Path | None = None
    wl_height_path: Path | None = None
    donor_height_path: Path | None = None
    donor_mask_path: Path | None = None
    gt_height_path: Path | None = None
    albedo_path: Path | None = None


def _parse_map_and_coords(meta: dict[str, Any], tile_dir: Path) -> tuple[str, int, int]:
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
        fallback_map = (
            map_name.strip()
            if isinstance(map_name, str) and map_name.strip()
            else tile_dir.parent.name
        )
        return fallback_map or "unknown", int(match.group(1)), int(match.group(2))
    return tile_dir.parent.name or "unknown", 0, 0


def discover_guide_pack_tiles(
    guide_pack_dir: str | Path,
    map_name_override: str | None = None,
) -> list[GuidePackTile]:
    """Discover tiles under a C# `export-loose-factors` or factor-pack directory."""
    root = Path(guide_pack_dir)
    if not root.exists():
        raise FileNotFoundError(f"Guide pack directory does not exist: {root}")

    filter_map = map_name_override.strip().lower() if map_name_override and map_name_override.strip() else None
    tiles: list[GuidePackTile] = []
    seen_dirs: set[Path] = set()

    for meta_path in sorted(root.rglob("meta.json")):
        tile_dir = meta_path.parent
        resolved = tile_dir.resolve()
        if resolved in seen_dirs:
            continue

        real_path = tile_dir / "i_real.png"
        clean_path = tile_dir / "i_clean.png"
        input_path = real_path if real_path.is_file() else (clean_path if clean_path.is_file() else None)
        if input_path is None:
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue

        parsed_map, tx, ty = _parse_map_and_coords(meta, tile_dir)
        if filter_map is not None and parsed_map.lower() != filter_map:
            continue

        seen_dirs.add(resolved)

        def _opt(name: str, td: Path = tile_dir) -> Path | None:
            p = td / name
            return p if p.is_file() else None

        tiles.append(
            GuidePackTile(
                tile_id=f"{parsed_map}/{tx}_{ty}",
                map_name=parsed_map,
                tile_x=tx,
                tile_y=ty,
                tile_dir=tile_dir,
                input_path=input_path,
                wdl_path=_opt("h_wdl_257.npy"),
                mprr_masks_path=_opt("mprr_masks_256.npy"),
                wl_height_path=_opt("wl_height_256.npy"),
                donor_height_path=_opt("donor_height_257.npy"),
                donor_mask_path=_opt("donor_mask_256.npy"),
                gt_height_path=_opt("h_mcvt.npy"),
                albedo_path=_opt("a_albedo.png"),
            )
        )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y, t.tile_dir.as_posix()))
    return tiles


def discover_loose_minimap_tiles(
    minimap_dir: str | Path,
    map_name: str | None = None,
) -> list[GuidePackTile]:
    """Discover loose minimap PNGs (`<map>_<x>_<y>.png` or `<x>_<y>.png`)."""
    root = Path(minimap_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Minimap directory does not exist: {root}")

    filter_map = map_name.strip() if isinstance(map_name, str) and map_name.strip() else None
    filter_lower = filter_map.lower() if filter_map is not None else None
    tiles: list[GuidePackTile] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        bare = _MINIMAP_BARE_RE.match(path.name)
        named = None if bare is not None else _MINIMAP_NAMED_RE.match(path.name)
        if bare is not None:
            parsed_map = filter_map if filter_map is not None else (root.name or "unknown")
            tx, ty = int(bare.group("x")), int(bare.group("y"))
        elif named is not None:
            parsed_map = named.group("map").strip()
            if not parsed_map:
                continue
            if filter_lower is not None:
                if parsed_map.lower() != filter_lower:
                    continue
                assert filter_map is not None
                parsed_map = filter_map
            tx, ty = int(named.group("x")), int(named.group("y"))
        else:
            continue

        if not (0 <= tx <= 63 and 0 <= ty <= 63):
            continue
        key = (parsed_map.lower(), tx, ty)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        tiles.append(
            GuidePackTile(
                tile_id=f"{parsed_map}/{tx}_{ty}",
                map_name=parsed_map,
                tile_x=tx,
                tile_y=ty,
                tile_dir=root,
                input_path=path,
            )
        )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y))
    return tiles


_T = TypeVar("_T")


def _threadsafe_lru_cache(maxsize: int) -> Callable[[Callable[..., _T]], Callable[..., _T]]:
    """Bounded thread-safe LRU cache locking only on lookup/insert, never during disk I/O."""

    def decorator(fn: Callable[..., _T]) -> Callable[..., _T]:
        cache: OrderedDict[tuple[Any, ...], _T] = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args: Any) -> _T:
            with lock:
                if args in cache:
                    cache.move_to_end(args)
                    return cache[args]
            value = fn(*args)
            with lock:
                if args in cache:
                    cache.move_to_end(args)
                    return cache[args]
                cache[args] = value
                if len(cache) > maxsize:
                    cache.popitem(last=False)
                return value

        def cache_clear() -> None:
            with lock:
                cache.clear()

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


@_threadsafe_lru_cache(maxsize=256)
def _load_rgb_cached(path_str: str) -> np.ndarray:
    with Image.open(path_str) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


@_threadsafe_lru_cache(maxsize=256)
def _load_mask_cached(path_str: str) -> np.ndarray:
    with Image.open(path_str) as img:
        gray = img.convert("L")
        if gray.size != (TILE_SIZE, TILE_SIZE):
            gray = gray.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255.0


def _find_stage1_tile_files(
    stage1_dir: Path | None,
    tile: GuidePackTile,
) -> tuple[Path | None, Path | None]:
    """Locate optional Stage 1 `(i_clean_pred.png, m_obj_pred.png)` for a tile."""
    if stage1_dir is None:
        return None, None
    candidate_dirs = (
        stage1_dir / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}",
        stage1_dir / tile.map_name / f"{tile.tile_x}_{tile.tile_y}",
        stage1_dir / f"{tile.tile_x:02d}_{tile.tile_y:02d}",
        stage1_dir / f"{tile.tile_x}_{tile.tile_y}",
    )
    for cand_dir in candidate_dirs:
        clean_path = cand_dir / "i_clean_pred.png"
        obj_path = cand_dir / "m_obj_pred.png"
        has_clean = clean_path.is_file()
        has_obj = obj_path.is_file()
        if has_clean or has_obj:
            return (clean_path if has_clean else None), (obj_path if has_obj else None)
    return None, None


def _dilate_mask_2d(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Separable `(2*radius+1)x(2*radius+1)` morphological max dilation on a 2D `[0, 1]` mask."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    padded_c = np.pad(mask, ((0, 0), (radius, radius)), mode="edge")
    horiz = padded_c[:, :w].copy()
    for shift in range(1, 2 * radius + 1):
        np.maximum(horiz, padded_c[:, shift : shift + w], out=horiz)

    padded_r = np.pad(horiz, ((radius, radius), (0, 0)), mode="edge")
    out = padded_r[:h, :].copy()
    for shift in range(1, 2 * radius + 1):
        np.maximum(out, padded_r[shift : shift + h, :], out=out)
    return out


@_threadsafe_lru_cache(maxsize=256)
def _load_wdl_256_cached(path_str: str) -> np.ndarray:
    """Load exact unsmoothed WDL grid at `(256, 256)` so coastline heights are not blurred."""
    raw = np.load(path_str).astype(np.float32, copy=False)
    clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    if clean.shape == (257, 257):
        return resample_257_to_256_align_corners(clean)
    if clean.shape == (TILE_SIZE, TILE_SIZE):
        return clean.copy()
    raise ValueError(f"Unsupported WDL grid shape {clean.shape} in {path_str}")


@_threadsafe_lru_cache(maxsize=256)
def _load_mprr_4ch_cached(mprr_str: str | None, wl_str: str | None) -> np.ndarray:
    masks = np.zeros((4, TILE_SIZE, TILE_SIZE), dtype=np.float32)
    if mprr_str is not None:
        raw = np.nan_to_num(np.load(mprr_str).astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
        if raw.ndim == 3 and raw.shape == (TILE_SIZE, TILE_SIZE, 4):
            masks = np.ascontiguousarray(raw.transpose(2, 0, 1))
        elif raw.ndim == 3 and raw.shape == (4, TILE_SIZE, TILE_SIZE):
            masks = np.ascontiguousarray(raw)
        masks = np.clip(masks, 0.0, 1.0)
    if wl_str is not None:
        wl = np.load(wl_str).astype(np.float32, copy=False)
        if wl.shape == (TILE_SIZE, TILE_SIZE):
            wl_valid = np.isfinite(wl) & (np.abs(wl) > 1e-4)
            masks[2] = np.maximum(masks[2], wl_valid.astype(np.float32))
    return masks


@_threadsafe_lru_cache(maxsize=128)
def _load_donor_cached(dh_str: str, dm_str: str) -> tuple[np.ndarray, np.ndarray]:
    dh = np.nan_to_num(np.load(dh_str).astype(np.float32, copy=False), nan=0.0)
    dm = np.clip(np.nan_to_num(np.load(dm_str).astype(np.float32, copy=False), nan=0.0), 0.0, 1.0)
    dh_256 = resample_257_to_256_align_corners(dh) if dh.shape == (257, 257) else dh[:TILE_SIZE, :TILE_SIZE]
    return dh_256, dm[:TILE_SIZE, :TILE_SIZE]


def assemble_halo_13ch(
    tile: GuidePackTile,
    neighbor_lookup: dict[tuple[str, int, int], GuidePackTile],
    halo: int,
    height_norm_yards: float,
    stage1_dir: Path | None = None,
    stage1_mode: str = "masked-inpaint",
) -> tuple[np.ndarray, float, bool]:
    """Assemble seamless `(13, 256 + 2*halo, 256 + 2*halo)` multi-signal tensor with real 8-neighbor context."""
    h_sz = TILE_SIZE
    w_sz = TILE_SIZE
    out_h = h_sz + 2 * halo
    out_w = w_sz + 2 * halo

    center_rgb = _load_rgb_cached(str(tile.input_path))
    center_s1_clean_path, center_s1_obj_path = _find_stage1_tile_files(stage1_dir, tile)
    center_s1_clean = (
        _load_rgb_cached(str(center_s1_clean_path)) if center_s1_clean_path is not None else None
    )
    center_s1_obj = (
        _load_mask_cached(str(center_s1_obj_path)) if center_s1_obj_path is not None else None
    )

    has_donor_files = tile.donor_height_path is not None and tile.donor_mask_path is not None
    if has_donor_files:
        assert tile.donor_height_path is not None and tile.donor_mask_path is not None
        center_dh, center_dm = _load_donor_cached(
            str(tile.donor_height_path), str(tile.donor_mask_path)
        )
    else:
        center_dh = np.zeros((h_sz, w_sz), dtype=np.float32)
        center_dm = np.zeros((h_sz, w_sz), dtype=np.float32)

    has_wdl = tile.wdl_path is not None
    if has_wdl:
        assert tile.wdl_path is not None
        center_wdl = _load_wdl_256_cached(str(tile.wdl_path))
        z_ref = float(np.mean(center_wdl))
        center_wdl_rel = center_wdl - z_ref
    else:
        covered_donor = center_dm > 1e-4
        z_ref = float(np.mean(center_dh[covered_donor])) if np.any(covered_donor) else 0.0
        center_wdl_rel = np.zeros((h_sz, w_sz), dtype=np.float32)

    center_mprr = _load_mprr_4ch_cached(
        str(tile.mprr_masks_path) if tile.mprr_masks_path is not None else None,
        str(tile.wl_height_path) if tile.wl_height_path is not None else None,
    )
    if center_s1_obj is not None:
        center_mprr = center_mprr.copy()
        center_mprr[3] = np.maximum(center_mprr[3], center_s1_obj)

    if has_donor_files:
        center_dh_rel = np.where(center_dm > 1e-4, center_dh - z_ref, 0.0).astype(np.float32)
    else:
        center_dh_rel = np.zeros((h_sz, w_sz), dtype=np.float32)

    if halo == 0:
        if center_s1_clean is not None:
            if stage1_mode == "full-clean":
                rgb_blended = center_s1_clean
            else:
                m_obj_dil = (
                    _dilate_mask_2d(center_s1_obj, radius=2)
                    if center_s1_obj is not None
                    else np.zeros((h_sz, w_sz), dtype=np.float32)
                )
                blend = m_obj_dil[..., None]
                rgb_blended = center_rgb * (1.0 - blend) + center_s1_clean * blend
            rgb_canvas = rgb_blended.transpose(2, 0, 1)
        else:
            rgb_canvas = center_rgb.transpose(2, 0, 1)
        wdl_canvas = center_wdl_rel
        wdl_mask_canvas = np.full((h_sz, w_sz), 1.0 if has_wdl else 0.0, dtype=np.float32)
        mprr_canvas = center_mprr
        dh_canvas = center_dh_rel
        dm_canvas = center_dm
    else:
        rgb_pad = np.pad(center_rgb, ((halo, halo), (halo, halo), (0, 0)), mode="reflect")
        wdl_canvas = np.pad(center_wdl_rel, ((halo, halo), (halo, halo)), mode="edge")
        wdl_mask_canvas = np.full((out_h, out_w), 1.0 if has_wdl else 0.0, dtype=np.float32)
        mprr_canvas = np.pad(center_mprr, ((0, 0), (halo, halo), (halo, halo)), mode="reflect")
        dh_canvas = np.pad(center_dh_rel, ((halo, halo), (halo, halo)), mode="constant", constant_values=0.0)
        dm_canvas = np.pad(center_dm, ((halo, halo), (halo, halo)), mode="constant", constant_values=0.0)

        s1_clean_pad: np.ndarray | None = None
        s1_obj_pad: np.ndarray | None = None
        s1_has_clean_pad: np.ndarray | None = None
        if stage1_dir is not None:
            if center_s1_clean is not None:
                s1_clean_pad = np.pad(
                    center_s1_clean, ((halo, halo), (halo, halo), (0, 0)), mode="reflect"
                )
                s1_has_clean_pad = np.ones((out_h, out_w), dtype=bool)
            else:
                s1_clean_pad = rgb_pad.copy()
                s1_has_clean_pad = np.zeros((out_h, out_w), dtype=bool)
            if center_s1_obj is not None:
                s1_obj_pad = np.pad(center_s1_obj, ((halo, halo), (halo, halo)), mode="reflect")
            else:
                s1_obj_pad = np.zeros((out_h, out_w), dtype=np.float32)

        row_slices = {
            -1: (slice(h_sz - halo, h_sz), slice(0, halo)),
            0: (slice(0, h_sz), slice(halo, halo + h_sz)),
            1: (slice(0, halo), slice(halo + h_sz, out_h)),
        }
        col_slices = {
            -1: (slice(w_sz - halo, w_sz), slice(0, halo)),
            0: (slice(0, w_sz), slice(halo, halo + w_sz)),
            1: (slice(0, halo), slice(halo + w_sz, out_w)),
        }
        map_key = tile.map_name.lower()

        for dy in (-1, 0, 1):
            src_r, dst_r = row_slices[dy]
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nbr = neighbor_lookup.get((map_key, tile.tile_x + dx, tile.tile_y + dy))
                if nbr is None:
                    continue
                src_c, dst_c = col_slices[dx]
                nbr_rgb = _load_rgb_cached(str(nbr.input_path))
                rgb_pad[dst_r, dst_c, :] = nbr_rgb[src_r, src_c, :]

                if has_wdl and nbr.wdl_path is not None:
                    nbr_wdl = _load_wdl_256_cached(str(nbr.wdl_path)) - z_ref
                    wdl_canvas[dst_r, dst_c] = nbr_wdl[src_r, src_c]
                    wdl_mask_canvas[dst_r, dst_c] = 1.0

                nbr_mprr = _load_mprr_4ch_cached(
                    str(nbr.mprr_masks_path) if nbr.mprr_masks_path is not None else None,
                    str(nbr.wl_height_path) if nbr.wl_height_path is not None else None,
                )
                mprr_canvas[:, dst_r, dst_c] = nbr_mprr[:, src_r, src_c]

                if stage1_dir is not None:
                    assert s1_clean_pad is not None
                    assert s1_obj_pad is not None
                    assert s1_has_clean_pad is not None
                    nbr_s1_clean_path, nbr_s1_obj_path = _find_stage1_tile_files(stage1_dir, nbr)
                    if nbr_s1_obj_path is not None:
                        nbr_s1_obj = _load_mask_cached(str(nbr_s1_obj_path))
                        nbr_obj_slice = nbr_s1_obj[src_r, src_c]
                        mprr_canvas[3, dst_r, dst_c] = np.maximum(
                            mprr_canvas[3, dst_r, dst_c], nbr_obj_slice
                        )
                        s1_obj_pad[dst_r, dst_c] = nbr_obj_slice
                    else:
                        s1_obj_pad[dst_r, dst_c] = 0.0

                    if nbr_s1_clean_path is not None:
                        nbr_s1_clean = _load_rgb_cached(str(nbr_s1_clean_path))
                        s1_clean_pad[dst_r, dst_c, :] = nbr_s1_clean[src_r, src_c, :]
                        s1_has_clean_pad[dst_r, dst_c] = True
                    else:
                        s1_clean_pad[dst_r, dst_c, :] = nbr_rgb[src_r, src_c, :]
                        s1_has_clean_pad[dst_r, dst_c] = False

                if nbr.donor_height_path is not None and nbr.donor_mask_path is not None:
                    nbr_dh, nbr_dm = _load_donor_cached(
                        str(nbr.donor_height_path), str(nbr.donor_mask_path)
                    )
                    nbr_dm_slice = nbr_dm[src_r, src_c]
                    dh_canvas[dst_r, dst_c] = np.where(
                        nbr_dm_slice > 1e-4, nbr_dh[src_r, src_c] - z_ref, 0.0
                    )
                    dm_canvas[dst_r, dst_c] = nbr_dm_slice

        if stage1_dir is not None and s1_clean_pad is not None and s1_obj_pad is not None and s1_has_clean_pad is not None:
            if stage1_mode == "full-clean":
                rgb_pad = np.where(s1_has_clean_pad[..., None], s1_clean_pad, rgb_pad)
            else:
                m_obj_dilated = _dilate_mask_2d(s1_obj_pad, radius=2)
                blend = np.where(s1_has_clean_pad, m_obj_dilated, 0.0)[..., None]
                rgb_pad = rgb_pad * (1.0 - blend) + s1_clean_pad * blend

        rgb_canvas = rgb_pad.transpose(2, 0, 1)

    if has_wdl:
        pixel_ds = WOW_TILE_SIZE_YARDS / float(TILE_SIZE - 1)
        wdl_smooth = smooth_wdl_grid(wdl_canvas, passes=2)
        wdl_grad_r, wdl_grad_c = compute_height_gradients_2d(
            wdl_smooth, pixel_spacing_yards=pixel_ds
        )
        wdl_grad_r = np.clip(wdl_grad_r, -_WDL_GRAD_CLAMP, _WDL_GRAD_CLAMP) * wdl_mask_canvas
        wdl_grad_c = np.clip(wdl_grad_c, -_WDL_GRAD_CLAMP, _WDL_GRAD_CLAMP) * wdl_mask_canvas
        wdl_norm = (
            np.clip(wdl_smooth / float(height_norm_yards), -_HEIGHT_NORM_CLAMP, _HEIGHT_NORM_CLAMP)
            * wdl_mask_canvas
        )
    else:
        wdl_norm = np.zeros((out_h, out_w), dtype=np.float32)
        wdl_grad_r = np.zeros((out_h, out_w), dtype=np.float32)
        wdl_grad_c = np.zeros((out_h, out_w), dtype=np.float32)

    donor_norm = np.where(
        dm_canvas > 1e-4,
        np.clip(dh_canvas / float(height_norm_yards), -_HEIGHT_NORM_CLAMP, _HEIGHT_NORM_CLAMP),
        0.0,
    ).astype(np.float32)

    tensor_13 = np.concatenate(
        [
            rgb_canvas,
            wdl_norm[None, :, :],
            wdl_grad_r[None, :, :],
            wdl_grad_c[None, :, :],
            wdl_mask_canvas[None, :, :],
            mprr_canvas,
            donor_norm[None, :, :],
            dm_canvas[None, :, :],
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    return tensor_13, z_ref, has_wdl


def _atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_png_save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _rgb_float_to_pil(rgb_hw3: np.ndarray) -> Image.Image:
    clean = np.nan_to_num(rgb_hw3.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.clip(clean * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _load_stage3c_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[TerrainRefinerUNet, TerrainRefinerConfig, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage 3C checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    model_cfg = TerrainRefinerConfig(
        in_channels=int(cfg_dict.get("in_channels", 13)),
        base_channels=int(cfg_dict.get("base_channels", 48)),
        levels=int(cfg_dict.get("levels", 4)),
        height_norm_yards=float(cfg_dict.get("height_norm_yards", 100.0)),
        max_inner_dev_yards=float(cfg_dict.get("max_inner_dev_yards", 6.0)),
    )
    model = TerrainRefinerUNet(model_cfg).to(device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model, model_cfg, ckpt


def _load_optional_stage2(
    stage2_ckpt: str | Path | None,
    device: torch.device,
) -> IntrinsicDecompUNet | None:
    if stage2_ckpt is None:
        return None
    path = Path(stage2_ckpt)
    if not path.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    s2_cfg = IntrinsicDecompConfig(
        in_channels=int(cfg_dict.get("in_channels", 3)),
        base_channels=int(cfg_dict.get("base_channels", 48)),
        levels=int(cfg_dict.get("levels", 4)),
    )
    model = IntrinsicDecompUNet(s2_cfg).to(device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model


def _find_reusable_albedo(albedo_dir: Path | None, tile: GuidePackTile) -> Path | None:
    if albedo_dir is None:
        return None
    candidates = (
        albedo_dir / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}" / "a_albedo_pred.png",
        albedo_dir / tile.map_name / f"{tile.tile_x}_{tile.tile_y}" / "a_albedo_pred.png",
        albedo_dir / f"{tile.tile_x:02d}_{tile.tile_y:02d}" / "a_albedo_pred.png",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_pil_rgb_256(path: Path) -> Image.Image:
    with Image.open(path) as img:
        alb_img = img.convert("RGB")
        if alb_img.size != (TILE_SIZE, TILE_SIZE):
            alb_img = alb_img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return alb_img


def _mask_float_to_pil(mask_hw: np.ndarray) -> Image.Image:
    clean = np.nan_to_num(mask_hw.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.clip(clean * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _prepare_tile_input(
    tile: GuidePackTile,
    neighbor_lookup: dict[tuple[str, int, int], GuidePackTile],
    halo: int,
    height_norm_yards: float,
    albedo_root: Path | None,
    has_stage2: bool,
    stage1_root: Path | None,
    stage1_mode: str,
) -> tuple[np.ndarray, float, bool, float, np.ndarray, Image.Image | None, bool, np.ndarray | None]:
    inp_13, z_ref, has_wdl = assemble_halo_13ch(
        tile,
        neighbor_lookup,
        halo=halo,
        height_norm_yards=height_norm_yards,
        stage1_dir=stage1_root,
        stage1_mode=stage1_mode,
    )
    center_dm = inp_13[12, halo : halo + TILE_SIZE, halo : halo + TILE_SIZE]
    donor_cov = float(np.mean(center_dm > 1e-4))
    center_rgb = _load_rgb_cached(str(tile.input_path))

    s1_clean_path, s1_obj_path = _find_stage1_tile_files(stage1_root, tile)
    used_stage1 = (s1_clean_path is not None) or (s1_obj_path is not None)
    stage1_obj_mask = _load_mask_cached(str(s1_obj_path)) if s1_obj_path is not None else None

    preloaded_albedo: Image.Image | None = None
    reuse_path = _find_reusable_albedo(albedo_root, tile)
    if reuse_path is not None:
        preloaded_albedo = _load_pil_rgb_256(reuse_path)
    elif not has_stage2:
        if tile.albedo_path is not None:
            preloaded_albedo = _load_pil_rgb_256(tile.albedo_path)
        else:
            preloaded_albedo = _rgb_float_to_pil(center_rgb)

    return (
        inp_13,
        z_ref,
        has_wdl,
        donor_cov,
        center_rgb,
        preloaded_albedo,
        used_stage1,
        stage1_obj_mask,
    )


def _write_tile_outputs(
    idx: int,
    tile: GuidePackTile,
    dest_root: Path,
    h_257: np.ndarray,
    albedo_img: Image.Image,
    center_rgb: np.ndarray,
    has_wdl: bool,
    donor_cov: float,
    halo: int,
    preview_limit: int,
    used_stage1: bool = False,
    stage1_obj_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    tile_out = dest_root / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}"
    tile_out.mkdir(parents=True, exist_ok=True)

    n_257 = compute_central_diff_normals_257(h_257)
    outer_17, inner_16 = extract_wdl_grids(h_257)

    _atomic_npy_save(h_257.astype("<f4", copy=False), tile_out / "h_mcvt_pred.npy")
    _atomic_npy_save(n_257.astype("<f4", copy=False), tile_out / "n_mcnr_pred.npy")
    _atomic_npy_save(outer_17.astype("<i2", copy=False), tile_out / "wdl_outer_17.npy")
    _atomic_npy_save(inner_16.astype("<i2", copy=False), tile_out / "wdl_inner_16.npy")
    _atomic_png_save(albedo_img, tile_out / "a_albedo_pred.png")
    _atomic_png_save(_rgb_float_to_pil(center_rgb), tile_out / "i_input.png")
    if stage1_obj_mask is not None:
        _atomic_png_save(_mask_float_to_pil(stage1_obj_mask), tile_out / "m_obj_pred.png")

    atomic_json_save(
        {
            "map": tile.map_name,
            "tile_x": tile.tile_x,
            "tile_y": tile.tile_y,
            "stage": "stage3c",
            "halo_px": halo,
            "has_wdl": has_wdl,
            "has_donor": donor_cov > 0.0,
            "donor_coverage": donor_cov,
            "used_stage1": used_stage1,
            "source_input": str(tile.input_path),
        },
        tile_out / "meta.json",
    )

    tile_metrics: dict[str, float] | None = None
    gt_height: np.ndarray | None = None
    if tile.gt_height_path is not None and tile.gt_height_path.is_file():
        loaded_gt = np.load(tile.gt_height_path).astype(np.float32, copy=False)
        if loaded_gt.shape == (257, 257):
            gt_height = loaded_gt
            tile_metrics = evaluate_height_recovery(h_257, gt_height)

    if preview_limit > 0 and idx < preview_limit:
        save_height_preview(
            input_rgb_hw3=center_rgb,
            gt_height_257=gt_height,
            pred_height_257=h_257,
            out_path=tile_out / "height_preview.png",
        )

    record = {
        "tile_id": tile.tile_id,
        "map": tile.map_name,
        "tile_x": tile.tile_x,
        "tile_y": tile.tile_y,
        "output_dir": str(tile_out),
        "has_wdl": has_wdl,
        "has_donor": donor_cov > 0.0,
        "donor_coverage": donor_cov,
        "used_stage1": used_stage1,
        "metrics": tile_metrics,
    }
    return record, tile_metrics


def run_stage3c_inference(
    ckpt_path: str | Path,
    out_dir: str | Path,
    guide_pack_dir: str | Path | None = None,
    minimap_dir: str | Path | None = None,
    map_name: str | None = None,
    halo: int = 64,
    batch_size: int = 16,
    io_workers: int = 8,
    device: str = "auto",
    amp_mode: str = "auto",
    no_amp: bool = False,
    stage1_dir: str | Path | None = None,
    stage1_mode: str = "masked-inpaint",
    stage2_ckpt: str | Path | None = None,
    albedo_dir: str | Path | None = None,
    stitch: bool = False,
    seam_feather: bool = True,
    seam_blend_width: int = 8,
    limit: int | None = None,
    preview_limit: int = 0,
) -> dict[str, Any]:
    """Run Stage 3C seamless halo inference and write drop-in prediction packs for C# build-map."""
    if (guide_pack_dir is None) == (minimap_dir is None):
        raise ValueError("Specify exactly one of --guide-pack-dir or --minimap-dir.")
    if halo < 0 or halo > 128 or (halo % 16) != 0:
        raise ValueError(f"halo must be a multiple of 16 in [0, 128], got {halo}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if stage1_mode not in ("masked-inpaint", "full-clean"):
        raise ValueError(
            f"stage1_mode must be 'masked-inpaint' or 'full-clean', got {stage1_mode!r}."
        )
    io_workers = max(1, int(io_workers))

    t_total_start = time.perf_counter()
    exec_device = resolve_device(device)
    use_cuda = exec_device.type == "cuda"
    amp_dtype, _ = resolve_amp(exec_device, no_amp=no_amp, amp_mode=amp_mode)
    model, model_cfg, _ = _load_stage3c_model(Path(ckpt_path), exec_device)
    stage2_model = _load_optional_stage2(stage2_ckpt, exec_device)
    albedo_root = Path(albedo_dir) if albedo_dir is not None else None
    stage1_root = Path(stage1_dir) if stage1_dir is not None else None

    if guide_pack_dir is not None:
        all_tiles = discover_guide_pack_tiles(guide_pack_dir, map_name_override=map_name)
    else:
        assert minimap_dir is not None
        all_tiles = discover_loose_minimap_tiles(minimap_dir, map_name=map_name)

    if not all_tiles:
        raise RuntimeError("No input tiles discovered for Stage 3C inference.")

    selected = all_tiles[:limit] if (limit is not None and limit > 0) else list(all_tiles)
    total_tiles = len(selected)
    neighbor_lookup: dict[tuple[str, int, int], GuidePackTile] = {
        (t.map_name.lower(), t.tile_x, t.tile_y): t for t in all_tiles
    }

    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[stage3c-infer] Tiles={total_tiles} | halo={halo}px | batch={batch_size} | "
        f"io_workers={io_workers} | stitch={stitch} | "
        f"stage1={stage1_mode if stage1_root is not None else 'off'} | "
        f"device={exec_device} | amp={amp_dtype}",
        flush=True,
    )

    heights_257_list: list[np.ndarray] = []
    has_wdl_flags: list[bool] = []
    donor_coverages: list[float] = []
    albedo_images: list[Image.Image] = []
    rgb_cache_for_preview: list[np.ndarray] = []
    used_stage1_flags: list[bool] = []
    stage1_obj_masks: list[np.ndarray | None] = []

    batches = [selected[i : i + batch_size] for i in range(0, total_tiles, batch_size)]
    has_stage2 = stage2_model is not None

    def _submit_batch(
        pool: ThreadPoolExecutor,
        chunk: list[GuidePackTile],
    ) -> list[
        Future[
            tuple[
                np.ndarray,
                float,
                bool,
                float,
                np.ndarray,
                Image.Image | None,
                bool,
                np.ndarray | None,
            ]
        ]
    ]:
        return [
            pool.submit(
                _prepare_tile_input,
                tile,
                neighbor_lookup,
                halo,
                model_cfg.height_norm_yards,
                albedo_root,
                has_stage2,
                stage1_root,
                stage1_mode,
            )
            for tile in chunk
        ]

    t_infer_start = time.perf_counter()
    processed_tiles = 0
    last_infer_log = 0

    with torch.no_grad(), ThreadPoolExecutor(max_workers=io_workers) as pool:
        pending_futs = _submit_batch(pool, batches[0])
        for batch_idx, chunk in enumerate(batches):
            prepared = [fut.result() for fut in pending_futs]
            if batch_idx + 1 < len(batches):
                pending_futs = _submit_batch(pool, batches[batch_idx + 1])

            batch_inputs = [item[0] for item in prepared]
            batch_cpu = torch.from_numpy(np.ascontiguousarray(np.stack(batch_inputs, axis=0)))
            if use_cuda:
                batch_cpu = batch_cpu.pin_memory()
            batch_t = batch_cpu.to(exec_device, non_blocking=use_cuda)

            ctx = (
                torch.amp.autocast(device_type=exec_device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                preds = model(batch_t)

            outer_t = preds["outer_129"].float()
            inner_t = preds["inner_dev_128"].float()
            if halo > 0:
                o0 = halo // 2
                outer_t = outer_t[:, :, o0 : o0 + 129, o0 : o0 + 129]
                inner_t = inner_t[:, :, o0 : o0 + 128, o0 : o0 + 128]

            dense_t = assemble_height_257(outer_t, inner_t).cpu().numpy()

            stage2_albedos: np.ndarray | None = None
            if stage2_model is not None:
                rgb_t = batch_t[:, :3, :, :]
                with ctx:
                    s2_out = stage2_model(rgb_t)
                alb_t = s2_out["albedo"].float()
                if halo > 0:
                    alb_t = alb_t[:, :, halo : halo + TILE_SIZE, halo : halo + TILE_SIZE]
                stage2_albedos = alb_t.cpu().numpy()

            for local_idx, (
                _inp,
                z_ref,
                has_wdl,
                donor_cov,
                center_rgb,
                preloaded_alb,
                used_s1,
                s1_obj_mask,
            ) in enumerate(prepared):
                h_257 = (dense_t[local_idx, 0] + z_ref).astype(np.float32)
                heights_257_list.append(h_257)
                has_wdl_flags.append(has_wdl)
                donor_coverages.append(donor_cov)
                rgb_cache_for_preview.append(center_rgb)
                used_stage1_flags.append(used_s1)
                stage1_obj_masks.append(s1_obj_mask)

                if preloaded_alb is not None:
                    albedo_images.append(preloaded_alb)
                elif stage2_albedos is not None:
                    albedo_images.append(
                        _rgb_float_to_pil(stage2_albedos[local_idx].transpose(1, 2, 0))
                    )
                else:
                    albedo_images.append(_rgb_float_to_pil(center_rgb))

            processed_tiles += len(chunk)
            if (
                total_tiles <= 64
                or processed_tiles == total_tiles
                or (processed_tiles - last_infer_log) >= 64
            ):
                infer_elapsed = max(time.perf_counter() - t_infer_start, 1e-6)
                rate = processed_tiles / infer_elapsed
                eta = max(total_tiles - processed_tiles, 0) / rate if rate > 0.0 else 0.0
                print(
                    f"[infer {processed_tiles}/{total_tiles} | {rate:.1f} tiles/s | "
                    f"elapsed {infer_elapsed:.1f}s | ETA {eta:.1f}s]",
                    flush=True,
                )
                last_infer_log = processed_tiles

    # Optional multi-tile stitching + seam feathering per map
    if stitch:
        by_map: dict[str, dict[tuple[int, int], int]] = {}
        for idx, tile in enumerate(selected):
            by_map.setdefault(tile.map_name, {})[(tile.tile_x, tile.tile_y)] = idx

        for coord_to_idx in by_map.values():
            map_heights = {c: heights_257_list[i] for c, i in coord_to_idx.items()}
            anchors = {
                c: 0.0
                for c, i in coord_to_idx.items()
                if has_wdl_flags[i] or donor_coverages[i] > 0.0
            }
            stitched = stitch_tile_heights(map_heights, anchor_offsets=anchors or None)
            if seam_feather:
                stitched = feather_tile_seams(stitched, blend_width=seam_blend_width)
            for coord, i in coord_to_idx.items():
                heights_257_list[i] = stitched[coord]

    records_by_idx: list[dict[str, Any] | None] = [None] * total_tiles
    metrics_by_idx: list[dict[str, float] | None] = [None] * total_tiles

    t_write_start = time.perf_counter()
    write_log_step = 250 if total_tiles > 250 else (64 if total_tiles > 64 else total_tiles)
    written_count = 0
    last_write_log = 0

    with ThreadPoolExecutor(max_workers=io_workers) as write_pool:
        future_to_idx: dict[Future[tuple[dict[str, Any], dict[str, float] | None]], int] = {
            write_pool.submit(
                _write_tile_outputs,
                idx,
                tile,
                dest_root,
                heights_257_list[idx],
                albedo_images[idx],
                rgb_cache_for_preview[idx],
                has_wdl_flags[idx],
                donor_coverages[idx],
                halo,
                preview_limit,
                used_stage1_flags[idx],
                stage1_obj_masks[idx],
            ): idx
            for idx, tile in enumerate(selected)
        }
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            record, tile_metrics = fut.result()
            records_by_idx[idx] = record
            metrics_by_idx[idx] = tile_metrics
            written_count += 1
            if written_count == total_tiles or (written_count - last_write_log) >= write_log_step:
                write_elapsed = max(time.perf_counter() - t_write_start, 1e-6)
                print(
                    f"[write {written_count}/{total_tiles} | elapsed {write_elapsed:.1f}s]",
                    flush=True,
                )
                last_write_log = written_count

    per_tile_records: list[dict[str, Any]] = [r for r in records_by_idx if r is not None]
    gt_metrics_list: list[dict[str, float]] = [m for m in metrics_by_idx if m is not None]

    donor_tile_count = sum(1 for cov in donor_coverages if cov > 0.0)
    mean_donor_coverage = float(np.mean(donor_coverages)) if donor_coverages else 0.0
    stage1_tiles_used = sum(1 for used in used_stage1_flags if used)

    agg: dict[str, float] = {}
    if gt_metrics_list:
        for key in ("height_corr", "height_mae_yd", "height_rmse_yd", "scale_ratio"):
            vals = [float(m[key]) for m in gt_metrics_list if key in m and np.isfinite(m[key])]
            if vals:
                agg[f"mean_{key}"] = float(np.mean(vals))
                agg[f"median_{key}"] = float(np.median(vals))

    summary: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "guide_pack_dir": str(guide_pack_dir) if guide_pack_dir is not None else None,
        "minimap_dir": str(minimap_dir) if minimap_dir is not None else None,
        "stage1_dir": str(stage1_dir) if stage1_dir is not None else None,
        "stage1_mode": stage1_mode if stage1_dir is not None else None,
        "stage1_tiles_used": stage1_tiles_used,
        "halo_px": halo,
        "stitched": bool(stitch),
        "seam_feathered": bool(stitch and seam_feather),
        "tile_count": total_tiles,
        "donor_tile_count": donor_tile_count,
        "mean_donor_coverage": mean_donor_coverage,
        "gt_tile_count": len(gt_metrics_list),
        "aggregate_metrics": agg,
        "tiles": per_tile_records,
    }
    summary_path = dest_root / "stage3c_infer_summary.json"
    atomic_json_save(summary, summary_path)
    total_elapsed = time.perf_counter() - t_total_start
    print(
        f"[stage3c-infer] Wrote {total_tiles} tile(s) "
        f"(donor_tiles={donor_tile_count}/{total_tiles}, "
        f"mean_donor_coverage={mean_donor_coverage:.1%}, "
        f"stage1_tiles_used={stage1_tiles_used}/{total_tiles}, "
        f"total={total_elapsed:.1f}s) -> {summary_path}",
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimap_lab_stage3c_infer",
        description=(
            "Run seamless halo inference with a trained Stage 3C TerrainRefinerUNet checkpoint "
            "over a C# export-loose-factors guide pack or minimap directory."
        ),
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Stage 3C checkpoint (.pt).")
    parser.add_argument("--out", type=str, required=True, help="Output prediction directory.")
    parser.add_argument(
        "--guide-pack-dir",
        type=str,
        default=None,
        help="Directory containing guide-pack tile folders (i_real.png, h_wdl_257.npy, mprr_masks_256.npy, meta.json).",
    )
    parser.add_argument(
        "--minimap-dir",
        type=str,
        default=None,
        help="Flat directory of loose minimap PNG tiles (<map>_<x>_<y>.png or <x>_<y>.png).",
    )
    parser.add_argument("--map-name", type=str, default=None, help="Optional map name filter/override.")
    parser.add_argument(
        "--halo",
        type=int,
        default=64,
        help="8-neighbor overlap halo in pixels (multiple of 16 in [0, 128], default: 64).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16).")
    parser.add_argument(
        "--io-workers",
        type=int,
        default=8,
        help="Worker threads for parallel halo assembly prefetch and disk writes (default: 8, clamped >= 1).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "fp16", "bf16", "none"),
        default="auto",
        help="Mixed precision mode on CUDA.",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP on CUDA.")
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default=None,
        help="Optional directory produced by minimap_lab_stage1_infer.py (i_clean_pred.png + m_obj_pred.png).",
    )
    parser.add_argument(
        "--stage1-mode",
        choices=("masked-inpaint", "full-clean"),
        default="masked-inpaint",
        help=(
            "How to apply Stage 1 clean minimap RGB when --stage1-dir is set: "
            "'masked-inpaint' (default, replaces only dilated object pixels) or 'full-clean'."
        ),
    )
    parser.add_argument(
        "--stage2-ckpt",
        type=str,
        default=None,
        help="Optional Stage 2 IntrinsicDecompUNet checkpoint to emit crisp a_albedo_pred.png.",
    )
    parser.add_argument(
        "--albedo-dir",
        type=str,
        default=None,
        help="Optional directory of existing Stage 2 predictions (e.g. dev-pred-v1) to reuse a_albedo_pred.png.",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="Apply multi-tile height stitching and smooth seam feathering across adjacent tiles.",
    )
    parser.add_argument(
        "--no-seam-feather",
        action="store_true",
        help="Disable smooth cosine seam feathering when --stitch is enabled.",
    )
    parser.add_argument(
        "--seam-blend-width",
        type=int,
        default=8,
        help="Seam feather blend width in vertices when --stitch is active (default: 8).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max tile count.")
    parser.add_argument("--preview-limit", type=int, default=0, help="Write height_preview.png for first N tiles.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_stage3c_inference(
        ckpt_path=args.ckpt,
        out_dir=args.out,
        guide_pack_dir=args.guide_pack_dir,
        minimap_dir=args.minimap_dir,
        map_name=args.map_name,
        halo=args.halo,
        batch_size=args.batch_size,
        io_workers=max(1, args.io_workers),
        device=args.device,
        amp_mode=args.amp,
        no_amp=args.no_amp,
        stage1_dir=args.stage1_dir,
        stage1_mode=args.stage1_mode,
        stage2_ckpt=args.stage2_ckpt,
        albedo_dir=args.albedo_dir,
        stitch=args.stitch,
        seam_feather=not args.no_seam_feather,
        seam_blend_width=args.seam_blend_width,
        limit=args.limit,
        preview_limit=args.preview_limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
