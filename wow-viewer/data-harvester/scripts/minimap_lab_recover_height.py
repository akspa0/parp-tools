"""CLI for Stage 3B normal-to-height Poisson recovery, optional tile stitching, and WDL array export."""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from minimap_lab.checkpoint import atomic_json_save, resolve_device  # noqa: E402
from minimap_lab.dataset import TILE_SIZE  # noqa: E402
from minimap_lab.height_recovery import (  # noqa: E402
    WOW_TILE_SIZE_YARDS,
    evaluate_height_recovery,
    extract_wdl_grids,
    feather_tile_seams,
    integrate_normals_poisson,
    resample_normals_256_to_257,
    save_height_preview,
    stitch_tile_heights,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet  # noqa: E402
from minimap_lab.visuals import SHADE_DISPLAY_MAX  # noqa: E402

_COORD_RE = re.compile(r"(\d+)_(\d+)$")
_MINIMAP_NAMED_RE = re.compile(r"^(?P<map>.+)_(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)
_MINIMAP_BARE_RE = re.compile(r"^(?P<x>\d{1,2})_(?P<y>\d{1,2})\.png$", re.IGNORECASE)
_FLAT_STD_THRESHOLD = 0.005


@dataclass(frozen=True)
class InferenceTile:
    """Minimal tile descriptor for Stage 3B inference (works with or without GT arrays)."""

    tile_id: str
    map_name: str
    tile_x: int
    tile_y: int
    tile_dir: Path
    input_path: Path
    gt_height_path: Path | None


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
        parsed_x = int(match.group(1))
        parsed_y = int(match.group(2))
        fallback_map = (
            map_name.strip()
            if isinstance(map_name, str) and map_name.strip()
            else tile_dir.parent.name
        )
        return fallback_map, parsed_x, parsed_y

    return tile_dir.parent.name or "unknown", 0, 0


def _hash_unit_interval(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def discover_inference_tiles(
    data_roots: Sequence[str | Path],
    input_mode: str,
) -> list[InferenceTile]:
    """Discover tile folders containing `meta.json` and the requested input PNG."""
    if input_mode not in ("clean", "real"):
        raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'clean' or 'real'.")

    input_filename = "i_clean.png" if input_mode == "clean" else "i_real.png"
    tiles: list[InferenceTile] = []
    seen_dirs: set[Path] = set()

    for root_raw in data_roots:
        root = Path(root_raw)
        if not root.exists():
            raise FileNotFoundError(f"Data root does not exist: {root}")

        for meta_path in sorted(root.rglob("meta.json")):
            tile_dir = meta_path.parent
            resolved = tile_dir.resolve()
            if resolved in seen_dirs:
                continue

            input_path = tile_dir / input_filename
            if not input_path.is_file():
                continue

            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict):
                continue

            seen_dirs.add(resolved)
            map_name, tile_x, tile_y = _parse_map_and_coords(meta, tile_dir)
            tile_id = f"{map_name}/{tile_x}_{tile_y}"
            gt_height_candidate = tile_dir / "h_mcvt.npy"
            tiles.append(
                InferenceTile(
                    tile_id=tile_id,
                    map_name=map_name,
                    tile_x=tile_x,
                    tile_y=tile_y,
                    tile_dir=tile_dir,
                    input_path=input_path,
                    gt_height_path=gt_height_candidate if gt_height_candidate.is_file() else None,
                )
            )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y, t.tile_dir.as_posix()))
    return tiles


def discover_minimap_dir_tiles(
    minimap_dir: str | Path,
    map_name: str | None = None,
) -> list[InferenceTile]:
    """Discover loose minimap PNG tiles (`<map>_<x>_<y>.png` or `<x>_<y>.png`) in a flat directory."""
    root = Path(minimap_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Minimap directory does not exist: {root}")

    filter_map = map_name.strip() if isinstance(map_name, str) and map_name.strip() else None
    filter_map_lower = filter_map.lower() if filter_map is not None else None

    tiles: list[InferenceTile] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue

        bare_match = _MINIMAP_BARE_RE.match(path.name)
        named_match = None if bare_match is not None else _MINIMAP_NAMED_RE.match(path.name)
        if bare_match is not None:
            parsed_map = filter_map if filter_map is not None else (root.name or "unknown")
            tile_x = int(bare_match.group("x"))
            tile_y = int(bare_match.group("y"))
        elif named_match is not None:
            parsed_map = named_match.group("map").strip()
            if not parsed_map:
                continue
            if filter_map_lower is not None:
                if parsed_map.lower() != filter_map_lower:
                    continue
                assert filter_map is not None
                parsed_map = filter_map
            tile_x = int(named_match.group("x"))
            tile_y = int(named_match.group("y"))
        else:
            continue

        if not (0 <= tile_x <= 63 and 0 <= tile_y <= 63):
            continue

        dedup_key = (parsed_map.lower(), tile_x, tile_y)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        tiles.append(
            InferenceTile(
                tile_id=f"{parsed_map}/{tile_x}_{tile_y}",
                map_name=parsed_map,
                tile_x=tile_x,
                tile_y=tile_y,
                tile_dir=root,
                input_path=path,
                gt_height_path=None,
            )
        )

    tiles.sort(key=lambda t: (t.map_name, t.tile_x, t.tile_y))
    return tiles


def select_split_tiles(
    tiles: Sequence[InferenceTile],
    split: str,
    ckpt_val_tile_ids: set[str],
    val_fraction: float,
) -> list[InferenceTile]:
    """Select either all tiles or the checkpoint/deterministic validation subset."""
    ordered = list(tiles)
    if split == "all" or not ordered:
        return ordered
    if split != "val":
        raise ValueError(f"Unsupported split={split!r}; expected 'val' or 'all'.")

    if ckpt_val_tile_ids:
        matched = [t for t in ordered if t.tile_id in ckpt_val_tile_ids]
        if matched:
            return matched

    if len(ordered) == 1:
        return ordered

    frac = float(np.clip(val_fraction, 0.0, 1.0))
    scored = [(_hash_unit_interval(t.tile_id), idx, t) for idx, t in enumerate(ordered)]
    val_items = [item for item in scored if item[0] < frac]
    if not val_items and frac > 0.0:
        val_items = [min(scored, key=lambda x: (x[0], x[1]))]
    val_items.sort(key=lambda x: x[1])
    return [item[2] for item in val_items]


def _load_rgb_hw3_float(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (TILE_SIZE, TILE_SIZE):
            rgb = rgb.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


@functools.lru_cache(maxsize=256)
def _load_rgb_hw3_float_cached(path_str: str) -> np.ndarray:
    return _load_rgb_hw3_float(Path(path_str))


def assemble_halo_input(
    center_rgb: np.ndarray,
    tile: InferenceTile,
    neighbor_lookup: dict[tuple[str, int, int], Path],
    halo: int,
) -> np.ndarray:
    """Assemble a `(256 + 2*halo, 256 + 2*halo, 3)` float32 canvas with real 8-neighbor context."""
    if halo == 0:
        return center_rgb
    h, w = center_rgb.shape[:2]
    if halo < 0 or halo > min(h, w):
        raise ValueError(f"halo must be in [0, {min(h, w)}], got {halo}.")

    canvas = np.pad(center_rgb, ((halo, halo), (halo, halo), (0, 0)), mode="reflect")
    map_key = tile.map_name.lower()

    row_slices = {
        -1: (slice(h - halo, h), slice(0, halo)),
        0: (slice(0, h), slice(halo, halo + h)),
        1: (slice(0, halo), slice(halo + h, h + 2 * halo)),
    }
    col_slices = {
        -1: (slice(w - halo, w), slice(0, halo)),
        0: (slice(0, w), slice(halo, halo + w)),
        1: (slice(0, halo), slice(halo + w, w + 2 * halo)),
    }

    for dy in (-1, 0, 1):
        src_r, dst_r = row_slices[dy]
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nbr_path = neighbor_lookup.get((map_key, tile.tile_x + dx, tile.tile_y + dy))
            if nbr_path is None:
                continue
            src_c, dst_c = col_slices[dx]
            nbr_rgb = _load_rgb_hw3_float_cached(str(nbr_path))
            canvas[dst_r, dst_c, :] = nbr_rgb[src_r, src_c, :]

    return canvas


def _atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, path)


def _atomic_png_save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    img.save(tmp_path, format="PNG")
    os.replace(tmp_path, path)


def _is_whiteplate(rgb_hw3: np.ndarray) -> bool:
    if float(np.std(rgb_hw3)) >= _FLAT_STD_THRESHOLD:
        return False
    mean_val = float(np.mean(rgb_hw3))
    return mean_val > 0.95 or mean_val < 0.05


def _select_preview_indices(total_tiles: int, preview_limit: int | None) -> set[int]:
    if total_tiles <= 0:
        return set()
    if preview_limit is None:
        return set(range(total_tiles))
    if preview_limit <= 0:
        return set()
    if preview_limit >= total_tiles:
        return set(range(total_tiles))
    if preview_limit == 1:
        return {0}
    return {int(round(v)) for v in np.linspace(0, total_tiles - 1, preview_limit)}


def _rgb_float_to_image(rgb_hw3: np.ndarray) -> Image.Image:
    clean = np.nan_to_num(rgb_hw3.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.clip(clean * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _shade_float_to_image(shade_chw_or_hw: np.ndarray) -> Image.Image:
    arr = np.nan_to_num(
        np.asarray(shade_chw_or_hw, dtype=np.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    if arr.ndim == 3:
        arr = arr[0]
    norm = np.clip(arr / float(SHADE_DISPLAY_MAX), 0.0, 1.0)
    u8 = np.clip(norm * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    if img.size != (TILE_SIZE, TILE_SIZE):
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
    return img


def _load_stage2_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[IntrinsicDecompUNet, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected Stage 2 checkpoint dict in {ckpt_path}, got {type(ckpt).__name__}")

    cfg_dict = ckpt.get("config") or {}
    model_cfg = IntrinsicDecompConfig(
        in_channels=int(cfg_dict.get("in_channels", 3)),
        base_channels=int(cfg_dict.get("base_channels", 48)),
        levels=int(cfg_dict.get("levels", 4)),
    )
    model = IntrinsicDecompUNet(model_cfg).to(device)
    state = ckpt.get("ema_state") or ckpt.get("model_state")
    if state is None:
        raise KeyError(f"Stage 2 checkpoint {ckpt_path} missing both 'ema_state' and 'model_state'.")
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def _load_stage1_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    """Gracefully load an optional Stage 1 real-to-clean CanonicalizerUNet checkpoint."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {ckpt_path}")

    # First try graceful import of minimap_lab.stage1.model (CanonicalizerUNet).
    try:
        stage1_model_mod = importlib.import_module("minimap_lab.stage1.model")
        cfg_cls = getattr(stage1_model_mod, "CanonicalizerConfig", None)
        unet_cls = getattr(stage1_model_mod, "CanonicalizerUNet", None)
    except ModuleNotFoundError:
        cfg_cls = None
        unet_cls = None

    if cfg_cls is not None and unet_cls is not None:
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(raw, dict) and ("ema_state" in raw or "model_state" in raw):
            cfg_dict = raw.get("config") or {}
            s1_cfg = cfg_cls(
                in_channels=int(cfg_dict.get("in_channels", 3)),
                base_channels=int(cfg_dict.get("base_channels", 48)),
                levels=int(cfg_dict.get("levels", 4)),
            )
            model = unet_cls(s1_cfg).to(device)
            state = raw.get("ema_state") or raw["model_state"]
            model.load_state_dict(state)
            model.eval()
            return model

    # Next check for any custom loader function inside Stage 1 modules.
    for mod_name in (
        "minimap_lab.stage1",
        "minimap_lab.stage1_model",
        "minimap_lab.translator",
        "minimap_lab.cleaner",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        loader = getattr(mod, "load_stage1_checkpoint", None) or getattr(mod, "load_checkpoint", None)
        if callable(loader):
            loaded = loader(ckpt_path, device=device)
            if isinstance(loaded, tuple):
                loaded = loaded[0]
            if isinstance(loaded, nn.Module):
                loaded.to(device).eval()
                return loaded

    # Fallback: support TorchScript archives or directly saved nn.Module objects.
    try:
        scripted = torch.jit.load(str(ckpt_path), map_location=device)
        scripted.eval()
        return scripted
    except Exception:
        pass

    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(raw, nn.Module):
        raw.to(device).eval()
        return raw

    raise RuntimeError(
        f"Unable to instantiate Stage 1 model from {ckpt_path}: no compatible Stage 1 module "
        "(minimap_lab.stage1.model.CanonicalizerUNet) is installed and checkpoint "
        "is not a TorchScript/nn.Module archive."
    )


def _apply_stage1(stage1_model: nn.Module, batch_x: torch.Tensor) -> torch.Tensor:
    out = stage1_model(batch_x)
    if isinstance(out, dict):
        for key in ("clean", "i_clean", "pred", "output", "rgb"):
            if key in out and isinstance(out[key], torch.Tensor):
                return out[key].float().clamp(0.0, 1.0)
        raise KeyError(f"Stage 1 model returned dict with unrecognized keys: {sorted(out.keys())}")
    if isinstance(out, torch.Tensor):
        return out.float().clamp(0.0, 1.0)
    raise TypeError(f"Stage 1 model returned unsupported output type: {type(out).__name__}")


def _aggregate_tile_metrics(per_tile_metrics: Sequence[dict[str, float]]) -> dict[str, Any]:
    if not per_tile_metrics:
        return {}
    keys = (
        "height_corr",
        "height_mae_yd",
        "height_rmse_yd",
        "gt_range_yd",
        "pred_range_yd",
        "scale_ratio",
    )
    summary: dict[str, Any] = {}
    for key in keys:
        vals = [float(m[key]) for m in per_tile_metrics if key in m and np.isfinite(m[key])]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"median_{key}"] = float(np.median(vals))
    return summary


def run_height_recovery(
    stage2_ckpt: str | Path,
    out_dir: str | Path,
    data_roots: Sequence[str | Path] | None = None,
    stage1_ckpt: str | Path | None = None,
    input_mode: str = "clean",
    split: str | None = None,
    limit: int | None = None,
    stitch: bool = False,
    device: str = "auto",
    batch_size: int = 8,
    min_nz: float = 0.15,
    tile_size_yards: float = WOW_TILE_SIZE_YARDS,
    minimap_dir: str | Path | None = None,
    map_name: str | None = None,
    skip_whiteplates: bool = False,
    preview_limit: int | None = None,
    seam_feather: bool = True,
    halo: int | None = None,
) -> dict[str, Any]:
    """Run Stage 3B normal-to-height recovery pipeline and write per-tile artifacts + summary JSON."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if minimap_dir is not None and data_roots:
        raise ValueError("Specify either --minimap-dir or --data-root, not both.")

    effective_halo = (64 if minimap_dir is not None else 0) if halo is None else int(halo)
    if effective_halo < 0 or effective_halo > 128 or (effective_halo % 16) != 0:
        raise ValueError(
            f"halo must be a multiple of 16 between 0 and 128 inclusive, got {effective_halo}."
        )

    effective_split = split if split is not None else ("all" if minimap_dir is not None else "val")

    exec_device = resolve_device(device)
    stage2_path = Path(stage2_ckpt)
    stage2_model, stage2_meta = _load_stage2_model(stage2_path, exec_device)

    stage1_model: nn.Module | None = None
    stage1_path: Path | None = None
    if stage1_ckpt is not None:
        stage1_path = Path(stage1_ckpt)
        stage1_model = _load_stage1_model(stage1_path, exec_device)

    ckpt_cfg = stage2_meta.get("config") or {}
    if minimap_dir is not None:
        all_tiles = discover_minimap_dir_tiles(minimap_dir, map_name=map_name)
        if not all_tiles:
            raise RuntimeError(
                f"No valid minimap PNG tiles found in {minimap_dir} (map_name={map_name!r})."
            )
    else:
        roots = [str(r) for r in data_roots] if data_roots else list(ckpt_cfg.get("data_roots") or [])
        if not roots:
            raise ValueError("No --data-root or --minimap-dir provided and checkpoint config has no data_roots.")

        all_tiles = discover_inference_tiles(roots, input_mode=input_mode)
        if not all_tiles:
            raise RuntimeError(f"No valid tiles found under {roots} for input_mode={input_mode!r}.")

    ckpt_val_ids = set(stage2_meta.get("val_tile_ids") or [])
    val_fraction = float(ckpt_cfg.get("val_fraction", 0.1))
    selected_tiles = select_split_tiles(
        all_tiles,
        split=effective_split,
        ckpt_val_tile_ids=ckpt_val_ids,
        val_fraction=val_fraction,
    )

    skipped_whiteplates = 0
    whiteplate_status: dict[tuple[str, int, int], bool] = {}
    if skip_whiteplates:
        kept_tiles: list[InferenceTile] = []
        for tile in selected_tiles:
            tile_key = (tile.map_name.lower(), tile.tile_x, tile.tile_y)
            rgb_check = _load_rgb_hw3_float_cached(str(tile.input_path))
            is_wp = _is_whiteplate(rgb_check)
            whiteplate_status[tile_key] = is_wp
            if is_wp:
                skipped_whiteplates += 1
            else:
                kept_tiles.append(tile)
        print(
            f"[minimap_lab] Whiteplate filter: kept {len(kept_tiles)} tile(s), "
            f"skipped {skipped_whiteplates} tile(s)."
        )
        selected_tiles = kept_tiles
        if not selected_tiles:
            raise RuntimeError("No tiles remained after --skip-whiteplates filtering.")

    if limit is not None and limit > 0:
        selected_tiles = selected_tiles[:limit]

    neighbor_lookup: dict[tuple[str, int, int], Path] = {}
    if effective_halo > 0:
        all_tile_lookup: dict[tuple[str, int, int], Path] = {
            (t.map_name.lower(), t.tile_x, t.tile_y): t.input_path for t in all_tiles
        }
        if skip_whiteplates:
            needed_keys: set[tuple[str, int, int]] = set()
            for tile in selected_tiles:
                map_key = tile.map_name.lower()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nbr_key = (map_key, tile.tile_x + dx, tile.tile_y + dy)
                        if nbr_key in all_tile_lookup:
                            needed_keys.add(nbr_key)
            for nbr_key in needed_keys:
                is_wp = whiteplate_status.get(nbr_key)
                if is_wp is None:
                    is_wp = _is_whiteplate(_load_rgb_hw3_float_cached(str(all_tile_lookup[nbr_key])))
                    whiteplate_status[nbr_key] = is_wp
                if not is_wp:
                    neighbor_lookup[nbr_key] = all_tile_lookup[nbr_key]
        else:
            neighbor_lookup = all_tile_lookup

    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    preview_indices = _select_preview_indices(len(selected_tiles), preview_limit)

    print(
        f"[minimap_lab] Starting height recovery: tiles={len(selected_tiles)}, "
        f"device={exec_device}, batch_size={batch_size}, halo={effective_halo}px, "
        f"stitch={stitch}",
        flush=True,
    )

    # Run batched Stage 1 (optional) -> Stage 2 inference -> Poisson normal integration.
    # Write stitch-independent per-tile outputs immediately to keep peak RAM bounded on large corpora.
    preview_rgb_by_idx: dict[int, np.ndarray] = {}
    heights_257_list: list[np.ndarray] = []
    total_selected = len(selected_tiles)
    processed_count = 0

    with torch.no_grad():
        for start in range(0, total_selected, batch_size):
            chunk = selected_tiles[start : start + batch_size]
            batch_rgbs = [_load_rgb_hw3_float_cached(str(tile.input_path)) for tile in chunk]
            if effective_halo > 0:
                batch_inputs = [
                    assemble_halo_input(rgb, tile, neighbor_lookup, effective_halo)
                    for rgb, tile in zip(batch_rgbs, chunk, strict=True)
                ]
            else:
                batch_inputs = batch_rgbs

            batch_np = np.stack([arr.transpose(2, 0, 1) for arr in batch_inputs], axis=0)
            batch_tensor = torch.from_numpy(np.ascontiguousarray(batch_np)).to(exec_device)
            if stage1_model is not None:
                batch_tensor = _apply_stage1(stage1_model, batch_tensor)

            preds = stage2_model(batch_tensor)
            pred_albedo_t = preds["albedo"]
            pred_shade_t = preds["shade"]
            pred_normal_t = preds["normal"]
            if effective_halo > 0:
                crop_end = effective_halo + TILE_SIZE
                pred_albedo_t = pred_albedo_t[:, :, effective_halo:crop_end, effective_halo:crop_end]
                pred_shade_t = pred_shade_t[:, :, effective_halo:crop_end, effective_halo:crop_end]
                pred_normal_t = pred_normal_t[:, :, effective_halo:crop_end, effective_halo:crop_end]

            pred_albedos = pred_albedo_t.detach().float().cpu().numpy()
            pred_shades = pred_shade_t.detach().float().cpu().numpy()
            pred_normals = pred_normal_t.detach().float().cpu().numpy()

            for local_idx, tile in enumerate(chunk):
                global_idx = start + local_idx
                rgb_hw3 = batch_rgbs[local_idx]
                if global_idx in preview_indices:
                    preview_rgb_by_idx[global_idx] = rgb_hw3

                if float(np.std(rgb_hw3)) < _FLAT_STD_THRESHOLD:
                    h_257 = np.zeros((257, 257), dtype=np.float32)
                    n_257 = np.zeros((257, 257, 3), dtype=np.float32)
                    n_257[..., 2] = 1.0
                else:
                    normal_chw = pred_normals[local_idx]
                    h_257 = integrate_normals_poisson(
                        normal_chw,
                        tile_size_yards=tile_size_yards,
                        min_nz=min_nz,
                    )
                    n_257 = resample_normals_256_to_257(normal_chw)

                heights_257_list.append(h_257)

                tile_out = dest_root / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}"
                tile_out.mkdir(parents=True, exist_ok=True)
                _atomic_npy_save(n_257.astype("<f4", copy=False), tile_out / "n_mcnr_pred.npy")

                albedo_hw3 = np.transpose(pred_albedos[local_idx], (1, 2, 0))
                _atomic_png_save(_rgb_float_to_image(albedo_hw3), tile_out / "a_albedo_pred.png")
                _atomic_png_save(_shade_float_to_image(pred_shades[local_idx]), tile_out / "s_shade_pred.png")
                _atomic_png_save(_rgb_float_to_image(rgb_hw3), tile_out / "i_input.png")
                atomic_json_save(
                    {
                        "map": tile.map_name,
                        "tile_x": tile.tile_x,
                        "tile_y": tile.tile_y,
                        "source_minimap": str(tile.input_path),
                    },
                    tile_out / "meta.json",
                )

            prev_processed = processed_count
            processed_count += len(chunk)
            if total_selected >= 100 and (
                (processed_count // 100) > (prev_processed // 100)
                or processed_count == total_selected
            ):
                print(
                    f"[minimap_lab] Inference progress: {processed_count}/{total_selected} tiles",
                    flush=True,
                )

    # Optional multi-tile seam stitching (and smooth seam feathering) per map
    if stitch:
        by_map: dict[str, dict[tuple[int, int], int]] = {}
        for idx, tile in enumerate(selected_tiles):
            by_map.setdefault(tile.map_name, {})[(tile.tile_x, tile.tile_y)] = idx

        for coord_to_list_idx in by_map.values():
            map_heights = {
                coord: heights_257_list[list_idx]
                for coord, list_idx in coord_to_list_idx.items()
            }
            stitched_map = stitch_tile_heights(map_heights)
            if seam_feather:
                stitched_map = feather_tile_seams(stitched_map)
            for coord, list_idx in coord_to_list_idx.items():
                heights_257_list[list_idx] = stitched_map[coord]

    per_tile_records: list[dict[str, Any]] = []
    gt_metrics_list: list[dict[str, float]] = []

    for idx, tile in enumerate(selected_tiles):
        tile_out = dest_root / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}"
        tile_out.mkdir(parents=True, exist_ok=True)

        h_257 = heights_257_list[idx]
        outer_17, inner_16 = extract_wdl_grids(h_257)

        _atomic_npy_save(h_257.astype("<f4", copy=False), tile_out / "h_mcvt_pred.npy")
        _atomic_npy_save(outer_17.astype("<i2", copy=False), tile_out / "wdl_outer_17.npy")
        _atomic_npy_save(inner_16.astype("<i2", copy=False), tile_out / "wdl_inner_16.npy")

        gt_height: np.ndarray | None = None
        tile_metrics: dict[str, float] | None = None
        if tile.gt_height_path is not None:
            loaded_gt = np.load(tile.gt_height_path).astype(np.float32, copy=False)
            if loaded_gt.shape == (257, 257):
                gt_height = loaded_gt
                tile_metrics = evaluate_height_recovery(h_257, gt_height)
                gt_metrics_list.append(tile_metrics)

        if idx in preview_indices:
            save_height_preview(
                input_rgb_hw3=preview_rgb_by_idx[idx],
                gt_height_257=gt_height,
                pred_height_257=h_257,
                out_path=tile_out / "height_preview.png",
            )

        per_tile_records.append(
            {
                "tile_id": tile.tile_id,
                "map": tile.map_name,
                "tile_x": tile.tile_x,
                "tile_y": tile.tile_y,
                "output_dir": str(tile_out),
                "has_gt": gt_height is not None,
                "metrics": tile_metrics,
            }
        )

    summary: dict[str, Any] = {
        "stage2_ckpt": str(stage2_path),
        "stage1_ckpt": str(stage1_path) if stage1_path is not None else None,
        "minimap_dir": str(minimap_dir) if minimap_dir is not None else None,
        "map_name": map_name,
        "input_mode": input_mode,
        "split": effective_split,
        "halo_px": effective_halo,
        "stitched": bool(stitch),
        "seam_feathered": bool(stitch and seam_feather),
        "skipped_whiteplates": skipped_whiteplates,
        "preview_count": len(preview_indices),
        "tile_count": len(selected_tiles),
        "gt_tile_count": len(gt_metrics_list),
        "aggregate_metrics": _aggregate_tile_metrics(gt_metrics_list),
        "tiles": per_tile_records,
    }
    summary_path = dest_root / "height_recovery_summary.json"
    atomic_json_save(summary, summary_path)
    print(
        f"[minimap_lab] Recovered height for {len(selected_tiles)} tile(s) "
        f"(gt={len(gt_metrics_list)}, halo={effective_halo}px, stitched={stitch}, "
        f"feathered={stitch and seam_feather}) -> {summary_path}"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimap_lab_recover_height",
        description=(
            "Run Stage 3B normal-to-height Poisson recovery, optional multi-tile stitching, "
            "and WDL 17x17/16x16 array extraction from a Stage 2 intrinsic decomposition checkpoint."
        ),
    )
    parser.add_argument(
        "--stage2-ckpt",
        type=str,
        required=True,
        help="Path to Stage 2 IntrinsicDecompUNet checkpoint (.pt).",
    )
    parser.add_argument(
        "--stage1-ckpt",
        type=str,
        default=None,
        help="Optional path to Stage 1 real-to-clean translator checkpoint (.pt) for i_real.png inputs.",
    )
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="Root directory containing FactorExportWriter tile folders (repeatable; defaults to checkpoint config).",
    )
    parser.add_argument(
        "--minimap-dir",
        type=str,
        default=None,
        help="Directory of loose minimap PNG tiles (<map>_<x>_<y>.png or <x>_<y>.png); requires no meta.json or GT.",
    )
    parser.add_argument(
        "--map-name",
        type=str,
        default=None,
        help="Optional map name filter (or assigned map name for bare <x>_<y>.png tiles) when using --minimap-dir.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for per-tile height/WDL arrays, previews, and summary JSON.",
    )
    parser.add_argument(
        "--input-mode",
        choices=("clean", "real"),
        default="clean",
        help="Select i_clean.png or i_real.png as input (default: clean).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "all"),
        default=None,
        help="Run on validation split or all discovered tiles (default: val for --data-root, all for --minimap-dir).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of tiles to process.",
    )
    parser.add_argument(
        "--skip-whiteplates",
        action="store_true",
        help="Skip uniform near-white or near-black tiles (std < 0.005 and mean > 0.95 or < 0.05).",
    )
    parser.add_argument(
        "--preview-limit",
        type=int,
        default=None,
        help="Save height_preview.png for up to N evenly-spaced tiles (0 disables previews; default: all).",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="Stitch adjacent tiles per map into a globally offset-aligned heightfield.",
    )
    parser.add_argument(
        "--no-seam-feather",
        action="store_true",
        help="Disable smooth seam edge feathering after --stitch.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device ('cuda' fails loudly if CUDA is unavailable).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Inference batch size (default: 8).",
    )
    parser.add_argument(
        "--halo",
        type=int,
        default=None,
        help=(
            "Overlap-tile halo padding in pixels for seamless Stage 2 inference "
            "(multiple of 16, 0..128; default: 64 for --minimap-dir, 0 for --data-root)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_height_recovery(
        stage2_ckpt=args.stage2_ckpt,
        out_dir=args.out,
        data_roots=args.data_root,
        stage1_ckpt=args.stage1_ckpt,
        input_mode=args.input_mode,
        split=args.split,
        limit=args.limit,
        stitch=args.stitch,
        device=args.device,
        batch_size=args.batch_size,
        minimap_dir=args.minimap_dir,
        map_name=args.map_name,
        skip_whiteplates=args.skip_whiteplates,
        preview_limit=args.preview_limit,
        seam_feather=not args.no_seam_feather,
        halo=args.halo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
