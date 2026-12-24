"""CLI for Stage 3B normal-to-height Poisson recovery, optional tile stitching, and WDL array export."""

from __future__ import annotations

import argparse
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
    integrate_normals_poisson,
    resample_normals_256_to_257,
    save_height_preview,
    stitch_tile_heights,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet  # noqa: E402

_COORD_RE = re.compile(r"(\d+)_(\d+)$")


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


def _atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, path)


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
    split: str = "val",
    limit: int | None = None,
    stitch: bool = False,
    device: str = "auto",
    batch_size: int = 8,
    min_nz: float = 0.15,
    tile_size_yards: float = WOW_TILE_SIZE_YARDS,
) -> dict[str, Any]:
    """Run Stage 3B normal-to-height recovery pipeline and write per-tile artifacts + summary JSON."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    exec_device = resolve_device(device)
    stage2_path = Path(stage2_ckpt)
    stage2_model, stage2_meta = _load_stage2_model(stage2_path, exec_device)

    stage1_model: nn.Module | None = None
    stage1_path: Path | None = None
    if stage1_ckpt is not None:
        stage1_path = Path(stage1_ckpt)
        stage1_model = _load_stage1_model(stage1_path, exec_device)

    ckpt_cfg = stage2_meta.get("config") or {}
    roots = [str(r) for r in data_roots] if data_roots else list(ckpt_cfg.get("data_roots") or [])
    if not roots:
        raise ValueError("No --data-root provided and checkpoint config has no data_roots.")

    all_tiles = discover_inference_tiles(roots, input_mode=input_mode)
    if not all_tiles:
        raise RuntimeError(f"No valid tiles found under {roots} for input_mode={input_mode!r}.")

    ckpt_val_ids = set(stage2_meta.get("val_tile_ids") or [])
    val_fraction = float(ckpt_cfg.get("val_fraction", 0.1))
    selected_tiles = select_split_tiles(all_tiles, split=split, ckpt_val_tile_ids=ckpt_val_ids, val_fraction=val_fraction)
    if limit is not None and limit > 0:
        selected_tiles = selected_tiles[:limit]

    # Run batched Stage 1 (optional) -> Stage 2 inference -> Poisson normal integration
    rgb_inputs: list[np.ndarray] = []
    normals_257_list: list[np.ndarray] = []
    heights_257_list: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(selected_tiles), batch_size):
            chunk = selected_tiles[start : start + batch_size]
            batch_rgbs = [_load_rgb_hw3_float(tile.input_path) for tile in chunk]
            rgb_inputs.extend(batch_rgbs)

            batch_np = np.stack([arr.transpose(2, 0, 1) for arr in batch_rgbs], axis=0)
            batch_tensor = torch.from_numpy(np.ascontiguousarray(batch_np)).to(exec_device)
            if stage1_model is not None:
                batch_tensor = _apply_stage1(stage1_model, batch_tensor)

            preds = stage2_model(batch_tensor)
            pred_normals = preds["normal"].detach().float().cpu().numpy()

            for idx in range(len(chunk)):
                normal_chw = pred_normals[idx]
                h_257 = integrate_normals_poisson(
                    normal_chw,
                    tile_size_yards=tile_size_yards,
                    min_nz=min_nz,
                )
                n_257 = resample_normals_256_to_257(normal_chw)
                heights_257_list.append(h_257)
                normals_257_list.append(n_257)

    # Optional multi-tile seam stitching per map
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
            for coord, list_idx in coord_to_list_idx.items():
                heights_257_list[list_idx] = stitched_map[coord]

    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    per_tile_records: list[dict[str, Any]] = []
    gt_metrics_list: list[dict[str, float]] = []

    for idx, tile in enumerate(selected_tiles):
        tile_out = dest_root / tile.map_name / f"{tile.tile_x:02d}_{tile.tile_y:02d}"
        tile_out.mkdir(parents=True, exist_ok=True)

        h_257 = heights_257_list[idx]
        n_257 = normals_257_list[idx]
        outer_17, inner_16 = extract_wdl_grids(h_257)

        _atomic_npy_save(h_257.astype("<f4", copy=False), tile_out / "h_mcvt_pred.npy")
        _atomic_npy_save(n_257.astype("<f4", copy=False), tile_out / "n_mcnr_pred.npy")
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

        save_height_preview(
            input_rgb_hw3=rgb_inputs[idx],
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
        "input_mode": input_mode,
        "split": split,
        "stitched": bool(stitch),
        "tile_count": len(selected_tiles),
        "gt_tile_count": len(gt_metrics_list),
        "aggregate_metrics": _aggregate_tile_metrics(gt_metrics_list),
        "tiles": per_tile_records,
    }
    summary_path = dest_root / "height_recovery_summary.json"
    atomic_json_save(summary, summary_path)
    print(
        f"[minimap_lab] Recovered height for {len(selected_tiles)} tile(s) "
        f"(gt={len(gt_metrics_list)}, stitched={stitch}) -> {summary_path}"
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
        default="val",
        help="Run on validation split or all discovered tiles (default: val).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of tiles to process.",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="Stitch adjacent tiles per map into a globally offset-aligned heightfield.",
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
