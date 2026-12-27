"""Spec 325: apply the landed 6-channel Trestle Residual refiner to all WDL-backed tiles.

Consumes the 1,241 canonical ``original_development`` guide-pack tiles that carry a real
``h_wdl_257.npy``, builds the exact 6-channel features of ``v325_trestle_residual.build_features``
(grayscale luma x3, normalised WDL trestle, 2-channel photometric normals), predicts the residual
with the EMA weights of ``trestle-residual-dev-v1/last.pt`` (epoch 60), applies landed T6
``suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)``, and writes 257x257
little-endian float32 ``<x>_<y>/h_mcvt_pred.npy`` into a refined factor pred-dir.

Sibling factor files (``n_mcnr_pred.npy``, ``a_albedo_pred.png``, ``meta.json``, WDL inner/outer
arrays, ...) are copied verbatim from the source factor pred-dir for every written tile, and the
remaining non-WDL factor tile folders are copied so the output is a complete drop-in for
``MinimapLab build-map --pred-dir <refined-pred-dir> --map development``. ``MapBuilderCommand``
selects ``h_mcvt_pred.npy`` first, so textures/objects/liquid stay on the base factor pipeline
while terrain heights come from the refined field.

No GPU training, no ``build-map``, no MPQ harvests, no client-root loose ``development`` files.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from harvester.v60.no_wdl_benchmark import CANONICAL_CORPUS_TOKEN, canonical_source_ok
from harvester.v60.trestle_spike_suppression import laplacian_max_abs, suppress_spikes

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from v325_trestle_residual import (  # noqa: E402
    DEFAULT_GUIDE_ROOT,
    TrestleElevationUNet,
    build_features,
    evaluate_predictions,
    roughness_ratio,
    wdl_anchor_error,
)

_WOWVIEWER = Path(__file__).resolve().parents[4]
DEFAULT_PRED_DIR = _WOWVIEWER / "output" / "minimap-lab" / "dev-pred-stage3c-v2b-clean"
DEFAULT_CHECKPOINT = (
    _WOWVIEWER / "output" / "minimap-lab" / "runs" / "trestle-residual-dev-v1" / "last.pt"
)
DEFAULT_OUT_DIR = _WOWVIEWER / "output" / "minimap-lab" / "dev-pred-trestle-residual-t6"
DEFAULT_METRICS_OUT = (
    _WOWVIEWER / "output" / "minimap-lab" / "dev-pred-trestle-residual-t6-metrics.json"
)

MAP_NAME = "development"
HEIGHT_FILENAME = "h_mcvt_pred.npy"
GRID = 257
STRIDE = 16
EXPECTED_WDL_TILE_COUNT = 1241
EXPECTED_EPOCH = 60
SPIKE_LIMIT = 6.0
RESIDUAL_SCALE = 0.6
SPIKE_TILE_LAPLACIAN_LIMIT = 25.0  # T6 diagnostic threshold (yards)


@dataclass(frozen=True)
class ApplyTileRef:
    """Metadata-only reference to one canonical WDL-backed tile."""

    stem: str
    x: int
    y: int
    guide_dir: Path
    pred_tile_dir: Path | None
    has_gt: bool


@dataclass(frozen=True)
class ApplySample:
    """Loaded arrays for one canonical WDL-backed tile."""

    stem: str
    x: int
    y: int
    rgb: np.ndarray  # (256, 256, 3) float32 in [0, 1]
    wdl: np.ndarray  # (257, 257) float32
    gt: np.ndarray | None  # (257, 257) float32, real h_mcvt where available
    pred_tile_dir: Path | None


def resolve_pred_tile_dir(pred_dir: Path, stem: str) -> Path | None:
    """Resolve ``<pred-dir>/development/<stem>`` or flat ``<pred-dir>/<stem>``."""
    nested = pred_dir / MAP_NAME / stem
    if nested.is_dir():
        return nested
    flat = pred_dir / stem
    if flat.is_dir():
        return flat
    return None


def discover_wdl_tiles(
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    pred_dir: Path | None = None,
    *,
    expected_count: int = EXPECTED_WDL_TILE_COUNT,
) -> list[ApplyTileRef]:
    """Discover canonical WDL-backed tiles without loading arrays.

    Strict ``original_development`` provenance guard: every tile's ``meta.json`` must declare
    every non-null ``source_adt``/``source_minimap`` under ``original_development`` via
    ``canonical_source_ok``. Tiles with ``source_adt: null`` (WDL-only tiles) are accepted when
    their declared minimap source is canonical. Non-canonical tiles are skipped; the discovered
    count must equal ``expected_count`` (1,241).
    """
    guide_root = Path(guide_root)
    if not guide_root.is_dir():
        raise ValueError(f"missing canonical guide root: {guide_root}")
    if pred_dir is not None and not Path(pred_dir).is_dir():
        raise ValueError(f"missing factor pred-dir: {pred_dir}")

    refs: list[ApplyTileRef] = []
    skipped_noncanonical = 0
    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        wdl_path = tile_dir / "h_wdl_257.npy"
        minimap_path = tile_dir / "i_real.png"
        if not (meta_path.is_file() and wdl_path.is_file() and minimap_path.is_file()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not canonical_source_ok(meta):
            skipped_noncanonical += 1
            continue
        parts = tile_dir.name.split("_")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            continue
        pred_tile_dir = resolve_pred_tile_dir(Path(pred_dir), tile_dir.name) if pred_dir else None
        if pred_dir is not None and (
            pred_tile_dir is None or not (pred_tile_dir / HEIGHT_FILENAME).is_file()
        ):
            raise ValueError(f"missing factor height file for canonical tile {tile_dir.name}")
        refs.append(
            ApplyTileRef(
                stem=tile_dir.name,
                x=int(parts[0]),
                y=int(parts[1]),
                guide_dir=tile_dir,
                pred_tile_dir=pred_tile_dir,
                has_gt=(tile_dir / "h_mcvt.npy").is_file(),
            )
        )

    if len(refs) != expected_count:
        raise ValueError(
            f"canonical WDL tile count drift: expected {expected_count}, found {len(refs)} "
            f"(skipped_noncanonical={skipped_noncanonical}, guide_root={guide_root})"
        )
    return refs


def load_apply_samples(refs: list[ApplyTileRef], *, limit: int | None = None) -> list[ApplySample]:
    """Load minimap, WDL trestle, and optional real ``h_mcvt`` for selected tile refs."""
    selected = refs if limit is None else refs[:limit]
    samples: list[ApplySample] = []
    for ref in selected:
        wdl = np.asarray(np.load(ref.guide_dir / "h_wdl_257.npy"), dtype=np.float32)
        if wdl.shape != (GRID, GRID) or not np.all(np.isfinite(wdl)):
            raise ValueError(f"invalid WDL trestle for {ref.stem}: {wdl.shape}")
        rgb = np.asarray(Image.open(ref.guide_dir / "i_real.png").convert("RGB"), dtype=np.float32) / 255.0
        if rgb.shape != (256, 256, 3):
            raise ValueError(f"invalid minimap shape for {ref.stem}: {rgb.shape}")
        gt = None
        if ref.has_gt:
            gt = np.asarray(np.load(ref.guide_dir / "h_mcvt.npy"), dtype=np.float32)
            if gt.shape != (GRID, GRID) or not np.all(np.isfinite(gt)):
                raise ValueError(f"invalid h_mcvt for {ref.stem}: {gt.shape}")
        samples.append(
            ApplySample(
                stem=ref.stem,
                x=ref.x,
                y=ref.y,
                rgb=rgb,
                wdl=wdl,
                gt=gt,
                pred_tile_dir=ref.pred_tile_dir,
            )
        )
    return samples


def load_ema_model(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    device_spec: str = "cpu",
) -> tuple[TrestleElevationUNet, torch.device, dict[str, Any]]:
    """Load EMA weights from the landed Trestle Residual checkpoint in eval mode."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f"missing refiner checkpoint: {checkpoint}")
    device = torch.device(device_spec)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "ema_state" not in ckpt:
        raise ValueError(f"checkpoint has no ema_state: {checkpoint}")
    config = ckpt.get("config") or {}
    if config.get("in_channels", 6) != 6:
        raise ValueError(f"checkpoint is not 6-channel: {config}")
    model = TrestleElevationUNet(in_channels=6).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()
    info = {
        "epoch": ckpt.get("epoch"),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "in_channels": 6,
        "parameters": model.parameter_count,
    }
    return model, device, info


def predict_refined_height(
    sample: ApplySample,
    model: TrestleElevationUNet,
    device: torch.device,
    *,
    spike_limit: float = SPIKE_LIMIT,
    residual_scale: float = RESIDUAL_SCALE,
) -> np.ndarray:
    """Predict one refined 257x257 height field with exact 6-channel parity and T6 suppression."""
    features = build_features(sample.rgb, sample.wdl)[None]
    with torch.no_grad():
        delta, _ = model(features.to(device))
    pred = sample.wdl + delta[0].float().cpu().numpy()
    height = suppress_spikes(
        pred, sample.wdl, spike_limit=spike_limit, residual_scale=residual_scale
    )
    if height.shape != (GRID, GRID) or height.dtype != np.float32 or not np.all(np.isfinite(height)):
        raise ValueError(f"invalid refined height for {sample.stem}")
    return height


def predict_refined_batch(
    samples: list[ApplySample],
    model: TrestleElevationUNet,
    device: torch.device,
    *,
    spike_limit: float = SPIKE_LIMIT,
    residual_scale: float = RESIDUAL_SCALE,
) -> list[np.ndarray]:
    """Batched inference with identical per-tile math to ``predict_refined_height``."""
    batch = torch.stack([build_features(s.rgb, s.wdl) for s in samples]).to(device)
    with torch.no_grad():
        delta, _ = model(batch)
    delta_np = delta.float().cpu().numpy()
    heights: list[np.ndarray] = []
    for i, sample in enumerate(samples):
        pred = sample.wdl + delta_np[i]
        height = suppress_spikes(
            pred, sample.wdl, spike_limit=spike_limit, residual_scale=residual_scale
        )
        if height.shape != (GRID, GRID) or height.dtype != np.float32 or not np.all(np.isfinite(height)):
            raise ValueError(f"invalid refined height for {sample.stem}")
        heights.append(height)
    return heights


def copy_sibling_factors(src_tile_dir: Path, dst_tile_dir: Path) -> list[str]:
    """Copy every factor file except ``h_mcvt_pred.npy`` verbatim into the output tile folder."""
    dst_tile_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in sorted(src_tile_dir.iterdir()):
        if item.name == HEIGHT_FILENAME:
            continue
        target = dst_tile_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        elif item.is_file():
            shutil.copy2(item, target)
        else:
            continue
        copied.append(item.name)
    return copied


def copy_unrefined_factor_tiles(
    pred_dir: Path, out_dir: Path, written_stems: set[str]
) -> int:
    """Copy the remaining factor tile folders so the output pred-dir is complete for build-map."""
    src_root = pred_dir / MAP_NAME if (pred_dir / MAP_NAME).is_dir() else pred_dir
    dst_root = out_dir / MAP_NAME
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for tile_dir in sorted(src_root.glob("*_*")):
        if not tile_dir.is_dir() or tile_dir.name in written_stems:
            continue
        target = dst_root / tile_dir.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(tile_dir, target)
        copied += 1
    return copied


def write_refined_tile(sample: ApplySample, height: np.ndarray, out_dir: Path) -> dict[str, Any]:
    """Write one refined tile folder with sibling factor files and the refined height array."""
    if sample.pred_tile_dir is None:
        raise ValueError(f"no source factor tile folder for {sample.stem}")
    dst_tile_dir = out_dir / MAP_NAME / sample.stem
    siblings = copy_sibling_factors(sample.pred_tile_dir, dst_tile_dir)
    arr = np.ascontiguousarray(height, dtype="<f4")
    np.save(dst_tile_dir / HEIGHT_FILENAME, arr, allow_pickle=False)
    return {
        "stem": sample.stem,
        "height_path": str(dst_tile_dir / HEIGHT_FILENAME),
        "sibling_files": siblings,
    }


def compute_metrics(
    samples: list[ApplySample],
    heights: dict[str, np.ndarray],
    *,
    tile_count: int,
    discovered_wdl_tiles: int,
    sibling_files_copied: int,
    unrefined_tiles_copied: int,
    total_pred_tiles: int,
    ckpt_info: dict[str, Any],
    spike_limit: float,
    residual_scale: float,
    guide_root: Path,
    pred_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute real height metrics against ``h_mcvt`` where available plus T6 diagnostics."""
    gt_samples = [s for s in samples if s.gt is not None]
    gt_preds = {s.stem: heights[s.stem] for s in gt_samples}
    eval_rows = [
        {"stem": s.stem, "h": s.gt, "w": s.wdl} for s in gt_samples if s.gt is not None
    ]
    gt_metrics = evaluate_predictions(gt_preds, eval_rows) if eval_rows else {}

    anchor_maes = [wdl_anchor_error(heights[s.stem], s.wdl) for s in samples]
    anchor_max = [
        float(np.max(np.abs(heights[s.stem][::STRIDE, ::STRIDE] - s.wdl[::STRIDE, ::STRIDE])))
        for s in samples
    ]
    laplacians = [laplacian_max_abs(heights[s.stem]) for s in samples]
    wdl_laplacians = [laplacian_max_abs(s.wdl) for s in samples]
    spike_tiles = sum(lap > SPIKE_TILE_LAPLACIAN_LIMIT for lap in laplacians)
    wdl_spike_tiles = sum(lap > SPIKE_TILE_LAPLACIAN_LIMIT for lap in wdl_laplacians)
    model_added_spikes = sum(
        lap > SPIKE_TILE_LAPLACIAN_LIMIT >= wlap
        for lap, wlap in zip(laplacians, wdl_laplacians, strict=True)
    )
    roughness_ratios = [
        roughness_ratio(heights[s.stem], s.gt) for s in gt_samples if s.gt is not None
    ]
    finite_heights = all(
        heights[s.stem].shape == (GRID, GRID)
        and heights[s.stem].dtype == np.float32
        and bool(np.all(np.isfinite(heights[s.stem])))
        for s in samples
    )

    return {
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "method": "trestle_residual_ema6_t6_suppression",
        "checkpoint_epoch": ckpt_info["epoch"],
        "checkpoint": ckpt_info["checkpoint"],
        "device": ckpt_info["device"],
        "in_channels": ckpt_info["in_channels"],
        "parameters": ckpt_info["parameters"],
        "spike_limit": spike_limit,
        "residual_scale": residual_scale,
        "guide_root": str(guide_root),
        "pred_dir": str(pred_dir),
        "out_dir": str(out_dir),
        "height_filename": HEIGHT_FILENAME,
        "discovered_wdl_tiles": discovered_wdl_tiles,
        "tile_count": tile_count,
        "gt_tiles": len(gt_samples),
        "sibling_files_copied": sibling_files_copied,
        "unrefined_tiles_copied": unrefined_tiles_copied,
        "total_pred_tiles": total_pred_tiles,
        "finite_heights": finite_heights,
        "mae_mean": gt_metrics.get("mae_mean"),
        "mae_median": gt_metrics.get("mae_median"),
        "r_mean": gt_metrics.get("r_mean"),
        "r_median": gt_metrics.get("r_median"),
        "roughness_ratio_mean": float(np.mean(roughness_ratios)) if roughness_ratios else None,
        "spike_tiles": spike_tiles,
        "wdl_spike_tiles": wdl_spike_tiles,
        "model_added_spike_tiles": model_added_spikes,
        "anchor_mae": float(np.mean(anchor_maes)) if anchor_maes else None,
        "anchor_max_abs": float(np.max(anchor_max)) if anchor_max else None,
        "anchor_exact": all(m == 0.0 for m in anchor_maes),
    }


def apply_refiner(
    *,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    pred_dir: Path = DEFAULT_PRED_DIR,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    out_dir: Path = DEFAULT_OUT_DIR,
    metrics_out: Path | None = DEFAULT_METRICS_OUT,
    device_spec: str = "cpu",
    limit: int | None = None,
    batch_size: int = 8,
    spike_limit: float = SPIKE_LIMIT,
    residual_scale: float = RESIDUAL_SCALE,
    copy_unrefined: bool = True,
    expected_count: int = EXPECTED_WDL_TILE_COUNT,
) -> dict[str, Any]:
    """Apply the landed EMA refiner to canonical WDL tiles and write a complete pred-dir."""
    refs = discover_wdl_tiles(guide_root, pred_dir, expected_count=expected_count)
    samples = load_apply_samples(refs, limit=limit)
    if not samples:
        raise ValueError("no canonical WDL-backed tiles selected")
    model, device, ckpt_info = load_ema_model(checkpoint, device_spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    heights: dict[str, np.ndarray] = {}
    sibling_files_copied = 0
    for start in range(0, len(samples), max(1, batch_size)):
        chunk = samples[start : start + max(1, batch_size)]
        predicted = predict_refined_batch(
            chunk, model, device, spike_limit=spike_limit, residual_scale=residual_scale
        )
        for sample, height in zip(chunk, predicted, strict=True):
            record = write_refined_tile(sample, height, out_dir)
            sibling_files_copied += len(record["sibling_files"])
            heights[sample.stem] = height

    written_stems = set(heights)
    unrefined_tiles_copied = (
        copy_unrefined_factor_tiles(Path(pred_dir), out_dir, written_stems)
        if copy_unrefined
        else 0
    )
    src_root = Path(pred_dir) / MAP_NAME if (Path(pred_dir) / MAP_NAME).is_dir() else Path(pred_dir)
    total_pred_tiles = len(written_stems) + unrefined_tiles_copied
    metrics = compute_metrics(
        samples,
        heights,
        tile_count=len(heights),
        discovered_wdl_tiles=len(refs),
        sibling_files_copied=sibling_files_copied,
        unrefined_tiles_copied=unrefined_tiles_copied,
        total_pred_tiles=total_pred_tiles,
        ckpt_info=ckpt_info,
        spike_limit=spike_limit,
        residual_scale=residual_scale,
        guide_root=Path(guide_root),
        pred_dir=Path(pred_dir),
        out_dir=out_dir,
    )
    metrics["source_pred_tiles"] = len(list(src_root.glob("*_*")))
    if metrics_out is not None:
        metrics_out = Path(metrics_out)
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        metrics["metrics_out"] = str(metrics_out)
    return metrics


def check_inputs(
    *,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    pred_dir: Path = DEFAULT_PRED_DIR,
    checkpoint: Path = DEFAULT_CHECKPOINT,
) -> dict[str, Any]:
    """Read-only preflight: canonical 1,241 discovery, factor folders, and EMA checkpoint."""
    refs = discover_wdl_tiles(guide_root, pred_dir)
    _, _, ckpt_info = load_ema_model(checkpoint, "cpu")
    return {
        "ok": True,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "wdl_tiles": len(refs),
        "gt_tiles": sum(r.has_gt for r in refs),
        "pred_tile_folders": len(list((Path(pred_dir) / MAP_NAME).glob("*_*"))),
        "checkpoint_epoch": ckpt_info["epoch"],
        "in_channels": ckpt_info["in_channels"],
        "parameters": ckpt_info["parameters"],
        "spike_limit": SPIKE_LIMIT,
        "residual_scale": RESIDUAL_SCALE,
        "height_filename": HEIGHT_FILENAME,
        "map_name": MAP_NAME,
    }
