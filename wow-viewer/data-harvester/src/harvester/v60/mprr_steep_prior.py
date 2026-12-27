"""Spec 325: minimap -> MPRR-steep prior classifier and 7-channel refiner ablation.

Tests a discrete target (MPRR leaf type ``0x05``, "too steep") against the information limit
that killed continuous minimap -> height regression. The steep target is read from the canonical
``original_development`` guide packs' ``mprr_masks_256.npy`` channel 0 (2x2 mean of the 512x512
MPRR steep raster); ``steep_target_from_mcnr`` provides the ADT MCNR derivation used to verify
that raster (2x2 cell too steep when either triangle normal Z < cos 53 deg = 0.6018).

The classifier predicts a 256x256 steep probability from minimap luma, gradient magnitude, and
local contrast. Its held-out IoU/AUC is gated against deterministic shuffled and wrong-tile
controls. The predicted steepness mask is then appended as a 7th channel to
``v325_trestle_residual.build_features`` and the 7-channel refiner is gated against the landed
6-channel T6 baseline (MAE 4.1395 yd, roughness <= 1.2, 0 model-added spikes on 54 paired val
tiles). No datastores, no client-root loose ``development`` files, no GPU work in this module.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

_HARVESTER = Path(__file__).resolve().parents[3]
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.no_wdl_benchmark import (  # noqa: E402
    BLOCK_SIZE,
    CANONICAL_CORPUS_TOKEN,
    FLAT_HEIGHT_STD,
    SPLIT_SEED,
    canonical_source_ok,
    freeze_split,
)
from harvester.v60.trestle_spike_suppression import laplacian_max_abs, suppress_spikes  # noqa: E402

_WOWVIEWER = Path(__file__).resolve().parents[4]
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"

GRID = 256
HEIGHT_GRID = 257
MPRR_STEEP_CHANNEL = 0
MPRR_LEAF_STEEP = 0x05
COS_STEEP_THRESHOLD = 0.6018  # cos(53 deg)
SPIKE_LAPLACIAN_LIMIT = 25.0
SUPPRESS_SPIKE_LIMIT = 6.0
SUPPRESS_RESIDUAL_SCALE = 0.6

# Landed 6-channel T6 baseline (operator GPU run + CPU EMA confirmation).
BASELINE_MAE_MEAN = 4.1395
BASELINE_VAL_TILES = 54
GATE_ROUGHNESS_MAX = 1.2
GATE_MODEL_ADDED_SPIKES_MAX = 0
GATE_ANCHOR_MAE_MAX = 0.0

# Classifier gate: held-out IoU/AUC clearly above shuffled and wrong-tile controls.
GATE_CLASSIFIER_IOU_MIN = 0.12
GATE_CLASSIFIER_AUC_MIN = 0.60
GATE_CLASSIFIER_IOU_LIFT_MIN = 0.05
GATE_CLASSIFIER_AUC_LIFT_MIN = 0.08
GATE_CONTROL_AUC_MAX = 0.55

CLASSIFIER_BASE_CHANNELS = 16
CLASSIFIER_MAX_PARAMS = 150_000


@dataclass(frozen=True)
class ClassifierGate:
    """Explicit pass/fail for the held-out MPRR-steep classifier and its controls."""

    metrics: dict[str, Any]
    controls: dict[str, float]
    criteria: dict[str, dict[str, Any]]
    passed: bool
    failures: list[str]


@dataclass(frozen=True)
class AblationGate:
    """Combined gate for classifier + 7-channel refiner ablation."""

    classifier: dict[str, Any]
    refiner: dict[str, Any]
    criteria: dict[str, dict[str, Any]]
    passed: bool
    failures: list[str]
    fail_closed_action: str | None


def canonical_tile_ok(meta: dict[str, Any]) -> bool:
    """True only when every declared source in a guide-pack meta.json is original_development."""
    if meta.get("map") != "development":
        return False
    return canonical_source_ok(meta)


def steep_target_from_mprr(path: Path) -> np.ndarray:
    """Read the 256x256 MPRR steep fraction from ``mprr_masks_256.npy`` channel 0.

    Channel 0 is the 2x2 mean of the 512x512 MPRR leaf-type ``0x05`` ("too steep") raster,
    produced by ``LooseFactorExportCommand.DownsampleMprrMasks256``.
    """
    masks = np.load(path)
    if masks.shape != (GRID, GRID, 4):
        raise ValueError(f"expected (256, 256, 4) MPRR masks, got {masks.shape}: {path}")
    steep = np.asarray(masks[..., MPRR_STEEP_CHANNEL], dtype=np.float32)
    if float(steep.min()) < 0.0 or float(steep.max()) > 1.0:
        raise ValueError(f"MPRR steep channel out of [0, 1]: {path}")
    return steep


def steep_target_from_mcnr(normals: np.ndarray) -> np.ndarray:
    """Derive a 256x256 steep mask from 257x257 ADT MCNR normals.

    A 2x2-cell square is too steep when either of its two triangles has a corner normal with
    Z < cos(53 deg) = 0.6018. Returns float32 values in {0, 1}.
    """
    n = np.asarray(normals, dtype=np.float32)
    if n.ndim != 3 or n.shape[:2] != (HEIGHT_GRID, HEIGHT_GRID) or n.shape[2] < 3:
        raise ValueError(f"expected (257, 257, >=3) MCNR normals, got {n.shape}")
    z = n[..., 2]
    min_corner_z = np.minimum(
        np.minimum(z[:-1, :-1], z[:-1, 1:]),
        np.minimum(z[1:, :-1], z[1:, 1:]),
    )
    return (min_corner_z < COS_STEEP_THRESHOLD).astype(np.float32)


def minimap_features(rgb: np.ndarray) -> np.ndarray:
    """Build (3, 256, 256) classifier features: luma, gradient magnitude, local contrast."""
    img = np.asarray(rgb, dtype=np.float32)
    if img.shape != (GRID, GRID, 3):
        raise ValueError(f"expected (256, 256, 3) minimap RGB, got {img.shape}")
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    # 5x5 local standard deviation via box-filter identity (no SciPy dependency).
    kernel = np.ones((5, 5), dtype=np.float32) / 25.0
    padded = np.pad(gray, 2, mode="reflect")
    mean = np.zeros_like(gray)
    mean_sq = np.zeros_like(gray)
    for dy in range(5):
        for dx in range(5):
            window = padded[dy : dy + GRID, dx : dx + GRID]
            mean += kernel[dy, dx] * window
            mean_sq += kernel[dy, dx] * window * window
    contrast = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)
    return np.stack([gray, grad, contrast], axis=0)


def frozen_val_blocks(guide_root: Path) -> set[tuple[int, int]]:
    """Recover the frozen 4x4 leak-free val blocks from the 266 non-flat h_mcvt anchor tiles."""
    anchor: list[dict[str, Any]] = []
    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        hp = tile_dir / "h_mcvt.npy"
        if not meta_path.is_file() or not hp.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not canonical_tile_ok(meta):
            continue
        parts = tile_dir.name.split("_")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            continue
        if float(np.load(hp, mmap_mode="r").astype(np.float32).std()) < FLAT_HEIGHT_STD:
            continue
        anchor.append({"x": int(parts[0]), "y": int(parts[1]), "stem": tile_dir.name})
    _, val = freeze_split(anchor)
    return {(int(s["x"]) // BLOCK_SIZE, int(s["y"]) // BLOCK_SIZE) for s in val}


def split_samples_by_blocks(
    samples: list[dict[str, Any]], val_blocks: set[tuple[int, int]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split samples by 4x4 block membership; no block crosses train/val."""
    train = [s for s in samples if (int(s["x"]) // BLOCK_SIZE, int(s["y"]) // BLOCK_SIZE) not in val_blocks]
    val = [s for s in samples if (int(s["x"]) // BLOCK_SIZE, int(s["y"]) // BLOCK_SIZE) in val_blocks]
    return train, val


def load_steep_samples(guide_root: Path) -> list[dict[str, Any]]:
    """Load canonical tiles with paired minimap + MPRR steep raster + WDL (+ optional MCVT)."""
    samples: list[dict[str, Any]] = []
    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not canonical_tile_ok(meta) or not meta.get("has_mprr") or not meta.get("has_wdl"):
            continue
        parts = tile_dir.name.split("_")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            continue
        ip, wp, mp = (
            tile_dir / "i_real.png",
            tile_dir / "h_wdl_257.npy",
            tile_dir / "mprr_masks_256.npy",
        )
        if not all(p.is_file() for p in (ip, wp, mp)):
            continue
        rgb = np.asarray(Image.open(ip).convert("RGB"), dtype=np.float32) / 255.0
        if rgb.shape != (GRID, GRID, 3):
            continue
        wdl = np.load(wp).astype(np.float32)
        if wdl.shape != (HEIGHT_GRID, HEIGHT_GRID):
            continue
        steep = steep_target_from_mprr(mp)
        if float(steep.sum()) < 1.0:
            continue  # no positive steep pixels: undefined per-tile IoU/AUC
        hp = tile_dir / "h_mcvt.npy"
        h = np.load(hp).astype(np.float32) if hp.is_file() else None
        if h is not None and (h.shape != (HEIGHT_GRID, HEIGHT_GRID) or float(h.std()) < FLAT_HEIGHT_STD):
            h = None
        samples.append(
            {
                "stem": tile_dir.name,
                "x": int(parts[0]),
                "y": int(parts[1]),
                "rgb": rgb,
                "w": wdl,
                "steep": steep,
                "h": h,
            }
        )
    return samples


def load_refiner_samples(guide_root: Path) -> list[dict[str, Any]]:
    """Load the exact 266 non-flat h_mcvt tiles used by the landed 6-channel refiner."""
    from scripts.v325_trestle_residual import load_trestle_samples  # local import for CLI path

    return load_trestle_samples(guide_root)


def _conv(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(),
    )


class SteepPriorNet(nn.Module):
    """Compact minimap -> MPRR-steep probability U-Net (3 -> 1, 256x256)."""

    def __init__(self, in_channels: int = 3, base: int = CLASSIFIER_BASE_CHANNELS) -> None:
        super().__init__()
        self.enc1 = _conv(in_channels, base)
        self.enc2 = _conv(base, base * 2, stride=2)
        self.enc3 = _conv(base * 2, base * 4, stride=2)
        self.bottleneck = _conv(base * 4, base * 4)
        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec1 = _conv(base * 4, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec2 = _conv(base * 2, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return (B, 256, 256) steep probabilities in [0, 1]."""
        e1 = self.enc1(features)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)
        d1 = self.dec1(torch.cat([self.up1(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        return torch.sigmoid(self.head(d2)).squeeze(1)


class SteepDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        return {
            "features": torch.from_numpy(minimap_features(s["rgb"])).float(),
            "target": torch.from_numpy(s["steep"]).float() if "steep" in s else torch.zeros((GRID, GRID)),
            "stem": s["stem"],
        }


def steep_loss(pred: torch.Tensor, target: torch.Tensor, pos_weight: float = 4.0) -> torch.Tensor:
    """BCE (positive-weighted for ~11% steep fraction) + soft Dice for IoU alignment.

    Always computed in float32: under bf16 autocast ``1.0 - 1e-6`` rounds to ``1.0``, so a
    saturated sigmoid probability of exactly 1.0 makes ``log(1 - p)`` -> -inf -> NaN loss.
    """
    p = pred.float().clamp(1e-6, 1.0 - 1e-6)
    t = target.float()
    weight = 1.0 + (pos_weight - 1.0) * t
    bce = -(weight * (t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p))).mean()
    intersection = (p * t).sum(dim=(-2, -1))
    dice = 1.0 - (2.0 * intersection + 1.0) / (p.sum(dim=(-2, -1)) + t.sum(dim=(-2, -1)) + 1.0)
    return bce + 0.5 * dice.mean()


def predict_steep_masks(
    model: nn.Module,
    samples: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """Predict (256, 256) steep probabilities for every sample using the given model."""
    model.eval()
    loader = DataLoader(SteepDataset(samples), batch_size=batch_size, shuffle=False)
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for batch in loader:
            probs = model(batch["features"].to(device)).float().cpu().numpy()
            for i, stem in enumerate(batch["stem"]):
                out[stem] = probs[i].astype(np.float32)
    return out


def _iou(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    p = np.asarray(pred, dtype=np.float32) >= threshold
    t = np.asarray(target, dtype=np.float32) >= 0.5
    union = int(np.count_nonzero(p | t))
    return float(np.count_nonzero(p & t) / union) if union else 0.0


def _auc(pred: np.ndarray, target: np.ndarray) -> float:
    """Rank-based ROC AUC with average ranks for ties (no sklearn dependency)."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = (np.asarray(target, dtype=np.float32).ravel() >= 0.5).astype(np.int64)
    n_pos = int(t.sum())
    n_neg = int(t.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(p.size, dtype=np.float64)
    sorted_p = p[order]
    i = 0
    while i < p.size:
        j = i + 1
        while j < p.size and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[t == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    """Deterministic permutation with no fixed points."""
    if n < 2:
        return np.arange(n)
    identity = np.arange(n)
    for _ in range(256):
        order = rng.permutation(n)
        if not np.any(order == identity):
            return order
    return (identity + 1) % n


def calibrate_iou_threshold(
    probs: dict[str, np.ndarray],
    samples: list[dict[str, Any]],
) -> float:
    """One held-out threshold matching predicted positive fraction to the true steep fraction.

    With pos_weight ~7 and a ~12-14% positive rate, sigmoid probabilities can sit entirely below
    0.5 even when ranking (AUC) is strong; a fixed 0.5 cut then yields an empty mask and IoU 0.
    Prior-matching on the held-out set is deterministic, uses no per-tile tuning, and is applied
    identically to the shuffled/wrong-tile controls.
    """
    all_p = np.concatenate([np.asarray(probs[s["stem"]], dtype=np.float32).ravel() for s in samples])
    all_t = np.concatenate([(np.asarray(s["steep"], dtype=np.float32).ravel() >= 0.5) for s in samples])
    q = float(np.mean(all_t))
    if q <= 0.0 or q >= 1.0 or all_p.size == 0:
        return 0.5
    return float(np.clip(np.quantile(all_p, 1.0 - q), 0.0, 1.0))


def evaluate_classifier(
    probs: dict[str, np.ndarray],
    samples: list[dict[str, Any]],
    *,
    seed: int = SPLIT_SEED,
) -> ClassifierGate:
    """Evaluate held-out IoU/AUC plus shuffled and wrong-tile controls at one calibrated threshold."""
    if not samples:
        raise ValueError("cannot evaluate classifier on empty sample set")
    stems = [s["stem"] for s in samples]
    if any(stem not in probs for stem in stems):
        raise ValueError("missing steep predictions for classifier gate samples")
    threshold = calibrate_iou_threshold(probs, samples)
    ious = [_iou(probs[s["stem"]], s["steep"], threshold=threshold) for s in samples]
    aucs = [_auc(probs[s["stem"]], s["steep"]) for s in samples]

    rng = np.random.default_rng(seed)
    shuffled_order = _derangement(rng, len(stems))
    shift = max(1, len(stems) // 2)
    wrong_order = [(i + shift) % len(stems) for i in range(len(stems))]
    shuffled_ious = [_iou(probs[stems[j]], samples[i]["steep"], threshold=threshold) for i, j in enumerate(shuffled_order)]
    shuffled_aucs = [_auc(probs[stems[j]], samples[i]["steep"]) for i, j in enumerate(shuffled_order)]
    wrong_ious = [_iou(probs[stems[j]], samples[i]["steep"], threshold=threshold) for i, j in enumerate(wrong_order)]
    wrong_aucs = [_auc(probs[stems[j]], samples[i]["steep"]) for i, j in enumerate(wrong_order)]

    controls = {
        "shuffled_iou": float(np.mean(shuffled_ious)),
        "shuffled_auc": float(np.mean(shuffled_aucs)),
        "wrong_tile_iou": float(np.mean(wrong_ious)),
        "wrong_tile_auc": float(np.mean(wrong_aucs)),
    }
    best_control_iou = max(controls["shuffled_iou"], controls["wrong_tile_iou"])
    best_control_auc = max(controls["shuffled_auc"], controls["wrong_tile_auc"])
    iou_lift = float(np.mean(ious)) - best_control_iou
    auc_lift = float(np.mean(aucs)) - best_control_auc
    metrics = {
        "tile_count": len(samples),
        "iou_mean": float(np.mean(ious)),
        "iou_median": float(np.median(ious)),
        "auc_mean": float(np.mean(aucs)),
        "auc_median": float(np.median(aucs)),
        "iou_lift_over_controls": iou_lift,
        "auc_lift_over_controls": auc_lift,
        "steep_fraction_mean": float(np.mean([s["steep"].mean() for s in samples])),
        "iou_threshold": threshold,
        "predicted_positive_fraction": float(
            np.mean([np.mean(np.asarray(probs[s["stem"]], dtype=np.float32) >= threshold) for s in samples])
        ),
    }
    checks = {
        "iou_mean": (metrics["iou_mean"] >= GATE_CLASSIFIER_IOU_MIN, f">= {GATE_CLASSIFIER_IOU_MIN}"),
        "auc_mean": (metrics["auc_mean"] >= GATE_CLASSIFIER_AUC_MIN, f">= {GATE_CLASSIFIER_AUC_MIN}"),
        "iou_lift_over_controls": (
            iou_lift >= GATE_CLASSIFIER_IOU_LIFT_MIN,
            f">= best control + {GATE_CLASSIFIER_IOU_LIFT_MIN}",
        ),
        "auc_lift_over_controls": (
            auc_lift >= GATE_CLASSIFIER_AUC_LIFT_MIN,
            f">= best control + {GATE_CLASSIFIER_AUC_LIFT_MIN}",
        ),
        "shuffled_control_auc": (
            controls["shuffled_auc"] <= GATE_CONTROL_AUC_MAX,
            f"<= {GATE_CONTROL_AUC_MAX}",
        ),
        "wrong_tile_control_auc": (
            controls["wrong_tile_auc"] <= GATE_CONTROL_AUC_MAX,
            f"<= {GATE_CONTROL_AUC_MAX}",
        ),
    }
    criteria = {
        name: {
            "value": metrics.get(name, controls.get(name)),
            "threshold": threshold,
            "passed": ok,
        }
        for name, (ok, threshold) in checks.items()
    }
    failures = [name for name, c in criteria.items() if not c["passed"]]
    return ClassifierGate(metrics, controls, criteria, not failures, failures)


def build_features_7ch(rgb: np.ndarray, w: np.ndarray, steep_prob: np.ndarray) -> torch.Tensor:
    """Extend ``v325_trestle_residual.build_features`` with the predicted steepness mask."""
    from scripts.v325_trestle_residual import build_features  # local import for CLI path

    p = np.asarray(steep_prob, dtype=np.float32)
    if p.shape != (GRID, GRID):
        raise ValueError(f"expected (256, 256) steep probability, got {p.shape}")
    if float(p.min()) < 0.0 or float(p.max()) > 1.0:
        raise ValueError("steep probability must lie in [0, 1]")
    base = build_features(rgb, w)
    return torch.cat([base, torch.from_numpy(p)[None]], dim=0)


class TrestleResidual7ChDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], steep_probs: dict[str, np.ndarray]) -> None:
        self.samples = samples
        self.steep_probs = steep_probs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        return {
            "features": build_features_7ch(s["rgb"], s["w"], self.steep_probs[s["stem"]]),
            "z_trestle": torch.from_numpy(s["w"]).float(),
            "delta_z": torch.from_numpy(s["h"] - s["w"]).float(),
            "bounds": torch.tensor([float(s["h"].min()), float(s["h"].max())], dtype=torch.float32),
            "stem": s["stem"],
        }


def evaluate_refiner(
    preds: dict[str, np.ndarray],
    samples: list[dict[str, Any]],
    *,
    spike_limit: float = SPIKE_LAPLACIAN_LIMIT,
) -> dict[str, Any]:
    """Evaluate T6-suppressed 7-channel refiner predictions on paired val tiles."""
    maes, corrs, ratios, anchors = [], [], [], []
    model_added_spikes = 0
    wdl_spike_tiles = 0
    for s in samples:
        p = np.asarray(preds[s["stem"]], dtype=np.float32)
        g, w = s["h"], s["w"]
        if p.shape != (HEIGHT_GRID, HEIGHT_GRID):
            raise ValueError(f"expected (257, 257) height prediction for {s['stem']}, got {p.shape}")
        maes.append(float(np.mean(np.abs(p - g))))
        x = (p - p.mean()).reshape(-1)
        y = (g - g.mean()).reshape(-1)
        d = float(np.linalg.norm(x) * np.linalg.norm(y))
        corrs.append(float((x @ y) / d) if d > 1e-12 else 0.0)
        ratios.append(_roughness_ratio(p, g))
        anchors.append(float(np.mean(np.abs(p[::16, ::16] - w[::16, ::16]))))
        wdl_spike = laplacian_max_abs(w) > spike_limit
        wdl_spike_tiles += int(wdl_spike)
        if not wdl_spike and laplacian_max_abs(p) > spike_limit:
            model_added_spikes += 1
    return {
        "tile_count": len(samples),
        "mae_mean": float(np.mean(maes)),
        "mae_median": float(np.median(maes)),
        "r_mean": float(np.mean(corrs)),
        "r_median": float(np.median(corrs)),
        "roughness_ratio_mean": float(np.mean(ratios)),
        "model_added_spike_tiles": model_added_spikes,
        "wdl_inherent_spike_tiles": wdl_spike_tiles,
        "wdl_anchor_mae": float(np.mean(anchors)),
    }


def _roughness_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    def rough(a: np.ndarray) -> float:
        return float(np.mean(np.abs(np.diff(a, axis=0))) + np.mean(np.abs(np.diff(a, axis=1))))

    gt_rough = rough(gt)
    if gt_rough < 1e-6:
        return 1.0 if rough(pred) < 1e-6 else float("inf")
    return rough(pred) / gt_rough


def evaluate_ablation_gate(
    classifier_gate: ClassifierGate,
    refiner_metrics: dict[str, Any],
    *,
    expected_val_tiles: int = BASELINE_VAL_TILES,
) -> AblationGate:
    """Evaluate both operator-approved gate criteria; fail closed on any miss."""
    checks = {
        "classifier_iou_mean": (
            classifier_gate.criteria["iou_mean"]["passed"],
            f">= {GATE_CLASSIFIER_IOU_MIN} and above controls",
        ),
        "classifier_auc_mean": (
            classifier_gate.criteria["auc_mean"]["passed"],
            f">= {GATE_CLASSIFIER_AUC_MIN} and above controls",
        ),
        "classifier_controls": (
            all(
                classifier_gate.criteria[k]["passed"]
                for k in (
                    "iou_lift_over_controls",
                    "auc_lift_over_controls",
                    "shuffled_control_auc",
                    "wrong_tile_control_auc",
                )
            ),
            "held-out IoU/AUC clearly above shuffled/wrong-tile controls",
        ),
        "refiner_val_tile_count": (
            refiner_metrics["tile_count"] == expected_val_tiles,
            f"== {expected_val_tiles} paired val tiles",
        ),
        "refiner_mae_beats_baseline": (
            refiner_metrics["mae_mean"] < BASELINE_MAE_MEAN,
            f"< {BASELINE_MAE_MEAN} yd (landed 6-channel T6 baseline)",
        ),
        "refiner_roughness": (
            refiner_metrics["roughness_ratio_mean"] <= GATE_ROUGHNESS_MAX,
            f"<= {GATE_ROUGHNESS_MAX}",
        ),
        "refiner_model_added_spikes": (
            refiner_metrics["model_added_spike_tiles"] <= GATE_MODEL_ADDED_SPIKES_MAX,
            f"<= {GATE_MODEL_ADDED_SPIKES_MAX}",
        ),
        "refiner_wdl_anchor_mae": (
            refiner_metrics["wdl_anchor_mae"] <= GATE_ANCHOR_MAE_MAX,
            "== 0.0 (exact)",
        ),
    }
    values = {
        "classifier_iou_mean": classifier_gate.metrics["iou_mean"],
        "classifier_auc_mean": classifier_gate.metrics["auc_mean"],
        "classifier_controls": classifier_gate.controls,
        "refiner_val_tile_count": refiner_metrics["tile_count"],
        "refiner_mae_beats_baseline": refiner_metrics["mae_mean"],
        "refiner_roughness": refiner_metrics["roughness_ratio_mean"],
        "refiner_model_added_spikes": refiner_metrics["model_added_spike_tiles"],
        "refiner_wdl_anchor_mae": refiner_metrics["wdl_anchor_mae"],
    }
    criteria = {
        name: {"value": values[name], "threshold": threshold, "passed": ok}
        for name, (ok, threshold) in checks.items()
    }
    failures = [name for name, c in criteria.items() if not c["passed"]]
    passed = not failures
    return AblationGate(
        classifier={
            "metrics": classifier_gate.metrics,
            "controls": classifier_gate.controls,
            "criteria": classifier_gate.criteria,
            "passed": classifier_gate.passed,
            "failures": classifier_gate.failures,
        },
        refiner=refiner_metrics,
        criteria=criteria,
        passed=passed,
        failures=failures,
        fail_closed_action=None if passed else "Stop — keep landed 6-channel T6 baseline; no post-hoc gate relaxation",
    )


def _lr_schedule(optimizer: torch.optim.Optimizer, lr: float, step: int, total_steps: int) -> None:
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        value = lr * (step + 1) / warmup
    else:
        progress = (step - warmup) / max(1, total_steps - warmup)
        value = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
    for group in optimizer.param_groups:
        group["lr"] = value


def _update_ema(ema: nn.Module, model: nn.Module, decay: float, step: int) -> None:
    d = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), model.parameters(), strict=True):
            ep.mul_(d).add_(p.detach().float(), alpha=1.0 - d)


def train_classifier(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    *,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 3e-4,
    device_spec: str = "auto",
    amp: bool = False,
    ema_decay: float = 0.995,
    seed: int = SPLIT_SEED,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train the compact minimap -> MPRR-steep classifier and evaluate its held-out gate."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model = SteepPriorNet().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * math.ceil(len(train_samples) / batch_size))
    train_loader = DataLoader(SteepDataset(train_samples), batch_size=batch_size, shuffle=True)
    pos_frac = float(np.mean([s["steep"].mean() for s in train_samples]))
    pos_weight = float(np.clip((1.0 - pos_frac) / max(pos_frac, 1e-3), 1.0, 8.0))

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, batch in enumerate(train_loader):
            gstep = (epoch - 1) * len(train_loader) + step
            _lr_schedule(optimizer, lr, gstep, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(batch["features"].to(device))
                loss = steep_loss(pred, batch["target"].to(device), pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _update_ema(ema, model, ema_decay, gstep)
            tr_loss += float(loss.item()) * len(batch["stem"])
        tr_loss /= len(train_samples)
        val_probs = predict_steep_masks(ema, val_samples, device, batch_size=batch_size)
        gate = evaluate_classifier(val_probs, val_samples, seed=seed)
        history.append({"epoch": epoch, "train_loss": tr_loss, **asdict(gate)})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  classifier {epoch:3d}/{epochs} train={tr_loss:.4f} "
                f"iou={gate.metrics['iou_mean']:.4f} auc={gate.metrics['auc_mean']:.4f} "
                f"gate={'PASS' if gate.passed else 'FAIL'}",
                flush=True,
            )
    return ema, {"parameters": model.parameter_count, "pos_weight": pos_weight, "history": history}


def train_refiner_7ch(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    steep_probs: dict[str, np.ndarray],
    *,
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 3e-4,
    device_spec: str = "auto",
    amp: bool = False,
    ema_decay: float = 0.995,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Train the 7-channel TrestleElevationUNet and evaluate T6-suppressed val predictions."""
    from harvester.v60.trestle_elevation_model import TrestleElevationUNet
    from scripts.v325_trestle_residual import residual_loss  # local import for CLI path

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model = TrestleElevationUNet(in_channels=7).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * math.ceil(len(train_samples) / batch_size))
    train_loader = DataLoader(TrestleResidual7ChDataset(train_samples, steep_probs), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TrestleResidual7ChDataset(val_samples, steep_probs), batch_size=batch_size, shuffle=False)
    wdl_by_stem = {s["stem"]: s["w"] for s in val_samples}

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, batch in enumerate(train_loader):
            gstep = (epoch - 1) * len(train_loader) + step
            _lr_schedule(optimizer, lr, gstep, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                delta, bounds = model(batch["features"].to(device))
                loss, _ = residual_loss(delta, batch["delta_z"].to(device), bounds, batch["bounds"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _update_ema(ema, model, ema_decay, gstep)
            tr_loss += float(loss.item()) * len(batch["stem"])
        tr_loss /= len(train_samples)

        ema.eval()
        val_loss = 0.0
        preds: dict[str, np.ndarray] = {}
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            for batch in val_loader:
                delta, bounds = ema(batch["features"].to(device))
                loss, _ = residual_loss(delta, batch["delta_z"].to(device), bounds, batch["bounds"].to(device))
                val_loss += float(loss.item()) * len(batch["stem"])
                z = batch["z_trestle"].to(device) + delta.float()
                for i, stem in enumerate(batch["stem"]):
                    raw = z[i].float().cpu().numpy()
                    preds[stem] = suppress_spikes(
                        raw,
                        wdl_by_stem[stem],
                        spike_limit=SUPPRESS_SPIKE_LIMIT,
                        residual_scale=SUPPRESS_RESIDUAL_SCALE,
                    )
        val_loss /= len(val_samples)
        metrics = evaluate_refiner(preds, val_samples)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, **metrics})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  refiner   {epoch:3d}/{epochs} train={tr_loss:.4f} val={val_loss:.4f} "
                f"mae={metrics['mae_mean']:.4f} rough={metrics['roughness_ratio_mean']:.4f} "
                f"spikes={metrics['model_added_spike_tiles']}",
                flush=True,
            )
    return {"parameters": model.parameter_count, "history": history, "final": history[-1]}


def verify_check(guide_root: Path) -> dict[str, Any]:
    """Read-only canonical corpus, steep target, split parity, and 7-channel shape check."""
    steep_samples = load_steep_samples(guide_root)
    val_blocks = frozen_val_blocks(guide_root)
    train, val = split_samples_by_blocks(steep_samples, val_blocks)
    refiner_samples = load_refiner_samples(guide_root)
    ref_train, ref_val = split_samples_by_blocks(refiner_samples, val_blocks)
    if len(ref_train) != 212 or len(ref_val) != BASELINE_VAL_TILES:
        raise ValueError(f"refiner split parity drifted: {len(ref_train)}/{len(ref_val)}")
    s = steep_samples[0]
    feats = build_features_7ch(s["rgb"], s["w"], s["steep"])
    if feats.shape != (7, GRID, GRID):
        raise ValueError(f"7-channel feature shape drifted: {feats.shape}")
    return {
        "ok": True,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "guide_root": str(guide_root),
        "steep_tiles": len(steep_samples),
        "steep_train": len(train),
        "steep_val": len(val),
        "val_blocks": len(val_blocks),
        "refiner_train": len(ref_train),
        "refiner_val": len(ref_val),
        "refiner_val_with_mprr": sum(
            (guide_root / x["stem"] / "mprr_masks_256.npy").is_file() for x in ref_val
        ),
        "steep_fraction_mean": float(np.mean([x["steep"].mean() for x in steep_samples])),
        "feature_shape": list(feats.shape),
        "baseline_mae_mean": BASELINE_MAE_MEAN,
        "baseline_roughness_max": GATE_ROUGHNESS_MAX,
        "baseline_model_added_spikes_max": GATE_MODEL_ADDED_SPIKES_MAX,
    }


def run_ablation(
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    *,
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 3e-4,
    device_spec: str = "auto",
    amp: bool = False,
    ema_decay: float = 0.995,
    seed: int = SPLIT_SEED,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run classifier + 7-channel refiner ablation and evaluate the combined gate."""
    steep_samples = load_steep_samples(guide_root)
    val_blocks = frozen_val_blocks(guide_root)
    steep_train, steep_val = split_samples_by_blocks(steep_samples, val_blocks)
    refiner_samples = load_refiner_samples(guide_root)
    ref_train, ref_val = split_samples_by_blocks(refiner_samples, val_blocks)
    if not steep_train or not steep_val or not ref_train or not ref_val:
        raise ValueError("empty canonical train/val split")
    if limit is not None and limit > 0:
        steep_train, steep_val = steep_train[:limit], steep_val[:limit]
        ref_train, ref_val = ref_train[:limit], ref_val[:limit]
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    resolved_device = str(device)

    classifier, clf_info = train_classifier(
        steep_train,
        steep_val,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device_spec=resolved_device,
        amp=amp,
        ema_decay=ema_decay,
        seed=seed,
    )
    clf_gate = evaluate_classifier(
        predict_steep_masks(classifier, steep_val, device, batch_size=batch_size),
        steep_val,
        seed=seed,
    )
    steep_probs = predict_steep_masks(classifier, refiner_samples, device, batch_size=batch_size)
    ref_info = train_refiner_7ch(
        ref_train,
        ref_val,
        steep_probs,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device_spec=resolved_device,
        amp=amp,
        ema_decay=ema_decay,
        seed=seed,
    )
    gate = evaluate_ablation_gate(clf_gate, ref_info["final"], expected_val_tiles=len(ref_val))
    return {
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "device": resolved_device,
        "amp": amp,
        "seed": seed,
        "limit": limit,
        "smoke": bool(limit and limit < BASELINE_VAL_TILES),
        "steep_train_tiles": len(steep_train),
        "steep_val_tiles": len(steep_val),
        "refiner_train_tiles": len(ref_train),
        "refiner_val_tiles": len(ref_val),
        "classifier_parameters": clf_info["parameters"],
        "refiner_parameters": ref_info["parameters"],
        "classifier_history": clf_info["history"],
        "refiner_history": ref_info["history"],
        "gate": asdict(gate),
    }
