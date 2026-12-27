"""Spec 325 Wayfinder T1: does the raw DXT1 endpoint field carry WDL signal decoded RGB loses?

Reads the 64x64 endpoint-pair NPZ files produced at the frozen no-wdl-v1 benchmark paths
(`dxt1_endpoints/<stem>.npz`), downsamples them to the 17x17 WDL lattice, and measures
per-tile Pearson correlation against real `h_wdl_257.npy` against the grayscale luma17
baseline (|r| = 0.3866 from the no-WDL hole receipt), with shuffled and wrong-tile controls
and a leak-free train/val ridge fusion test.

No datastores, no GPU, no client MPQ reads in this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

FEATURES = (
    "luma",
    "contrast",
    "c0_luma",
    "c1_luma",
    "signed_endpoint_luma",
    "index_entropy",
    "luma_hp",
    "contrast_hp",
)
_IDX_64_TO_17 = np.rint(np.linspace(0, 63, 17)).astype(int)
_IDX_256_TO_17 = np.rint(np.linspace(0, 255, 17)).astype(int)


def downsample_64_to_17(field: np.ndarray) -> np.ndarray:
    """Align-corners sample of a 64x64 block field onto the 17x17 WDL lattice."""
    arr = np.asarray(field, dtype=np.float32)
    if arr.shape != (64, 64):
        raise ValueError(f"expected (64, 64) endpoint field, got {arr.shape}")
    return arr[_IDX_64_TO_17[:, None], _IDX_64_TO_17[None, :]]


def _luma_from_rgb(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def luma17_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Grayscale luma17 baseline from a 256x256 minimap RGB image."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.shape != (256, 256, 3):
        raise ValueError(f"expected (256, 256, 3) minimap RGB, got {arr.shape}")
    gray = _luma_from_rgb(arr) / 255.0
    return gray[_IDX_256_TO_17[:, None], _IDX_256_TO_17[None, :]]


def _expand_rgb565(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.uint16)
    r = ((c >> 11) & 0x1F).astype(np.float32)
    g = ((c >> 5) & 0x3F).astype(np.float32)
    b = (c & 0x1F).astype(np.float32)
    r = ((r * 8.0) + (r / 4.0)) / 255.0
    g = ((g * 4.0) + (g / 16.0)) / 255.0
    b = ((b * 8.0) + (b / 4.0)) / 255.0
    return np.stack([r, g, b], axis=-1)


def endpoint_luma(c0: np.ndarray, c1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode RGB565 endpoint pairs to normalized grayscale luma."""
    return _luma_from_rgb(_expand_rgb565(c0)), _luma_from_rgb(_expand_rgb565(c1))


def load_endpoint_field(path: Path) -> dict[str, np.ndarray]:
    """Load and validate one frozen endpoint NPZ file."""
    with np.load(path, allow_pickle=False) as data:
        field = {key: np.asarray(data[key]) for key in ("c0", "c1", "contrast", "index_entropy")}
    for key, arr in field.items():
        if arr.shape != (64, 64):
            raise ValueError(f"{path}: {key} has shape {arr.shape}, expected (64, 64)")
    return field


def highpass_3x3(field: np.ndarray) -> np.ndarray:
    """Subtract a 3x3 edge-replicated box mean (detail-scale signal)."""
    padded = np.pad(np.asarray(field, dtype=np.float32), 1, mode="edge")
    mean = sum(
        padded[dy : dy + field.shape[0], dx : dx + field.shape[1]]
        for dy in range(3)
        for dx in range(3)
    ) / 9.0
    return field - mean


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2 or x.std() < 1e-8 or y.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _aggregate(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_r": float(arr.mean()) if arr.size else 0.0,
        "mean_abs_r": float(np.abs(arr).mean()) if arr.size else 0.0,
        "median_abs_r": float(np.median(np.abs(arr))) if arr.size else 0.0,
        "frac_r_lt_minus_half": float((arr < -0.5).mean()) if arr.size else 0.0,
        "frac_r_gt_half": float((arr > 0.5).mean()) if arr.size else 0.0,
        "frac_abs_r_gt_half": float((np.abs(arr) > 0.5).mean()) if arr.size else 0.0,
    }


def _ridge_fit_predict(
    train_features: list[np.ndarray],
    train_targets: list[np.ndarray],
    val_features: list[np.ndarray],
    val_targets: list[np.ndarray],
) -> float:
    y = np.concatenate([t.ravel() for t in train_targets], axis=0).astype(np.float64)
    n_features = len(train_features[0])
    columns = [
        np.concatenate([feats[k].ravel() for feats in train_features], axis=0).astype(np.float64)
        for k in range(n_features)
    ]
    design = np.stack([np.ones_like(y), *columns], axis=1)
    reg = np.eye(design.shape[1], dtype=np.float64) * 1e-3
    reg[0, 0] = 0.0  # do not regularize the intercept
    weights = np.linalg.solve(design.T @ design + reg, design.T @ y)
    preds = [
        weights[0] + sum(w * f.ravel() for w, f in zip(weights[1:], vf, strict=True))
        for vf in val_features
    ]
    return float(np.mean([pearson(p, t) for p, t in zip(preds, val_targets, strict=True)]))


def measure_endpoint_signal(benchmark_dir: Path, guide_root: Path) -> dict[str, Any]:
    """Measure endpoint-field vs luma17 correlation with WDL17 on the frozen benchmark."""
    manifest = json.loads((benchmark_dir / "manifest.json").read_text(encoding="utf-8"))
    tiles = [t for t in manifest["tiles"] if t.get("dxt1_endpoint_file") and not t.get("is_blank_minimap", False)]
    tiles.sort(key=lambda t: t["stem"])

    per_tile: dict[str, dict[str, float]] = {}
    wdl_by_stem: dict[str, np.ndarray] = {}
    feat_by_stem: dict[str, dict[str, np.ndarray]] = {}
    skipped: list[dict[str, str]] = []

    for row in tiles:
        stem = row["stem"]
        ep_path = benchmark_dir / row["dxt1_endpoint_file"]
        wdl_path = guide_root / row["guide_dir"] / "h_wdl_257.npy"
        rgb_path = guide_root / row["guide_dir"] / "i_real.png"
        if not (ep_path.is_file() and wdl_path.is_file() and rgb_path.is_file()):
            skipped.append({"stem": stem, "reason": "missing_input"})
            continue
        wdl = np.load(wdl_path).astype(np.float32)
        if wdl.shape != (257, 257) or float(wdl.std()) < 1e-3:
            skipped.append({"stem": stem, "reason": "flat_or_invalid_wdl"})
            continue
        wdl17 = wdl[::16, ::16]
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        luma17 = luma17_from_rgb(rgb)
        field = load_endpoint_field(ep_path)
        c0_17 = downsample_64_to_17(field["c0"])
        c1_17 = downsample_64_to_17(field["c1"])
        c0_l, c1_l = endpoint_luma(c0_17, c1_17)
        contrast17 = downsample_64_to_17(field["contrast"])
        entropy17 = downsample_64_to_17(field["index_entropy"])
        feats = {
            "luma": luma17,
            "contrast": contrast17,
            "c0_luma": c0_l,
            "c1_luma": c1_l,
            "signed_endpoint_luma": c0_l - c1_l,
            "index_entropy": entropy17,
            "luma_hp": highpass_3x3(luma17),
            "contrast_hp": highpass_3x3(contrast17),
        }
        feat_by_stem[stem] = feats
        wdl_by_stem[stem] = wdl17
        per_tile[stem] = {name: pearson(f, wdl17) for name, f in feats.items()}

    stems = sorted(per_tile)
    features = {name: _aggregate([per_tile[s][name] for s in stems]) for name in FEATURES}

    rng = np.random.default_rng(325)
    controls: dict[str, dict[str, float]] = {}
    for name in ("luma", "contrast"):
        shuffled = [pearson(feat_by_stem[s][name], rng.permutation(wdl_by_stem[s])) for s in stems]
        wrong = [
            pearson(feat_by_stem[s][name], wdl_by_stem[stems[(i + 1) % len(stems)]])
            for i, s in enumerate(stems)
        ]
        controls[f"{name}_shuffled"] = _aggregate(shuffled)
        controls[f"{name}_wrong_tile"] = _aggregate(wrong)

    split_by_stem = {t["stem"]: t.get("split", "train") for t in tiles}
    train_stems = [s for s in stems if split_by_stem.get(s) == "train"]
    val_stems = [s for s in stems if split_by_stem.get(s) == "val"]
    fusion: dict[str, Any] = {"train_tiles": len(train_stems), "val_tiles": len(val_stems)}
    if train_stems and val_stems:
        tr_y = [wdl_by_stem[s] for s in train_stems]
        va_y = [wdl_by_stem[s] for s in val_stems]
        r_luma = _ridge_fit_predict(
            [[feat_by_stem[s]["luma"]] for s in train_stems],
            tr_y,
            [[feat_by_stem[s]["luma"]] for s in val_stems],
            va_y,
        )
        r_both = _ridge_fit_predict(
            [[feat_by_stem[s]["luma"], feat_by_stem[s]["contrast"]] for s in train_stems],
            tr_y,
            [[feat_by_stem[s]["luma"], feat_by_stem[s]["contrast"]] for s in val_stems],
            va_y,
        )
        r_entropy = _ridge_fit_predict(
            [[feat_by_stem[s]["luma"], feat_by_stem[s]["index_entropy"]] for s in train_stems],
            tr_y,
            [[feat_by_stem[s]["luma"], feat_by_stem[s]["index_entropy"]] for s in val_stems],
            va_y,
        )
        fusion = {
            "train_tiles": len(train_stems),
            "val_tiles": len(val_stems),
            "val_r_luma_only": r_luma,
            "val_r_luma_plus_contrast": r_both,
            "val_r_luma_plus_entropy": r_entropy,
            "contrast_gain_abs_r": abs(r_both) - abs(r_luma),
            "entropy_gain_abs_r": abs(r_entropy) - abs(r_luma),
        }

    strong = [s for s in stems if abs(per_tile[s]["luma"]) > 0.5]
    sign_flip_frac = (
        float(np.mean([per_tile[s]["luma"] * per_tile[s]["contrast"] < 0 for s in strong]))
        if strong
        else 0.0
    )
    answer = {
        "contrast_improves_abs_r": bool(
            features["contrast"]["mean_abs_r"] > features["luma"]["mean_abs_r"]
            or fusion.get("contrast_gain_abs_r", 0.0) > 0.0
        ),
        "resolves_sign_inversion": bool(strong) and sign_flip_frac >= 0.5,
        "sign_flip_frac_on_strong_luma_tiles": sign_flip_frac,
        "r_luma_vs_r_contrast": pearson(
            [per_tile[s]["luma"] for s in stems], [per_tile[s]["contrast"] for s in stems]
        ),
    }

    return {
        "version": "no-wdl-v1",
        "counts": {"requested": len(tiles), "measured": len(stems), "skipped": len(skipped)},
        "skipped": skipped,
        "features": features,
        "controls": controls,
        "fusion": fusion,
        "answer": answer,
        "per_tile": per_tile,
    }
