"""Can the minimap predict terrain height? Deterministic least-squares baseline.

Loads the harvested development elevation corpus (rgb 256x256, z 257x257), builds per-pixel
features from the minimap (luminance, gradient, local variance, RGB), fits a linear model on a
train split, and reports the error on a held-out split against a mean-height baseline.

No training framework, no GPU: a closed-form least-squares fit, reproducible with a fixed seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "output" / "datasets" / "development_elevation_corpus.npz"


def features(rgb: np.ndarray) -> np.ndarray:
    """Return an (N, F) feature matrix for a 256x256x3 minimap."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gy, gx = np.gradient(lum)
    grad = np.sqrt(gx * gx + gy * gy)

    # 5x5 local variance of luminance.
    k = 5
    pad = k // 2
    p = np.pad(lum, pad, mode="edge")
    mean = np.zeros_like(lum)
    mean_sq = np.zeros_like(lum)
    for dy in range(k):
        for dx in range(k):
            win = p[dy : dy + lum.shape[0], dx : dx + lum.shape[1]]
            mean += win
            mean_sq += win * win
    mean /= k * k
    mean_sq /= k * k
    var = np.maximum(mean_sq - mean * mean, 0.0)

    feats = np.stack([lum, grad, var, r, g, b, np.ones_like(lum)], axis=-1)
    return feats.reshape(-1, feats.shape[-1])


def target(z: np.ndarray) -> np.ndarray:
    """Downsample the 257x257 height to 256x256 by 2x2 mean of the first 256 rows/cols."""
    return z[:256, :256].reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    with np.load(args.corpus, allow_pickle=True) as data:
        items = list(data["train"]) + list(data["val"])

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(items))
    split = int(len(items) * 0.8)
    train_idx, test_idx = order[:split], order[split:]

    def build(indices):
        xs, ys = [], []
        for i in indices:
            item = items[i]
            xs.append(features(item["rgb"].astype(np.float32)))
            ys.append(target(item["z"].astype(np.float32)))
        return np.concatenate(xs), np.concatenate(ys)

    xtr, ytr = build(train_idx)
    xte, yte = build(test_idx)

    # Closed-form least squares with a small ridge term.
    lam = 1e-3
    ata = xtr.T @ xtr + lam * np.eye(xtr.shape[1])
    atb = xtr.T @ ytr
    w = np.linalg.solve(ata, atb)

    pred = xte @ w
    err = np.abs(pred - yte)
    baseline = np.abs(ytr.mean() - yte)
    corr = float(np.corrcoef(pred, yte)[0, 1]) if pred.std() > 0 and yte.std() > 0 else 0.0

    print(f"tiles: {len(items)} (train {len(train_idx)}, test {len(test_idx)})")
    print(f"pixels: train {len(ytr)}, test {len(yte)}")
    print(f"weights: {np.round(w, 4).tolist()}")
    print(f"test mean |dZ|: {err.mean():.3f} yd")
    print(f"test median |dZ|: {np.median(err):.3f} yd")
    print(f"test p90 |dZ|: {np.percentile(err, 90):.3f} yd")
    print(f"test correlation: {corr:.4f}")
    print(f"mean-height baseline |dZ|: {baseline.mean():.3f} yd")
    print(f"improvement over baseline: {baseline.mean() - err.mean():.3f} yd")


if __name__ == "__main__":
    main()
