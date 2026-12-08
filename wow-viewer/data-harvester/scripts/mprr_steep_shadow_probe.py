"""Read-only probe: does MPRR 'steep' correlate with the minimap's terrain shadow?

Joins the harvested development elevation corpus (rgb 256x256) to real PM4 files by tile stem.
For each tile:
  - build the MPRR steep mask (leaf type 0x05) on the 512x512 grid, downsample to 256x256;
  - compute the minimap luminance (shadow = low luminance) and its gradient;
  - correlate steep with luminance (negative = steep is darker/shadowed) and luminance gradient.

Controls: shuffled steep mask (fixed seed), wrong-tile steep mask (previous tile).

No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "output" / "datasets" / "development_elevation_corpus.npz"
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"


def read_pm4_chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    chunks: dict[str, tuple[int, int]] = {}
    pos = 0
    total = len(data)
    while pos + 8 <= total:
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunks[magic] = (pos + 8, size)
        pos += 8 + size
    return chunks


def mprr_steep_mask_256(path: Path) -> np.ndarray | None:
    """Build a 256x256 steep mask from the MPRR quadtree (leaf type 0x05)."""
    chunks = read_pm4_chunks(path)
    if "MPRR" not in chunks:
        return None
    off, size = chunks["MPRR"]
    block_count = size // 16
    if block_count == 0:
        return None
    data = path.read_bytes()
    raw = np.frombuffer(data[off : off + block_count * 16], dtype=np.uint8).reshape(-1, 16)
    mask = np.zeros((512, 512), dtype=np.float32)
    any_leaf = False
    for row in raw:
        pair0_low, pair0_high, pair1_low, pair1_high = struct.unpack_from("<HHHH", row.tobytes(), 0)
        leaf_type = pair0_high >> 8
        if leaf_type == 0:
            continue
        any_leaf = True
        min_x, min_y, max_x, max_y = struct.unpack_from("<HHHH", row.tobytes(), 8)
        if max_x >= 512 or max_y >= 512 or min_x > max_x or min_y > max_y:
            continue
        if leaf_type == 0x05:
            mask[min_y : max_y + 1, min_x : max_x + 1] = 1.0
    if not any_leaf:
        return None
    # Downsample 512 -> 256 by 2x2 mean.
    return mask.reshape(256, 2, 256, 2).mean(axis=(1, 3))


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(field)
    return np.sqrt(gx * gx + gy * gy)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2:
        return 0.0
    xs, ys = float(x.std()), float(y.std())
    if not np.isfinite(xs) or not np.isfinite(ys) or xs < 1e-9 or ys < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def run(limit: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with np.load(CORPUS, allow_pickle=True) as data:
        items = list(data["train"]) + list(data["val"])

    steep_lum: list[float] = []
    steep_grad: list[float] = []
    shuf_lum: list[float] = []
    wrong_lum: list[float] = []
    steep_frac: list[float] = []
    lum_steep: list[float] = []
    lum_flat: list[float] = []
    lum_delta: list[float] = []
    joined = 0
    prev_mask: np.ndarray | None = None

    for item in items:
        if joined >= limit:
            break
        stem = str(item["stem"])
        pm4 = PM4_DIR / f"{stem}.pm4"
        if not pm4.is_file():
            continue
        mask = mprr_steep_mask_256(pm4)
        if mask is None or mask.sum() < 1:
            continue
        rgb = item["rgb"].astype(np.float32)
        lum = luma(rgb)
        lum_grad = gradient_magnitude(lum)

        steep_lum.append(pearson(mask, lum))
        steep_grad.append(pearson(mask, lum_grad))
        steep_frac.append(float(mask.mean()))

        # Direct contrast: mean minimap luminance on steep vs non-steep cells.
        steep_bool = mask > 0.5
        flat_bool = mask < 0.5
        if steep_bool.any() and flat_bool.any():
            ms = float(lum[steep_bool].mean())
            mf = float(lum[flat_bool].mean())
            lum_steep.append(ms)
            lum_flat.append(mf)
            lum_delta.append(ms - mf)

        shuf = mask.ravel().copy()
        rng.shuffle(shuf)
        shuf = shuf.reshape(mask.shape)
        shuf_lum.append(pearson(shuf, lum))
        if prev_mask is not None:
            wrong_lum.append(pearson(prev_mask, lum))
        prev_mask = mask
        joined += 1

    def stats(name: str, values: list[float]) -> None:
        if not values:
            print(f"{name}: n=0")
            return
        arr = np.asarray(values)
        print(f"{name}: n={len(arr)} mean={arr.mean():+.4f} median={np.median(arr):+.4f} "
              f"p10={np.percentile(arr, 10):+.4f} p90={np.percentile(arr, 90):+.4f}")

    print(f"joined tiles: {joined} (limit={limit}, seed={seed})")
    stats("mprr_steep_fraction", steep_frac)
    stats("corr(steep, minimap luminance)", steep_lum)
    stats("corr(steep, minimap luminance gradient)", steep_grad)
    stats("corr(shuffled steep, luminance)", shuf_lum)
    stats("corr(wrong-tile steep, luminance)", wrong_lum)
    stats("mean luminance on steep cells", lum_steep)
    stats("mean luminance on non-steep cells", lum_flat)
    stats("luminance delta (steep - non-steep)", lum_delta)
    if steep_lum and shuf_lum:
        print(f"lift over shuffled: {np.mean(steep_lum) - np.mean(shuf_lum):+.4f}")
    if steep_lum and wrong_lum:
        print(f"lift over wrong-tile: {np.mean(steep_lum) - np.mean(wrong_lum):+.4f}")
    if lum_delta:
        arr = np.asarray(lum_delta)
        print(f"tiles where steep is darker: {int((arr < 0).sum())}/{len(arr)} "
              f"({(arr < 0).mean():.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    run(args.limit, args.seed)
