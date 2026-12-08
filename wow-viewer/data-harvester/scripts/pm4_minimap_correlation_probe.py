"""Read-only correlation probe: harvested minimap/height vs real PM4 collision geometry.

Joins the harvested development elevation corpus (rgb 256x256, z 257x257) to real PM4
files by tile stem. Rasterizes PM4 MSVT collision vertices directly into a 256x256 mask
(no KD-tree clustering — that is O(n^2) and explodes on large tiles), then measures:

  Q1  Does the PM4 collision mask overlap minimap "object-looking" pixels (high local
      luminance gradient) more than shuffled / wrong-tile controls?
  Q2  Does excluding PM4-masked pixels change the correlation between minimap luminance
      gradient and ground-truth height gradient?

No training, no GPU, no writes outside output/tmp. All numbers measured from real fixtures.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "output" / "datasets" / "development_elevation_corpus.npz"
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
TILE_WORLD_SIZE = 533.33333


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(field)
    return np.sqrt(gx * gx + gy * gy)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel(), b.ravel()
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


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


def rasterize_msvt(path: Path, tile_x: int, tile_y: int) -> np.ndarray:
    """Rasterize PM4 MSVT collision vertices into a 256x256 occupancy mask."""
    mask = np.zeros((256, 256), dtype=bool)
    chunks = read_pm4_chunks(path)
    if "MSVT" not in chunks:
        return mask
    off, size = chunks["MSVT"]
    if size < 12:
        return mask
    data = path.read_bytes()
    verts = np.frombuffer(data[off : off + size], dtype=np.float32).reshape(-1, 3)
    if verts.size == 0:
        return mask
    x_origin = tile_y * TILE_WORLD_SIZE
    y_origin = tile_x * TILE_WORLD_SIZE
    px = np.clip(((verts[:, 0] - x_origin) / TILE_WORLD_SIZE * 256.0).astype(int), 0, 255)
    py = np.clip(((verts[:, 1] - y_origin) / TILE_WORLD_SIZE * 256.0).astype(int), 0, 255)
    mask[py, px] = True
    return mask


def shuffled_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flat = mask.ravel().copy()
    rng.shuffle(flat)
    return flat.reshape(mask.shape)


def run(limit: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with np.load(CORPUS, allow_pickle=True) as data:
        items = list(data["train"]) + list(data["val"])

    joined = 0
    q1_overlap: list[float] = []
    q1_shuffle: list[float] = []
    q1_wrong: list[float] = []
    q2_with: list[float] = []
    q2_without: list[float] = []
    q2_shuffle: list[float] = []
    q3_flat: list[float] = []
    q3_flat_shuffle: list[float] = []
    coverage: list[float] = []
    prev_mask: np.ndarray | None = None

    for item in items:
        if joined >= limit:
            break
        stem = str(item["stem"])
        pm4_path = PM4_DIR / f"{stem}.pm4"
        if not pm4_path.is_file():
            continue
        parts = stem.split("_")
        if len(parts) < 3 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        tile_x, tile_y = int(parts[-2]), int(parts[-1])

        mask = rasterize_msvt(pm4_path, tile_x, tile_y)
        if mask.sum() < 32:
            continue

        rgb = item["rgb"].astype(np.float32)
        z = item["z"].astype(np.float32)
        lum = luma(rgb)
        lum_grad = gradient_magnitude(lum)
        z_grad = gradient_magnitude(z[:256, :256])

        obj_pixels = lum_grad >= np.percentile(lum_grad, 90)
        overlap = float((mask & obj_pixels).sum()) / max(1, int(mask.sum()))
        shuf = shuffled_mask(mask, rng)
        q1_overlap.append(overlap)
        q1_shuffle.append(float((shuf & obj_pixels).sum()) / max(1, int(shuf.sum())))
        # Wrong-tile control: previous tile's mask against this tile's object pixels.
        if prev_mask is not None and prev_mask.sum() >= 32:
            q1_wrong.append(float((prev_mask & obj_pixels).sum()) / max(1, int(prev_mask.sum())))
        prev_mask = mask
        coverage.append(float(mask.mean()))

        keep = ~mask
        q2_with.append(pearson(lum_grad, z_grad))
        q2_without.append(pearson(lum_grad[keep], z_grad[keep]))
        keep_shuf = ~shuf
        q2_shuffle.append(pearson(lum_grad[keep_shuf], z_grad[keep_shuf]))

        # Q3: buildings flatten terrain -> PM4 footprint should sit on LOW height-gradient ground.
        flat_pixels = z_grad <= np.percentile(z_grad, 25)
        q3_flat.append(float((mask & flat_pixels).sum()) / max(1, int(mask.sum())))
        q3_flat_shuffle.append(float((shuf & flat_pixels).sum()) / max(1, int(shuf.sum())))
        joined += 1

    def stats(name: str, values: list[float]) -> None:
        if not values:
            print(f"{name}: n=0")
            return
        arr = np.asarray(values)
        print(f"{name}: n={len(arr)} mean={arr.mean():.4f} median={np.median(arr):.4f} "
              f"p10={np.percentile(arr, 10):.4f} p90={np.percentile(arr, 90):.4f}")

    print(f"joined tiles: {joined} (limit={limit}, seed={seed})")
    stats("pm4_mask_coverage", coverage)
    stats("Q1 pm4_mask overlap high-lum-gradient", q1_overlap)
    stats("Q1 shuffled-mask control", q1_shuffle)
    stats("Q1 wrong-tile control", q1_wrong)
    stats("Q2 corr(lum_grad, height_grad) all pixels", q2_with)
    stats("Q2 corr excluding PM4 mask", q2_without)
    stats("Q2 corr excluding shuffled mask", q2_shuffle)
    stats("Q3 pm4_mask overlap flat-ground (low height-grad)", q3_flat)
    stats("Q3 shuffled-mask control", q3_flat_shuffle)
    if q1_overlap and q1_shuffle:
        print(f"Q1 lift over shuffled: {np.mean(q1_overlap) - np.mean(q1_shuffle):+.4f}")
    if q1_overlap and q1_wrong:
        print(f"Q1 lift over wrong-tile: {np.mean(q1_overlap) - np.mean(q1_wrong):+.4f}")
    if q2_without and q2_with:
        print(f"Q2 delta (exclude PM4 - all): {np.mean(q2_without) - np.mean(q2_with):+.4f}")
    if q2_without and q2_shuffle:
        print(f"Q2 delta (exclude PM4 - exclude shuffled): {np.mean(q2_without) - np.mean(q2_shuffle):+.4f}")
    if q3_flat and q3_flat_shuffle:
        print(f"Q3 lift over shuffled: {np.mean(q3_flat) - np.mean(q3_flat_shuffle):+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    run(args.limit, args.seed)
