"""Read-only probe: does PM4 MPRR steepness predict the WDL-prior residual?

Uses the harvested residual_elevation_corpus (z_init = coarse prior, z_gt = ground truth,
delta_z = z_gt - z_init) joined to real PM4 files. For each tile:

  - MPRR steep fraction (leaves with type 0x05) from the PM4 MPRR quadtree.
  - Residual magnitude |delta_z| and ground-truth relief (z_gt span).
  - Correlation of MPRR steep fraction with residual magnitude and relief.
  - Controls: shuffled steep fraction, wrong-tile steep fraction.

If MPRR steepness predicts where the prior is wrong, it is a usable refinement signal.
No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "output" / "datasets" / "residual_elevation_corpus.npz"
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


def mprr_steep_fraction(path: Path) -> float | None:
    """Fraction of MPRR leaf blocks whose node type is 0x05 (too steep)."""
    chunks = read_pm4_chunks(path)
    if "MPRR" not in chunks:
        return None
    off, size = chunks["MPRR"]
    if size < 16:
        return None
    data = path.read_bytes()
    block_count = size // 16
    if block_count == 0:
        return None
    types = np.frombuffer(data[off : off + block_count * 16], dtype=np.uint8).reshape(-1, 16)[:, 3]
    leaves = types[types != 0]
    if leaves.size == 0:
        return None
    return float((leaves == 0x05).sum()) / float(leaves.size)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run(limit: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with np.load(CORPUS, allow_pickle=True) as data:
        items = list(data["train"]) + list(data["val"])

    steep: list[float] = []
    resid: list[float] = []
    relief: list[float] = []
    relief_gap: list[float] = []
    joined = 0
    prev_steep: float | None = None
    wrong_pairs: list[tuple[float, float]] = []

    for item in items:
        if joined >= limit:
            break
        stem = str(item["stem"])
        pm4_path = PM4_DIR / f"{stem}.pm4"
        if not pm4_path.is_file():
            continue
        frac = mprr_steep_fraction(pm4_path)
        if frac is None:
            continue
        z_gt = item["z_gt"].astype(np.float32)
        z_init = item["z_init"].astype(np.float32)
        delta = item["delta_z"].astype(np.float32)
        gt_relief = float(z_gt.max() - z_gt.min())
        init_relief = float(z_init.max() - z_init.min())
        steep.append(frac)
        resid.append(float(np.mean(np.abs(delta))))
        relief.append(gt_relief)
        relief_gap.append(gt_relief - init_relief)
        if prev_steep is not None:
            wrong_pairs.append((prev_steep, float(np.mean(np.abs(delta)))))
        prev_steep = frac
        joined += 1

    s = np.asarray(steep)
    r = np.asarray(resid)
    rel = np.asarray(relief)
    gap = np.asarray(relief_gap)
    print(f"joined tiles: {joined} (limit={limit}, seed={seed})")
    print(f"mprr_steep_fraction: mean={s.mean():.4f} median={np.median(s):.4f} max={s.max():.4f}")
    print(f"residual |delta_z|: mean={r.mean():.3f} median={np.median(r):.3f} yd")
    print(f"ground-truth relief: mean={rel.mean():.3f} median={np.median(rel):.3f} yd")
    print(f"prior relief underestimate (gt-init): mean={gap.mean():.3f} median={np.median(gap):.3f} yd")
    print(f"corr(mprr_steep, residual):     {pearson(s, r):+.4f}")
    print(f"corr(mprr_steep, relief):       {pearson(s, rel):+.4f}")
    print(f"corr(mprr_steep, relief_gap):   {pearson(s, gap):+.4f}")
    print(f"corr(residual, relief):         {pearson(r, rel):+.4f}")
    print(f"corr(residual, relief_gap):     {pearson(r, gap):+.4f}")
    if wrong_pairs:
        ws = np.asarray([p[0] for p in wrong_pairs])
        wr = np.asarray([p[1] for p in wrong_pairs])
        print(f"wrong-tile corr(mprr_steep, residual): {pearson(ws, wr):+.4f}")
    shuf = s.copy()
    rng.shuffle(shuf)
    print(f"shuffled corr(mprr_steep, residual):   {pearson(shuf, r):+.4f}")
    print(f"shuffled corr(mprr_steep, relief_gap): {pearson(shuf, gap):+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    run(args.limit, args.seed)
