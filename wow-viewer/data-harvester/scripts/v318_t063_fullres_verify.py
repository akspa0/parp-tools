"""T063 fix: full-resolution verification of the rank-1 minimap matches.

32x32 correlation lets generic donor tiles (uniform grass/dirt) match many dev
tiles at corr >= 0.8 — the operator saw this as "some tiles right, neighbours
wrong". This script recomputes the correlation at the full 256x256 resolution
for every rank-1 blank match and writes a verified transfer plan.

Donor minimap sources:
- 3.3.5 donors: the full extraction under output/tmp/v318/minimaps-335-full/<Map>/
- 0.5.3 zarr donors: minimap_rgb from the zarr archive (map label `<Map>@<rev>`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def full_res_corr(a: Image.Image, b: Image.Image) -> float:
    if a.size != (256, 256):
        a = a.resize((256, 256))
    if b.size != (256, 256):
        b = b.resize((256, 256))
    va = np.asarray(a.convert("RGB"), dtype=np.float64).reshape(-1)
    vb = np.asarray(b.convert("RGB"), dtype=np.float64).reshape(-1)
    va -= va.mean()
    vb -= vb.mean()
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na <= 0 or nb <= 0:
        return 0.0
    return float(va @ vb / (na * nb))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=ROOT / "output/tmp/v318/minimap-donor-full/minimap-donor-match.parquet")
    parser.add_argument("--pairing", type=Path, default=ROOT / "output/tmp/v317-real/pairing-fixed/pairing.parquet")
    parser.add_argument("--donor-root", type=Path, default=ROOT / "output/tmp/v318/minimaps-335-full")
    parser.add_argument("--zarr-archive", type=Path, default=ROOT / "output/zarr/donor-archive")
    parser.add_argument("--zarr-rev", default="01M9Q6PN7KG4SZ52Q2EQY2XEXE")
    parser.add_argument("--min-corr", type=float, default=0.8)
    parser.add_argument("--full-res-threshold", type=float, default=0.95)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    matches = pq.read_table(args.matches).to_pylist()
    pairing = {
        (int(r["tile_x"]), int(r["tile_y"])): r
        for r in pq.read_table(args.pairing).to_pylist()
    }

    rows = []
    for m in matches:
        if m["rank"] != 1 or m["corr"] < args.min_corr:
            continue
        key = (int(m["tile_x"]), int(m["tile_y"]))
        r = pairing.get(key)
        if r is None or r["has_real_terrain"]:
            continue

        dev_png = MINIMAPS_DEV = ROOT / "output/tmp/v317-real/minimaps-fixed" / f"development_{m['tile_x']}_{m['tile_y']}.png"
        if not dev_png.exists():
            continue
        dev_img = Image.open(dev_png)

        donor_map = m["donor_map"]
        donor_png = None
        if "@0" in donor_map or "@01" in donor_map:
            map_name, rev = donor_map.split("@", 1)
            try:
                sig = _read_signal(args.zarr_archive, rev, map_name, "minimap_rgb", m["donor_tile_x"], m["donor_tile_y"])
            except Exception:
                sig = None
            if sig is not None:
                arr = np.asarray(sig, dtype=np.float32)
                arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6) * 255.0
                donor_png = Image.fromarray(arr.astype(np.uint8))
                source = f"zarr:{rev}"
        else:
            candidate = args.donor_root / donor_map / f"{donor_map}_{m['donor_tile_x']}_{m['donor_tile_y']}.png"
            if candidate.exists():
                donor_png = Image.open(candidate)
                source = "335-full"

        if donor_png is None:
            rows.append({
                "tile_x": m["tile_x"], "tile_y": m["tile_y"],
                "donor_map": donor_map, "donor_tile_x": m["donor_tile_x"], "donor_tile_y": m["donor_tile_y"],
                "corr_32": round(float(m["corr"]), 4), "corr_full": None,
                "verified": False, "reason": "donor minimap unavailable", "source": None,
            })
            continue

        corr_full = full_res_corr(dev_img, donor_png)
        rows.append({
            "tile_x": m["tile_x"], "tile_y": m["tile_y"],
            "donor_map": donor_map, "donor_tile_x": m["donor_tile_x"], "donor_tile_y": m["donor_tile_y"],
            "corr_32": round(float(m["corr"]), 4), "corr_full": round(corr_full, 4),
            "verified": corr_full >= args.full_res_threshold,
            "reason": None if corr_full >= args.full_res_threshold else "full-res corr below threshold",
            "source": source,
        })

    verified = [r for r in rows if r["verified"]]
    rejected = [r for r in rows if not r["verified"]]
    verified.sort(key=lambda r: (r["tile_y"], r["tile_x"]))
    plan = {
        "spec": "318-wdl-refiner-v7",
        "task": "T061 whole-tile donor transfer (full-res verified)",
        "donor_build": "3.0.1 (staged clients 8303/8334/8391)",
        "full_res_threshold": args.full_res_threshold,
        "tiles": [
            {
                "tile_x": r["tile_x"], "tile_y": r["tile_y"],
                "donor_map": r["donor_map"],
                "donor_tile_x": r["donor_tile_x"], "donor_tile_y": r["donor_tile_y"],
                "corr": r["corr_full"],
                "offset_x": r["tile_x"] - r["donor_tile_x"],
                "offset_y": r["tile_y"] - r["donor_tile_y"],
            }
            for r in verified
        ],
        "summary": {
            "candidates": len(rows),
            "verified": len(verified),
            "rejected": len(rejected),
            "rejected_by_reason": {
                reason: sum(1 for r in rejected if r["reason"] == reason)
                for reason in sorted({r["reason"] for r in rejected})
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2))

    corr_full_values = sorted(r["corr_full"] for r in rows if r["corr_full"] is not None)
    if corr_full_values:
        import statistics
        print(f"candidates: {len(rows)}; verified: {len(verified)}; rejected: {len(rejected)}")
        print(f"full-res corr: min {corr_full_values[0]:.4f} / median {statistics.median(corr_full_values):.4f} / max {corr_full_values[-1]:.4f}")
        buckets = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 1.01]
        for lo, hi in zip(buckets, buckets[1:]):
            n = sum(1 for v in corr_full_values if lo <= v < hi)
            print(f"  [{lo:.2f},{hi:.2f}): {n}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())