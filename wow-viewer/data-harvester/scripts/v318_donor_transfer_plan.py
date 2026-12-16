"""Build the T061 whole-tile donor transfer plan (Spec 318).

Input: the tile-level minimap-donor match parquet (rank-1, corr >= threshold),
the pairing-fixed ledger (blank = not has_real_terrain), and the 3.0.1 zarr
WDL signals (evidence only, not a gate).

Output: a JSON plan consumed by the C# `development-donor-tile-transfer` verb:
one row per matched blank dev tile with the 3.0.1 donor map/tile to copy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402


def wdl_stats(values) -> dict:
    flat = [float(v) for v in values]
    import math

    if any(math.isnan(v) for v in flat):
        return {"state": "nan", "mean": None, "span": None}
    span = max(flat) - min(flat)
    return {
        "state": "flat" if span < 0.5 else "shaped",
        "mean": sum(flat) / len(flat),
        "span": span,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--pairing", type=Path, required=True)
    parser.add_argument("--zarr-archive", type=Path, required=True)
    parser.add_argument("--zarr-rev", default="01M9QRGXMW9T126DWCSXC910ZB")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-corr", type=float, default=0.8)
    args = parser.parse_args()

    matches = pq.read_table(args.matches).to_pylist()
    pairing = {
        (int(r["tile_x"]), int(r["tile_y"])): r
        for r in pq.read_table(args.pairing).to_pylist()
    }

    rows = []
    skipped_real = 0
    for m in matches:
        if m["rank"] != 1 or m["corr"] < args.min_corr:
            continue
        key = (int(m["tile_x"]), int(m["tile_y"]))
        r = pairing.get(key)
        if r is None:
            continue
        if r["has_real_terrain"]:
            skipped_real += 1
            continue

        donor_wdl = None
        try:
            o = _read_signal(args.zarr_archive, args.zarr_rev, m["donor_map"], "wdl_outer_17", m["donor_tile_x"], m["donor_tile_y"])
            i = _read_signal(args.zarr_archive, args.zarr_rev, m["donor_map"], "wdl_inner_16", m["donor_tile_x"], m["donor_tile_y"])
        except Exception:
            o = i = None
        if o is not None and i is not None:
            import numpy as np

            of = np.asarray(o, dtype=np.float64).reshape(-1)
            ifl = np.asarray(i, dtype=np.float64).reshape(-1)
            donor_wdl = {
                "outer_mean": float(of.mean()),
                "inner_mean": float(ifl.mean()),
            }

        tw = wdl_stats(r["wdl_outer_17"]) if r["wdl_outer_17"] is not None else {"state": "missing", "mean": None, "span": None}
        rows.append(
            {
                "tile_x": m["tile_x"],
                "tile_y": m["tile_y"],
                "donor_map": m["donor_map"],
                "donor_tile_x": m["donor_tile_x"],
                "donor_tile_y": m["donor_tile_y"],
                "corr": round(float(m["corr"]), 4),
                "offset_x": int(m["offset_x"]),
                "offset_y": int(m["offset_y"]),
                "dev_wdl": tw,
                "donor_wdl_3_0_1": donor_wdl,
            }
        )

    rows.sort(key=lambda r: (r["tile_y"], r["tile_x"]))
    plan = {
        "spec": "318-wdl-refiner-v7",
        "task": "T061 whole-tile donor transfer",
        "donor_build": "3.0.1 (zarr rev 01M9QRGXMW9T126DWCSXC910ZB / staged clients)",
        "min_corr": args.min_corr,
        "pairing": str(args.pairing),
        "tiles": rows,
        "summary": {
            "transfer_rows": len(rows),
            "skipped_real_terrain": skipped_real,
            "donor_maps": sorted({r["donor_map"] for r in rows}),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2))
    print(f"plan rows: {len(rows)} (skipped real-terrain: {skipped_real})")
    print(f"donor maps: {len(plan['summary']['donor_maps'])}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
