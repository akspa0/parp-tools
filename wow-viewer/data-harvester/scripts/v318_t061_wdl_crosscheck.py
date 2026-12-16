"""T061 pre-check: do the matched blank dev tiles' WDL match the 3.0.1 donor WDL?

If the dev WDL lattice at a matched blank tile equals the donor tile's WDL (same
era, same lattice), the donor ADT can be transferred byte-exact with no Z fit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

ARCHIVE = Path(__file__).resolve().parents[2] / "output" / "zarr" / "donor-archive"
REV = "01M9QRGXMW9T126DWCSXC910ZB"  # 3.0.1.8303
MATCHES = Path(__file__).resolve().parents[2] / "output" / "tmp" / "v318" / "minimap-donor-full" / "minimap-donor-match.parquet"
PAIRING = Path(__file__).resolve().parents[2] / "output" / "tmp" / "v317-real" / "pairing-fixed" / "pairing.parquet"


def main() -> int:
    matches = pq.read_table(MATCHES).to_pylist()
    pairing = {
        (r["tile_x"], r["tile_y"]): r
        for r in pq.read_table(PAIRING).to_pylist()
    }
    top = [m for m in matches if m["rank"] == 1 and m["corr"] >= 0.8]
    blanks = [m for m in top if not pairing.get((m["tile_x"], m["tile_y"]), {}).get("has_real_terrain", True)]
    print(f"blank rank-1 matches: {len(blanks)}")

    n_avail = n_miss = 0
    rows: list[tuple[float, str, str, str, float]] = []
    for m in blanks:
        mp, dx, dy = m["donor_map"], m["donor_tile_x"], m["donor_tile_y"]
        try:
            o = _read_signal(ARCHIVE, REV, mp, "wdl_outer_17", dx, dy)
            i = _read_signal(ARCHIVE, REV, mp, "wdl_inner_16", dx, dy)
        except Exception:
            o = i = None
        r = pairing[(m["tile_x"], m["tile_y"])]
        if o is None or i is None:
            n_miss += 1
            continue
        n_avail += 1
        do = np.asarray(o, dtype=np.float64).reshape(-1)
        di = np.asarray(i, dtype=np.float64).reshape(-1)
        to = np.asarray(r["wdl_outer_17"], dtype=np.float64)
        ti = np.asarray(r["wdl_inner_16"], dtype=np.float64)
        mae = float((np.abs(do - to).mean() + np.abs(di - ti).mean()) / 2)
        rows.append((mae, f"{m['tile_x']}_{m['tile_y']}", mp, f"{dx}_{dy}", m["corr"]))

    rows.sort()
    print(f"donor WDL available in 3.0.1 zarr: {n_avail}, missing: {n_miss}")
    if rows:
        print(f"wdl mae min/median/max: {rows[0][0]:.3f} / {rows[len(rows)//2][0]:.3f} / {rows[-1][0]:.3f}")
        exact = sum(1 for r in rows if r[0] < 0.01)
        print(f"exact (<0.01 yd): {exact}/{len(rows)}")
        print("best 8:")
        for row in rows[:8]:
            print("  ", row)
        print("worst 8:")
        for row in rows[-8:]:
            print("  ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
