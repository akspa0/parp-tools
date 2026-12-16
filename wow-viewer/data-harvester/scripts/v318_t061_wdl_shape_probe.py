"""T061 probe 2: is the dev WDL at matched blanks flat/NaN, and does the SHAPE
match the donor WDL after removing a constant Z offset?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "output" / "zarr" / "donor-archive"
REV = "01M9QRGXMW9T126DWCSXC910ZB"  # 3.0.1.8303
MATCHES = ROOT / "output" / "tmp" / "v318" / "minimap-donor-full" / "minimap-donor-match.parquet"
PAIRING = ROOT / "output" / "tmp" / "v317-real" / "pairing-fixed" / "pairing.parquet"


def main() -> int:
    matches = pq.read_table(MATCHES).to_pylist()
    pairing = {
        (r["tile_x"], r["tile_y"]): r
        for r in pq.read_table(PAIRING).to_pylist()
    }
    top = [m for m in matches if m["rank"] == 1 and m["corr"] >= 0.8]
    blanks = [m for m in top if not pairing.get((m["tile_x"], m["tile_y"]), {}).get("has_real_terrain", True)]

    n_flat = n_nan = n_shaped = 0
    shape_rows: list[tuple[float, str, str, str, float]] = []
    for m in blanks:
        r = pairing[(m["tile_x"], m["tile_y"])]
        to = np.asarray(r["wdl_outer_17"], dtype=np.float64).reshape(-1)
        ti = np.asarray(r["wdl_inner_16"], dtype=np.float64).reshape(-1)
        t = np.concatenate([to, ti])
        if np.isnan(t).any():
            n_nan += 1
            continue
        if float(t.max() - t.min()) < 0.5:
            n_flat += 1
        else:
            n_shaped += 1

        mp, dx, dy = m["donor_map"], m["donor_tile_x"], m["donor_tile_y"]
        try:
            o = _read_signal(ARCHIVE, REV, mp, "wdl_outer_17", dx, dy)
            i = _read_signal(ARCHIVE, REV, mp, "wdl_inner_16", dx, dy)
        except Exception:
            o = i = None
        if o is None or i is None:
            continue
        d = np.concatenate([
            np.asarray(o, dtype=np.float64).reshape(-1),
            np.asarray(i, dtype=np.float64).reshape(-1),
        ])
        if np.isnan(d).any():
            continue
        shape_mae = float(np.abs((d - d.mean()) - (t - t.mean())).mean())
        offset = float(t.mean() - d.mean())
        shape_rows.append((shape_mae, f"{m['tile_x']}_{m['tile_y']}", mp, f"{dx}_{dy}", offset))

    print(f"blank rank-1 matches: {len(blanks)}")
    print(f"dev WDL at blanks: NaN {n_nan}, flat {n_flat}, shaped {n_shaped}")
    shape_rows.sort()
    print(f"shape MAE (offset removed) over {len(shape_rows)} comparable: "
          f"min {shape_rows[0][0]:.3f} / median {shape_rows[len(shape_rows)//2][0]:.3f} / max {shape_rows[-1][0]:.3f}")
    exact = sum(1 for r in shape_rows if r[0] < 0.5)
    print(f"shape-exact (<0.5 yd): {exact}/{len(shape_rows)}")
    print("best 10 (shape_mae, dev tile, donor map, donor tile, z_offset):")
    for row in shape_rows[:10]:
        print("  ", (round(row[0], 3), row[1], row[2], row[3], round(row[4], 2)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
