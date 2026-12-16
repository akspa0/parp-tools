"""T063 probe: are the dev minimaps in a 'same donor tile' run identical repeats?

If development_X_Y.png are mutually identical across a run that all matched ONE
donor tile, the dev map really is a repeated stamp and the transfer is correct.
If they differ, the matcher crowded out the true donor.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
MATCHES = ROOT / "output" / "tmp" / "v318" / "minimap-donor-full" / "minimap-donor-match.parquet"
MINIMAPS = ROOT / "output" / "tmp" / "v317-real" / "minimaps-fixed"
RUN1 = ROOT / "output" / "tmp" / "v318" / "donor-transfer" / "run1"


def main() -> int:
    matches = pq.read_table(MATCHES).to_pylist()
    best = {}
    for m in matches:
        if m["rank"] == 1 and m["corr"] >= 0.8:
            best[(m["tile_x"], m["tile_y"])] = m

    # group transferred tiles by (donor map, donor tile)
    groups = defaultdict(list)
    for (x, y), m in best.items():
        if (RUN1 / f"development_{x}_{y}.adt").exists():
            groups[(m["donor_map"], m["donor_tile_x"], m["donor_tile_y"])].append((x, y))

    repeated = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"donor tiles used by more than one dev tile: {len(repeated)}")
    for key, tiles in sorted(repeated.items(), key=lambda kv: -len(kv[1]))[:10]:
        hashes = {}
        for (x, y) in sorted(tiles):
            png = MINIMAPS / f"development_{x}_{y}.png"
            hashes[(x, y)] = hashlib.sha256(png.read_bytes()).hexdigest()[:12] if png.exists() else "MISSING"
        unique = len(set(hashes.values()))
        print(f"  {key[0]} {key[1]}_{key[2]} <- {len(tiles)} dev tiles; "
              f"distinct dev minimap hashes: {unique}")
        for tile, h in list(hashes.items())[:6]:
            print(f"    {tile[0]}_{tile[1]}: {h}")

    # rank-2/3 ambiguity for one run
    print("\nrank-2/3 for 5_33 (all matches):")
    for m in matches:
        if (m["tile_x"], m["tile_y"]) == (5, 33):
            print(f"  rank {m['rank']}: {m['donor_map']} {m['donor_tile_x']}_{m['donor_tile_y']} corr {m['corr']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())