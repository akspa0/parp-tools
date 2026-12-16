"""T061 probe: reconcile blank counts and inspect the 3.0.1 zarr signal layout."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "output" / "zarr" / "donor-archive"
REV = "01M9QRGXMW9T126DWCSXC910ZB"
MATCHES = ROOT / "output" / "tmp" / "v318" / "minimap-donor-full" / "minimap-donor-match.parquet"
PAIRING = ROOT / "output" / "tmp" / "v317-real" / "pairing-fixed" / "pairing.parquet"


def main() -> int:
    matches = pq.read_table(MATCHES).to_pylist()
    pairing = {
        (r["tile_x"], r["tile_y"]): r
        for r in pq.read_table(PAIRING).to_pylist()
    }
    print("pairing rows:", len(pairing))
    print("has_real_terrain distribution:", Counter(r["has_real_terrain"] for r in pairing.values()))

    top = [m for m in matches if m["rank"] == 1 and m["corr"] >= 0.8]
    print("rank-1 corr>=0.8:", len(top))
    states = Counter()
    for m in top:
        r = pairing.get((m["tile_x"], m["tile_y"]))
        if r is None:
            states["missing-from-pairing"] += 1
        else:
            states["blank" if not r["has_real_terrain"] else "real"] += 1
    print("rank-1 states:", dict(states))

    all326 = [m for m in matches if m["corr"] >= 0.8]
    states2 = Counter()
    for m in all326:
        r = pairing.get((m["tile_x"], m["tile_y"]))
        if r is None:
            states2["missing-from-pairing"] += 1
        else:
            states2["blank" if not r["has_real_terrain"] else "real"] += 1
    print("all-rank states:", dict(states2))

    # zarr layout probe for one donor map used by a blank match
    blank = [m for m in top if pairing.get((m["tile_x"], m["tile_y"])) and not pairing[(m["tile_x"], m["tile_y"])]["has_real_terrain"]]
    if blank:
        m = blank[0]
        mp = m["donor_map"]
        sig = ARCHIVE / "revisions" / REV / "signals" / mp
        print("probe map:", mp, "exists:", sig.exists())
        if sig.exists():
            kinds = sorted(p.name for p in sig.iterdir() if p.is_dir())
            print("signal kinds:", kinds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
