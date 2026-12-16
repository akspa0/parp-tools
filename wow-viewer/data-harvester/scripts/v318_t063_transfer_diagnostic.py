"""T063 diagnostic: objects and neighbour consistency for the transferred tiles.

1. Objects — do the donor tiles carry MDDF/MODF placements, and did the byte copy
   keep them? (The zarr `mddf`/`modf` signals give the donor counts; the provenance
   CSV gives what was transferred.)
2. Neighbour consistency — for each transferred tile, do its matched 4-neighbours
   use the same donor map + offset? Inconsistent neighbours point at false-positive
   minimap matches inside copied regions.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "output" / "zarr" / "donor-archive"
REVS = ["01M9QRGXMW9T126DWCSXC910ZB", "01M9RAY7X5AE9RRR8CTEP8HMWA"]
RUN1 = ROOT / "output" / "tmp" / "v318" / "donor-transfer" / "run1"
MATCHES = ROOT / "output" / "tmp" / "v318" / "minimap-donor-full" / "minimap-donor-match.parquet"


def main() -> int:
    provenance = list(csv.DictReader((RUN1 / "donor-transfer-provenance.csv").open()))
    transferred = [r for r in provenance if r["status"] == "transferred"]
    print(f"transferred tiles: {len(transferred)}")

    # --- objects ---
    with_objects = 0
    total_mddf = total_modf = 0
    zero_object_tiles = []
    for row in transferred:
        dx, dy = int(row["donor_tile"].split("_")[0]), int(row["donor_tile"].split("_")[1])
        mddf = modf = None
        for rev in REVS:
            try:
                mddf = _read_signal(ARCHIVE, rev, row["donor_map"], "mddf", dx, dy)
                modf = _read_signal(ARCHIVE, rev, row["donor_map"], "modf", dx, dy)
                if mddf is not None or modf is not None:
                    break
            except Exception:
                continue
        n_mddf = len(mddf) if mddf else 0
        n_modf = len(modf) if modf else 0
        if n_mddf or n_modf:
            with_objects += 1
        total_mddf += n_mddf
        total_modf += n_modf
        if not (n_mddf or n_modf):
            zero_object_tiles.append(row["target_tile"])
    print(f"donor tiles with placements: {with_objects}/{len(transferred)} "
          f"(MDDF total {total_mddf}, MODF total {total_modf})")
    print(f"donor tiles with NO placements: {len(zero_object_tiles)}")

    # --- neighbour consistency ---
    matches = pq.read_table(MATCHES).to_pylist()
    best = {}
    for m in matches:
        if m["rank"] == 1 and m["corr"] >= 0.8:
            best[(m["tile_x"], m["tile_y"])] = m
    transferred_set = {(int(r["target_tile"].split("_")[0]), int(r["target_tile"].split("_")[1])) for r in transferred}

    consistent = inconsistent = no_matched_neighbour = 0
    inconsistent_rows = []
    for (x, y) in sorted(transferred_set):
        m = best[(x, y)]
        neighbours = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
        matched_neighbours = [n for n in neighbours if n in best and n in transferred_set]
        if not matched_neighbours:
            no_matched_neighbour += 1
            continue
        # A copied region keeps the donor tile lattice: neighbour n must map to
        # donor_tile(m) + (n - tile) in the SAME donor map.
        same = 0
        for n in matched_neighbours:
            expect_dx = m["donor_tile_x"] + (n[0] - x)
            expect_dy = m["donor_tile_y"] + (n[1] - y)
            bn = best[n]
            if bn["donor_map"] == m["donor_map"] and (bn["donor_tile_x"], bn["donor_tile_y"]) == (expect_dx, expect_dy):
                same += 1
        if same == len(matched_neighbours):
            consistent += 1
        else:
            inconsistent += 1
            if len(inconsistent_rows) < 20:
                detail = ", ".join(
                    f"{n[0]}_{n[1]}->{best[n]['donor_map']} {best[n]['donor_tile_x']}_{best[n]['donor_tile_y']}"
                    f" (corr {best[n]['corr']:.3f})"
                    for n in matched_neighbours)
                inconsistent_rows.append(
                    f"{x}_{y} -> {m['donor_map']} {m['donor_tile_x']}_{m['donor_tile_y']}"
                    f" (corr {m['corr']:.3f}) | neighbours: {detail}")
    print(f"neighbour consistency: consistent {consistent}, inconsistent {inconsistent}, "
          f"no matched neighbour {no_matched_neighbour}")
    for row in inconsistent_rows:
        print("  ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())