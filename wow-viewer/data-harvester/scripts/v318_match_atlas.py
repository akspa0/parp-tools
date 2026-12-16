"""Atlas view of the minimap-donor matches (Spec 318).

Renders two whole-map grids:
1. The development map: every tile coloured by its minimap match state
   (donor-map colour for matched tiles, gray for unmatched blank/real).
2. The donor maps: the source tiles highlighted in the same colours.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

DONOR_COLORS = {
    "Azeroth": (70, 200, 70),
    "Kalimdor": (240, 160, 40),
    "Northrend": (80, 160, 240),
}
FALLBACK_DONOR = (200, 80, 200)
UNMATCHED_BLANK = (40, 40, 44)
UNMATCHED_REAL = (110, 110, 116)
NO_MINIMAP = (16, 16, 18)
GRID = 64
CELL = 22


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--pairing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-corr", type=float, default=0.8)
    parser.add_argument("--cell", type=int, default=CELL)
    args = parser.parse_args()

    matches = pq.read_table(args.matches).to_pylist()
    pairing = pq.read_table(args.pairing).to_pylist()
    real = {(int(r["tile_x"]), int(r["tile_y"])) for r in pairing if r.get("has_real_terrain")}
    minimaps = {(int(r["tile_x"]), int(r["tile_y"])) for r in pairing}

    best: dict[tuple[int, int], dict] = {}
    for row in matches:
        if row["rank"] != 1:
            continue
        best[(int(row["tile_x"]), int(row["tile_y"]))] = row

    cell = args.cell
    dev = Image.new("RGB", (GRID * cell, GRID * cell), NO_MINIMAP)
    draw = ImageDraw.Draw(dev)
    matched = 0
    for (x, y), row in best.items():
        if row["corr"] < args.min_corr:
            continue
        color = DONOR_COLORS.get(row["donor_map"], FALLBACK_DONOR)
        shade = 0.55 + 0.45 * min(1.0, (row["corr"] - args.min_corr) / (1.0 - args.min_corr))
        color = tuple(int(c * shade) for c in color)
        draw.rectangle(
            (x * cell, y * cell, (x + 1) * cell - 1, (y + 1) * cell - 1), fill=color
        )
        matched += 1
    for x, y in minimaps:
        if (x, y) in best and best[(x, y)]["corr"] >= args.min_corr:
            continue
        color = UNMATCHED_REAL if (x, y) in real else UNMATCHED_BLANK
        draw.rectangle((x * cell, y * cell, (x + 1) * cell - 1, (y + 1) * cell - 1), fill=color)
    args.out.mkdir(parents=True, exist_ok=True)
    dev_path = args.out / "development_match_atlas.png"
    dev.save(dev_path)

    # Donor-side atlas: highlight the used source tiles per donor map.
    used: dict[str, list[tuple[int, int, float]]] = {}
    for _tile, row in best.items():
        if row["corr"] < args.min_corr:
            continue
        used.setdefault(row["donor_map"], []).append(
            (int(row["donor_tile_x"]), int(row["donor_tile_y"]), float(row["corr"]))
        )
    donor_paths = []
    for map_name, tiles in used.items():
        image = Image.new("RGB", (GRID * cell, GRID * cell), (24, 24, 26))
        d = ImageDraw.Draw(image)
        color = DONOR_COLORS.get(map_name, FALLBACK_DONOR)
        for x, y, corr in tiles:
            shade = 0.55 + 0.45 * min(1.0, (corr - args.min_corr) / (1.0 - args.min_corr))
            d.rectangle(
                (x * cell, y * cell, (x + 1) * cell - 1, (y + 1) * cell - 1),
                fill=tuple(int(c * shade) for c in color),
            )
        path = args.out / f"donor_{map_name}_used_atlas.png"
        image.save(path)
        donor_paths.append(path)

    print(f"matched tiles: {matched}; development atlas: {dev_path}")
    for path in donor_paths:
        print(f"donor atlas: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
