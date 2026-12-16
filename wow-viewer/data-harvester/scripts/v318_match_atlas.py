"""Atlas view of the minimap-donor matches (Spec 318) with legend and lineage.

Renders the development map grid coloured by minimap match state, with a title,
a legend (colour swatches + counts), and the copied-region annotations (donor map
+ constant offset) drawn on the image. Also writes a markdown lineage report
describing what the atlas shows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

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


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--pairing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-corr", type=float, default=0.8)
    parser.add_argument("--cell", type=int, default=22)
    parser.add_argument("--title", default="Spec 318 - development map minimap-donor match atlas")
    args = parser.parse_args()

    matches = pq.read_table(args.matches).to_pylist()
    regions = pq.read_table(args.regions).to_pylist()
    pairing = pq.read_table(args.pairing).to_pylist()
    real = {(int(r["tile_x"]), int(r["tile_y"])) for r in pairing if r.get("has_real_terrain")}
    minimaps = {(int(r["tile_x"]), int(r["tile_y"])) for r in pairing}

    best: dict[tuple[int, int], dict] = {}
    for row in matches:
        if row["rank"] != 1:
            continue
        best[(int(row["tile_x"]), int(row["tile_y"]))] = row

    cell = args.cell
    grid_px = GRID * cell
    panel_w = 430
    title_h = 34
    width = grid_px + panel_w
    height = grid_px + title_h
    image = Image.new("RGB", (width, height), (10, 10, 12))
    draw = ImageDraw.Draw(image)
    title_font = _font(18)
    text_font = _font(13)
    small_font = _font(11)

    draw.text((8, 8), args.title, fill=(235, 235, 235), font=title_font)

    origin_y = title_h
    counts: dict[str, int] = defaultdict(int)
    matched = 0
    for (x, y), row in best.items():
        if row["corr"] < args.min_corr:
            continue
        color = DONOR_COLORS.get(row["donor_map"], FALLBACK_DONOR)
        shade = 0.55 + 0.45 * min(1.0, (row["corr"] - args.min_corr) / (1.0 - args.min_corr))
        color = tuple(int(c * shade) for c in color)
        draw.rectangle(
            (x * cell, origin_y + y * cell, (x + 1) * cell - 1, origin_y + (y + 1) * cell - 1),
            fill=color,
        )
        counts[row["donor_map"]] += 1
        matched += 1
    for x, y in minimaps:
        if (x, y) in best and best[(x, y)]["corr"] >= args.min_corr:
            continue
        color = UNMATCHED_REAL if (x, y) in real else UNMATCHED_BLANK
        draw.rectangle(
            (x * cell, origin_y + y * cell, (x + 1) * cell - 1, origin_y + (y + 1) * cell - 1),
            fill=color,
        )
        counts["unmatched real-terrain" if (x, y) in real else "unmatched blank"] += 1
    counts["no minimap"] = GRID * GRID - len(minimaps)

    # Region annotations: outline each copied region and label it.
    region_boxes: dict[tuple[str, int, int], list[tuple[int, int]]] = defaultdict(list)
    for row in regions:
        if row["mean_corr"] < args.min_corr:
            continue
        key = (row["donor_map"], int(row["offset_x"]), int(row["offset_y"]))
        for member in row["members"]:
            mx, my = (int(v) for v in member.split("_"))
            region_boxes[key].append((mx, my))
    label_font = _font(12)
    for (dmap, ox, oy), members in region_boxes.items():
        xs = [p[0] for p in members]
        ys = [p[1] for p in members]
        x0, x1 = min(xs) * cell, (max(xs) + 1) * cell
        y0, y1 = origin_y + min(ys) * cell, origin_y + (max(ys) + 1) * cell
        color = DONOR_COLORS.get(dmap, FALLBACK_DONOR)
        draw.rectangle((x0 - 2, y0 - 2, x1 + 1, y1 + 1), outline=color, width=2)
        label = f"{dmap} offset({ox:+d},{oy:+d}) x{len(members)}"
        draw.text((x1 + 4, y0 + 2), label, fill=color, font=label_font)

    # Legend panel.
    panel_x = grid_px + 14
    panel_y = origin_y + 8
    draw.text((panel_x, panel_y), "Legend", fill=(235, 235, 235), font=title_font)
    panel_y += 30
    legend_items = [
        ("Azeroth (3.3.5 client)", DONOR_COLORS["Azeroth"], counts.get("Azeroth", 0)),
        ("Kalimdor (3.3.5 client)", DONOR_COLORS["Kalimdor"], counts.get("Kalimdor", 0)),
        ("Northrend (3.3.5 client)", DONOR_COLORS["Northrend"], counts.get("Northrend", 0)),
        ("0.5.3 zarr donors", FALLBACK_DONOR, 0),
        ("unmatched real-terrain", UNMATCHED_REAL, counts.get("unmatched real-terrain", 0)),
        ("unmatched blank", UNMATCHED_BLANK, counts.get("unmatched blank", 0)),
        ("no minimap", NO_MINIMAP, counts.get("no minimap", 0)),
    ]
    for label, color, count in legend_items:
        draw.rectangle((panel_x, panel_y, panel_x + 18, panel_y + 18), fill=color)
        draw.text((panel_x + 26, panel_y + 1), f"{label} ({count})", fill=(220, 220, 220), font=text_font)
        panel_y += 24
    zarr_count = sum(v for k, v in counts.items() if "@" in k)
    panel_y += 6
    draw.text(
        (panel_x, panel_y),
        f"0.5.3 zarr donors (magenta): {zarr_count}",
        fill=(220, 220, 220),
        font=text_font,
    )
    panel_y += 28
    draw.text((panel_x, panel_y), "Copied regions (offset = dev - donor)", fill=(235, 235, 235), font=text_font)
    panel_y += 20
    for row in regions:
        if row["mean_corr"] < args.min_corr:
            continue
        color = DONOR_COLORS.get(row["donor_map"], FALLBACK_DONOR)
        draw.rectangle((panel_x, panel_y + 2, panel_x + 12, panel_y + 12), fill=color)
        draw.text(
            (panel_x + 18, panel_y),
            f"{row['donor_map']} ({row['offset_x']:+d},{row['offset_y']:+d}) "
            f"x{row['tiles']} corr {row['min_corr']:.2f}-{row['mean_corr']:.2f}",
            fill=(220, 220, 220),
            font=small_font,
        )
        panel_y += 17
    panel_y += 10
    draw.text(
        (panel_x, panel_y),
        f"strong matches: {matched} (corr >= {args.min_corr})",
        fill=(235, 235, 235),
        font=text_font,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    dev_path = args.out / "development_match_atlas.png"
    image.save(dev_path)

    # Donor-side atlases with the same legend treatment.
    used: dict[str, list[tuple[int, int, float]]] = {}
    for _tile, row in best.items():
        if row["corr"] < args.min_corr:
            continue
        used.setdefault(row["donor_map"], []).append(
            (int(row["donor_tile_x"]), int(row["donor_tile_y"]), float(row["corr"]))
        )
    donor_paths = []
    for map_name, tiles in sorted(used.items()):
        dimage = Image.new("RGB", (width, height), (10, 10, 12))
        d = ImageDraw.Draw(dimage)
        d.text((8, 8), f"Spec 318 - donor source atlas: {map_name} (used tiles)", fill=(235, 235, 235), font=title_font)
        color = DONOR_COLORS.get(map_name, FALLBACK_DONOR)
        for x, y, corr in tiles:
            shade = 0.55 + 0.45 * min(1.0, (corr - args.min_corr) / (1.0 - args.min_corr))
            d.rectangle(
                (x * cell, origin_y + y * cell, (x + 1) * cell - 1, origin_y + (y + 1) * cell - 1),
                fill=tuple(int(c * shade) for c in color),
            )
        d.text(
            (grid_px + 14, origin_y + 8),
            f"{len(tiles)} development tiles copied from {map_name}",
            fill=(220, 220, 220),
            font=text_font,
        )
        d.text(
            (grid_px + 14, origin_y + 30),
            "brighter = higher correlation",
            fill=(180, 180, 180),
            font=small_font,
        )
        path = args.out / f"donor_{map_name.replace('@', '_')}_used_atlas.png"
        dimage.save(path)
        donor_paths.append(path)

    print(f"matched tiles: {matched}; development atlas: {dev_path}")
    for path in donor_paths:
        print(f"donor atlas: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
