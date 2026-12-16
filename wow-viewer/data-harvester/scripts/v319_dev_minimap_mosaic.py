"""Spec 319 — mosaic the development minimaps into whole-map images.

Renders two mosaics from the development minimap PNGs:
1. `development-mosaic.png`        — the plain mosaic (all available tiles).
2. `development-mosaic-states.png` — colour-coded by tile state (real terrain /
   regenerated / blank / missing) using the pairing-fixed ledger.

The mosaic is the "photoshop reconstruction" base layer to compare against the
BlizzCon 2003 Northrend Sneak Peek zone photo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MINIMAPS = ROOT / "output" / "tmp" / "v317-real" / "minimaps-fixed"
PAIRING = ROOT / "output/tmp/v317-real/pairing-fixed/pairing.parquet".replace("output/tmp/", "output/tmp/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimap-dir", type=Path, default=MINIMAPS)
    parser.add_argument("--pairing", type=Path,
                        default=ROOT / "output" / "tmp" / "v317-real" / "pairing-fixed" / "pairing.parquet")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "tmp" / "v319")
    parser.add_argument("--scale", type=int, default=1, help="output scale per 256px tile")
    args = parser.parse_args()

    tiles = {}
    for path in sorted(args.minimap_dir.glob("development_*.png")):
        parts = path.stem.split("_")
        if len(parts) != 3:
            continue
        tiles[(int(parts[1]), int(parts[2]))] = path
    if not tiles:
        print("no development minimaps found")
        return 1

    xs = [x for x, _ in tiles]
    ys = [y for _, y in tiles]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    print(f"tiles: {len(tiles)}; span x {x0}..{x1}, y {y0}..{y1}")

    states = {}
    if args.pairing.exists():
        for r in pq.read_table(args.pairing).to_pylist():
            states[(int(r["tile_x"]), int(r["tile_y"]))] = (
                "real" if r["has_real_terrain"] else "blank")

    cell = 256 // args.scale
    width = (x1 - x0 + 1) * cell
    height = (y1 - y0 + 1) * cell

    mosaic = Image.new("RGB", (width, height), (12, 12, 16))
    state_img = Image.new("RGB", (width, height), (24, 24, 30))
    draw = ImageDraw.Draw(state_img)

    state_colors = {
        "real": (70, 160, 90),
        "blank": (60, 60, 70),
        "missing": (30, 30, 36),
    }

    for (x, y), path in tiles.items():
        img = Image.open(path).convert("RGB").resize((cell, cell))
        px, py = (x - x0) * cell, (y - y0) * cell
        mosaic.paste(img, (px, py))
        state = states.get((x, y), "missing")
        # regenerated tiles: blank state but a minimap exists -> amber
        color = state_colors.get(state, (30, 30, 36))
        if state == "blank":
            color = (170, 130, 40)
        draw.rectangle([px, py, px + cell - 1, py + cell - 1], fill=color, outline=(0, 0, 0))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mosaic_path = args.out_dir / "development-mosaic.png"
    mosaic.save(mosaic_path)
    state_path = args.out_dir / "development-mosaic-states.png"
    state_img.save(state_path)
    print(f"wrote {mosaic_path} ({width}x{height})")
    print(f"wrote {state_path}")
    print("state colours: green=real terrain, amber=blank tile with minimap (regenerable), "
          "dark=missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
