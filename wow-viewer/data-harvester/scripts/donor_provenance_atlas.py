"""Donor provenance atlas: which donor map each patched tile came from.

Reads the `donor-adt-transfer` provenance JSON and the base map, then renders a 64x64 tile
atlas (16 px per tile) where:
  - donor-patched tiles are coloured by their donor map (Expansion01, Northrend, ...)
  - held-out tiles that already carried real full-resolution MCVT are green
  - tiles with no data are black

Writes only under output/exports/atlas/. Read-only over the ADT/provenance inputs.

Usage (from data-harvester/):
  uv run python scripts/donor_provenance_atlas.py \
      --provenance ../output/donor-restored-v3/donor-adt/donor-provenance.json \
      --base ../output/development_base_with_objects/World/Maps/development
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WOW = ROOT.parent
DEFAULT_PROV = WOW / "output" / "donor-restored-v3" / "donor-adt" / "donor-provenance.json"
DEFAULT_BASE = WOW / "output" / "development_base_with_objects" / "World" / "Maps" / "development"
DEFAULT_OUT = WOW / "output" / "exports" / "atlas"

GRID = 64
TILE_PX = 16

HELD_OUT_COLOR = (40, 200, 60)
NO_DATA_COLOR = (0, 0, 0)
DONOR_COLORS = [
    (255, 140, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0),
    (150, 0, 255), (0, 255, 150), (255, 80, 80), (80, 80, 255),
    (200, 120, 0), (0, 160, 120), (200, 0, 120), (120, 120, 0),
]


def tile_of(stem: str) -> tuple[int, int] | None:
    # Handles both "0_3" (provenance tile field) and "development_0_3" (ADT filename stem).
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provenance", type=Path, default=DEFAULT_PROV)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.provenance.is_file():
        print(f"provenance not found: {args.provenance}")
        return 1
    if not args.base.is_dir():
        print(f"base map not found: {args.base}")
        return 1

    prov = json.loads(args.provenance.read_text(encoding="utf-8"))
    donor_by_tile: dict[tuple[int, int], str] = {}
    for row in prov:
        t = tile_of(str(row.get("tile", "")))
        if t is not None:
            donor_by_tile[t] = str(row.get("donorMap", "unknown"))

    base_tiles: set[tuple[int, int]] = set()
    for p in args.base.glob("*.adt"):
        t = tile_of(p.stem)
        if t is not None:
            base_tiles.add(t)

    donor_maps = sorted(set(donor_by_tile.values()))
    donor_color = {m: DONOR_COLORS[i % len(DONOR_COLORS)] for i, m in enumerate(donor_maps)}

    img = Image.new("RGB", (GRID * TILE_PX, GRID * TILE_PX), NO_DATA_COLOR)
    draw = ImageDraw.Draw(img)
    counts: Counter[str] = Counter()
    for y in range(GRID):
        for x in range(GRID):
            t = (x, y)
            if t in donor_by_tile:
                color = donor_color[donor_by_tile[t]]
                counts[f"donor:{donor_by_tile[t]}"] += 1
            elif t in base_tiles:
                color = HELD_OUT_COLOR
                counts["held-out-real-mcvt"] += 1
            else:
                color = NO_DATA_COLOR
                counts["no-data"] += 1
            draw.rectangle(
                [x * TILE_PX, y * TILE_PX, (x + 1) * TILE_PX - 1, (y + 1) * TILE_PX - 1],
                fill=color,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    png = args.out / "donor_provenance_atlas.png"
    img.save(png)
    manifest = {
        "png": str(png),
        "provenance": str(args.provenance),
        "base": str(args.base),
        "donorMaps": donor_maps,
        "donorColors": {m: list(c) for m, c in donor_color.items()},
        "heldOutColor": list(HELD_OUT_COLOR),
        "counts": dict(counts),
        "donorTiles": {f"{x}_{y}": m for (x, y), m in sorted(donor_by_tile.items())},
    }
    (args.out / "donor_provenance_atlas.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"atlas: {png}")
    print(f"counts: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
