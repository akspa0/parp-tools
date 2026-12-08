"""Provenance atlas: which source produced each development tile, drawn over the minimap.

The operator asked for an atlas of tiles restored/fixed so the data source of every tile is
visible without guessing. This probe classifies each tile by the source the clean rebuild used:

  dev-adt            real development root ADT exists (terrain patched from it)
  museum             Museum-only tile (no development ADT; Museum terrain kept)
  ghost-rebuilt      absent tile with PM4 portal-link geometry (rebuilt from neighbours/portals)
  ghost-no-geometry  absent tile referenced only by anchor-only links (Museum terrain kept)
  corrupt-padding    one of the 22 Museum ADTs with trailing zero padding
  arathi-basin       the 13 Arathi Basin tiles (39..42 x 40..43)

It renders a 64x64 tile atlas (16 px per tile) with the development minimap as a faint
background and the source colour on top, plus a JSON manifest with per-tile source and counts.

Read-only. Writes only under output/exports/atlas/.

Usage:
  uv run python scripts/tile_provenance_atlas.py [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MINIMAP = ROOT.parent / "test_data" / "original_development" / "World" / "Textures" / "Minimap"
OUT = ROOT.parent / "output" / "exports" / "atlas"

GRID = 64
TILE_PX = 16

CORRUPT_PADDING = {
    (39, 40), (40, 40), (40, 41), (40, 42), (40, 43),
    (41, 40), (41, 41), (41, 42), (41, 43),
    (42, 40), (42, 41), (42, 42), (42, 43),
    (51, 20), (52, 20), (53, 20), (53, 23), (54, 20), (54, 22), (54, 23), (55, 20), (56, 20),
}
ARATHI = {(x, y) for x in range(39, 43) for y in range(40, 44)}

COLORS = {
    "dev-adt": (40, 200, 60),
    "museum": (150, 150, 150),
    "ghost-rebuilt": (255, 140, 0),
    "ghost-no-geometry": (220, 30, 30),
    "corrupt-padding": (255, 0, 255),
    "arathi-basin": (0, 200, 255),
    "no-data": (0, 0, 0),
}


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def index_tiles(directory: Path, pattern: str) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if not directory.is_dir():
        return out
    for p in directory.glob(pattern):
        t = tile_of(p.stem)
        if t is not None:
            out.add(t)
    return out


def ghost_tiles(pm4_dir: Path) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return (all absent tiles, absent tiles with portal geometry)."""
    present = index_tiles(pm4_dir, "development_*.pm4")
    absent: set[tuple[int, int]] = set()
    with_geometry: set[tuple[int, int]] = set()
    for path in sorted(pm4_dir.glob("development_*.pm4")):
        data = path.read_bytes()
        chunks = read_chunks(data)
        if "MSLK" not in chunks:
            continue
        off, size = chunks["MSLK"]
        has_mspi = "MSPI" in chunks and "MSPV" in chunks
        for i in range(size // 20):
            base = off + i * 20
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            if (link_id >> 16) & 0xFFFF != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) in present:
                continue
            absent.add((tx, ty))
            if not has_mspi:
                continue
            first = struct.unpack_from("<i", data, base + 0x08)[0] & 0xFFFFFF
            if first & 0x800000:
                first -= 0x1000000
            count = data[base + 0x0B]
            if first >= 0 and count >= 2:
                with_geometry.add((tx, ty))
    return absent, with_geometry


def read_chunks(data: bytes) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + size > len(data):
            break
        out[tag] = (pos + 8, size)
        pos += 8 + size
    return out


def classify(tile: tuple[int, int], dev: set, museum: set, absent: set, geom: set) -> str:
    if tile in ARATHI:
        return "arathi-basin"
    if tile in CORRUPT_PADDING:
        return "corrupt-padding"
    if tile in dev:
        return "dev-adt"
    if tile in geom:
        return "ghost-rebuilt"
    if tile in absent:
        return "ghost-no-geometry"
    if tile in museum:
        return "museum"
    return "no-data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    dev = index_tiles(DEV, "development_*_*.adt")
    museum = index_tiles(MUSEUM, "development_*_*.adt")
    absent, geom = ghost_tiles(DEV)
    print(f"development ADTs: {len(dev)}")
    print(f"museum ADTs: {len(museum)}")
    print(f"absent (ghost) tiles: {len(absent)} (with portal geometry: {len(geom)})")

    all_tiles = dev | museum | absent
    sources: dict[tuple[int, int], str] = {}
    for tile in all_tiles:
        sources[tile] = classify(tile, dev, museum, absent, geom)

    counts = Counter(sources.values())
    print("source counts:")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")

    # Render the atlas: minimap background + source colour overlay.
    atlas = Image.new("RGB", (GRID * TILE_PX, GRID * TILE_PX), (0, 0, 0))
    draw = ImageDraw.Draw(atlas)
    for (tx, ty), source in sources.items():
        if not (0 <= tx < GRID and 0 <= ty < GRID):
            continue
        x0, y0 = tx * TILE_PX, ty * TILE_PX
        color = COLORS[source]
        # Faint minimap background when available.
        mini = MINIMAP / f"development_{tx}_{ty}.png"
        if mini.is_file():
            try:
                with Image.open(mini) as img:
                    bg = img.convert("RGB").resize((TILE_PX, TILE_PX), Image.Resampling.BILINEAR)
                bg = Image.blend(bg, Image.new("RGB", (TILE_PX, TILE_PX), color), 0.55)
                atlas.paste(bg, (x0, y0))
                continue
            except Exception:  # noqa: BLE001
                pass
        draw.rectangle([x0, y0, x0 + TILE_PX - 1, y0 + TILE_PX - 1], fill=color)

    # Legend.
    legend_h = 24 * len(COLORS) + 16
    canvas = Image.new("RGB", (atlas.width, atlas.height + legend_h), (20, 20, 20))
    canvas.paste(atlas, (0, 0))
    ldraw = ImageDraw.Draw(canvas)
    y = atlas.height + 8
    for name, color in COLORS.items():
        ldraw.rectangle([8, y, 24, y + 14], fill=color)
        ldraw.text((32, y), f"{name}  ({counts.get(name, 0)})", fill=(230, 230, 230))
        y += 24

    args.out.mkdir(parents=True, exist_ok=True)
    png = args.out / "development_tile_provenance.png"
    canvas.save(png)
    manifest = {
        "grid": GRID,
        "tilePx": TILE_PX,
        "counts": dict(sorted(counts.items())),
        "tiles": [
            {"x": tx, "y": ty, "source": source}
            for (tx, ty), source in sorted(sources.items())
        ],
    }
    json_path = args.out / "development_tile_provenance.json"
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"atlas: {png}")
    print(f"manifest: {json_path}")


if __name__ == "__main__":
    main()
