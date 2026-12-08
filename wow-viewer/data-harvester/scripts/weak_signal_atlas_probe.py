"""Weak-signal terrain farming: flag flattened/erased tiles and record their adjacent reference.

The operator wants the existing development terrain scanned for weak-signal tiles (terrain that
looks scaled back / erased), marked on an atlas, and paired with the adjacent terrain height so a
future pass can rehydrate the erased relief at the right level.

Classification follows the v60 store's signal_class definition:
  strong  relief range > 50 yd AND >= 64 distinct height levels
  weak    relief range < 5 yd OR < 64 distinct height levels
  other   in between

For every weak tile the four neighbours' shared edges give a reference height (median) and the
tile's own median gives the offset to rehydrate from.

Read-only. Writes the atlas + manifest under output/exports/atlas/.

Usage:
  uv run python scripts/weak_signal_atlas_probe.py [--in <dir>] [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT.parent / "output" / "exports" / "clean_development"
MINIMAP = ROOT.parent / "test_data" / "original_development" / "World" / "Textures" / "Minimap"
OUT = ROOT.parent / "output" / "exports" / "atlas"

GRID = 64
TILE_PX = 16
MCVT = 145


def scan_chunks(d: bytes) -> list[tuple[str, int, int]]:
    out = []
    pos = 0
    while pos + 8 <= len(d):
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if pos + 8 + size > len(d):
            break
        out.append((tag, pos + 8, size))
        pos += 8 + size
    return out


def read_tile_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (chunk_medians, all_heights) as absolute yards."""
    d = path.read_bytes()
    medians = []
    all_h = []
    for tag, off, size in scan_chunks(d):
        if tag not in ("MCNK", "KNCM") or size < 0x80:
            continue
        ofs_h = struct.unpack_from("<i", d, off + 0x14)[0]
        base = struct.unpack_from("<f", d, off + 0x70)[0]
        if ofs_h <= 0 or off + ofs_h + MCVT * 4 > off + size:
            continue
        h = np.frombuffer(d, dtype="<f4", count=MCVT, offset=off + ofs_h) + base
        all_h.append(h)
        medians.append(float(np.median(h)))
    if not all_h:
        return np.array([]), np.array([])
    return np.array(medians), np.concatenate(all_h)


def classify(heights: np.ndarray) -> tuple[str, dict]:
    if heights.size == 0:
        return "empty", {"range": 0.0, "levels": 0, "median": 0.0}
    relief = float(heights.max() - heights.min())
    levels = int(np.unique(np.round(heights, 2)).size)
    median = float(np.median(heights))
    if relief < 5.0 or levels < 64:
        label = "weak"
    elif relief > 50.0 and levels >= 64:
        label = "strong"
    else:
        label = "other"
    return label, {"range": round(relief, 3), "levels": levels, "median": round(median, 3)}


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", type=Path, default=CLEAN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    tiles: dict[tuple[int, int], Path] = {}
    for p in sorted(args.input.glob("development_*_*.adt")):
        t = tile_of(p.stem)
        if t is not None:
            tiles[t] = p
    print(f"tiles: {len(tiles)}")

    labels: dict[tuple[int, int], str] = {}
    stats: dict[tuple[int, int], dict] = {}
    medians: dict[tuple[int, int], float] = {}
    for tile, path in tiles.items():
        chunk_medians, heights = read_tile_stats(path)
        label, info = classify(heights)
        labels[tile] = label
        stats[tile] = info
        if chunk_medians.size:
            medians[tile] = float(np.median(chunk_medians))

    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    print("classification:", counts)

    # Adjacent reference for weak tiles: median of the four neighbours' tile medians.
    weak_rows = []
    for tile, label in sorted(labels.items()):
        if label != "weak":
            continue
        tx, ty = tile
        neighbour_medians = [
            medians[(tx + dx, ty + dy)]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if (tx + dx, ty + dy) in medians
        ]
        reference = float(np.median(neighbour_medians)) if neighbour_medians else None
        own = medians.get(tile)
        weak_rows.append({
            "tile": f"{tx}_{ty}",
            **stats[tile],
            "ownMedian": None if own is None else round(own, 3),
            "adjacentMedian": None if reference is None else round(reference, 3),
            "rehydrationOffset": None if (reference is None or own is None) else round(reference - own, 3),
        })
    print(f"weak tiles: {len(weak_rows)}")
    for row in weak_rows[:40]:
        print(f"  {row['tile']}: range={row['range']} levels={row['levels']} "
              f"own={row['ownMedian']} adjacent={row['adjacentMedian']} "
              f"offset={row['rehydrationOffset']}")

    # Atlas: provenance-neutral background + weak tiles in red.
    atlas = Image.new("RGB", (GRID * TILE_PX, GRID * TILE_PX), (10, 10, 10))
    draw = ImageDraw.Draw(atlas)
    for (tx, ty), label in labels.items():
        if not (0 <= tx < GRID and 0 <= ty < GRID):
            continue
        x0, y0 = tx * TILE_PX, ty * TILE_PX
        mini = MINIMAP / f"development_{tx}_{ty}.png"
        base = Image.new("RGB", (TILE_PX, TILE_PX), (60, 60, 60))
        if mini.is_file():
            try:
                with Image.open(mini) as img:
                    base = img.convert("RGB").resize((TILE_PX, TILE_PX), Image.Resampling.BILINEAR)
            except Exception:  # noqa: BLE001
                pass
        if label == "weak":
            base = Image.blend(base, Image.new("RGB", (TILE_PX, TILE_PX), (255, 40, 40)), 0.65)
        atlas.paste(base, (x0, y0))
        if label == "weak":
            draw.rectangle([x0, y0, x0 + TILE_PX - 1, y0 + TILE_PX - 1], outline=(255, 220, 0))

    legend_h = 60
    canvas = Image.new("RGB", (atlas.width, atlas.height + legend_h), (20, 20, 20))
    canvas.paste(atlas, (0, 0))
    ldraw = ImageDraw.Draw(canvas)
    y = atlas.height + 8
    ldraw.rectangle([8, y, 24, y + 14], fill=(255, 40, 40))
    ldraw.text((32, y), f"weak-signal tiles ({counts.get('weak', 0)})", fill=(230, 230, 230))
    ldraw.rectangle([8, y + 24, 24, y + 38], fill=(60, 60, 60))
    ldraw.text((32, y + 24), f"other ({counts.get('other', 0) + counts.get('strong', 0)})",
               fill=(230, 230, 230))

    args.out.mkdir(parents=True, exist_ok=True)
    png = args.out / "development_weak_signal.png"
    canvas.save(png)
    args.out.joinpath("development_weak_signal.json").write_text(json.dumps({
        "counts": counts,
        "weakTiles": weak_rows,
    }, indent=2), encoding="utf-8")
    print(f"atlas: {png}")
    print(f"manifest: {args.out / 'development_weak_signal.json'}")


if __name__ == "__main__":
    main()