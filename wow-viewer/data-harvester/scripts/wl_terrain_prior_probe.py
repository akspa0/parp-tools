"""WL* terrain prior: the water plane is a reference for missing terrain.

A WLW/WLM/WLL body places water at a plane Z. By map design, terrain sits within about +/-2.7 yd
of that plane. For tiles with a WL* body and no terrain signal (no development ADT, no Museum ADT,
or an empty ADT), that plane is a usable prior for the missing terrain.

Read-only. Writes a manifest under output/exports/atlas/.

Usage:
  uv run python scripts/wl_terrain_prior_probe.py [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
OUT = ROOT.parent / "output" / "exports" / "atlas" / "wl_terrain_prior.json"

TILE_SIZE = 533.33333
MAP_ORIGIN = 17066.666
PRIOR_BAND_YD = 2.7


def read_blocks(path: Path) -> list[list[tuple[float, float, float]]]:
    """Read WL* blocks: 16-byte header, blockCount at +8, then 360-byte blocks of 16 vertices."""
    data = path.read_bytes()
    if len(data) < 16:
        return []
    block_count = struct.unpack_from("<I", data, 12)[0]
    out = []
    for b in range(block_count):
        base = 16 + b * 360
        if base + 360 > len(data):
            break
        verts = []
        for v in range(16):
            x, y, z = struct.unpack_from("<fff", data, base + v * 12)
            verts.append((x, y, z))
        out.append(verts)
    return out


def tile_of_world(x: float, y: float) -> tuple[int, int] | None:
    tx = int((MAP_ORIGIN - y) // TILE_SIZE)
    ty = int((MAP_ORIGIN - x) // TILE_SIZE)
    if 0 <= tx < 64 and 0 <= ty < 64:
        return tx, ty
    return None


def has_terrain_signal(tile: tuple[int, int], dev: set, museum: set) -> bool:
    """A REAL terrain signal is the development ADT. The Museum ADT is a reconstruction, so a
    WL* tile with only a Museum ADT is still prior-only relative to real terrain."""
    return tile in dev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    dev = {t for t in _index(DEV)}
    museum = {t for t in _index(MUSEUM)}

    per_tile: dict[tuple[int, int], list[float]] = defaultdict(list)
    files = 0
    for path in sorted(DEV.iterdir()):
        if path.suffix.lower() not in (".wlw", ".wlm", ".wll"):
            continue
        files += 1
        for verts in read_blocks(path):
            zs = [v[2] for v in verts if abs(v[0]) < 20000 and abs(v[1]) < 20000]
            if not zs:
                continue
            cx = sum(v[0] for v in verts) / len(verts)
            cy = sum(v[1] for v in verts) / len(verts)
            tile = tile_of_world(cx, cy)
            if tile is None:
                continue
            per_tile[tile].append(sum(zs) / len(zs))

    prior_only = []
    with_terrain = []
    for tile, planes in sorted(per_tile.items()):
        plane = sum(planes) / len(planes)
        record = {
            "tile": f"{tile[0]}_{tile[1]}",
            "planeZ": round(plane, 3),
            "bodies": len(planes),
            "priorBand": [round(plane - PRIOR_BAND_YD, 3), round(plane + PRIOR_BAND_YD, 3)],
        }
        if has_terrain_signal(tile, dev, museum):
            with_terrain.append(record)
        else:
            record["priorOnly"] = True
            prior_only.append(record)

    print(f"WL* files: {files}")
    print(f"tiles with a WL* body: {len(per_tile)}")
    print(f"  with a terrain signal: {len(with_terrain)}")
    print(f"  prior-only (no ADT): {len(prior_only)}")
    for r in prior_only[:40]:
        print(f"    {r['tile']}: planeZ={r['planeZ']} band={r['priorBand']}")
    zero_plane = [r for r in with_terrain + prior_only if abs(r["planeZ"]) < 0.01]
    print(f"  WLW at ~0 sea level: {len(zero_plane)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "priorBandYd": PRIOR_BAND_YD,
        "wlFiles": files,
        "tilesWithBody": len(per_tile),
        "priorOnly": prior_only,
        "withTerrain": with_terrain,
    }, indent=2), encoding="utf-8")
    print(f"manifest: {args.out}")


def _index(directory: Path) -> list[tuple[int, int]]:
    out = []
    if not directory.is_dir():
        return out
    for p in directory.glob("development_*_*.adt"):
        parts = p.stem.split("_")
        if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
            out.append((int(parts[-2]), int(parts[-1])))
    return out


if __name__ == "__main__":
    main()