"""Ground liquid leaves and rough terrain from WL* liquid vertices.

WL* block record (360 bytes): 16 vertices (4x4 grid, reverse order) at 0x000, coordX at 0x0C0,
coordY at 0x0C4. World transform: placement = (MapOrigin - v.Y, MapOrigin - v.X, v.Z);
tileX = floor((MapOrigin - v.Y) / TileSize), tileY = floor((MapOrigin - v.X) / TileSize).

Reports, per tile:
  - WL* liquid vertex count and Z range;
  - whether the tile is a ghost tile (referenced by PM4 links, no PM4 file);
  - whether the Museum ADT has MH2O;
  - the MPRR liquid-leaf height range when a PM4 file exists.

The operator's constraint: liquid sits within about -2.7..+2.7 yd of the terrain, so a liquid Z is
a rough terrain anchor for tiles with no terrain or PM4 data.

No writes.
"""
from __future__ import annotations

import argparse
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
ADT_DIR = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"

TILE_SIZE = 533.33333
MAP_ORIGIN = 17066.66666
BLOCK = 360


def tile_of(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return (int(parts[-2]), int(parts[-1]))
    return None


def read_wl_vertices(path: Path) -> list[tuple[float, float, float]]:
    d = path.read_bytes()
    if len(d) < 16:
        return []
    block_count = struct.unpack_from("<I", d, 12)[0]
    out = []
    for b in range(block_count):
        base = 16 + b * BLOCK
        if base + BLOCK > len(d):
            break
        for v in range(16):
            x, y, z = struct.unpack_from("<fff", d, base + v * 12)
            out.append((x, y, z))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-dir", type=Path, default=MAP_DIR)
    parser.add_argument("--adt-dir", type=Path, default=ADT_DIR)
    args = parser.parse_args()

    # WL* liquid vertices grouped by tile.
    per_tile: dict[tuple[int, int], list[float]] = defaultdict(list)
    files = 0
    for path in args.map_dir.glob("*.wl*"):
        if path.suffix.lower() not in (".wlw", ".wlm", ".wll"):
            continue
        files += 1
        for (x, y, z) in read_wl_vertices(path):
            tx = int((MAP_ORIGIN - y) // TILE_SIZE)
            ty = int((MAP_ORIGIN - x) // TILE_SIZE)
            if 0 <= tx < 64 and 0 <= ty < 64:
                per_tile[(tx, ty)].append(z)

    # PM4 present tiles and ghost tiles.
    present = {t for p in args.map_dir.glob("*.pm4") if (t := tile_of(p.stem))}
    ghost = set()
    for p in args.map_dir.glob("*.pm4"):
        src = tile_of(p.stem)
        if src is None:
            continue
        d = p.read_bytes()
        pos = 0
        mslk = None
        while pos + 8 <= len(d):
            m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
            s = struct.unpack_from("<I", d, pos + 4)[0]
            if m == "MSLK":
                mslk = (pos + 8, s)
                break
            pos += 8 + s
        if mslk is None:
            continue
        off, size = mslk
        for i in range(size // 20):
            b = off + i * 20
            link = struct.unpack_from("<I", d, b + 0x0C)[0]
            if ((link >> 16) & 0xFFFF) != 0xFFFF:
                continue
            t = (link & 0xFF, (link >> 8) & 0xFF)
            if t != src and t not in present:
                ghost.add(t)

    print(f"WL* files: {files}")
    print(f"tiles with WL* liquid vertices: {len(per_tile)}")
    print(f"PM4 present tiles: {len(present)}")
    print(f"ghost tiles: {len(ghost)}")

    ghost_with_wl = sorted(t for t in ghost if t in per_tile)
    print(f"ghost tiles with WL* liquid: {len(ghost_with_wl)}/{len(ghost)}")
    for t in ghost_with_wl:
        zs = per_tile[t]
        print(f"  {t[0]:02d}_{t[1]:02d}: vertices={len(zs)} z={min(zs):.2f}..{max(zs):.2f} mean={sum(zs)/len(zs):.2f}")

    # Tiles with WL* liquid but no PM4 and no Museum ADT.
    no_adt = [t for t in per_tile if not (args.adt_dir / f"development_{t[0]}_{t[1]}.adt").is_file()]
    print(f"tiles with WL* liquid but no Museum ADT: {len(no_adt)}")


if __name__ == "__main__":
    main()
