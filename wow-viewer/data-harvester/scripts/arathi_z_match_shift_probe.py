"""Measure the Arathi object shift by matching PM4 MSUR placement-Z to Museum placement heights.

MSUR._0x1C is the producing placement's Position.Z (bit-exact for ~89% of objects). If the
Museum objects are shifted horizontally, the Z match still holds, so pairing each PM4 surface to
the Museum placement with the same height and measuring the XY offset gives a clean shift.

Read-only. No writes.

Usage:
  uv run python scripts/arathi_z_match_shift_probe.py [--tiles 40_41,41_42,...]
"""
from __future__ import annotations

import argparse
import statistics
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"

TILE_SIZE = 533.33333
CHUNK_SIZE = TILE_SIZE / 16.0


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


def pm4_surfaces(path: Path) -> list[tuple[float, float, float]]:
    """(worldX, worldY, placementZ) per MSUR surface with a non-zero placement Z."""
    data = path.read_bytes()
    chunks = read_chunks(data)
    if not all(k in chunks for k in ("MSUR", "MSVT", "MSVI")):
        return []
    msur_off, msur_size = chunks["MSUR"]
    msvt_off, msvt_size = chunks["MSVT"]
    msvi_off, msvi_size = chunks["MSVI"]
    msvt = np.frombuffer(data[msvt_off : msvt_off + msvt_size], dtype=np.float32).reshape(-1, 3)
    msvi = np.frombuffer(data[msvi_off : msvi_off + msvi_size], dtype=np.uint32)
    out = []
    for i in range(msur_size // 32):
        base = msur_off + i * 32
        index_count = data[base + 1]
        msvi_first = struct.unpack_from("<I", data, base + 20)[0]
        packed = struct.unpack_from("<I", data, base + 28)[0]
        z = struct.unpack_from("<f", data, base + 28)[0]
        if z == 0.0 or not np.isfinite(z):
            continue
        if index_count < 3 or msvi_first + index_count > len(msvi):
            continue
        verts = []
        for j in range(index_count):
            vi = int(msvi[msvi_first + j])
            if vi < len(msvt):
                verts.append(msvt[vi])
        if not verts:
            continue
        c = np.mean(np.array(verts, dtype=np.float64), axis=0)
        out.append((float(c[0]), float(c[1]), float(z)))
    return out


def museum_placements(path: Path) -> list[tuple[float, float, float]]:
    """(worldX, worldY, height) per MODF/MDDF placement."""
    data = path.read_bytes()
    chunks = read_chunks(data)
    out = []
    if "MODF" in chunks:
        off, size = chunks["MODF"]
        for i in range(size // 64):
            base = off + i * 64
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y))
    if "MDDF" in chunks:
        off, size = chunks["MDDF"]
        for i in range(size // 36):
            base = off + i * 36
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", default="40_41,40_42,41_41,41_42,41_43,42_42")
    args = parser.parse_args()
    tiles = [t.strip() for t in args.tiles.split(",") if t.strip()]

    for tile in tiles:
        pm4 = DEV / f"development_{tile}.pm4"
        adt = MUSEUM / f"development_{tile}.adt"
        if not pm4.is_file() or not adt.is_file():
            print(f"{tile}: missing")
            continue
        surfaces = pm4_surfaces(pm4)
        placements = museum_placements(adt)
        if not surfaces or not placements:
            print(f"{tile}: surfaces={len(surfaces)} placements={len(placements)}")
            continue

        # Index placements by height (rounded to 0.01 yd).
        by_z: dict[int, list[tuple[float, float]]] = {}
        for x, y, h in placements:
            by_z.setdefault(round(h * 100), []).append((x, y))

        offsets = []
        for sx, sy, sz in surfaces:
            key = round(sz * 100)
            candidates = by_z.get(key)
            if not candidates:
                continue
            # Nearest candidate in XY.
            best = min(candidates, key=lambda p: (p[0] - sx) ** 2 + (p[1] - sy) ** 2)
            offsets.append((best[0] - sx, best[1] - sy))

        if not offsets:
            print(f"{tile}: surfaces={len(surfaces)} placements={len(placements)} zMatches=0")
            continue
        dx = statistics.median(o[0] for o in offsets)
        dy = statistics.median(o[1] for o in offsets)
        print(f"{tile}: surfaces={len(surfaces)} placements={len(placements)} zMatches={len(offsets)}")
        print(f"  median (museum - pm4): dx={dx:.2f} dy={dy:.2f} yd  "
              f"chunks=({dx / CHUNK_SIZE:.2f},{dy / CHUNK_SIZE:.2f})  "
              f"tiles=({dx / TILE_SIZE:.2f},{dy / TILE_SIZE:.2f})")


if __name__ == "__main__":
    main()
