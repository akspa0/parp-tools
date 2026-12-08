"""Measure the object shift on the Arathi Basin tiles: PM4 object centroids vs Museum placements.

The operator reports the objects are shifted ~4x4 chunks northwest of where the PM4 data says
they belong. This probe reads the PM4 MSUR/MSVT/MSVI collision mesh, computes one world-space
centroid per CK24 object, reads the Museum ADT's MODF/MDDF placements, and reports the
nearest-neighbour offset in yards and chunks.

Read-only. No writes.

Usage:
  uv run python scripts/arathi_shift_probe.py [--tile 41_42] [--tiles 39_43,40_41,...]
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
MAP_ORIGIN = 17066.666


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


def pm4_object_centroids(path: Path) -> list[tuple[float, float, float, int]]:
    """One world-space centroid per CK24 object: (worldX, worldY, worldZ, ck24)."""
    data = path.read_bytes()
    chunks = read_chunks(data)
    if not all(k in chunks for k in ("MSUR", "MSVT", "MSVI")):
        return []
    msur_off, msur_size = chunks["MSUR"]
    msvt_off, msvt_size = chunks["MSVT"]
    msvi_off, msvi_size = chunks["MSVI"]
    msvt = np.frombuffer(data[msvt_off : msvt_off + msvt_size], dtype=np.float32).reshape(-1, 3)
    msvi = np.frombuffer(data[msvi_off : msvi_off + msvi_size], dtype=np.uint32)

    groups: dict[int, list[np.ndarray]] = {}
    for i in range(msur_size // 32):
        base = msur_off + i * 32
        index_count = data[base + 1]
        msvi_first = struct.unpack_from("<I", data, base + 20)[0]
        packed = struct.unpack_from("<I", data, base + 28)[0]
        ck24 = (packed >> 8) & 0x00FFFFFF
        if index_count < 3 or msvi_first + index_count > len(msvi):
            continue
        verts = []
        for j in range(index_count):
            vi = int(msvi[msvi_first + j])
            if vi < len(msvt):
                verts.append(msvt[vi])
        if not verts:
            continue
        centroid = np.mean(np.array(verts, dtype=np.float64), axis=0)
        groups.setdefault(ck24, []).append(centroid)

    out = []
    for ck24, centroids in groups.items():
        c = np.mean(np.array(centroids), axis=0)
        # Raw MSVT is (worldX, worldY, height) in the 0..34133 band.
        out.append((float(c[0]), float(c[1]), float(c[2]), ck24))
    return out


def museum_placements(path: Path) -> list[tuple[float, float, float, str]]:
    """MODF/MDDF world positions: (worldX, worldY, worldZ, kind)."""
    data = path.read_bytes()
    chunks = read_chunks(data)
    out: list[tuple[float, float, float, str]] = []
    # MODF/MDDF store (posX, posY=height, posZ=worldY). Return (worldX, worldY, height).
    if "MODF" in chunks:
        off, size = chunks["MODF"]
        for i in range(size // 64):
            base = off + i * 64
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y, "modf"))
    if "MDDF" in chunks:
        off, size = chunks["MDDF"]
        for i in range(size // 36):
            base = off + i * 36
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y, "mddf"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile", default="41_42")
    parser.add_argument("--tiles", default="")
    args = parser.parse_args()

    tiles = [args.tile] if not args.tiles else [t.strip() for t in args.tiles.split(",") if t.strip()]
    for tile in tiles:
        pm4 = DEV / f"development_{tile}.pm4"
        adt = MUSEUM / f"development_{tile}.adt"
        if not pm4.is_file() or not adt.is_file():
            print(f"{tile}: missing pm4={pm4.is_file()} adt={adt.is_file()}")
            continue
        objects = pm4_object_centroids(pm4)
        placements = museum_placements(adt)
        if not objects or not placements:
            print(f"{tile}: objects={len(objects)} placements={len(placements)}")
            continue

        obj_xy = np.array([[o[0], o[1]] for o in objects])
        pl_xy = np.array([[p[0], p[1]] for p in placements])
        offsets = []
        for p in pl_xy:
            d = obj_xy - p
            dist2 = (d * d).sum(axis=1)
            j = int(np.argmin(dist2))
            offsets.append((float(d[j, 0]), float(d[j, 1]), float(np.sqrt(dist2[j]))))
        dx = statistics.median(o[0] for o in offsets)
        dy = statistics.median(o[1] for o in offsets)
        dist = statistics.median(o[2] for o in offsets)
        print(f"{tile}: pm4Objects={len(objects)} museumPlacements={len(placements)}")
        print(f"  median nearest offset (pm4 - museum): dx={dx:.2f} dy={dy:.2f} dist={dist:.2f} yd")
        print(f"  in chunks: dx={dx / CHUNK_SIZE:.2f} dy={dy / CHUNK_SIZE:.2f}")
        print(f"  in tiles:  dx={dx / TILE_SIZE:.2f} dy={dy / TILE_SIZE:.2f}")


if __name__ == "__main__":
    main()
