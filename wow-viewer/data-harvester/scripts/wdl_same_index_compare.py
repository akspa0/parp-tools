"""Same-index WDL comparison: development map vs the 3.3.5 development map.

For each tile index present in both WDLs, compare the 17x17 outer heights. Tiles whose heights are
identical are terrain-unchanged between the development release and 3.3.5, so the 3.3.5 ADT's
MCVT/MCNR is the real terrain for that development tile and can be copied in (mesh only).

Usage: uv run python scripts/wdl_same_index_compare.py [--dev ...] [--donor ...]
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV_WDL = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
DONOR_WDL = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development" / "development.wdl"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17 * 17


def read_wdl(path: Path) -> dict[tuple[int, int], tuple[int, ...]]:
    d = path.read_bytes()
    pos = 0
    maof = None
    while pos + 8 <= len(d):
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if tag == "MAOF":
            maof = (pos + 8, size)
            break
        pos += 8 + size
    if maof is None:
        return {}
    off, size = maof
    tiles = {}
    for i in range(GRID * GRID):
        if i * 4 + 4 > size:
            break
        offset = struct.unpack_from("<I", d, off + i * 4)[0]
        if offset == 0 or offset + MARE * 2 > len(d):
            continue
        tag = d[offset : offset + 4][::-1].decode("latin1", "ignore")
        chunk_size = struct.unpack_from("<I", d, offset + 4)[0]
        payload = offset + 8 if tag == "MARE" and chunk_size >= MARE * 2 else offset
        if payload + MARE * 2 > len(d):
            continue
        tiles[(i % GRID, i // GRID)] = struct.unpack_from(f"<{MARE}h", d, payload)
    return tiles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV_WDL)
    parser.add_argument("--donor", type=Path, default=DONOR_WDL)
    args = parser.parse_args()

    dev = read_wdl(args.dev)
    donor = read_wdl(args.donor)
    print(f"development WDL tiles: {len(dev)}")
    print(f"3.3.5 development WDL tiles: {len(donor)}")

    both = sorted(set(dev) & set(donor))
    print(f"tiles in both: {len(both)}")

    deltas = []
    for tile in both:
        dv = np.asarray(dev[tile], dtype=np.int32).ravel()[:OUTER]
        nv = np.asarray(donor[tile], dtype=np.int32).ravel()[:OUTER]
        if dv.size != OUTER or nv.size != OUTER:
            continue
        deltas.append((tile, int(np.max(np.abs(dv - nv)))))

    arr = np.asarray([d for _, d in deltas])
    if arr.size == 0:
        print("no comparable tiles")
        return
    for tol in (0, 1, 2, 4, 8, 16, 32):
        n = int((arr <= tol).sum())
        print(f"  max|dZ| <= {tol:2d} shorts ({tol/8:.2f} yd): {n}/{len(arr)} ({n/len(arr):.3f})")
    print(f"  median max|dZ|: {float(np.median(arr)):.1f} shorts ({float(np.median(arr))/8:.2f} yd)")

    exact = [f"{t[0]}_{t[1]}" for t, d in deltas if d == 0]
    print(f"terrain-unchanged tiles (max|dZ| = 0): {len(exact)}")
    if exact:
        print(f"  first 20: {exact[:20]}")


if __name__ == "__main__":
    main()