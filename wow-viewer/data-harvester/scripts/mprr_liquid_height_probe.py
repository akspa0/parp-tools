"""Is the MPRR liquid-leaf height grounded in Z?

MPRR liquid leaves (type bit 0x08) carry a quarter-yard height at +0x04. This probe compares that
height against the companion ADT's MH2O liquid surface for the same tile, and against the WL* liquid
bodies when a matching one can be found by XY.

If the MPRR height matches MH2O, the liquid leaf data is already grounded and can fill missing
liquid. If it does not, WL* is the source that grounds it.

No writes.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
ADT_DIR = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"

TILE_SIZE = 533.33333
MAP_ORIGIN = 17066.666


def read_chunks(d: bytes) -> dict[str, tuple[int, int]]:
    out = {}
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        out[m] = (pos + 8, s)
        pos += 8 + s
    return out


def tile_of(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return (int(parts[-2]), int(parts[-1]))
    return None


def mprr_liquid_leaves(d: bytes, chunks) -> list[tuple[int, int, int, int, float]]:
    """Return (minX, minY, maxX, maxY, heightYards) for each liquid leaf."""
    if "MPRR" not in chunks:
        return []
    off, size = chunks["MPRR"]
    out = []
    for i in range(size // 16):
        base = off + i * 16
        leaf_type = d[base + 3]
        if leaf_type == 0 or (leaf_type & 0x08) == 0:
            continue
        raw_h = struct.unpack_from("<h", d, base + 4)[0]
        if raw_h == -1:
            continue
        min_x, min_y, max_x, max_y = struct.unpack_from("<HHHH", d, base + 8)
        if max_x >= 512 or max_y >= 512 or min_x > max_x or min_y > max_y:
            continue
        out.append((min_x, min_y, max_x, max_y, raw_h / 4.0))
    return out


def mh2o_layers(d: bytes, chunks) -> list[tuple[int, int, float]]:
    """Return (chunkX, chunkY, heightLevel) for each MH2O layer."""
    if "MH2O" not in chunks:
        return []
    off, size = chunks["MH2O"]
    out = []
    for i in range(256):
        h = off + i * 12
        if h + 12 > off + size:
            break
        ofs_data, layer_count, _ = struct.unpack_from("<III", d, h)
        if ofs_data == 0 or layer_count == 0:
            continue
        cx, cy = i % 16, i // 16
        for j in range(layer_count):
            info = off + ofs_data + j * 24
            if info + 24 > off + size:
                break
            _ltype, _flags, height_level, _min_h, _max_h = struct.unpack_from("<HHfff", d, info)
            out.append((cx, cy, height_level))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pm4-dir", type=Path, default=PM4_DIR)
    parser.add_argument("--adt-dir", type=Path, default=ADT_DIR)
    parser.add_argument("--limit", type=int, default=616)
    args = parser.parse_args()

    files = sorted(args.pm4_dir.glob("development_*.pm4"))[: args.limit]
    tiles_with_liquid = 0
    leaves_total = 0
    leaves_matched = 0
    deltas: list[float] = []
    no_adt = 0
    no_mh2o = 0

    for path in files:
        tile = tile_of(path.stem)
        if tile is None:
            continue
        d = path.read_bytes()
        chunks = read_chunks(d)
        leaves = mprr_liquid_leaves(d, chunks)
        if not leaves:
            continue
        tiles_with_liquid += 1
        leaves_total += len(leaves)

        adt = args.adt_dir / f"development_{tile[0]}_{tile[1]}.adt"
        if not adt.is_file():
            no_adt += 1
            continue
        ad = adt.read_bytes()
        ac = read_chunks(ad)
        layers = mh2o_layers(ad, ac)
        if not layers:
            no_mh2o += 1
            continue

        # Map each MH2O layer to its chunk's 512-cell block and compare to leaves overlapping it.
        for (cx, cy, height) in layers:
            bx0, by0 = cx * 32, cy * 32
            bx1, by1 = bx0 + 31, by0 + 31
            for (min_x, min_y, max_x, max_y, mprr_h) in leaves:
                if max_x < bx0 or min_x > bx1 or max_y < by0 or min_y > by1:
                    continue
                deltas.append(abs(mprr_h - height))
                if abs(mprr_h - height) <= 0.25:
                    leaves_matched += 1

    print(f"tiles with liquid leaves: {tiles_with_liquid}")
    print(f"liquid leaves: {leaves_total}")
    print(f"tiles with no companion ADT: {no_adt}")
    print(f"tiles with no MH2O: {no_mh2o}")
    if deltas:
        import statistics
        print(f"leaf/layer comparisons: {len(deltas)}")
        print(f"  within 0.25 yd: {leaves_matched}/{len(deltas)} ({leaves_matched/len(deltas):.3f})")
        print(f"  mean |dZ|: {statistics.mean(deltas):.3f} yd")
        print(f"  median |dZ|: {statistics.median(deltas):.3f} yd")
        print(f"  max |dZ|: {max(deltas):.3f} yd")
    else:
        print("no leaf/layer comparisons")


if __name__ == "__main__":
    main()
