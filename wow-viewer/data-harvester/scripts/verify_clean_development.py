"""Verify the clean development rebuild.

Checks, per tile:
  1. Terrain: the output MCVT absolute heights equal the development ADT's absolute heights
     (for tiles that have a development root ADT).
  2. Non-mesh bytes: every byte outside the MCVT/MCNR subchunks equals the Museum source byte.
  3. The 9 known-bad tiles report mean |dZ| against the development ADT.

Read-only. No writes outside stdout.

Usage:
  uv run python scripts/verify_clean_development.py [--out <dir>] [--museum <dir>] [--dev <dir>]
"""
from __future__ import annotations

import argparse
import statistics
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "output" / "exports" / "clean_development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

MCVT_SAMPLES = 145
BAD_TILES = {
    (25, 34), (15, 34), (18, 34), (26, 34), (48, 17),
    (25, 35), (18, 37), (18, 36), (18, 35),
}


def scan_chunks(d: bytes) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    pos = 0
    while pos + 8 <= len(d):
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if pos + 8 + size > len(d):
            break
        out.append((tag, pos + 8, size))
        pos += 8 + size
    return out


def reorder_alpha(raw: list[float]) -> list[float]:
    interleaved = [0.0] * MCVT_SAMPLES
    dst = 0
    for row in range(17):
        if row % 2 == 0:
            outer_row = row // 2
            for col in range(9):
                interleaved[dst] = raw[outer_row * 9 + col]
                dst += 1
        else:
            inner_row = row // 2
            for col in range(8):
                interleaved[dst] = raw[81 + inner_row * 8 + col]
                dst += 1
    return interleaved


def read_adt(path: Path) -> dict[tuple[int, int], list[float]]:
    """Absolute MCVT heights per chunk.

    Both the development root ADT and the Museum/output use reversed fourCC tags and the SAME
    interleaved MCVT order, stored relative to the MCNK base height at +0x70. There is no grouped
    alpha reorder: measured on tile 0_0, raw + base equals the Museum absolute height exactly.
    """
    d = path.read_bytes()
    out: dict[tuple[int, int], list[float]] = {}
    for tag, off, size in scan_chunks(d):
        if tag not in ("MCNK", "KNCM") or size < 0x80:
            continue
        cx = struct.unpack_from("<i", d, off + 0x04)[0]
        cy = struct.unpack_from("<i", d, off + 0x08)[0]
        base = struct.unpack_from("<f", d, off + 0x70)[0]
        ofs_height = struct.unpack_from("<i", d, off + 0x14)[0]
        # ofsHeight is relative to the MCNK payload and already points at the MCVT data.
        if ofs_height <= 0 or off + ofs_height + (MCVT_SAMPLES * 4) > off + size:
            continue
        raw = list(struct.unpack_from(f"<{MCVT_SAMPLES}f", d, off + ofs_height))
        out[(cx, cy)] = [h + base for h in raw]
    return out


def mesh_ranges(d: bytes) -> list[tuple[int, int]]:
    """Byte ranges of MCVT/MCNR payloads (the only bytes allowed to differ).

    Uses the MCNK header offsets, not a subchunk walk: the Museum's RNCM size field is 435 while
    the region is 448 bytes (13 padding), so a size-driven walk desyncs after MCNR.
    """
    ranges: list[tuple[int, int]] = []
    for tag, off, size in scan_chunks(d):
        if tag not in ("MCNK", "KNCM") or size < 0x80:
            continue
        ofs_height = struct.unpack_from("<i", d, off + 0x14)[0]
        ofs_normal = struct.unpack_from("<i", d, off + 0x18)[0]
        # Both offsets are relative to the MCNK payload and already point at the data.
        if ofs_height > 0:
            ranges.append((off + ofs_height, off + ofs_height + (MCVT_SAMPLES * 4)))
        if ofs_normal > 0:
            ranges.append((off + ofs_normal, off + ofs_normal + 448))
    return ranges


def non_mesh_diff(museum: bytes, out: bytes) -> int:
    """Count differing bytes outside the MCVT/MCNR ranges and outside appended/trimmed tails."""
    ranges = mesh_ranges(museum)
    limit = min(len(museum), len(out))
    diff = 0
    ri = 0
    for i in range(limit):
        while ri < len(ranges) and i >= ranges[ri][1]:
            ri += 1
        if ri < len(ranges) and ranges[ri][0] <= i < ranges[ri][1]:
            continue
        if museum[i] != out[i]:
            diff += 1
    # Bytes appended after the Museum file are the MH2O fill (allowed).
    return diff


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--dev", type=Path, default=DEV)
    args = parser.parse_args()

    out_tiles: dict[tuple[int, int], Path] = {}
    for p in sorted(args.out.glob("development_*_*.adt")):
        t = tile_of(p.stem)
        if t is not None:
            out_tiles[t] = p
    dev_tiles: dict[tuple[int, int], Path] = {}
    for p in sorted(args.dev.glob("development_*_*.adt")):
        t = tile_of(p.stem)
        if t is not None:
            dev_tiles[t] = p
    museum_tiles: dict[tuple[int, int], Path] = {}
    for p in sorted(args.museum.glob("development_*_*.adt")):
        t = tile_of(p.stem)
        if t is not None:
            museum_tiles[t] = p

    print(f"output tiles: {len(out_tiles)}")
    print(f"development tiles: {len(dev_tiles)}")
    print(f"museum tiles: {len(museum_tiles)}")

    # 1. Terrain accuracy on tiles with a development ADT.
    terrain_tiles = 0
    terrain_vertices = 0
    terrain_within = 0
    terrain_deltas: list[float] = []
    bad_report: list[tuple[float, tuple[int, int]]] = []
    for tile in sorted(set(out_tiles) & set(dev_tiles)):
        dev = read_adt(dev_tiles[tile])
        if not dev:
            continue
        out = read_adt(out_tiles[tile])
        shared = sorted(set(dev) & set(out))
        if not shared:
            continue
        terrain_tiles += 1
        tile_deltas: list[float] = []
        for key in shared:
            for a, b in zip(dev[key], out[key]):
                delta = abs(a - b)
                tile_deltas.append(delta)
                terrain_deltas.append(delta)
                terrain_vertices += 1
                if delta <= 0.01:
                    terrain_within += 1
        if tile in BAD_TILES:
            bad_report.append((statistics.mean(tile_deltas), tile))

    print(f"\nterrain tiles compared: {terrain_tiles}")
    print(f"terrain vertices compared: {terrain_vertices}")
    if terrain_vertices:
        print(f"  within 0.01 yd: {terrain_within}/{terrain_vertices} "
              f"({terrain_within / terrain_vertices:.4f})")
        print(f"  mean |dZ|: {statistics.mean(terrain_deltas):.6f} yd")
        print(f"  max |dZ|: {max(terrain_deltas):.6f} yd")
    print("  known-bad tiles:")
    for mean_abs, tile in sorted(bad_report, reverse=True):
        print(f"    {tile[0]:>2}_{tile[1]:<2} mean |dZ| = {mean_abs:.6f} yd")

    # 2. Non-mesh byte identity against the Museum source.
    checked = 0
    clean = 0
    dirty: list[tuple[int, tuple[int, int]]] = []
    for tile, out_path in sorted(out_tiles.items()):
        museum_path = museum_tiles.get(tile)
        if museum_path is None:
            continue
        checked += 1
        diff = non_mesh_diff(museum_path.read_bytes(), out_path.read_bytes())
        if diff == 0:
            clean += 1
        else:
            dirty.append((diff, tile))

    print(f"\nnon-mesh byte identity: {clean}/{checked} tiles clean")
    if dirty:
        print("  tiles with non-mesh differences (ghost rebuilds are expected):")
        for diff, tile in sorted(dirty, reverse=True)[:20]:
            print(f"    {tile[0]:>2}_{tile[1]:<2} differing bytes = {diff}")


if __name__ == "__main__":
    main()
