"""Is the WoWMuseum 335-dev development map authentic terrain, or a regenerated stand-in?

The operator suspects the Museum map that the PM4 merge used as its base is not real terrain.
This probe answers that with data: for every tile present in both maps it reads the 145 MCVT
heights per chunk from

  * the real development map  (test_data/development/.../development_X_Y.adt, alpha format:
    reversed fourCC, absolute non-interleaved MCVT), and
  * the Museum map            (test_data/WoWMuseum/335-dev/.../development_X_Y.adt, LK format:
    normal fourCC, MCVT relative to the MCNK base height),

and reports how closely the two agree. If the Museum is a faithful copy of the development
terrain the per-chunk deltas are ~0; if it was regenerated from the WDL they are large.

Read-only. No writes outside stdout.

Usage:
  uv run python scripts/map_source_audit_probe.py [--limit N] [--tolerance 0.1]
"""
from __future__ import annotations

import argparse
import struct
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"

MCVT_SAMPLES = 145


def scan_chunks(d: bytes) -> list[tuple[str, int, int]]:
    """Top-level chunk scan. Returns (tag, payload_offset, size)."""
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
    """Alpha MCVT is 81 outer (9x9 row-major) then 64 inner (8x8 row-major)."""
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
    """Return {(chunkX, chunkY): 145 interleaved absolute heights}."""
    d = path.read_bytes()
    alpha = d[:4] in (b"REVM", b"RDHM")
    chunks = scan_chunks(d)
    out: dict[tuple[int, int], list[float]] = {}
    for tag, off, size in chunks:
        if tag not in ("MCNK", "KNCM") or size < 0x80:
            continue
        cx = struct.unpack_from("<i", d, off + 0x04)[0]
        cy = struct.unpack_from("<i", d, off + 0x08)[0]
        base = struct.unpack_from("<f", d, off + 0x70)[0]
        pos = off + 0x80
        end = off + size
        while pos + 8 <= end:
            sub = d[pos : pos + 4][::-1].decode("latin1", "ignore")
            sub_size = struct.unpack_from("<I", d, pos + 4)[0]
            if pos + 8 + sub_size > end:
                break
            if sub in ("MCVT", "TVCM"):
                if sub_size < MCVT_SAMPLES * 4:
                    break
                raw = list(struct.unpack_from(f"<{MCVT_SAMPLES}f", d, pos + 8))
                heights = reorder_alpha(raw) if sub == "TVCM" else raw
                if not alpha:
                    heights = [h + base for h in heights]
                out[(cx, cy)] = heights
                break
            pos += 8 + sub_size
    return out


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="0 = all common tiles")
    parser.add_argument("--tolerance", type=float, default=0.1, help="yards")
    args = parser.parse_args()

    dev_files = sorted(DEV.glob("development_*_*.adt"))
    dev_tiles: dict[tuple[int, int], Path] = {}
    for p in dev_files:
        t = tile_of(p.stem)
        if t is not None:
            dev_tiles[t] = p
    print(f"development root ADTs: {len(dev_tiles)}")

    museum_tiles: dict[tuple[int, int], Path] = {}
    for p in sorted(MUSEUM.glob("development_*_*.adt")):
        t = tile_of(p.stem)
        if t is not None:
            museum_tiles[t] = p
    print(f"museum root ADTs: {len(museum_tiles)}")

    common = sorted(set(dev_tiles) & set(museum_tiles))
    print(f"tiles in both maps: {len(common)}")
    if args.limit:
        common = common[: args.limit]

    tiles_compared = 0
    chunks_compared = 0
    chunks_within = 0
    all_deltas: list[float] = []
    tile_mean_abs: list[float] = []
    tile_outliers: list[tuple[float, tuple[int, int], float]] = []
    identical_tiles = 0
    large_tiles = 0

    for tile in common:
        dev = read_adt(dev_tiles[tile])
        mus = read_adt(museum_tiles[tile])
        shared = sorted(set(dev) & set(mus))
        if not shared:
            continue
        tiles_compared += 1
        tile_deltas: list[float] = []
        for key in shared:
            a = dev[key]
            b = mus[key]
            for ha, hb in zip(a, b):
                delta = abs(ha - hb)
                tile_deltas.append(delta)
                all_deltas.append(delta)
                chunks_compared += 1
                if delta <= args.tolerance:
                    chunks_within += 1
        mean_abs = statistics.mean(tile_deltas) if tile_deltas else 0.0
        tile_mean_abs.append(mean_abs)
        tile_outliers.append((mean_abs, tile, max(tile_deltas) if tile_deltas else 0.0))
        if mean_abs <= args.tolerance:
            identical_tiles += 1
        if mean_abs > 5.0:
            large_tiles += 1

    print(f"tiles compared: {tiles_compared}")
    print(f"chunk-vertex comparisons: {chunks_compared}")
    if chunks_compared:
        print(f"  within {args.tolerance} yd: {chunks_within}/{chunks_compared} "
              f"({chunks_within / chunks_compared:.4f})")
        print(f"  mean |dZ|: {statistics.mean(all_deltas):.4f} yd")
        print(f"  median |dZ|: {statistics.median(all_deltas):.4f} yd")
        print(f"  max |dZ|: {max(all_deltas):.4f} yd")
    if tile_mean_abs:
        print(f"tiles with mean |dZ| <= {args.tolerance} yd (faithful): {identical_tiles}/{tiles_compared}")
        print(f"tiles with mean |dZ| > 5 yd (regenerated): {large_tiles}/{tiles_compared}")
        print(f"tile mean |dZ| median: {statistics.median(tile_mean_abs):.4f} yd")

    if tile_outliers:
        print("worst tiles by mean |dZ|:")
        for mean_abs, tile, max_abs in sorted(tile_outliers, reverse=True)[:20]:
            print(f"  {tile[0]:>2}_{tile[1]:<2}  mean={mean_abs:9.4f}  max={max_abs:9.4f} yd")

    # Verdict
    if chunks_compared == 0:
        print("VERDICT: inconclusive (no shared chunks)")
    elif chunks_within / chunks_compared >= 0.95:
        print("VERDICT: Museum terrain is a faithful copy of the development terrain")
    elif chunks_within / chunks_compared <= 0.05:
        print("VERDICT: Museum terrain is NOT the development terrain (regenerated/stand-in)")
    else:
        print("VERDICT: Museum terrain partially matches the development terrain")


if __name__ == "__main__":
    main()
