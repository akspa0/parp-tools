"""Match development map tiles to donor-map tiles by WDL height.

A WDL tile is 17x17 outer + 16x16 inner shorts. Two tiles are the same place with the same macro
terrain when their WDL heights match. This compares the development WDL against a donor WDL and
reports, per tile, whether the donor is an exact match, a near match, or different.

Exact matches are the candidates for copying real donor MCVT/MCNR into the development tile.

Usage:
  uv run python scripts/wdl_tile_matcher_probe.py --dev <development.wdl> --donor <donor.wdl> \
      [--tolerance 0] [--out matches.json]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_WDL = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
DONOR_WDL = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development" / "development.wdl"

GRID = 64
MARE = (17 * 17) + (16 * 16)


def read_chunks(d: bytes):
    out = {}
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        out[m] = (pos + 8, s)
        pos += 8 + s
    return out


def read_wdl(path: Path) -> dict[tuple[int, int], tuple[int, ...]]:
    d = path.read_bytes()
    c = read_chunks(d)
    if "MAOF" not in c:
        return {}
    maof_off, maof_size = c["MAOF"]
    tiles: dict[tuple[int, int], tuple[int, ...]] = {}
    for i in range(GRID * GRID):
        if i * 4 + 4 > maof_size:
            break
        # MAOF offsets are absolute file offsets to a MARE chunk (tag + size + payload).
        offset = struct.unpack_from("<I", d, maof_off + i * 4)[0]
        if offset == 0 or offset + MARE * 2 > len(d):
            continue
        tag = d[offset : offset + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, offset + 4)[0]
        payload = offset + 8 if tag == "MARE" and size >= MARE * 2 else offset
        if payload + MARE * 2 > len(d):
            continue
        tiles[(i % GRID, i // GRID)] = struct.unpack_from(f"<{MARE}h", d, payload)
    return tiles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV_WDL)
    parser.add_argument("--donor", type=Path, default=DONOR_WDL)
    parser.add_argument("--tolerance", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    dev = read_wdl(args.dev)
    donor = read_wdl(args.donor)
    print(f"development WDL tiles: {len(dev)}")
    print(f"donor WDL tiles: {len(donor)}")

    exact = []
    near = []
    different = []
    missing = []

    for tile, heights in sorted(dev.items()):
        donor_heights = donor.get(tile)
        if donor_heights is None:
            missing.append(tile)
            continue
        max_delta = max(abs(a - b) for a, b in zip(heights, donor_heights))
        if max_delta == 0:
            exact.append(tile)
        elif max_delta <= args.tolerance:
            near.append((tile, max_delta))
        else:
            different.append((tile, max_delta))

    print(f"exact matches (max |dZ| = 0): {len(exact)}")
    print(f"near matches (0 < max |dZ| <= {args.tolerance}): {len(near)}")
    print(f"different: {len(different)}")
    print(f"donor missing the tile: {len(missing)}")
    if different:
        sample = sorted(different, key=lambda t: t[1])[:10]
        print(f"  smallest differences: {sample}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "developmentWdl": str(args.dev),
            "donorWdl": str(args.donor),
            "tolerance": args.tolerance,
            "exact": [f"{x}_{y}" for (x, y) in exact],
            "near": [{"tile": f"{x}_{y}", "maxDelta": d} for (x, y), d in near],
            "different": [{"tile": f"{x}_{y}", "maxDelta": d} for (x, y), d in different],
            "missing": [f"{x}_{y}" for (x, y) in missing],
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"matches written to {args.out}")


if __name__ == "__main__":
    main()