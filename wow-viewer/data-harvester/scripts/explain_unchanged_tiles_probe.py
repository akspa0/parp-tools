"""Explain why some merged tiles have unchanged MCVT.

For each PM4 tile, report:
  - MPRR block count (0 = empty stub),
  - steep leaf count,
  - whether the merged MCVT differs from the Museum.

If unchanged tiles are exactly the ones with no steep leaves, the merge is behaving as
designed: MPRR carries no ground Z, so it can only add relief where it classifies steep.
"""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MERGED = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

TILE_RE = re.compile(r"_(\d+)_(\d+)$")


def tile_of(stem: str):
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def read_chunks(data: bytes):
    out = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = (pos + 8, size)
        pos += 8 + size
    return out


def mprr_stats(path: Path):
    data = path.read_bytes()
    chunks = read_chunks(data)
    if "MPRR" not in chunks:
        return 0, 0
    off, size = chunks["MPRR"]
    blocks = size // 16
    steep = 0
    for i in range(blocks):
        base = off + i * 16
        leaf_type = data[base + 3]
        if leaf_type == 0x05:
            steep += 1
    return blocks, steep


def mcvt_signature(path: Path):
    data = path.read_bytes()
    chunks = read_chunks(data)
    if "MCIN" not in chunks:
        return None
    off, size = chunks["MCIN"]
    sig = []
    for i in range(min(256, size // 16)):
        mcnk = struct.unpack_from("<I", data, off + i * 16)[0]
        if mcnk == 0:
            sig.append(0.0)
            continue
        ofs_h = struct.unpack_from("<I", data, mcnk + 8 + 0x14)[0]
        if not ofs_h:
            sig.append(0.0)
            continue
        sub = mcnk + ofs_h
        vals = struct.unpack_from("<145f", data, sub + 8)
        sig.append(sum(vals))
    return tuple(sig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--merged", type=Path, default=MERGED)
    parser.add_argument("--pm4-src", type=Path, default=PM4_SRC)
    args = parser.parse_args()

    pm4_by_tile = {t: p for p in args.pm4_src.glob("*.pm4") if (t := tile_of(p.stem))}
    museum_by_tile = {t: p for p in args.museum.glob("*.adt") if (t := tile_of(p.stem))}
    merged_by_tile = {t: p for p in args.merged.glob("*.adt") if (t := tile_of(p.stem))}

    changed = unchanged = 0
    unchanged_empty = unchanged_no_steep = unchanged_has_steep = 0
    changed_empty = 0
    for tile in sorted(pm4_by_tile):
        if tile not in museum_by_tile or tile not in merged_by_tile:
            continue
        blocks, steep = mprr_stats(pm4_by_tile[tile])
        same = mcvt_signature(museum_by_tile[tile]) == mcvt_signature(merged_by_tile[tile])
        if same:
            unchanged += 1
            if blocks == 0:
                unchanged_empty += 1
            elif steep == 0:
                unchanged_no_steep += 1
            else:
                unchanged_has_steep += 1
        else:
            changed += 1
            if blocks == 0:
                changed_empty += 1

    print(f"tiles compared: {changed + unchanged}")
    print(f"  MCVT changed: {changed}")
    print(f"  MCVT unchanged: {unchanged}")
    print(f"    unchanged with empty MPRR (blocks=0): {unchanged_empty}")
    print(f"    unchanged with MPRR but 0 steep leaves: {unchanged_no_steep}")
    print(f"    unchanged with MPRR and >=1 steep leaf: {unchanged_has_steep}")
    print(f"  changed with empty MPRR: {changed_empty}")


if __name__ == "__main__":
    main()
