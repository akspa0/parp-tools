"""Read-only probe: are the Museum's ADTs real terrain, and do they carry objects?

Compares by tile coordinate (not filename, because the PM4 source uses zero-padded names
like `development_00_00` while the Museum and the PM4 export use `development_0_0`).

For every Museum ADT report:
  - how many of the 256 MCNK chunks have a real MCVT (ofsHeight != 0, MCVT size 580);
  - how many chunks are fully holed (holes == 0xFFFF);
  - how many MDDF/MODF object placements the tile carries.

Then report the same for the subset of tiles that have a PM4 file.

This decides whether a Museum+PM4 merge has anything to fill. If the Museum tiles are
already complete, the "missing terrain" premise applies to the development corpus, not the
Museum, and the merge is a no-op by construction.

No writes.
"""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

MCNK_COUNT = 256
MCVT_SIZE = 145 * 4
TILE_RE = re.compile(r"_(\d+)_(\d+)$")


def tile_of(stem: str) -> tuple[int, int] | None:
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def read_chunks(data: bytes) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = (pos + 8, size)
        pos += 8 + size
    return out


def tile_stats(path: Path) -> dict[str, int]:
    data = path.read_bytes()
    chunks = read_chunks(data)
    stats = {"chunksWithTerrain": 0, "chunksHoled": 0, "chunksMissing": 0, "mddf": 0, "modf": 0}
    if "MDDF" in chunks:
        stats["mddf"] = chunks["MDDF"][1] // 36
    if "MODF" in chunks:
        stats["modf"] = chunks["MODF"][1] // 64
    if "MCIN" not in chunks:
        stats["chunksMissing"] = MCNK_COUNT
        return stats

    mcin_off, mcin_size = chunks["MCIN"]
    entries = min(MCNK_COUNT, mcin_size // 16)
    for i in range(entries):
        mcnk_off = struct.unpack_from("<I", data, mcin_off + i * 16)[0]
        if mcnk_off == 0 or mcnk_off + 0x48 > len(data):
            stats["chunksMissing"] += 1
            continue
        # MCNK header fields are relative to the MCNK chunk start, which includes the
        # 8-byte chunk header; the header body begins at mcnk_off + 8.
        ofs_height = struct.unpack_from("<I", data, mcnk_off + 8 + 0x14)[0]
        holes = struct.unpack_from("<H", data, mcnk_off + 8 + 0x3C)[0]
        if holes == 0xFFFF:
            stats["chunksHoled"] += 1
        if ofs_height == 0:
            stats["chunksMissing"] += 1
            continue
        sub = mcnk_off + ofs_height
        if sub + 8 > len(data):
            stats["chunksMissing"] += 1
            continue
        magic = data[sub : sub + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, sub + 4)[0]
        if magic == "MCVT" and size == MCVT_SIZE:
            stats["chunksWithTerrain"] += 1
        else:
            stats["chunksMissing"] += 1
    return stats


def summarize(label: str, paths: list[Path]) -> None:
    complete = partial = 0
    terrain = holed = missing = mddf = modf = 0
    tiles_with_objects = 0
    for path in paths:
        s = tile_stats(path)
        terrain += s["chunksWithTerrain"]
        holed += s["chunksHoled"]
        missing += s["chunksMissing"]
        mddf += s["mddf"]
        modf += s["modf"]
        if s["mddf"] or s["modf"]:
            tiles_with_objects += 1
        if s["chunksWithTerrain"] == MCNK_COUNT:
            complete += 1
        else:
            partial += 1
    total_chunks = len(paths) * MCNK_COUNT
    print(f"[{label}] tiles={len(paths)}")
    print(f"  tiles with all 256 chunks carrying MCVT: {complete}")
    print(f"  tiles with some chunks missing terrain: {partial}")
    print(f"  chunks with real MCVT: {terrain} / {total_chunks}")
    print(f"  chunks fully holed (holes==0xFFFF): {holed}")
    print(f"  chunks missing terrain: {missing}")
    print(f"  MDDF placements: {mddf}")
    print(f"  MODF placements: {modf}")
    print(f"  tiles carrying any object: {tiles_with_objects}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--pm4-src", type=Path, default=PM4_SRC)
    args = parser.parse_args()

    museum_by_tile: dict[tuple[int, int], Path] = {}
    for p in args.museum.glob("*.adt"):
        t = tile_of(p.stem)
        if t is not None:
            museum_by_tile[t] = p

    pm4_tiles = {t for p in args.pm4_src.glob("*.pm4") if (t := tile_of(p.stem)) is not None}

    print(f"Museum ADTs: {len(museum_by_tile)}")
    print(f"PM4 tiles: {len(pm4_tiles)}")
    print(f"PM4 tiles present in Museum: {len(pm4_tiles & set(museum_by_tile))}")
    print(f"PM4 tiles absent from Museum: {len(pm4_tiles - set(museum_by_tile))}")
    print()

    summarize("whole Museum", list(museum_by_tile.values()))
    print()
    subset = [museum_by_tile[t] for t in sorted(pm4_tiles & set(museum_by_tile))]
    summarize("Museum tiles that have a PM4", subset)


if __name__ == "__main__":
    main()
