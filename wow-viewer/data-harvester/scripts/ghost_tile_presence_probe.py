"""Read-only probe: where do the 59 PM4 ghost tiles actually exist?

The ghost tiles are the tiles referenced by PM4 cross-tile MSLK links but absent from the
development PM4 corpus. This probe lists them and checks presence in:
  - the development PM4 corpus (expected absent by definition),
  - the development ADT corpus (if any),
  - the WoWMuseum 335-dev ADT corpus.

That decides whether a merged output already contains them (via the Museum) or whether they
must be regenerated from PM4 link geometry.

No writes.
"""
from __future__ import annotations

import argparse
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
DEV_ADT = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"


def read_pm4_chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    chunks: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunks[magic] = (pos + 8, size)
        pos += 8 + size
    return chunks


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return (int(parts[-2]), int(parts[-1]))
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pm4-dir", type=Path, default=PM4_DIR)
    parser.add_argument("--dev-adt", type=Path, default=DEV_ADT)
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    args = parser.parse_args()

    files = sorted(args.pm4_dir.glob("development_*.pm4"))
    present = {t for p in files if (t := tile_of(p.stem)) is not None}

    ghost: dict[tuple[int, int], int] = defaultdict(int)
    for path in files:
        chunks = read_pm4_chunks(path)
        if "MSLK" not in chunks:
            continue
        src = tile_of(path.stem)
        if src is None:
            continue
        off, size = chunks["MSLK"]
        data = path.read_bytes()
        for i in range(size // 20):
            base = off + i * 20
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            if ((link_id >> 16) & 0xFFFF) != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) == src:
                continue
            if (tx, ty) not in present:
                ghost[(tx, ty)] += 1

    dev_adts = {t for p in args.dev_adt.glob("*.adt") if (t := tile_of(p.stem)) is not None}
    museum_adts = {t for p in args.museum.glob("*.adt") if (t := tile_of(p.stem)) is not None}

    print(f"PM4 files: {len(files)}  present tiles: {len(present)}")
    print(f"ghost tiles: {len(ghost)}")
    print(f"development ADTs: {len(dev_adts)}  museum ADTs: {len(museum_adts)}")
    print()

    in_dev = sorted(t for t in ghost if t in dev_adts)
    in_museum = sorted(t for t in ghost if t in museum_adts)
    nowhere = sorted(t for t in ghost if t not in dev_adts and t not in museum_adts)

    print(f"ghost tiles present in development ADTs: {len(in_dev)}")
    print(f"ghost tiles present in Museum ADTs: {len(in_museum)}")
    print(f"ghost tiles present in NEITHER: {len(nowhere)}")
    print()
    print("ghost tiles (x_y, links, dev, museum):")
    for (tx, ty) in sorted(ghost, key=lambda t: -ghost[t]):
        print(f"  {tx:02d}_{ty:02d} links={ghost[(tx, ty)]:4d} "
              f"dev={'Y' if (tx, ty) in dev_adts else 'n'} "
              f"museum={'Y' if (tx, ty) in museum_adts else 'n'}")


if __name__ == "__main__":
    main()
