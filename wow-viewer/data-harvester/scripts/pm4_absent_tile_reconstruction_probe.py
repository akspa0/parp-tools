"""Read-only probe: reconstruct what we know about PM4 tiles absent from disk.

Cross-tile MSLK links carry a packed target tile address in LinkId:
  low byte = targetX, next byte = targetY, upper 16 bits = 0xFFFF cross-tile marker.
RefIndex (+0x10 u16) names the target tile's MSUR polygon.

For every target tile that is NOT present on disk, this probe aggregates the links that point to
it: how many, from which source tiles, what RefIndex range, what link types. That is the "ghost
data" we already hold about absent tiles — enough to know a tile exists, its surface count lower
bound, and its adjacency, even though the file is missing.

No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import struct
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"


def read_pm4_chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    chunks: dict[str, tuple[int, int]] = {}
    pos = 0
    total = len(data)
    while pos + 8 <= total:
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunks[magic] = (pos + 8, size)
        pos += 8 + size
    return chunks


def run(limit: int) -> None:
    files = sorted(PM4_DIR.glob("development_*.pm4"))[:limit]
    present: set[tuple[int, int]] = set()
    for path in files:
        parts = path.stem.split("_")
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
            present.add((int(parts[-2]), int(parts[-1])))

    # target tile -> aggregate
    ghost_links: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    # (sourceX, sourceY, refIndex, typeFlags)
    total_cross = 0
    total_links = 0

    for path in files:
        chunks = read_pm4_chunks(path)
        if "MSLK" not in chunks:
            continue
        parts = path.stem.split("_")
        if len(parts) < 3 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        src_x, src_y = int(parts[-2]), int(parts[-1])
        off, size = chunks["MSLK"]
        data = path.read_bytes()
        n = size // 20
        for i in range(n):
            base = off + i * 20
            type_flags = data[base]
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            ref_index = struct.unpack_from("<H", data, base + 0x10)[0]
            total_links += 1
            upper = (link_id >> 16) & 0xFFFF
            if upper != 0xFFFF:
                continue
            tx = link_id & 0xFF
            ty = (link_id >> 8) & 0xFF
            if (tx, ty) == (src_x, src_y):
                continue  # local link
            total_cross += 1
            if (tx, ty) not in present:
                ghost_links[(tx, ty)].append((src_x, src_y, ref_index, type_flags))

    print(f"files scanned: {len(files)}; present tiles: {len(present)}")
    print(f"total MSLK links: {total_links}; cross-tile links: {total_cross}")
    print(f"absent target tiles referenced: {len(ghost_links)}")
    total_ghost_links = sum(len(v) for v in ghost_links.values())
    print(f"links pointing to absent tiles: {total_ghost_links}")

    print("\nabsent tiles by link count (top 20):")
    ranked = sorted(ghost_links.items(), key=lambda kv: len(kv[1]), reverse=True)
    for (tx, ty), links in ranked[:20]:
        refs = [l[2] for l in links]
        types = Counter(l[3] for l in links)
        sources = {(l[0], l[1]) for l in links}
        print(f"  tile {tx:02d}_{ty:02d}: links={len(links)} sources={len(sources)} "
              f"refIndex={min(refs)}..{max(refs)} types={dict(types)}")

    # Aggregate: how many absent tiles have >=1 link, and the RefIndex lower bound they imply.
    print("\nsummary:")
    print(f"  absent tiles with >=1 link: {len(ghost_links)}")
    print(f"  absent tiles with >=2 links: {sum(1 for v in ghost_links.values() if len(v) >= 2)}")
    print(f"  max links to one absent tile: {max((len(v) for v in ghost_links.values()), default=0)}")
    all_refs = [l[2] for v in ghost_links.values() for l in v]
    if all_refs:
        print(f"  RefIndex range across absent targets: {min(all_refs)}..{max(all_refs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=616)
    args = parser.parse_args()
    run(args.limit)
