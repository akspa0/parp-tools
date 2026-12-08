"""Read-only probe: are there hidden signals in the MPRR 16-byte block?

MPRR block layout (verified against Pm4ResearchChunkModels.MprrBlock16.Classify):
  leaf:  +0x00 u16 MPRL first index | +0x02 u8 MPRL count | +0x03 u8 type
         +0x04 i16 liquid height (0xFFFF absent) | +0x06 u16 UNCONSTRAINED on liquid leaves,
         required 0 on plain leaves | +0x08..+0x0E u16 bounds (minX,minY,maxX,maxY)
  inner: +0x00/+0x04/+0x08/+0x0C u16 child indices; +0x02/+0x06/+0x0A/+0x0E required 0

This probe reports, per byte offset, the distinct-value count and top values across the real
corpus, and specifically tests whether +0x06 on liquid leaves carries a repeatable signal
(correlation with liquid height / type) or is always zero.

No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import struct
from collections import Counter
from pathlib import Path

import numpy as np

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
    byte_distinct: list[set[int]] = [set() for _ in range(16)]
    byte_top: list[Counter] = [Counter() for _ in range(16)]
    leaf_count = 0
    liquid_leaf_count = 0
    pair1high_nonzero_plain = 0
    pair1high_liquid_values: Counter = Counter()
    liquid_height_by_pair1high: dict[int, list[int]] = {}
    type_by_pair1high: dict[int, Counter] = {}

    for path in files:
        chunks = read_pm4_chunks(path)
        if "MPRR" not in chunks:
            continue
        off, size = chunks["MPRR"]
        data = path.read_bytes()
        block_count = size // 16
        if block_count == 0:
            continue
        raw = np.frombuffer(data[off : off + block_count * 16], dtype=np.uint8).reshape(-1, 16)
        for row in raw:
            for i in range(16):
                byte_distinct[i].add(int(row[i]))
                byte_top[i][int(row[i])] += 1
            pair0_low, pair0_high, pair1_low, pair1_high = struct.unpack_from("<HHHH", row.tobytes(), 0)
            leaf_type = pair0_high >> 8
            if leaf_type == 0:
                continue  # inner node
            leaf_count += 1
            is_liquid = (leaf_type & 0x08) != 0
            if is_liquid:
                liquid_leaf_count += 1
                pair1high_liquid_values[pair1_high] += 1
                liquid_height_by_pair1high.setdefault(pair1_high, []).append(pair1_low)
                type_by_pair1high.setdefault(pair1_high, Counter())[leaf_type] += 1
            elif pair1_high != 0:
                pair1high_nonzero_plain += 1

    print(f"files scanned: {len(files)}")
    print(f"leaf blocks: {leaf_count}; liquid leaves: {liquid_leaf_count}")
    print("\nper-byte distinct-value counts (0 = constant, >1 = varies):")
    for i in range(16):
        top = byte_top[i].most_common(3)
        print(f"  +0x{i:02X}: distinct={len(byte_distinct[i]):3d} top={top}")
    print(f"\nplain leaves with +0x06 != 0: {pair1high_nonzero_plain} (should be 0 by Classify)")
    print(f"liquid leaves +0x06 distinct values: {len(pair1high_liquid_values)}")
    for value, count in pair1high_liquid_values.most_common(8):
        heights = liquid_height_by_pair1high[value]
        types = type_by_pair1high[value]
        print(f"  +0x06=0x{value:04X}: n={count} liquid_height_range={min(heights)}..{max(heights)} "
              f"types={dict(types)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    run(args.limit)
