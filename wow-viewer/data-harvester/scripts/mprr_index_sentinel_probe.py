"""Read-only probe: treat MPRR non-values as indexes/sentinels/windows, not padding.

MPRR leaf fields that look like "non-values" may be indexes or windows into other chunks:
  +0x00 u16 FirstMprlIndex  -> window start into the MPRL array
  +0x02 u8  MprlCount       -> window length
  +0x04 i16 liquid height   -> 0xFFFF sentinel when absent
  +0x06 u16                 -> constant 0; test whether it is a sentinel (e.g. 0xFFFF/0x3FFF)
                               or a window/index that is always "none" in this corpus

This probe validates, per leaf, whether [FirstMprlIndex, FirstMprlIndex+MprlCount) is in-bounds of
the real MPRL array, whether the window is contiguous, and whether +0x06 ever takes a sentinel value.
It also checks the MPRL records in each window for the known 0x3FFF interior sentinel.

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
    leaves = 0
    windows_in_bounds = 0
    windows_out_of_bounds = 0
    windows_empty = 0
    window_len_hist: Counter = Counter()
    pair1high_values: Counter = Counter()
    mprl_interior_sentinel = 0
    mprl_edge_values = 0
    mprl_total = 0
    oob_examples: list[str] = []

    for path in files:
        chunks = read_pm4_chunks(path)
        if "MPRR" not in chunks:
            continue
        data = path.read_bytes()
        mprr_off, mprr_size = chunks["MPRR"]
        mprl_count = chunks["MPRL"][1] // 24 if "MPRL" in chunks else 0
        block_count = mprr_size // 16
        if block_count == 0:
            continue
        raw = np.frombuffer(data[mprr_off : mprr_off + block_count * 16], dtype=np.uint8).reshape(-1, 16)
        for row in raw:
            pair0_low, pair0_high, pair1_low, pair1_high = struct.unpack_from("<HHHH", row.tobytes(), 0)
            leaf_type = pair0_high >> 8
            if leaf_type == 0:
                continue  # inner node
            leaves += 1
            first = pair0_low
            count = pair0_high & 0xFF
            pair1high_values[pair1_high] += 1
            window_len_hist[count] += 1
            if count == 0:
                windows_empty += 1
            elif first + count <= mprl_count:
                windows_in_bounds += 1
            else:
                windows_out_of_bounds += 1
                if len(oob_examples) < 8:
                    oob_examples.append(
                        f"{path.name}: first={first} count={count} mprl_count={mprl_count} type=0x{leaf_type:02X}"
                    )

        # Inspect MPRL records for the known 0x3FFF interior sentinel at +0x16.
        if "MPRL" in chunks:
            mprl_off, mprl_size = chunks["MPRL"]
            n = mprl_size // 24
            mprl_total += n
            for i in range(n):
                base = mprl_off + i * 24
                edge = struct.unpack_from("<h", data, base + 0x14)[0]
                marker = struct.unpack_from("<H", data, base + 0x16)[0]
                if marker == 0x3FFF:
                    mprl_interior_sentinel += 1
                if edge >= 0:
                    mprl_edge_values += 1

    print(f"files scanned: {len(files)}")
    print(f"leaf blocks: {leaves}")
    print(f"MPRL records: {mprl_total}")
    print("\nMPRR leaf MPRL window validation:")
    print(f"  empty window (count=0): {windows_empty}")
    print(f"  in-bounds window:       {windows_in_bounds}")
    print(f"  OUT-OF-BOUNDS window:   {windows_out_of_bounds}")
    print(f"  window length histogram (count : leaves): {dict(sorted(window_len_hist.items()))}")
    if oob_examples:
        print("  out-of-bounds examples:")
        for e in oob_examples:
            print(f"    {e}")
    print("\n+0x06 (Pair1High) distinct values:", dict(pair1high_values))
    print("\nMPRL sentinel check:")
    print(f"  records with +0x16 == 0x3FFF (interior): {mprl_interior_sentinel}")
    print(f"  records with +0x14 edge >= 0:            {mprl_edge_values}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=616)
    args = parser.parse_args()
    run(args.limit)
