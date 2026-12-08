"""Read-only probe: find rarely-set bits ("low signal bands") in MPRR and MPRL records.

The operator suspects hidden structure in bits that are almost always 0 but occasionally 1 — the
kind of low-signal band the UI weak-signal amplifier is for. This probe counts, per byte offset and
per bit, how often the bit is set across all records, and reports bits in the "rare but non-zero"
band (0 < fraction < threshold). A bit that is always 0 is padding; a bit that is always 1 is a
constant; a bit that is rare-but-non-zero is a candidate hidden signal.

No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import struct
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


def scan_chunk(files, chunk_name: str, stride: int, rare_threshold: float) -> None:
    bit_counts: dict[int, np.ndarray] = {}
    total_records = 0
    for path in files:
        chunks = read_pm4_chunks(path)
        if chunk_name not in chunks:
            continue
        off, size = chunks[chunk_name]
        n = size // stride
        if n == 0:
            continue
        data = path.read_bytes()
        raw = np.frombuffer(data[off : off + n * stride], dtype=np.uint8).reshape(-1, stride)
        total_records += n
        for byte_off in range(stride):
            col = raw[:, byte_off]
            if byte_off not in bit_counts:
                bit_counts[byte_off] = np.zeros(8, dtype=np.int64)
            for bit in range(8):
                bit_counts[byte_off][bit] += int(((col >> bit) & 1).sum())

    print(f"\n=== {chunk_name} ({stride}-byte stride, {total_records} records) ===")
    if total_records == 0:
        print("  no records")
        return
    rare: list[str] = []
    for byte_off in sorted(bit_counts):
        for bit in range(8):
            frac = bit_counts[byte_off][bit] / total_records
            if 0.0 < frac < rare_threshold:
                rare.append(f"  +0x{byte_off:02X} bit {bit} (0x{1 << bit:02X}): set {frac*100:.4f}% "
                            f"({bit_counts[byte_off][bit]}/{total_records})")
    if rare:
        print(f"  rare-but-non-zero bits (< {rare_threshold*100:.1f}%):")
        for line in rare:
            print(line)
    else:
        print(f"  no rare-but-non-zero bits (< {rare_threshold*100:.1f}%)")


def run(limit: int, rare_threshold: float) -> None:
    files = sorted(PM4_DIR.glob("development_*.pm4"))[:limit]
    print(f"files scanned: {len(files)}; rare threshold: {rare_threshold*100:.1f}%")
    scan_chunk(files, "MPRR", 16, rare_threshold)
    scan_chunk(files, "MPRL", 24, rare_threshold)
    scan_chunk(files, "MSLK", 20, rare_threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=616)
    parser.add_argument("--rare-threshold", type=float, default=0.05)
    args = parser.parse_args()
    run(args.limit, args.rare_threshold)
