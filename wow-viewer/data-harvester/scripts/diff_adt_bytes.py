"""Diff two ADT files and report the differing byte runs, with chunk context.

Usage:
  uv run python scripts/diff_adt_bytes.py <a.adt> <b.adt>
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path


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


def main() -> None:
    a = Path(sys.argv[1]).read_bytes()
    b = Path(sys.argv[2]).read_bytes()
    print(f"a={len(a)} b={len(b)}")
    n = min(len(a), len(b))
    diffs = [i for i in range(n) if a[i] != b[i]]
    print(f"differing bytes: {len(diffs)}")
    if not diffs:
        return

    runs: list[tuple[int, int]] = []
    start = prev = diffs[0]
    for i in diffs[1:]:
        if i != prev + 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    print(f"runs: {len(runs)}")
    for s, e in runs[:40]:
        print(f"  {s}-{e} ({e - s + 1} bytes)")

    # Map the first few runs to top-level chunks.
    chunks = scan_chunks(a)
    for s, e in runs[:10]:
        owner = None
        for tag, off, size in chunks:
            if off <= s < off + size:
                owner = (tag, off, size)
                break
        print(f"  run {s}-{e} -> {owner}")


if __name__ == "__main__":
    main()
