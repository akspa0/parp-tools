"""Determine the real MCVT vertex order by smoothness on a real ADT.

Two candidate layouts for the 145 floats:
  A (interleaved): rows 0..16, even rows 9 vertices, odd rows 8 vertices.
  B (grouped):     first 81 = outer 9x9 (even rows/cols), next 64 = inner 8x8 (odd rows/cols).

The correct layout produces a smooth 17x17 surface; the wrong one produces large jumps between
adjacent vertices. Reports the mean absolute adjacent-vertex difference for each.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"


def chunks(d):
    out = {}
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        out[m] = (pos + 8, s)
        pos += 8 + s
    return out


def layout_a(h):
    g = [[None] * 17 for _ in range(17)]
    idx = 0
    for row in range(17):
        count = 9 if row % 2 == 0 else 8
        for col in range(count):
            x = col * 2 if row % 2 == 0 else col * 2 + 1
            g[row][x] = h[idx]
            idx += 1
    return g


def layout_b(h):
    g = [[None] * 17 for _ in range(17)]
    idx = 0
    for row in range(0, 17, 2):
        for col in range(0, 17, 2):
            g[row][col] = h[idx]
            idx += 1
    for row in range(1, 17, 2):
        for col in range(1, 17, 2):
            g[row][col] = h[idx]
            idx += 1
    return g


def smoothness(g):
    total = 0.0
    n = 0
    for r in range(17):
        for c in range(17):
            if g[r][c] is None:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < 17 and cc < 17 and g[rr][cc] is not None:
                    total += abs(g[r][c] - g[rr][cc])
                    n += 1
    return total / n if n else 0.0


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else MUSEUM / "development_14_50.adt"
    d = path.read_bytes()
    c = chunks(d)
    off, size = c["MCIN"]
    a_sum = b_sum = 0.0
    count = 0
    for i in range(min(256, size // 16)):
        mcnk = struct.unpack_from("<I", d, off + i * 16)[0]
        if mcnk == 0:
            continue
        ofs = struct.unpack_from("<I", d, mcnk + 8 + 0x14)[0]
        if not ofs:
            continue
        h = struct.unpack_from("<145f", d, mcnk + ofs + 8)
        if max(h) - min(h) < 0.5:
            continue
        a_sum += smoothness(layout_a(h))
        b_sum += smoothness(layout_b(h))
        count += 1
    print(f"{path.name}: chunks with relief = {count}")
    print(f"  layout A (interleaved) mean adjacent |dZ| = {a_sum / count:.4f}")
    print(f"  layout B (grouped)     mean adjacent |dZ| = {b_sum / count:.4f}")
    print(f"  smoother: {'A' if a_sum < b_sum else 'B'}")


if __name__ == "__main__":
    main()
