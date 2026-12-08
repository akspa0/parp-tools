"""Print PM4 MSVT/MSCN and Museum placement coordinate ranges for one tile."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"


def chunks(data: bytes):
    out = {}
    pos = 0
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + size > len(data):
            break
        out[tag] = (pos + 8, size)
        pos += 8 + size
    return out


def main():
    tile = sys.argv[1] if len(sys.argv) > 1 else "41_42"
    pm4 = DEV / f"development_{tile}.pm4"
    adt = MUSEUM / f"development_{tile}.adt"
    d = pm4.read_bytes()
    c = chunks(d)
    for name in ("MSVT", "MSCN", "MSPV"):
        if name in c:
            off, size = c[name]
            v = np.frombuffer(d[off : off + size], dtype=np.float32).reshape(-1, 3)
            print(f"{name}: n={len(v)} min={v.min(axis=0)} max={v.max(axis=0)}")
    a = adt.read_bytes()
    ac = chunks(a)
    for name in ("MODF", "MDDF"):
        if name in ac:
            off, size = ac[name]
            stride = 64 if name == "MODF" else 36
            xs, ys, zs = [], [], []
            for i in range(size // stride):
                base = off + i * stride
                x, y, z = struct.unpack_from("<fff", a, base + 8)
                xs.append(x); ys.append(y); zs.append(z)
            print(f"{name}: n={len(xs)} x=[{min(xs):.1f},{max(xs):.1f}] y=[{min(ys):.1f},{max(ys):.1f}] z=[{min(zs):.1f},{max(zs):.1f}]")


if __name__ == "__main__":
    main()
