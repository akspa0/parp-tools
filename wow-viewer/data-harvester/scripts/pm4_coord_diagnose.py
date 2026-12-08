"""Diagnose the coordinate spaces: tile-centre markers vs PM4 MSVT/MSPV vertices."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
TILE = 533.33333
ORIGIN = 32.0 * TILE


def chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    out = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = (pos + 8, size)
        pos += 8 + size
    return out


for tile in ["14_50", "29_18", "32_23", "42_49"]:
    path = PM4_DIR / f"development_{tile}.pm4"
    if not path.is_file():
        continue
    tx, ty = (int(x) for x in tile.split("_"))
    c = chunks(path)
    data = path.read_bytes()
    print(f"\n=== {tile} (tx={tx}, ty={ty}) ===")
    print(f"  tile-centre marker (Y-up): x={tx*TILE:.1f} z={ty*TILE:.1f}")
    for name in ("MSVT", "MSPV"):
        if name not in c:
            continue
        off, size = c[name]
        v = np.frombuffer(data[off : off + size], dtype=np.float32).reshape(-1, 3)
        if len(v) == 0:
            continue
        print(f"  {name} raw: X {v[:,0].min():.1f}..{v[:,0].max():.1f}  "
              f"Y {v[:,1].min():.1f}..{v[:,1].max():.1f}  Z {v[:,2].min():.1f}..{v[:,2].max():.1f}")
        wx = ORIGIN - v[:, 0]
        wy = ORIGIN - v[:, 1]
        print(f"  {name} MapOrigin-x: X {wx.min():.1f}..{wx.max():.1f}  "
              f"Y {wy.min():.1f}..{wy.max():.1f}  Z {v[:,2].min():.1f}..{v[:,2].max():.1f}")
        print(f"  {name} /TILE: X {wx.min()/TILE:.2f}..{wx.max()/TILE:.2f}  "
              f"Y {wy.min()/TILE:.2f}..{wy.max()/TILE:.2f}")
