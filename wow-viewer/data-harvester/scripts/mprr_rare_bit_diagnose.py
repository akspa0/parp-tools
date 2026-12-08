"""Diagnose the +0x0F rare bit: dump raw MPRR blocks where it is set."""
from __future__ import annotations

import struct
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


shown = 0
for path in sorted(PM4_DIR.glob("development_*.pm4")):
    chunks = read_pm4_chunks(path)
    if "MPRR" not in chunks:
        continue
    off, size = chunks["MPRR"]
    data = path.read_bytes()
    n = size // 16
    for i in range(n):
        base = off + i * 16
        block = data[base : base + 16]
        if block[15] & 0x04:  # +0x0F bit 2
            p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h = struct.unpack("<HHHHHHHH", block)
            leaf_type = p0h >> 8
            print(f"{path.name} block {i}: bytes={block.hex()}")
            print(f"  pair0=({p0l},{p0h}) pair1=({p1l},{p1h}) pair2=({p2l},{p2h}) pair3=({p3l},{p3h})")
            print(f"  leaf_type=0x{leaf_type:02X}  minX={p2l} minY={p2h} maxX={p3l} maxY={p3h}")
            shown += 1
            if shown >= 6:
                raise SystemExit(0)
