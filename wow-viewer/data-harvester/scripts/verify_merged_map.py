"""Verify the merged Museum+PM4 map folder: WDT tiles, ADT count, PM4 integrity."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "output" / "exports" / "merged_development"
SRC_PM4 = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"


def read_chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    out = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = (pos + 8, size)
        pos += 8 + size
    return out


wdt = OUT / "development.wdt"
chunks = read_chunks(wdt)
off, size = chunks["MAIN"]
data = wdt.read_bytes()
has = sum(1 for i in range(64 * 64) if struct.unpack_from("<I", data, off + i * 8)[0] & 1)
print(f"WDT chunks: {list(chunks)}")
print(f"WDT HasAdt tiles: {has}")

adts = len(list(OUT.glob("*.adt")))
pm4s = len(list(OUT.glob("*.pm4")))
print(f"ADTs in output: {adts}")
print(f"PM4 files in output: {pm4s}")

sample = "development_14_50.pm4"
a = (OUT / sample).read_bytes()
b = (SRC_PM4 / sample).read_bytes()
print(f"PM4 {sample} intact: {hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()} ({len(a)} bytes)")
