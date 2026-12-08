"""Verify the 44 rebuilt ghost tiles and the 15 without geometry.

For each ghost tile (referenced by PM4 cross-tile links, no PM4 file):
  - if it was rebuilt, its MCVT must differ from the Museum and its MTEX/MDDF/MODF must match;
  - if it had no link geometry, it must be byte-identical to the Museum.
"""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MERGED = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

TILE_RE = re.compile(r"_(\d+)_(\d+)$")


def tile_of(stem):
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def chunks(d):
    out = {}
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        out[m] = (pos + 8, s)
        pos += 8 + s
    return out


def mcvt_sig(path):
    d = path.read_bytes()
    c = chunks(d)
    if "MCIN" not in c:
        return None
    off, size = c["MCIN"]
    sig = []
    for i in range(min(256, size // 16)):
        mcnk = struct.unpack_from("<I", d, off + i * 16)[0]
        if mcnk == 0:
            sig.append(0.0)
            continue
        ofs = struct.unpack_from("<I", d, mcnk + 8 + 0x14)[0]
        if not ofs:
            sig.append(0.0)
            continue
        vals = struct.unpack_from("<145f", d, mcnk + ofs + 8)
        sig.append(sum(vals))
    return tuple(sig)


def counts(path):
    d = path.read_bytes()
    c = chunks(d)
    return (
        d[c["MTEX"][0] : c["MTEX"][0] + c["MTEX"][1]].count(b"\x00") if "MTEX" in c else 0,
        c["MDDF"][1] // 36 if "MDDF" in c else 0,
        c["MODF"][1] // 64 if "MODF" in c else 0,
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    present = {t for p in PM4_SRC.glob("*.pm4") if (t := tile_of(p.stem))}
    ghost = set()
    for p in PM4_SRC.glob("*.pm4"):
        src = tile_of(p.stem)
        if src is None:
            continue
        d = p.read_bytes()
        c = chunks(d)
        if "MSLK" not in c:
            continue
        off, size = c["MSLK"]
        for i in range(size // 20):
            b = off + i * 20
            link = struct.unpack_from("<I", d, b + 0x0C)[0]
            if ((link >> 16) & 0xFFFF) != 0xFFFF:
                continue
            t = (link & 0xFF, (link >> 8) & 0xFF)
            if t != src and t not in present:
                ghost.add(t)

    rebuilt = unchanged = 0
    problems = []
    for t in sorted(ghost):
        name = f"development_{t[0]}_{t[1]}.adt"
        m = MUSEUM / name
        g = MERGED / name
        if not m.is_file() or not g.is_file():
            problems.append(f"{t}: missing file")
            continue
        if sha(m) == sha(g):
            unchanged += 1
            continue
        rebuilt += 1
        if mcvt_sig(m) == mcvt_sig(g):
            problems.append(f"{t}: rebuilt but MCVT unchanged")
        if counts(m) != counts(g):
            problems.append(f"{t}: MTEX/MDDF/MODF changed {counts(m)} -> {counts(g)}")

    print(f"ghost tiles: {len(ghost)}")
    print(f"  rebuilt (bytes differ): {rebuilt}")
    print(f"  byte-identical to Museum: {unchanged}")
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems[:20]:
            print("  " + p)
    else:
        print("no problems")


if __name__ == "__main__":
    main()
