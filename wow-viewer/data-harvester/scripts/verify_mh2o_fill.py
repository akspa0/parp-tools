"""Verify the MH2O fill: tiles with MPRR liquid leaves and no Museum MH2O now have MH2O."""
from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MERGED = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
PM4 = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"


def chunks(d):
    out = {}
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        out[m] = (pos + 8, s)
        pos += 8 + s
    return out


def tile_of(stem):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return (int(parts[-2]), int(parts[-1]))
    return None


def has_liquid_leaves(pm4: Path) -> bool:
    d = pm4.read_bytes()
    c = chunks(d)
    if "MPRR" not in c:
        return False
    off, size = c["MPRR"]
    for i in range(size // 16):
        t = d[off + i * 16 + 3]
        if t and (t & 0x08):
            return True
    return False


def main():
    filled = 0
    still_missing = 0
    already = 0
    for p in PM4.glob("*.pm4"):
        t = tile_of(p.stem)
        if t is None:
            continue
        name = f"development_{t[0]}_{t[1]}.adt"
        m = MUSEUM / name
        g = MERGED / name
        if not m.is_file() or not g.is_file():
            continue
        mh2o_m = "MH2O" in chunks(m.read_bytes())
        mh2o_g = "MH2O" in chunks(g.read_bytes())
        if mh2o_m:
            already += 1
            continue
        if not has_liquid_leaves(p):
            continue
        if mh2o_g:
            filled += 1
        else:
            still_missing += 1
    print(f"tiles that already had MH2O: {already}")
    print(f"tiles with liquid leaves and no Museum MH2O, now filled: {filled}")
    print(f"tiles with liquid leaves and no Museum MH2O, still missing: {still_missing}")


if __name__ == "__main__":
    main()
