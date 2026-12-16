"""Grill probe: what MCNK header position values do the byte-copied remix tiles carry?

The operator says MCNK tile_x/tile_y must be updated when relocating a tile or it
will never render at its new location. This reads the raw MCNK headers (0x68/0x6C
= PosX/PosY, 0x04/0x08 = IndexX/IndexY) from a byte-copied output tile and its
donor, and computes what the positions SHOULD be for the new tile coordinate.
"""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "exports" / "northrend-prealpha-relocated"
PROV = ROOT / "output" / "tmp" / "v318" / "donor-transfer" / "run-verified" / "donor-transfer-provenance.csv"

TILE_SIZE = 533.3333333
CHUNK_SIZE = 33.3333333
MAP_ORIGIN = 17066.6666667


def mcnk_headers(path: Path):
    data = path.read_bytes()
    # MCIN gives 256 offsets; but simpler: scan for MCNK tokens at 8-byte boundaries.
    out = []
    pos = 0
    while True:
        pos = data.find(b"KNCM", pos)
        if pos < 0:
            break
        h = data[pos + 8:pos + 8 + 0x80]
        if len(h) >= 0x74:
            flags, ix, iy = struct.unpack_from("<III", h, 0)
            px, py, pz = struct.unpack_from("<fff", h, 0x68)
            out.append((ix, iy, px, py, pz))
        pos += 4
    return out


def expected(tx: int, ty: int, ix: int, iy: int):
    # LK renderer convention from the codebase: worldX = Origin - tileY*Tile - IndexY*Chunk
    # worldY = Origin - tileX*Tile - IndexX*Chunk. MCNK header PosX/PosY are in inches? yards?
    # Print both the raw expected-in-yards and the *533 scale for comparison.
    wx = MAP_ORIGIN - (ty * TILE_SIZE) - (iy * CHUNK_SIZE)
    wy = MAP_ORIGIN - (tx * TILE_SIZE) - (ix * CHUNK_SIZE)
    return wx, wy


def main() -> int:
    import csv

    rows = list(csv.DictReader(PROV.open()))
    sample = [r for r in rows if r["status"] == "transferred"][:3]
    for r in sample:
        tx, ty = (int(v) for v in r["target_tile"].split("_"))
        path = OUT / "World" / "Maps" / "northrend_prealpha" / f"northrend_prealpha_{tx}_{ty}.adt"
        if not path.exists():
            path = OUT / f"development_{tx}_{ty}.adt"
        if not path.exists():
            print(f"missing output for {tx}_{ty}")
            continue
        hs = mcnk_headers(path)
        print(f"\n{tx}_{ty} donor {r['donor_map']} {r['donor_tile']} -> {path.name}: {len(hs)} MCNK")
        for ix, iy, px, py, pz in hs[:3]:
            ex, ey = expected(tx, ty, ix, iy)
            print(f"  idx=({ix},{iy}) header Pos=({px:.1f},{py:.1f},{pz:.1f}) "
                  f"expected for new tile=({ex:.1f},{ey:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
