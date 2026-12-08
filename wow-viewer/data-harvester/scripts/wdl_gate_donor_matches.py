"""WDL gate for donor matches: reject visual matches whose WDL heights disagree.

For each ledger match, compare the development tile's WDL (17x17 outer heights, 1/8 yard) with the
donor tile's WDL. A visual match is accepted only if the two WDL lattices agree within a tolerance.

Development WDL: test_data/development/.../development.wdl (MAOF absolute offsets to MARE chunks).
3.0.1 Northrend WDL: output/northrend_wdl_301.npz (tile_xy, outer).

Usage:
  uv run python scripts/wdl_gate_donor_matches.py [--ledger ...] [--dev-wdl ...] [--nr-wdl ...]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT.parent / "output" / "multi_era_donor_matches.json"
DEV_WDL = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
NR_WDL = ROOT.parent / "output" / "northrend_wdl_301.npz"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17 * 17


def read_wdl(path: Path) -> dict[tuple[int, int], tuple[int, ...]]:
    d = path.read_bytes()
    pos = 0
    maof = None
    while pos + 8 <= len(d):
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if tag == "MAOF":
            maof = (pos + 8, size)
            break
        pos += 8 + size
    if maof is None:
        return {}
    off, size = maof
    tiles = {}
    for i in range(GRID * GRID):
        if i * 4 + 4 > size:
            break
        offset = struct.unpack_from("<I", d, off + i * 4)[0]
        if offset == 0 or offset + MARE * 2 > len(d):
            continue
        tag = d[offset : offset + 4][::-1].decode("latin1", "ignore")
        chunk_size = struct.unpack_from("<I", d, offset + 4)[0]
        payload = offset + 8 if tag == "MARE" and chunk_size >= MARE * 2 else offset
        if payload + MARE * 2 > len(d):
            continue
        tiles[(i % GRID, i // GRID)] = struct.unpack_from(f"<{MARE}h", d, payload)
    return tiles


def tile_of(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--dev-wdl", type=Path, default=DEV_WDL)
    parser.add_argument("--nr-wdl", type=Path, default=NR_WDL)
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    dev = read_wdl(args.dev_wdl)
    print(f"development WDL tiles: {len(dev)}")

    nr = np.load(args.nr_wdl)
    nr_map: dict[tuple[int, int], np.ndarray] = {}
    t_xy = nr["tile_xy"]
    outer = nr["outer"]
    for i in range(len(t_xy)):
        nr_map[(int(t_xy[i, 0]), int(t_xy[i, 1]))] = outer[i]
    print(f"northrend 3.0.1 WDL tiles: {len(nr_map)}")

    deltas = []
    gated = []
    no_dev = 0
    no_donor = 0
    for m in ledger["chosen"]:
        dev_tile = tile_of(m["developmentTile"])
        donor_tile = tile_of(m["donorTile"])
        if dev_tile not in dev:
            no_dev += 1
            continue
        if m["donorEra"] != "3.0.1":
            no_donor += 1
            continue
        donor_heights = nr_map.get(donor_tile)
        if donor_heights is None:
            no_donor += 1
            continue
        dv = np.asarray(dev[dev_tile], dtype=np.int32).ravel()[:OUTER]
        nv = np.asarray(donor_heights, dtype=np.int32).ravel()[:OUTER]
        if dv.size != OUTER or nv.size != OUTER:
            continue
        max_delta = int(np.max(np.abs(dv - nv)))
        deltas.append(max_delta)
        gated.append((m["developmentTile"], m["donorTile"], m["similarity"], max_delta))

    print(f"matches evaluated: {len(deltas)}")
    print(f"  development WDL missing the tile: {no_dev}")
    print(f"  donor WDL missing the tile (or non-3.0.1): {no_donor}")
    if not deltas:
        return
    arr = np.asarray(deltas)
    for tol in (0, 1, 2, 4, 8, 16):
        n = int((arr <= tol).sum())
        print(f"  max|dZ| <= {tol:2d} shorts ({tol/8:.3f} yd): {n}/{len(arr)} ({n/len(arr):.3f})")
    print(f"  median max|dZ|: {float(np.median(arr)):.1f} shorts ({float(np.median(arr))/8:.2f} yd)")

    # Write the gated set at 8 shorts (1 yd).
    accepted = [g for g in gated if g[3] <= 8]
    out = args.ledger.with_name("multi_era_donor_matches_gated.json")
    payload = {
        "gate": "northrend 3.0.1 WDL max|dZ| <= 8 shorts (1 yd)",
        "accepted": [{"developmentTile": a[0], "donorTile": a[1], "similarity": a[2], "maxWdlDelta": a[3]}
                     for a in accepted],
        "rejected": [{"developmentTile": g[0], "donorTile": g[1], "similarity": g[2], "maxWdlDelta": g[3]}
                     for g in gated if g[3] > 8],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"gated ledger: {out} (accepted {len(accepted)}, rejected {len(gated) - len(accepted)})")


if __name__ == "__main__":
    main()