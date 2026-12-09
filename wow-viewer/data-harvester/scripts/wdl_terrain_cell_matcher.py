"""Terrain-cell registration between the development WDL and a donor WDL.

The two maps do not share tile alignment, so a 17x17 development tile is matched as a moving window
over the donor's continuous WDL field, not against one donor tile. Each tile's outer grid is placed
at a 16-cell pitch (the 17x17 outers overlap on their edges), giving a continuous field.

For each development tile the search is guided by the minimap match (a donor tile), then widened by
a margin, and the best 17x17 window is reported with its SSD.

Usage:
  uv run python scripts/wdl_terrain_cell_matcher.py [--limit N] [--margin 64]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
DEV_WDL = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
DONOR_WDL = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development" / "development.wdl"
LEDGER = ROOT.parent / "output" / "multi_era_donor_matches.json"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17
PITCH = 16
FIELD = (GRID - 1) * PITCH + OUTER  # 1025

# The development and donor maps can be rotated and mirrored against each other, so the search
# covers all 8 dihedral transforms of the development patch, not just translation.
TRANSFORMS = [
    ("identity", lambda p: p),
    ("rot90", lambda p: np.rot90(p, 1)),
    ("rot180", lambda p: np.rot90(p, 2)),
    ("rot270", lambda p: np.rot90(p, 3)),
    ("mirrorH", lambda p: np.fliplr(p)),
    ("mirrorV", lambda p: np.flipud(p)),
    ("transpose", lambda p: p.T),
    ("antiTranspose", lambda p: np.rot90(np.fliplr(p), 1)),
]


def read_donor_npz(path: Path) -> dict[tuple[int, int], np.ndarray]:
    """Read a donor WDL NPZ (tile_xy, outer) in YARDS."""
    data = np.load(path)
    tile_xy = data["tile_xy"]
    outer = data["outer"].astype(np.float32)
    return {(int(tile_xy[i, 0]), int(tile_xy[i, 1])): outer[i] for i in range(len(tile_xy))}


def read_wdl(path: Path) -> dict[tuple[int, int], np.ndarray]:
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
        vals = np.frombuffer(d, dtype="<i2", count=MARE, offset=payload).astype(np.float32)
        tiles[(i % GRID, i // GRID)] = vals[: OUTER * OUTER].reshape(OUTER, OUTER)
    return tiles


def build_field(tiles: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    field = np.zeros((FIELD, FIELD), dtype=np.float32)
    count = np.zeros((FIELD, FIELD), dtype=np.float32)
    for (tx, ty), patch in tiles.items():
        y0, x0 = ty * PITCH, tx * PITCH
        field[y0 : y0 + OUTER, x0 : x0 + OUTER] += patch
        count[y0 : y0 + OUTER, x0 : x0 + OUTER] += 1
    mask = count > 0
    field[mask] /= count[mask]
    return field


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--margin", type=int, default=64)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--donor-npz", type=Path, default=None,
                        help="donor WDL NPZ (tile_xy, outer) in yards; overrides the WDL donor")
    parser.add_argument("--dev-divisor", type=float, default=1.0,
                        help="divide development WDL shorts by this (8 for a yards donor)")
    parser.add_argument("--out", type=Path,
                        default=ROOT.parent / "output" / "wdl_cell_matches.json")
    args = parser.parse_args()

    dev = read_wdl(DEV_WDL)
    if args.dev_divisor != 1.0:
        dev = {key: value / args.dev_divisor for key, value in dev.items()}
    donor = read_donor_npz(args.donor_npz) if args.donor_npz else read_wdl(DONOR_WDL)
    print(f"development WDL tiles: {len(dev)}")
    print(f"donor WDL tiles: {len(donor)}")

    dev_field = build_field(dev)
    donor_field = build_field(donor)

    ledger = json.loads(args.ledger.read_text(encoding="utf-8")) if args.ledger.is_file() else {"chosen": []}
    guess: dict[str, tuple[int, int]] = {}
    for m in ledger.get("chosen", []):
        parts = m["donorTile"].split("_")
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
            guess[m["developmentTile"]] = (int(parts[-2]), int(parts[-1]))

    tiles = sorted(dev.items())[: args.limit]
    results = []
    skipped = 0
    for (tx, ty), patch in tiles:
        guess_tile = guess.get(f"development_{tx}_{ty}")
        if guess_tile is None or guess_tile not in donor:
            # No donor-minimap guess for this tile in this era: skip rather than search the
            # whole field for a match that cannot exist.
            skipped += 1
            continue
        gx, gy = guess_tile
        ry = max(0, (gy * PITCH) - args.margin)
        rx = max(0, (gx * PITCH) - args.margin)
        h = min(FIELD - OUTER - ry, (2 * args.margin) + OUTER)
        w = min(FIELD - OUTER - rx, (2 * args.margin) + OUTER)
        region = donor_field[ry : ry + h + OUTER, rx : rx + w + OUTER]
        windows = sliding_window_view(region, (OUTER, OUTER))
        best = (float("inf"), 0, 0, "identity")
        for transform_name, transform in TRANSFORMS:
            transformed = transform(patch)
            ssd = ((windows - transformed[None, None, :, :]) ** 2).sum(axis=(2, 3))
            idx = int(np.argmin(ssd))
            wy, wx = divmod(idx, ssd.shape[1])
            value = float(ssd[wy, wx])
            if value < best[0]:
                best = (value, ry + wy, rx + wx, transform_name)
        results.append((f"{tx}_{ty}", best[1], best[2], best[0], best[3]))

    sd = np.asarray([r[3] for r in results])
    print(f"tiles sampled: {len(results)} (skipped, no donor guess in this era: {skipped})")
    print(f"  exact cell matches (SSD = 0): {int((sd == 0).sum())}")
    print(f"  SSD <= 64 (mean |dZ| <= 1 yd): {int((sd <= 64).sum())}")
    print(f"  SSD <= 256: {int((sd <= 256).sum())}")
    print(f"  median SSD: {float(np.median(sd)):.1f}")
    print(f"  best 10: {sorted(results, key=lambda r: r[3])[:10]}")

    # Per-tile ledger: the best 17x17 window in the donor WDL field and its SSD.
    ledger_out = {
        "donorWdl": str(DONOR_WDL),
        "pitch": PITCH,
        "outer": OUTER,
        "tiles": [
            {
                "developmentTile": name,
                "windowY": int(wy),
                "windowX": int(wx),
                "ssd": float(ssd),
                "transform": transform,
                "exact": bool(ssd == 0.0),
            }
            for (name, wy, wx, ssd, transform) in results
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger_out, indent=2), encoding="utf-8")
    print(f"cell ledger: {args.out}")


if __name__ == "__main__":
    main()