"""Fit the per-tile Arathi object shift that maximises PM4/Museum agreement.

For each Arathi tile with a PM4, pair every PM4 MSUR surface (placement Z at +0x1C) to the
Museum placement with the same height, then grid-search the translation (dx, dy) that puts the
most pairs within a tolerance. Writes a JSON of per-tile offsets for the C# shift command.

Read-only except the JSON under output/exports/atlas/.

Usage:
  uv run python scripts/arathi_shift_fit_probe.py [--tolerance 5] [--step 5] [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
OUT = ROOT.parent / "output" / "exports" / "atlas" / "arathi_shift_fit.json"

ARATHI = [(x, y) for x in range(39, 43) for y in range(40, 44)]


def read_chunks(data: bytes) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + size > len(data):
            break
        out[tag] = (pos + 8, size)
        pos += 8 + size
    return out


def pm4_surfaces(path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    chunks = read_chunks(data)
    if not all(k in chunks for k in ("MSUR", "MSVT", "MSVI")):
        return []
    msur_off, msur_size = chunks["MSUR"]
    msvt_off, msvt_size = chunks["MSVT"]
    msvi_off, msvi_size = chunks["MSVI"]
    msvt = np.frombuffer(data[msvt_off : msvt_off + msvt_size], dtype=np.float32).reshape(-1, 3)
    msvi = np.frombuffer(data[msvi_off : msvi_off + msvi_size], dtype=np.uint32)
    out = []
    for i in range(msur_size // 32):
        base = msur_off + i * 32
        index_count = data[base + 1]
        msvi_first = struct.unpack_from("<I", data, base + 20)[0]
        z = struct.unpack_from("<f", data, base + 28)[0]
        if z == 0.0 or not np.isfinite(z):
            continue
        if index_count < 3 or msvi_first + index_count > len(msvi):
            continue
        verts = []
        for j in range(index_count):
            vi = int(msvi[msvi_first + j])
            if vi < len(msvt):
                verts.append(msvt[vi])
        if not verts:
            continue
        c = np.mean(np.array(verts, dtype=np.float64), axis=0)
        out.append((float(c[0]), float(c[1]), float(z)))
    return out


def museum_placements(path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    chunks = read_chunks(data)
    out = []
    if "MODF" in chunks:
        off, size = chunks["MODF"]
        for i in range(size // 64):
            base = off + i * 64
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y))
    if "MDDF" in chunks:
        off, size = chunks["MDDF"]
        for i in range(size // 36):
            base = off + i * 36
            x, y, z = struct.unpack_from("<fff", data, base + 8)
            out.append((x, z, y))
    return out


def fit_tile(tile: tuple[int, int], tolerance: float, step: float, adt_dir: Path) -> dict | None:
    pm4 = DEV / f"development_{tile[0]}_{tile[1]}.pm4"
    adt = adt_dir / f"development_{tile[0]}_{tile[1]}.adt"
    if not pm4.is_file() or not adt.is_file():
        return None
    surfaces = pm4_surfaces(pm4)
    placements = museum_placements(adt)
    if not surfaces or not placements:
        return None

    by_z: dict[int, list[tuple[float, float]]] = {}
    for x, y, h in placements:
        by_z.setdefault(round(h * 100), []).append((x, y))

    pairs: list[tuple[float, float, float, float]] = []
    for sx, sy, sz in surfaces:
        candidates = by_z.get(round(sz * 100))
        if not candidates:
            continue
        best = min(candidates, key=lambda p: (p[0] - sx) ** 2 + (p[1] - sy) ** 2)
        pairs.append((sx, sy, best[0], best[1]))
    if not pairs:
        return None

    arr = np.array(pairs, dtype=np.float64)
    sx, sy, mx, my = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    # Vectorised grid: candidates x pairs, bounded to +/-800 yd (measured shifts are < 600).
    candidates = np.arange(-800.0, 800.0 + step, step)
    gx, gy = np.meshgrid(candidates, candidates, indexing="ij")
    gx = gx.ravel()[:, None]
    gy = gy.ravel()[:, None]
    d2 = (mx[None, :] + gx - sx[None, :]) ** 2 + (my[None, :] + gy - sy[None, :]) ** 2
    hits = (d2 <= tolerance * tolerance).sum(axis=1)
    best_idx = int(np.argmax(hits))
    best = (float(gx[best_idx, 0]), float(gy[best_idx, 0]), int(hits[best_idx]))
    return {
        "tile": f"{tile[0]}_{tile[1]}",
        "pairs": len(pairs),
        "dx": round(best[0], 2),
        "dy": round(best[1], 2),
        "hits": best[2],
        "hitRate": round(best[2] / len(pairs), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument("--adt-dir", type=Path, default=MUSEUM)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    results = []
    for tile in ARATHI:
        r = fit_tile(tile, args.tolerance, args.step, args.adt_dir)
        if r is None:
            print(f"{tile[0]}_{tile[1]}: no fit (missing pm4/adt or no Z pairs)")
            continue
        results.append(r)
        print(f"{r['tile']}: pairs={r['pairs']} best dx={r['dx']} dy={r['dy']} "
              f"hits={r['hits']} ({r['hitRate']:.3f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"tolerance": args.tolerance, "step": args.step,
                                    "tiles": results}, indent=2), encoding="utf-8")
    print(f"fit: {args.out}")


if __name__ == "__main__":
    main()
