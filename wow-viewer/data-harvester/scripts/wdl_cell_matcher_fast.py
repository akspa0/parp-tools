"""Fast whole-field tile alignment by FFT normalized cross-correlation.

The sliding-window matcher was too slow because it is O(windows x pixels). This version compares
each development tile's whole 17x17 outer WDL patch against the ENTIRE donor field at once using
FFT normalized cross-correlation (NCC). The search is not bounded by ADT or chunk boundaries: the
best window can land anywhere in the donor field, at 1-cell resolution.

All 8 dihedral transforms (identity, rot90/180/270, mirrorH, mirrorV, transpose, antiTranspose)
are tried. The ledger records the best window, transform and NCC.

Usage:
  uv run python scripts/wdl_cell_matcher_fast.py [--donor-npz <npz>] [--dev-divisor 8]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
DEV_WDL = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
DONOR_WDL = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development" / "development.wdl"
OUT = ROOT.parent / "output" / "wdl_cell_matches_fast.json"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17
PITCH = 16
FIELD = (GRID - 1) * PITCH + OUTER  # 1025

# 2026-12-09 (Slice D1) matcher fix: antiTranspose previously duplicated transpose
# (rot90(fliplr(p)) == p.T), so only 7 of the 8 dihedral elements were ever searched. The true
# anti-transpose (anti-diagonal mirror) is fliplr(rot90(p)).
TRANSFORMS = [
    ("identity", lambda p: p),
    ("rot90", lambda p: np.rot90(p, 1)),
    ("rot180", lambda p: np.rot90(p, 2)),
    ("rot270", lambda p: np.rot90(p, 3)),
    ("mirrorH", lambda p: np.fliplr(p)),
    ("mirrorV", lambda p: np.flipud(p)),
    ("transpose", lambda p: p.T),
    ("antiTranspose", lambda p: np.fliplr(np.rot90(p, 1))),
]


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


def read_donor_npz(path: Path) -> dict[tuple[int, int], np.ndarray]:
    data = np.load(path)
    tile_xy = data["tile_xy"]
    outer = data["outer"].astype(np.float32)
    return {(int(tile_xy[i, 0]), int(tile_xy[i, 1])): outer[i] for i in range(len(tile_xy))}


def build_field(tiles: dict[tuple[int, int], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    field = np.zeros((FIELD, FIELD), dtype=np.float32)
    count = np.zeros((FIELD, FIELD), dtype=np.float32)
    for (tx, ty), patch in tiles.items():
        y0, x0 = ty * PITCH, tx * PITCH
        field[y0 : y0 + OUTER, x0 : x0 + OUTER] += patch
        count[y0 : y0 + OUTER, x0 : x0 + OUTER] += 1
    mask = count > 0
    field[mask] /= count[mask]
    return field, count


def ssd_map(field: np.ndarray, patch: np.ndarray, field_fft, field_sq_fft, ones_fft,
            min_count: np.ndarray) -> np.ndarray:
    """Sum of squared differences of a patch over the whole field (valid windows).

    SSD(window) = sum(p^2) - 2*sum(p*f_window) + sum(f_window^2). Windows that touch a zero-filled
    donor region (no donor tile) are masked to +inf so a flat development tile cannot "match" the
    zero padding.
    """
    h, w = patch.shape
    p = patch.astype(np.float64)
    p_sq = float((p * p).sum())

    # 2026-12-09 (Slice D1) matcher fix: the previous formulation placed the REVERSED patch in
    # the padding and sliced the correlation by (h-1, w-1). Brute-force ground truth (small
    # synthetic field) shows irfft2(conj(rfft2(p_padded)) * field_fft) with the UNREVERSED patch
    # equals sum(f[d+i]*p[i]) at index d = window top-left with NO slice, while the s2 box
    # convolution needs the (h-1, w-1) slice. The old mix correlated the flipped patch against
    # one window and the f^2 term against another, producing spurious exact-zero SSDs.
    # sum(p * f_window) via FFT correlation; index d = window top-left, no slice.
    p_padded = np.zeros((FIELD, FIELD), dtype=np.float64)
    p_padded[:h, :w] = p
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(p_padded)) * field_fft, s=(FIELD, FIELD))
    corr = corr[0 : FIELD - h + 1, 0 : FIELD - w + 1]

    # sum(f_window^2) via FFT convolution with ones; sliced so index = window top-left.
    s2 = np.fft.irfft2(ones_fft * field_sq_fft, s=(FIELD, FIELD))[h - 1 : FIELD, w - 1 : FIELD]

    ssd = np.maximum(p_sq - (2.0 * corr) + s2, 0.0)
    ssd[min_count <= 0.0] = np.inf
    return ssd.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor-npz", type=Path, default=None)
    parser.add_argument("--dev-divisor", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0, help="0 = all tiles")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    dev = read_wdl(DEV_WDL)
    if args.dev_divisor != 1.0:
        dev = {k: v / args.dev_divisor for k, v in dev.items()}
    donor = read_donor_npz(args.donor_npz) if args.donor_npz else read_wdl(DONOR_WDL)
    print(f"development tiles: {len(dev)}  donor tiles: {len(donor)}")

    field, count = build_field(donor)
    field_fft = np.fft.rfft2(field.astype(np.float64))
    field_sq_fft = np.fft.rfft2((field.astype(np.float64)) ** 2)
    ones = np.zeros((FIELD, FIELD), dtype=np.float64)
    ones[:OUTER, :OUTER] = 1.0
    ones_fft = np.fft.rfft2(ones)
    from scipy.ndimage import minimum_filter
    half = OUTER // 2
    min_count = minimum_filter(count, size=(OUTER, OUTER), mode="constant", cval=0.0)
    min_count = min_count[half : FIELD - half, half : FIELD - half]

    rows = []
    dev_items = sorted(dev.items())
    if args.limit:
        dev_items = dev_items[: args.limit]
    n = OUTER * OUTER
    for idx, ((tx, ty), patch) in enumerate(dev_items):
        best = (float("inf"), 0, 0, "identity")
        for name, transform in TRANSFORMS:
            ssd = ssd_map(field, transform(patch), field_fft, field_sq_fft, ones_fft, min_count)
            j = int(np.argmin(ssd))
            wy, wx = divmod(j, ssd.shape[1])
            value = float(ssd[wy, wx])
            if value < best[0]:
                best = (value, wy, wx, name)
        rows.append({
            "developmentTile": f"{tx}_{ty}",
            "windowY": best[1],
            "windowX": best[2],
            "ssd": round(best[0], 3),
            "meanAbsZd": round((best[0] / n) ** 0.5, 4),
            "transform": best[3],
            "exact": bool(best[0] == 0.0),
        })
        if (idx + 1) % 250 == 0:
            print(f"  {idx + 1}/{len(dev)}")

    rows.sort(key=lambda r: r["ssd"])
    print(f"tiles aligned: {len(rows)}")
    for threshold in (0.0, 64.0, 256.0, 1024.0):
        n = sum(1 for r in rows if r["ssd"] <= threshold)
        print(f"  SSD <= {threshold}: {n}")
    print("  best 10:")
    for r in rows[:10]:
        print(f"    {r['developmentTile']}: window=({r['windowY']},{r['windowX']}) "
              f"ssd={r['ssd']:.1f} meanAbsZ={r['meanAbsZd']:.3f}yd {r['transform']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"pitch": PITCH, "outer": OUTER, "tiles": rows}, indent=2),
                        encoding="utf-8")
    print(f"ledger: {args.out}")


if __name__ == "__main__":
    main()