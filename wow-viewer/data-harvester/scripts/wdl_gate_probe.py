"""T013 - WDL gate at the derived offset, with a wrong-offset control.

Two arms, reported separately:

* **Self-donor arm (operator redirect).** For every self-donor pair from T012, compare the
  development tile's 17x17 WDL outer to the matched development tile's outer and report the
  ``max|dZ|`` distribution. This is the gate that decides whether a region of the development map
  may be regenerated from another region of the same map.

* **Museum-donor arm (original T012/T013).** At the offset derived in T012, compare the development
  WDL to the v60 Northrend WDL. The two are different maps at different scales (development shorts
  vs donor yards) and the v60 placement arrays are empty, so this arm is reported as a measured
  negative with a wrong-offset control rather than silently accepted.

Tolerance is stated explicitly and is operator-configurable. The operator directed a larger
starting gate (50-100 yd) because the corpus will never be perfect. Writes
``output/exports/donor_anchor/wdl_gate.json``.

Usage:
  uv run python scripts/wdl_gate_probe.py [--tolerance 50] [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
DEV_WDL = DEV / "development.wdl"
STORE = ROOT.parent / "output" / "datasets" / "v60" / "3_0_1_8303-Northrend.zarr"
ANCHOR_LEDGER = ROOT.parent / "output" / "exports" / "donor_anchor" / "donor_anchor.json"
OUT = ROOT.parent / "output" / "exports" / "donor_anchor" / "wdl_gate.json"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17
DEFAULT_TOLERANCE_YARDS = 50.0
DEV_DIVISOR = 8.0  # development WDL is 1/8-yard shorts; v60 donor WDL is yards

DEV_BLOCK = [(x, y) for x in range(52, 57) for y in range(21, 26)]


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
    tiles: dict[tuple[int, int], np.ndarray] = {}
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


def read_donor_wdl(store: Path) -> dict[tuple[int, int], np.ndarray]:
    import pyarrow.parquet as pq
    import zarr

    g = zarr.open_group(str(store), mode="r")
    outer = g["wdl_outer_17"][:]
    rows = pq.read_table(store / "index.parquet").to_pylist()
    return {(int(r["tile_x"]), int(r["tile_y"])): outer[r["tile_id"]] for r in rows}


def tile_key(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def distribution(values: np.ndarray, tolerance_yards: float) -> dict:
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "withinTolerance": int((values <= tolerance_yards).sum()),
        "withinToleranceRate": float((values <= tolerance_yards).mean()),
    }


def self_donor_gate(dev_wdl: dict, pairs: list[dict], tolerance_yards: float) -> dict:
    max_dz = []
    rows = []
    flat = 0
    exact = 0
    exact_flat = 0
    for p in pairs:
        a = dev_wdl.get(tile_key(p["tile"]))
        b = dev_wdl.get(tile_key(p["matchedTile"]))
        if a is None or b is None:
            continue
        d = np.abs(a - b) / DEV_DIVISOR
        max_value = float(d.max())
        max_dz.append(max_value)
        is_flat = float((a.max() - a.min()) / DEV_DIVISOR) < 1.0
        if is_flat:
            flat += 1
        if max_value == 0.0:
            exact += 1
            if is_flat:
                exact_flat += 1
        rows.append({
            "tile": p["tile"],
            "matchedTile": p["matchedTile"],
            "tileOffset": p.get("tileOffset"),
            "maxDz": max_value,
            "flat": is_flat,
            "accepted": max_value <= tolerance_yards,
        })
    arr = np.asarray(max_dz, dtype=np.float64)
    return {
        "pairs": len(arr),
        "exactMaxDzZero": exact,
        "exactFlat": exact_flat,
        "flatTiles": flat,
        "flatFraction": (flat / len(arr)) if len(arr) else None,
        "maxDz": distribution(arr, tolerance_yards),
        "acceptedPairs": rows,
    }


def museum_donor_gate(dev_wdl: dict, donor_wdl: dict, offset: tuple[int, int], tolerance_yards: float) -> dict:
    dx, dy = offset
    max_dz = []
    for (x, y) in DEV_BLOCK:
        a = dev_wdl.get((x, y))
        b = donor_wdl.get((x - dx, y - dy))
        if a is None or b is None:
            continue
        d = np.abs(a / DEV_DIVISOR - b)
        max_dz.append(float(d.max()))
    arr = np.asarray(max_dz, dtype=np.float64)
    return {
        "offsetTiles": [dx, dy],
        "tilesCompared": int(arr.size),
        "maxDz": distribution(arr, tolerance_yards),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE_YARDS,
                        help="WDL max|dZ| gate in yards (operator-directed starting value: 50-100).")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    tolerance = args.tolerance

    anchor = json.loads(ANCHOR_LEDGER.read_text(encoding="utf-8"))
    dev_wdl = read_wdl(DEV_WDL)
    donor_wdl = read_donor_wdl(STORE)
    pairs = anchor["selfDonorCrossReference"]["pairs"]
    derived = anchor["museumDonorWdlAnchor"]["bestOffsetTiles"]
    print(f"dev WDL tiles: {len(dev_wdl)}  donor WDL tiles: {len(donor_wdl)}  self-donor pairs: {len(pairs)}")

    self_gate = self_donor_gate(dev_wdl, pairs, tolerance)
    print(f"self-donor gate (tolerance {tolerance} yd): {self_gate}")

    museum_gate = museum_donor_gate(dev_wdl, donor_wdl, tuple(derived), tolerance)
    # Wrong-offset controls that still land inside the donor block (so the comparison is non-empty).
    wrong_offset_gate = museum_donor_gate(dev_wdl, donor_wdl, (derived[0] + 4, derived[1] + 4), tolerance)
    wrong_offset_gate_2 = museum_donor_gate(dev_wdl, donor_wdl, (derived[0] - 4, derived[1] - 4), tolerance)
    hyp_offset_gate = museum_donor_gate(dev_wdl, donor_wdl, (23, -5), tolerance)
    print(f"museum gate at derived {derived}: {museum_gate['maxDz']}")
    print(f"museum gate at wrong {[derived[0] + 4, derived[1] + 4]}: {wrong_offset_gate['maxDz']}")
    print(f"museum gate at wrong {[derived[0] - 4, derived[1] - 4]}: {wrong_offset_gate_2['maxDz']}")
    print(f"museum gate at hypothesized (23,-5): {hyp_offset_gate['maxDz']}")

    self_accepted = (
        self_gate["maxDz"].get("withinToleranceRate", 0.0) >= 0.5
        and self_gate["maxDz"].get("median", 1e9) <= tolerance
    )
    museum_accepted = (
        museum_gate["maxDz"].get("withinToleranceRate", 0.0) >= 0.5
        and museum_gate["maxDz"].get("median", 1e9) <= tolerance
    )

    ledger = {
        "probe": "wdl_gate_probe",
        "task": "T013",
        "toleranceYards": tolerance,
        "devDivisor": DEV_DIVISOR,
        "selfDonorGate": self_gate,
        "museumDonorGate": museum_gate,
        "wrongOffsetControl": wrong_offset_gate,
        "wrongOffsetControl2": wrong_offset_gate_2,
        "hypothesizedOffsetControl": hyp_offset_gate,
        "verdict": {
            "selfDonor": "accepted" if self_accepted else "rejected",
            "museumDonor": "accepted" if museum_accepted else "rejected",
            "museumDonorNote": (
                "development WDL and v60 Northrend WDL are different maps at different scales; "
                "the v60 placement arrays are empty, so the object anchor cannot run"
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"verdict: {ledger['verdict']}")
    print(f"ledger: {args.out}")


if __name__ == "__main__":
    main()
