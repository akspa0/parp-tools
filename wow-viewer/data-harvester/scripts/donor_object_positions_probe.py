"""T011 - development-map object placements (the non-museum donor set).

The operator's 2026-12-08 redirect requires this stage to use only PM4 data and the original
development map, so the donor object set is the development map's own ``*_obj0.adt`` MDDF/MODF
placements, not the museum v60 store. The probe also reports the v60 store's placement-array
quality so the museum arm is measured rather than assumed.

MDDF is 36 bytes and MODF is 64 bytes; both store ``rawX, rawZ, rawY`` at +0x08/+0x0C/+0x10 and the
measured placement transform is ``(MapOrigin - rawY, MapOrigin - rawX, rawZ)``.

Read-only. Deterministic. Writes ``output/exports/donor_anchor/donor_object_positions.json``.

Usage:
  uv run python scripts/donor_object_positions_probe.py [--dev <dir>] [--store <zarr>] [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
STORE = ROOT.parent / "output" / "datasets" / "v60" / "3_0_1_8303-Northrend.zarr"
OUT = ROOT.parent / "output" / "exports" / "donor_anchor" / "donor_object_positions.json"

MAP_ORIGIN = 17066.666
MDDF_STRIDE = 36
MODF_STRIDE = 64


def read_chunks(path: Path) -> dict[str, bytes]:
    data = path.read_bytes()
    pos = 0
    chunks: dict[str, bytes] = {}
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        end = pos + 8 + size
        if end > len(data):
            break
        chunks.setdefault(tag, data[pos + 8 : end])
        pos = end
    return chunks


def parse_mddf(payload: bytes) -> list[dict]:
    out = []
    for i in range(len(payload) // MDDF_STRIDE):
        off = i * MDDF_STRIDE
        name_id, unique_id = struct.unpack_from("<II", payload, off)
        raw_x, raw_z, raw_y = struct.unpack_from("<fff", payload, off + 8)
        out.append({
            "kind": "M2",
            "nameId": int(name_id),
            "uniqueId": int(unique_id),
            "x": float(MAP_ORIGIN - raw_y),
            "y": float(MAP_ORIGIN - raw_x),
            "z": float(raw_z),
        })
    return out


def parse_modf(payload: bytes) -> list[dict]:
    out = []
    for i in range(len(payload) // MODF_STRIDE):
        off = i * MODF_STRIDE
        name_id, unique_id = struct.unpack_from("<II", payload, off)
        raw_x, raw_z, raw_y = struct.unpack_from("<fff", payload, off + 8)
        out.append({
            "kind": "WMO",
            "nameId": int(name_id),
            "uniqueId": int(unique_id),
            "x": float(MAP_ORIGIN - raw_y),
            "y": float(MAP_ORIGIN - raw_x),
            "z": float(raw_z),
        })
    return out


def v60_store_quality(store: Path) -> dict:
    """Report how much of the v60 placement arrays is actually populated."""
    if not store.is_dir():
        return {"store": str(store), "present": False}
    import pyarrow.parquet as pq
    import zarr

    g = zarr.open_group(str(store), mode="r")
    mddf = g["mddf_placement_data"][:]
    modf = g["modf_placement_data"][:]
    mddf_count = g["mddf_count"][:].ravel()
    modf_count = g["modf_count"][:].ravel()
    mddf_nonzero_rows = int((np.abs(mddf).sum(axis=(1, 2)) > 0).sum())
    modf_nonzero_rows = int((np.abs(modf).sum(axis=(1, 2)) > 0).sum())
    rows = pq.read_table(store / "index.parquet").to_pylist()
    return {
        "store": str(store),
        "present": True,
        "indexRows": len(rows),
        "mddfCountSum": int(mddf_count.sum()),
        "mddfTilesWithCount": int((mddf_count > 0).sum()),
        "mddfPlacementArrayShape": list(mddf.shape),
        "mddfNonzeroRows": mddf_nonzero_rows,
        "modfCountSum": int(modf_count.sum()),
        "modfTilesWithCount": int((modf_count > 0).sum()),
        "modfPlacementArrayShape": list(modf.shape),
        "modfNonzeroRows": modf_nonzero_rows,
        "verdict": (
            "unusable: placement arrays are truncated/empty relative to mddf_count"
            if mddf_nonzero_rows < int((mddf_count > 0).sum())
            else "populated"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    files = sorted(args.dev.glob("*_obj0.adt"))
    print(f"development _obj0.adt files: {len(files)}")

    records = []
    total_m2 = 0
    total_wmo = 0
    for adt in files:
        tile = adt.stem.replace("development_", "").replace("_obj0", "")
        chunks = read_chunks(adt)
        m2 = parse_mddf(chunks.get("MDDF", b""))
        wmo = parse_modf(chunks.get("MODF", b""))
        total_m2 += len(m2)
        total_wmo += len(wmo)
        placements = m2 + wmo
        if placements:
            xs = [p["x"] for p in placements]
            ys = [p["y"] for p in placements]
            zs = [p["z"] for p in placements]
            pos_range = {"x": [min(xs), max(xs)], "y": [min(ys), max(ys)], "z": [min(zs), max(zs)]}
        else:
            pos_range = None
        records.append({
            "tile": tile,
            "adt": adt.name,
            "m2Count": len(m2),
            "wmoCount": len(wmo),
            "placementCount": len(placements),
            "positionRange": pos_range,
            "placements": placements,
        })

    quality = v60_store_quality(args.store)
    ledger = {
        "probe": "donor_object_positions_probe",
        "task": "T011",
        "source": "development _obj0.adt MDDF/MODF (non-museum)",
        "mapOrigin": MAP_ORIGIN,
        "devDirectory": str(args.dev),
        "tiles": len(records),
        "totalM2": total_m2,
        "totalWmo": total_wmo,
        "totalPlacements": total_m2 + total_wmo,
        "v60StoreQuality": quality,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"tiles with placements: {sum(1 for r in records if r['placementCount'])}")
    print(f"total M2: {total_m2}  total WMO: {total_wmo}  total: {total_m2 + total_wmo}")
    print(f"v60 store quality: {quality.get('verdict')} "
          f"(mddf nonzero rows {quality.get('mddfNonzeroRows')}/{quality.get('mddfTilesWithCount')}, "
          f"modf nonzero rows {quality.get('modfNonzeroRows')}/{quality.get('modfTilesWithCount')})")
    for r in records[:8]:
        print(f"  {r['tile']}: M2={r['m2Count']} WMO={r['wmoCount']} range={r['positionRange']}")
    print(f"ledger: {args.out}")


if __name__ == "__main__":
    main()
