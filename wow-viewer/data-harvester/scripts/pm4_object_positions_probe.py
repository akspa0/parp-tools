"""T010 - development PM4 object positions from the MSCN portal-point rule.

For every development ``*.pm4`` file, read the chunk set and emit one world position per distinct
``MSLK.GroupObjectId`` using Titi's portal-point rule: the object's portal point is
``MSCN[len(MSUR) + GroupObjectId]``. Positions are converted to ADT placement space with the
measured transform ``placement = (MapOrigin - MSCN.X, MapOrigin - MSCN.Y, MSCN.Z)``.

The probe also summarises each tile's ``MPRR`` quadtree (leaf count, liquid-height distribution and
cell-rectangle extent) because the operator's self-donor cross-reference uses MPRR as the
non-museum signal that a region of the development map matches another region of the same map.

Read-only. Deterministic. Writes ``output/exports/donor_anchor/pm4_object_positions.json``.

Usage:
  uv run python scripts/pm4_object_positions_probe.py [--dev <dir>] [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
OUT = ROOT.parent / "output" / "exports" / "donor_anchor" / "pm4_object_positions.json"

MAP_ORIGIN = 17066.666
MSUR_STRIDE = 32
MSLK_STRIDE = 20
MPRR_STRIDE = 16


def read_chunks(path: Path) -> dict[str, bytes]:
    """Walk a reversed-fourCC chunk file and return the first payload per tag."""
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


def parse_vectors(payload: bytes) -> np.ndarray:
    n = len(payload) // 12
    return np.frombuffer(payload[: n * 12], dtype="<f4").reshape(n, 3)


def parse_group_object_ids(payload: bytes) -> list[int]:
    """MSLK is 20 bytes; GroupObjectId is the u32 at +0x04."""
    n = len(payload) // MSLK_STRIDE
    ids: list[int] = []
    for i in range(n):
        ids.append(struct.unpack_from("<I", payload, i * MSLK_STRIDE + 4)[0])
    return ids


def summarise_mprr(payload: bytes) -> dict:
    """MPRR is a 16-byte adaptive quadtree; leaves carry a quarter-yard liquid height."""
    n = len(payload) // MPRR_STRIDE
    if n == 0:
        return {"nodes": 0, "leaves": 0, "liquidLeaves": 0, "liquidHeightMin": None,
                "liquidHeightMax": None, "liquidHeightMedian": None, "rectMin": None, "rectMax": None}
    leaves = 0
    liquid_heights: list[int] = []
    rect_min = [65535, 65535]
    rect_max = [0, 0]
    for i in range(n):
        off = i * MPRR_STRIDE
        is_leaf = payload[off + 3] != 0
        if not is_leaf:
            continue
        leaves += 1
        liquid = struct.unpack_from("<H", payload, off + 4)[0]
        if liquid != 0xFFFF:
            liquid_heights.append(liquid)
        x0, y0, x1, y1 = struct.unpack_from("<HHHH", payload, off + 8)
        rect_min[0] = min(rect_min[0], x0, x1)
        rect_min[1] = min(rect_min[1], y0, y1)
        rect_max[0] = max(rect_max[0], x0, x1)
        rect_max[1] = max(rect_max[1], y0, y1)
    heights = np.asarray(liquid_heights, dtype=np.float64) / 4.0 if liquid_heights else None
    return {
        "nodes": n,
        "leaves": leaves,
        "liquidLeaves": len(liquid_heights),
        "liquidHeightMin": float(heights.min()) if heights is not None else None,
        "liquidHeightMax": float(heights.max()) if heights is not None else None,
        "liquidHeightMedian": float(np.median(heights)) if heights is not None else None,
        "rectMin": rect_min if leaves else None,
        "rectMax": rect_max if leaves else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, default=DEV)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    files = sorted(args.dev.glob("*.pm4"))
    print(f"development PM4 files: {len(files)}")

    records = []
    total_objects = 0
    total_out_of_range = 0
    for pm4 in files:
        tile = pm4.stem.replace("development_", "")
        chunks = read_chunks(pm4)
        n_msur = len(chunks.get("MSUR", b"")) // MSUR_STRIDE
        mscn = parse_vectors(chunks.get("MSCN", b""))
        group_ids = sorted(set(parse_group_object_ids(chunks.get("MSLK", b""))))

        objects = []
        out_of_range = 0
        for gid in group_ids:
            idx = n_msur + gid
            if idx >= len(mscn):
                out_of_range += 1
                continue
            p = mscn[idx]
            objects.append({
                "groupId": int(gid),
                "x": float(MAP_ORIGIN - p[0]),
                "y": float(MAP_ORIGIN - p[1]),
                "z": float(p[2]),
            })

        total_objects += len(objects)
        total_out_of_range += out_of_range
        if objects:
            xs = [o["x"] for o in objects]
            ys = [o["y"] for o in objects]
            zs = [o["z"] for o in objects]
            pos_range = {
                "x": [min(xs), max(xs)],
                "y": [min(ys), max(ys)],
                "z": [min(zs), max(zs)],
            }
        else:
            pos_range = None

        records.append({
            "tile": tile,
            "pm4": pm4.name,
            "msurCount": n_msur,
            "mscnCount": int(len(mscn)),
            "mslkCount": len(chunks.get("MSLK", b"")) // MSLK_STRIDE,
            "distinctGroupObjectIds": len(group_ids),
            "objectCount": len(objects),
            "outOfRangeGroupIds": out_of_range,
            "positionRange": pos_range,
            "mprr": summarise_mprr(chunks.get("MPRR", b"")),
            "objects": objects,
        })

    ledger = {
        "probe": "pm4_object_positions_probe",
        "task": "T010",
        "rule": "MSCN[len(MSUR) + GroupObjectId] -> placement (MapOrigin - X, MapOrigin - Y, Z)",
        "mapOrigin": MAP_ORIGIN,
        "devDirectory": str(args.dev),
        "tiles": len(records),
        "totalObjects": total_objects,
        "totalOutOfRangeGroupIds": total_out_of_range,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"tiles with objects: {sum(1 for r in records if r['objectCount'])}")
    print(f"total objects: {total_objects}")
    print(f"out-of-range GroupObjectIds: {total_out_of_range}")
    for r in records[:8]:
        rng = r["positionRange"]
        print(f"  {r['tile']}: objects={r['objectCount']} msur={r['msurCount']} mscn={r['mscnCount']} "
              f"mprrLeaves={r['mprr']['leaves']} range={rng}")
    print(f"ledger: {args.out}")


if __name__ == "__main__":
    main()
