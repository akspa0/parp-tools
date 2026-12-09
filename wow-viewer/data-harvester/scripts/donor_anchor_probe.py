"""T012 - object-derived anchor and self-donor cross-reference.

Three measurements, all read-only and deterministic:

A. **Self-consistency anchor.** For every development tile that has both PM4 objects (T010) and
   ``_obj0.adt`` placements (T011), measure the nearest-neighbour distance from each placement to
   the nearest PM4 object. This validates the PM4 -> ADT placement transform on the development map
   itself, with no museum data.

B. **Self-donor cross-reference (operator redirect 2026-12-08).** Embed every development minimap,
   find each tile's most similar *other* development tile (excluding self and the 8 neighbours), and
   score the pair by WDL cell SSD and MPRR liquid-height agreement. This is the "regenerate a region
   from another region of the same map" signal, using only PM4 + original development data.

C. **Museum-donor WDL anchor (hypothesized pair).** The v60 Northrend placement arrays are empty
   (T011), so the object-based museum anchor cannot run. Instead derive the tile offset between the
   development block ``52_21..56_25`` and the donor block ``29_26..34_31`` from the WDL, and report
   the residual and match rate with shuffled and wrong-block controls.

Writes ``output/exports/donor_anchor/donor_anchor.json``.

Usage:
  uv run python scripts/donor_anchor_probe.py [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
DEV_MINIMAP = ROOT.parent / "test_data" / "original_development" / "World" / "Textures" / "Minimap"
DEV_WDL = DEV / "development.wdl"
STORE = ROOT.parent / "output" / "datasets" / "v60" / "3_0_1_8303-Northrend.zarr"
PM4_LEDGER = ROOT.parent / "output" / "exports" / "donor_anchor" / "pm4_object_positions.json"
PLACE_LEDGER = ROOT.parent / "output" / "exports" / "donor_anchor" / "donor_object_positions.json"
OUT = ROOT.parent / "output" / "exports" / "donor_anchor" / "donor_anchor.json"

GRID = 64
MARE = (17 * 17) + (16 * 16)
OUTER = 17
PITCH = 16
FIELD = (GRID - 1) * PITCH + OUTER  # 1025

DEV_BLOCK = [(x, y) for x in range(52, 57) for y in range(21, 26)]
DONOR_BLOCK = [(x, y) for x in range(29, 35) for y in range(26, 32)]
WRONG_DONOR_BLOCK = [(x, y) for x in range(10, 16) for y in range(10, 16)]


# --------------------------------------------------------------------------- WDL readers

def read_wdl(path: Path) -> dict[tuple[int, int], np.ndarray]:
    """Read a WDL MAOF/MARE file into {(tileX, tileY): 17x17 outer}."""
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
    """Read the v60 store's wdl_outer_17 into {(tileX, tileY): 17x17}."""
    import pyarrow.parquet as pq
    import zarr

    g = zarr.open_group(str(store), mode="r")
    outer = g["wdl_outer_17"][:]
    rows = pq.read_table(store / "index.parquet").to_pylist()
    return {(int(r["tile_x"]), int(r["tile_y"])): outer[r["tile_id"]] for r in rows}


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


# --------------------------------------------------------------------------- minimaps

def embed_minimaps(paths: list[Path], thumb: int = 32):
    feats, stems = [], []
    for p in paths:
        try:
            with Image.open(p) as img:
                arr = np.asarray(
                    img.convert("RGB").resize((thumb, thumb), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
            gray = arr.mean(axis=-1)
            gy, gx = np.gradient(gray)
            f = np.concatenate([arr.ravel(), gx.ravel(), gy.ravel()])
            n = np.linalg.norm(f)
            feats.append(f / n if n > 1e-4 else np.zeros_like(f))
            stems.append(p.stem)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {p.name}: {exc}")
    return np.asarray(feats, dtype=np.float32), stems


def tile_of(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


# --------------------------------------------------------------------------- A: self-consistency

def self_consistency(pm4: dict, place: dict) -> dict:
    pm4_by_tile = {r["tile"]: r["objects"] for r in pm4["records"]}
    place_by_tile = {r["tile"]: r["placements"] for r in place["records"]}
    rows = []
    all_placement_to_object = []
    for tile in sorted(set(pm4_by_tile) & set(place_by_tile)):
        objs = pm4_by_tile[tile]
        pls = place_by_tile[tile]
        if not objs or not pls:
            continue
        o = np.asarray([[p["x"], p["y"]] for p in objs], dtype=np.float64)
        q = np.asarray([[p["x"], p["y"]] for p in pls], dtype=np.float64)
        # placement -> nearest PM4 object (the mapping test)
        d_po = np.sqrt(((q[:, None, :] - o[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        # object -> nearest placement (context)
        d_op = np.sqrt(((o[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        all_placement_to_object.extend(d_po.tolist())
        rows.append({
            "tile": tile,
            "objects": len(objs),
            "placements": len(pls),
            "placementToObjectMedian": float(np.median(d_po)),
            "placementToObjectMean": float(d_po.mean()),
            "placementToObjectWithin5": float((d_po <= 5).mean()),
            "placementToObjectWithin30": float((d_po <= 30).mean()),
            "objectToPlacementMedian": float(np.median(d_op)),
        })
    arr = np.asarray(all_placement_to_object, dtype=np.float64)
    summary = {
        "tiles": len(rows),
        "placements": int(arr.size),
        "median": float(np.median(arr)) if arr.size else None,
        "mean": float(arr.mean()) if arr.size else None,
        "within5": float((arr <= 5).mean()) if arr.size else None,
        "within30": float((arr <= 30).mean()) if arr.size else None,
        "within100": float((arr <= 100).mean()) if arr.size else None,
    }
    return {"summary": summary, "tiles": rows}


# --------------------------------------------------------------------------- B: self-donor

def mprr_agreement(a: dict | None, b: dict | None) -> dict:
    """Coarse MPRR agreement between two tiles from the T010 summaries."""
    if not a or not b:
        return {"comparable": False}
    la, lb = a.get("liquidLeaves", 0), b.get("liquidLeaves", 0)
    ma, mb = a.get("liquidHeightMedian"), b.get("liquidHeightMedian")
    ra, rb = a.get("rectMin"), b.get("rectMin")
    rect_overlap = None
    if ra and rb and a.get("rectMax") and b.get("rectMax"):
        ax0, ay0 = ra
        ax1, ay1 = a["rectMax"]
        bx0, by0 = rb
        bx1, by1 = b["rectMax"]
        rect_overlap = not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)
    return {
        "comparable": True,
        "liquidLeavesA": la,
        "liquidLeavesB": lb,
        "liquidLeavesRatio": (min(la, lb) / max(la, lb)) if max(la, lb) else None,
        "liquidMedianDelta": abs(ma - mb) if ma is not None and mb is not None else None,
        "rectOverlap": rect_overlap,
    }


def self_donor_cross_reference(dev_wdl: dict, minimaps: list[Path], pm4: dict, top_k: int = 5) -> dict:
    feats, stems = embed_minimaps(minimaps)
    print(f"development minimaps embedded: {len(stems)}")
    if len(stems) == 0:
        return {"minimaps": 0, "pairs": []}
    mprr_by_tile = {r["tile"]: r["mprr"] for r in pm4["records"]}
    sim = feats @ feats.T
    tiles = [tile_of(s) for s in stems]
    pairs = []
    for i, stem in enumerate(stems):
        ti = tiles[i]
        if ti is None:
            continue
        best = None
        for j in range(len(stems)):
            if i == j:
                continue
            tj = tiles[j]
            if tj is None:
                continue
            if abs(tj[0] - ti[0]) <= 1 and abs(tj[1] - ti[1]) <= 1:
                continue
            s = float(sim[i, j])
            if best is None or s > best[0]:
                best = (s, j)
        if best is None:
            continue
        s, j = best
        tj = tiles[j]
        a = dev_wdl.get(ti)
        b = dev_wdl.get(tj)
        ssd = float(((a - b) ** 2).sum()) if a is not None and b is not None else None
        key_a = f"{ti[0]}_{ti[1]}"
        key_b = f"{tj[0]}_{tj[1]}"
        pairs.append({
            "tile": stem,
            "matchedTile": stems[j],
            "similarity": round(s, 4),
            "tileOffset": [tj[0] - ti[0], tj[1] - ti[1]],
            "wdlSsd": ssd,
            "mprr": mprr_agreement(mprr_by_tile.get(key_a), mprr_by_tile.get(key_b)),
        })
    pairs.sort(key=lambda p: -p["similarity"])
    ssds = np.asarray([p["wdlSsd"] for p in pairs if p["wdlSsd"] is not None], dtype=np.float64)
    mprr_deltas = np.asarray(
        [p["mprr"]["liquidMedianDelta"] for p in pairs
         if p["mprr"].get("liquidMedianDelta") is not None],
        dtype=np.float64,
    )
    summary = {
        "minimaps": len(stems),
        "pairs": len(pairs),
        "wdlSsdMedian": float(np.median(ssds)) if ssds.size else None,
        "wdlSsdExact": int((ssds == 0).sum()) if ssds.size else 0,
        "wdlSsdWithin64": int((ssds <= 64).sum()) if ssds.size else 0,
        "wdlSsdWithin256": int((ssds <= 256).sum()) if ssds.size else 0,
        "mprrComparable": int(mprr_deltas.size),
        "mprrLiquidMedianDeltaMedian": float(np.median(mprr_deltas)) if mprr_deltas.size else None,
        "mprrLiquidMedianDeltaWithin1": int((mprr_deltas <= 1.0).sum()) if mprr_deltas.size else 0,
    }
    return {"summary": summary, "top": pairs[:top_k], "pairs": pairs}


# --------------------------------------------------------------------------- C: museum WDL anchor

def block_wdl_ssd(dev_wdl: dict, donor_wdl: dict, dev_block, donor_block, dx: int, dy: int) -> float:
    """Mean squared WDL-outer difference for dev (x,y) vs donor (x-dx, y-dy).

    Only donor tiles that belong to ``donor_block`` are counted, so a wrong-block control cannot
    silently reuse the hypothesized block's tiles.
    """
    donor_set = set(donor_block)
    total = 0.0
    n = 0
    for (x, y) in dev_block:
        donor_tile = (x - dx, y - dy)
        if donor_tile not in donor_set:
            continue
        a = dev_wdl.get((x, y))
        b = donor_wdl.get(donor_tile)
        if a is None or b is None:
            continue
        total += float(((a - b) ** 2).sum())
        n += 1
    return total / n if n else float("inf")


def museum_donor_wdl_anchor(dev_wdl: dict, donor_wdl: dict) -> dict:
    # Hypothesized tile offset: dev (52,21) -> donor (29,26) => dx=23, dy=-5.
    hyp_dx, hyp_dy = 52 - 29, 21 - 26
    # Search a window around the hypothesis.
    best = (float("inf"), hyp_dx, hyp_dy)
    for dx in range(hyp_dx - 8, hyp_dx + 9):
        for dy in range(hyp_dy - 8, hyp_dy + 9):
            v = block_wdl_ssd(dev_wdl, donor_wdl, DEV_BLOCK, DONOR_BLOCK, dx, dy)
            if v < best[0]:
                best = (v, dx, dy)
    best_ssd, best_dx, best_dy = best
    hyp_ssd = block_wdl_ssd(dev_wdl, donor_wdl, DEV_BLOCK, DONOR_BLOCK, hyp_dx, hyp_dy)

    # Wrong-block control: map the dev block onto a different donor block (10_10..15_15).
    # The offset that lands dev 52..56,21..25 inside 10..15,10..15 is around (42, 10).
    wrong_best = (float("inf"), 0, 0)
    for dx in range(38, 47):
        for dy in range(6, 15):
            v = block_wdl_ssd(dev_wdl, donor_wdl, DEV_BLOCK, WRONG_DONOR_BLOCK, dx, dy)
            if v < wrong_best[0]:
                wrong_best = (v, dx, dy)

    # Shuffled control: permute the dev block's WDL cells with a fixed seed.
    rng = np.random.default_rng(20261208)
    dev_tiles = [dev_wdl[t] for t in DEV_BLOCK if t in dev_wdl]
    perm = rng.permutation(len(dev_tiles))
    shuffled = {DEV_BLOCK[i]: dev_tiles[perm[i]] for i in range(len(dev_tiles))}
    shuffled_ssd = block_wdl_ssd(shuffled, donor_wdl, DEV_BLOCK, DONOR_BLOCK, best_dx, best_dy)

    return {
        "hypothesizedOffsetTiles": [hyp_dx, hyp_dy],
        "hypothesizedSsd": hyp_ssd,
        "bestOffsetTiles": [best_dx, best_dy],
        "bestSsd": best_ssd,
        "bestMeanAbsDz": float(np.sqrt(best_ssd / (OUTER * OUTER))) if np.isfinite(best_ssd) else None,
        "wrongBlockBestOffsetTiles": [wrong_best[1], wrong_best[2]],
        "wrongBlockBestSsd": wrong_best[0],
        "shuffledSsd": shuffled_ssd,
        "devBlockTiles": len(DEV_BLOCK),
        "donorBlockTiles": len(DONOR_BLOCK),
        "devBlockPresent": sum(1 for t in DEV_BLOCK if t in dev_wdl),
        "donorBlockPresent": sum(1 for t in DONOR_BLOCK if t in donor_wdl),
    }


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    pm4 = json.loads(PM4_LEDGER.read_text(encoding="utf-8"))
    place = json.loads(PLACE_LEDGER.read_text(encoding="utf-8"))
    dev_wdl = read_wdl(DEV_WDL)
    donor_wdl = read_donor_wdl(STORE)
    minimaps = sorted(DEV_MINIMAP.glob("development_*.png"))
    print(f"dev WDL tiles: {len(dev_wdl)}  donor WDL tiles: {len(donor_wdl)}  minimaps: {len(minimaps)}")

    a = self_consistency(pm4, place)
    print(f"A self-consistency: {a['summary']}")

    b = self_donor_cross_reference(dev_wdl, minimaps, pm4)
    print(f"B self-donor: {b['summary']}")

    c = museum_donor_wdl_anchor(dev_wdl, donor_wdl)
    print(f"C museum WDL anchor: {c}")

    ledger = {
        "probe": "donor_anchor_probe",
        "task": "T012",
        "inputs": {
            "pm4Ledger": str(PM4_LEDGER),
            "placementLedger": str(PLACE_LEDGER),
            "devWdl": str(DEV_WDL),
            "donorStore": str(STORE),
            "devMinimaps": str(DEV_MINIMAP),
        },
        "selfConsistency": a,
        "selfDonorCrossReference": b,
        "museumDonorWdlAnchor": c,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"ledger: {args.out}")


if __name__ == "__main__":
    main()
