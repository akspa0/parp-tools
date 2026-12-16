"""Convert a canvas-swath ledger into a stitch plan (Spec 319 A5).

Each canvas-swath candidate covers a window x window block of chunks: dev chunk
(dev_row0 + r, dev_col0 + c) maps to donor chunk (donor_row0 + r, donor_col0 + c)
in the donor tile. For each dev tile, the best candidate per chunk (highest
score, then lowest MAE) wins; uncovered chunks are holes with reason
``no_candidate``. The plan is the JSON contract consumed by the C#
``development-chunk-stitch`` verb.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

#: 3.0.1.8303 zarr revision id (the donor dumps came from this build).
DONOR_REV = "01M9QRGXMW9T126DWCSXC910ZB"

TILE_RE = re.compile(r"^(?P<map>.+)_(?P<x>\d+)_(?P<y>\d+)_paint\.bin$")
DEV_RE = re.compile(r"^development_(?P<x>\d+)_(?P<y>\d+)_paint\.bin$")


def parse_donor(name: str) -> tuple[str, int, int]:
    m = TILE_RE.match(name)
    if not m:
        raise ValueError(f"unexpected donor tile name: {name}")
    return m.group("map"), int(m.group("x")), int(m.group("y"))


def parse_dev(name: str) -> tuple[int, int]:
    m = DEV_RE.match(name)
    if not m:
        raise ValueError(f"unexpected dev tile name: {name}")
    return int(m.group("x")), int(m.group("y"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map-name", default="northrend_prealpha")
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()

    rows = pq.read_table(args.ledger).to_pylist()
    # best candidate per (dev tile, chunk)
    best: dict[tuple[int, int, int], dict] = {}
    for r in rows:
        if r["score"] < args.min_score:
            continue
        dx, dy = parse_dev(r["dev_tile"])
        dmap, dtx, dty = parse_donor(r["donor_tile"])
        w = int(r["window"])
        for rr in range(w):
            for cc in range(w):
                chunk_row = int(r["dev_row0"]) + rr
                chunk_col = int(r["dev_col0"]) + cc
                if not (0 <= chunk_row < 16 and 0 <= chunk_col < 16):
                    continue
                chunk_index = chunk_row * 16 + chunk_col
                key = (dx, dy, chunk_index)
                cand = {
                    "rev": DONOR_REV,
                    "map": dmap,
                    "tile_x": dtx,
                    "tile_y": dty,
                    "chunk_x": int(r["donor_col0"]) + cc,
                    "chunk_y": int(r["donor_row0"]) + rr,
                    "score": float(r["score"]),
                    "mae": float(r["canvas_mae"]),
                }
                prev = best.get(key)
                if prev is None or (cand["score"], -cand["mae"]) > (prev["score"], -prev["mae"]):
                    best[key] = cand

    tiles: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for (dx, dy, chunk_index), cand in best.items():
        tiles[(dx, dy)].append((chunk_index, cand))

    plan_tiles = []
    for (dx, dy) in sorted(tiles, key=lambda k: (k[1], k[0])):
        entries = [None] * 256
        for chunk_index, cand in tiles[(dx, dy)]:
            entries[chunk_index] = {
                "verdict": "sourced",
                "source": {
                    "rev": cand["rev"],
                    "map": cand["map"],
                    "tile_x": cand["tile_x"],
                    "tile_y": cand["tile_y"],
                    "chunk_x": cand["chunk_x"],
                    "chunk_y": cand["chunk_y"],
                    "score": round(cand["score"], 6),
                },
            }
        for i in range(256):
            if entries[i] is None:
                entries[i] = {"verdict": "hole", "hole_reason": "no_candidate"}
        sourced = sum(1 for e in entries if e["verdict"] == "sourced")
        plan_tiles.append(
            {
                "tile_x": dx,
                "tile_y": dy,
                "mode": "chunk-stitch",
                "chunks": entries,
                "coverage": {"sourced": sourced, "holes": 256 - sourced},
            }
        )

    plan = {
        "spec": "319-northrend-prealpha-remix",
        "map_name": args.map_name,
        "donor_builds": ["3_0_1_8303"],
        "consensus_gate": 0.0,
        "conflict_policy": "score-then-coherence",
        "tiles": plan_tiles,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True))
    total_sourced = sum(t["coverage"]["sourced"] for t in plan_tiles)
    print(f"canvas-swath-plan: tiles={len(plan_tiles)} sourced_chunks={total_sourced} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())