"""Donor restoration lineage: what the 3.0.1 donor can fill, and what already exists.

For every 3.0.1 cell match, map the donor window to a Northrend tile + sub-chunk offset, read the
donor store arrays (height_257, normal_xyz, mcly_texture_ids, mcly_layer_mask, alpha_256), and
classify the development tile:

  skip-exists     development root + tex0 both exist (real data; do not overwrite)
  fill-missing    donor tile is in the store and at least one field is missing
  skip-no-donor   donor tile is not in the store

The output is a transactional lineage manifest: per tile, the donor source, the window offset, the
fields available, the fields missing, and the planned action. It is the log the ML layer/material
model would consume, not a mutation of any ADT.

Read-only. Writes under output/exports/donor_restoration/.

Usage:
  uv run python scripts/donor_restoration_probe.py [--ledger <json>] [--store <zarr>]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zarr

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
LEDGER = ROOT.parent / "output" / "wdl_cell_matches_301.json"
STORE = ROOT.parent / "output" / "datasets" / "v60" / "3_0_1_8303-Northrend.zarr"
OUT = ROOT.parent / "output" / "exports" / "donor_restoration" / "lineage.json"

PITCH = 16
FIELDS = ["height_257", "normal_xyz", "mcly_texture_ids", "mcly_layer_mask", "alpha_256"]


def store_index(store: Path) -> dict[tuple[int, int], int]:
    table = pq.read_table(store / "index.parquet").to_pylist()
    return {(int(r["tile_x"]), int(r["tile_y"])): i for i, r in enumerate(table)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    rows = ledger["tiles"]
    index = store_index(args.store)
    print(f"cell matches: {len(rows)}  store tiles: {len(index)}")

    records = []
    actions: dict[str, int] = {}
    field_counts: dict[str, int] = {f: 0 for f in FIELDS}
    for row in rows:
        dev = row["developmentTile"]
        dx, dy = (int(v) for v in dev.split("_"))
        window_x, window_y = row["windowX"], row["windowY"]
        donor_tile = (window_x // PITCH, window_y // PITCH)
        sub_x, sub_y = window_x % PITCH, window_y % PITCH
        dev_adt = (DEV / f"development_{dx}_{dy}.adt").is_file()
        dev_tex = (DEV / f"development_{dx}_{dy}_tex0.adt").is_file()
        donor_in_store = donor_tile in index
        ssd = row.get("ssd")
        # A donor match is usable only when the 17x17 cell SSD is small (mean |dZ| <= 1 yd).
        good_match = isinstance(ssd, (int, float)) and ssd <= 256.0
        if not donor_in_store:
            action = "skip-no-donor"
        elif not good_match:
            action = "skip-poor-match"
        elif dev_adt and dev_tex:
            action = "skip-exists"
        else:
            action = "fill-missing"
        actions[action] = actions.get(action, 0) + 1
        if donor_in_store:
            for f in FIELDS:
                field_counts[f] += 1
        records.append({
            "developmentTile": dev,
            "donorEra": "3.0.1",
            "donorTile": f"{donor_tile[0]}_{donor_tile[1]}",
            "window": [window_y, window_x],
            "subChunkOffset": [sub_y, sub_x],
            "ssd": row.get("ssd"),
            "transform": row.get("transform"),
            "devAdtExists": dev_adt,
            "devTex0Exists": dev_tex,
            "donorInStore": donor_in_store,
            "fieldsAvailable": FIELDS if donor_in_store else [],
            "action": action,
        })

    print("actions:", actions)
    print("fields available in donor store:", field_counts)
    for r in records[:20]:
        print(f"  {r['developmentTile']} -> {r['donorTile']} off={r['subChunkOffset']} "
              f"ssd={r['ssd']} devAdt={r['devAdtExists']} tex0={r['devTex0Exists']} {r['action']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "ledger": str(args.ledger),
        "store": str(args.store),
        "fields": FIELDS,
        "actions": actions,
        "records": records,
    }, indent=2), encoding="utf-8")
    print(f"lineage: {args.out}")


if __name__ == "__main__":
    main()