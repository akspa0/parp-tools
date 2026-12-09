"""Focused verification for the Slice C three-way provenance atlas (run after generation).

Checks: JSON top-level convention, required per-tile fields, counts conservation, ghost status
vocabulary, sample size/rosetta, sampled rows decision=pending, sampled-reviews dir has 17
parseable review files with all-pending decisions and zero ADTs.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WOW = ROOT.parent
MANIFEST = WOW / "output" / "exports" / "atlas" / "three_way_merge_provenance.json"
PNG = WOW / "output" / "exports" / "atlas" / "three_way_merge_provenance.png"
REVIEWS = WOW / "output" / "tmp" / "three-way-real" / "sampled-reviews"

REQUIRED = ["tile", "x", "y", "status", "donorBuild", "donorMap", "donorTile", "window",
            "transform", "cellSsd", "wdlDeltaYd", "ghostStatus", "pm4File", "baseAdt", "decision"]
GHOST_VOCAB = {"rebuilt", "no-geometry", "not-ghost", "unknown"}
STATUS_VOCAB = {"donor-proposed", "over-tolerance", "ghost-rebuilt", "ghost-no-geometry",
                "base-only", "no-PM4", "pm4-only"}


def main() -> None:
    failures: list[str] = []

    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for key in ("grid", "tilePx", "counts", "tiles"):
        if key not in m:
            failures.append(f"top-level key missing: {key}")
    if m.get("grid") != 64 or m.get("tilePx") != 16:
        failures.append(f"grid/tilePx wrong: {m.get('grid')}/{m.get('tilePx')}")

    bad_fields = [(t.get("tile"), [k for k in REQUIRED if k not in t])
                  for t in m["tiles"]]
    bad_fields = [x for x in bad_fields if x[1]]
    if bad_fields:
        failures.append(f"tiles missing required fields: {bad_fields[:5]}")

    counts_sum = sum(m["counts"].values())
    if counts_sum != len(m["tiles"]):
        failures.append(f"counts sum {counts_sum} != tiles {len(m['tiles'])}")

    statuses = {t["status"] for t in m["tiles"]}
    if not statuses <= STATUS_VOCAB:
        failures.append(f"unexpected statuses: {statuses - STATUS_VOCAB}")
    ghost_statuses = {t["ghostStatus"] for t in m["tiles"]}
    if not ghost_statuses <= GHOST_VOCAB:
        failures.append(f"unexpected ghostStatus values: {ghost_statuses - GHOST_VOCAB}")

    # WDL gate (Slice D1): over-tolerance rows must carry wdlDeltaYd above the tolerance and
    # stay visible; donor-proposed rows must be within it.
    tolerance = m.get("notes", {}).get("toleranceYd")
    if tolerance is None:
        failures.append("notes.toleranceYd missing")
    else:
        over_rows = [t for t in m["tiles"] if t["status"] == "over-tolerance"]
        bad_over = [t["tile"] for t in over_rows
                    if t.get("wdlDeltaYd") is None or t["wdlDeltaYd"] <= tolerance]
        if bad_over:
            failures.append(f"over-tolerance rows without wdlDeltaYd > tolerance: {bad_over[:5]}")
        bad_in = [t["tile"] for t in m["tiles"] if t["status"] == "donor-proposed"
                  and t.get("wdlDeltaYd") is not None and t["wdlDeltaYd"] > tolerance]
        if bad_in:
            failures.append(f"donor-proposed rows above tolerance: {bad_in[:5]}")
    pm4_only_notes = m.get("notes", {}).get("pm4OnlyTiles")
    pm4_only_count = sum(1 for t in m["tiles"] if t["status"] == "pm4-only")
    if pm4_only_notes != pm4_only_count:
        failures.append(f"pm4-only count {pm4_only_count} != notes.pm4OnlyTiles {pm4_only_notes}")

    # Slice F: every pm4-only tile must carry a generatedAdt stamped from the coverage manifest.
    coverage_path = Path(m.get("notes", {}).get("generatedAdtCoverage", {}).get("manifest", ""))
    if not coverage_path.is_file():
        failures.append(f"generatedAdtCoverage.manifest missing or unreadable: {coverage_path}")
    else:
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        generated = {t["Tile"] for t in coverage["tiles"]}
        bad_gen = [t["tile"] for t in m["tiles"] if t["status"] == "pm4-only"
                   and t.get("generatedAdt") != f"{coverage['mapName']}_{t['tile']}.adt"]
        if bad_gen:
            failures.append(f"pm4-only tiles without matching generatedAdt: {bad_gen[:5]}")
        if generated != {t["tile"] for t in m["tiles"] if t["status"] == "pm4-only"}:
            failures.append("coverage manifest generated set != atlas pm4-only set")
        cov_notes = m.get("notes", {}).get("generatedAdtCoverage", {})
        if cov_notes.get("count") != len(generated):
            failures.append(f"generatedAdtCoverage.count {cov_notes.get('count')} != generated {len(generated)}")
        if cov_notes.get("baked") != coverage["bakedTiles"]:
            failures.append(f"generatedAdtCoverage.baked {cov_notes.get('baked')} != manifest {coverage['bakedTiles']}")
    donor_maps = m.get("notes", {}).get("donorMapsInLedger", [])
    bad_donor = [t["tile"] for t in m["tiles"]
                 if t["status"] in ("donor-proposed", "over-tolerance")
                 and (t.get("donorMap") not in donor_maps or not t.get("donorBuild"))]
    if bad_donor:
        failures.append(f"ledger rows missing donorMap/donorBuild: {bad_donor[:5]}")

    sample = m.get("sample", {})
    sampled = sample.get("tiles", [])
    if not (12 <= len(sampled) - 1 <= 20) or "0_0" not in sampled:
        failures.append(f"sample size/rosetta wrong: {len(sampled)} tiles, rosetta in: "
                        f"{'0_0' in sampled}")
    by_tile = {t["tile"]: t for t in m["tiles"]}
    for tile in sampled:
        row = by_tile.get(tile)
        if row is None:
            failures.append(f"sampled tile not in atlas: {tile}")
        elif row["decision"] != "pending":
            failures.append(f"sampled tile decision != pending: {tile} = {row['decision']}")

    files = sorted(REVIEWS.iterdir())
    adts = [f for f in files if f.suffix == ".adt"]
    jsons = [f for f in files if f.suffix == ".json"]
    if adts:
        failures.append(f"ADT files in sampled-reviews: {[f.name for f in adts]}")
    if len(jsons) != len(sampled):
        failures.append(f"review files {len(jsons)} != sampled {len(sampled)}")
    review_tiles = set()
    for f in jsons:
        d = json.loads(f.read_text(encoding="utf-8"))
        decisions = {p["decision"] for p in d["proposals"]}
        if decisions != {"pending"}:
            failures.append(f"{f.name}: decisions {decisions}")
        review_tiles.add(d["tile"])
    if review_tiles != set(sampled):
        failures.append(f"review tiles != sampled: {review_tiles ^ set(sampled)}")

    if not PNG.is_file() or PNG.stat().st_size == 0:
        failures.append("PNG missing or empty")

    print(f"counts: {dict(sorted(m['counts'].items()))}")
    print(f"counts sum: {counts_sum} == tiles: {len(m['tiles'])}")
    print(f"ghostStatus distribution: "
          f"{dict(sorted(Counter(t['ghostStatus'] for t in m['tiles']).items()))}")
    print(f"decision distribution: "
          f"{dict(sorted(Counter(t['decision'] for t in m['tiles']).items()))}")
    print(f"wdl gate: tolerance={tolerance} yd; over-tolerance tiles={m['counts'].get('over-tolerance', 0)}")
    print(f"donorMapsInLedger: {', '.join(donor_maps)}")
    print(f"pm4-only: tiles={pm4_only_count} == notes.pm4OnlyTiles={pm4_only_notes}")
    cov_notes = m.get("notes", {}).get("generatedAdtCoverage", {})
    print(f"generatedAdt coverage: count={cov_notes.get('count')} baked={cov_notes.get('baked')} "
          f"missingMinimap={cov_notes.get('missingMinimapTiles')}")
    print(f"sample: seed={sample.get('seed')} population={sample.get('population')} "
          f"tiles={len(sampled)} (incl 0_0: {'0_0' in sampled})")
    print(f"sampled tiles: {', '.join(sorted(sampled))}")
    print(f"review files: {len(jsons)} json, {len(adts)} adt")
    print(f"png: {PNG} ({PNG.stat().st_size} bytes)" if PNG.is_file() else "png: MISSING")

    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
