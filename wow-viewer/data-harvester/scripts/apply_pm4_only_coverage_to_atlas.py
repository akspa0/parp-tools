"""Slice F: stamp Slice F PM4-only ADT coverage onto the three-way provenance atlas.

Reads the coverage manifest written by `inspect pm4-investigation export-pm4-only-adts`
(development.pm4-only-coverage.json) and the existing atlas manifest
(three_way_merge_provenance.json), then:

  * adds `generatedAdt` ("development_{x}_{y}.adt") to every pm4-only tile that the coverage
    manifest lists as generated, and
  * adds `notes.generatedAdtCoverage` with the counts, baked tiles, missing-minimap tiles and the
    coverage manifest path.

Idempotent: re-running with the same inputs reproduces the same JSON. The atlas generator
(three_way_provenance_atlas.py) accepts the same manifest via --coverage-manifest so a future
regeneration keeps the field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # data-harvester/
WOW = ROOT.parent  # wow-viewer/

DEFAULT_ATLAS = WOW / "output" / "exports" / "atlas" / "three_way_merge_provenance.json"
DEFAULT_COVERAGE = (
    WOW / "output" / "exports" / "mccv_minimap_proof_full" / "World" / "Maps" / "development"
    / "development.pm4-only-coverage.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--coverage-manifest", type=Path, default=DEFAULT_COVERAGE)
    args = parser.parse_args()

    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    coverage = json.loads(args.coverage_manifest.read_text(encoding="utf-8"))

    # The C# coverage manifest serializes Pm4OnlyCoverageTile with PascalCase property names.
    generated = {t["Tile"]: t for t in coverage["tiles"]}
    map_name = coverage["mapName"]

    stamped = 0
    for row in atlas["tiles"]:
        if row["status"] != "pm4-only":
            continue
        tile = row["tile"]
        if tile in generated:
            row["generatedAdt"] = f"{map_name}_{tile}.adt"
            stamped += 1
        else:
            row.pop("generatedAdt", None)

    notes = atlas.setdefault("notes", {})
    notes["generatedAdtCoverage"] = {
        "count": coverage["generatedTiles"],
        "baked": coverage["bakedTiles"],
        "bakedTiles": coverage["tiles"] and [t["Tile"] for t in coverage["tiles"] if t["Baked"]],
        "textureOverlayTiles": coverage.get("textureOverlayTiles", 0),
        "mccvFilter": coverage.get("mccvFilter"),
        # Slice H: byte-faithful Museum MCCV copy replaced the muddy sharpen bake.
        "museumMccvTiles": coverage.get("museumMccvTiles", 0),
        "minimapMccvTiles": coverage.get("minimapMccvTiles", 0),
        "museumMccvTilesList": [t["Tile"] for t in coverage["tiles"] if t.get("MccvSource") == "museum"],
        "minimapMccvTilesList": [t["Tile"] for t in coverage["tiles"] if t.get("MccvSource") == "minimap"],
        "missingMinimapTiles": coverage["missingMinimapTileIds"],
        "manifest": str(args.coverage_manifest),
        "statement": "pm4-only tiles have a generated terrain ADT (terrain-only, no placements); "
                     "MCCV is byte-copied from Museum ADTs where available, else a deterministic "
                     "minimap bake (no sharpen) — see the Slice H receipt",
    }

    args.atlas.write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    print(f"stamped generatedAdt on {stamped} pm4-only tiles")
    print(f"notes.generatedAdtCoverage: {json.dumps(notes['generatedAdtCoverage'])}")
    print(f"atlas: {args.atlas}")


if __name__ == "__main__":
    main()
