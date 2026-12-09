# Implementation Plan: Map Lineage & Editor-Construction Forensics

**Spec**: [spec.md](spec.md) · **Branch**: `309-map-lineage-forensics` · **Created**: 2026-12-08

## What already exists (measured 2026-12-08)

- `data-harvester/scripts/adt_water_band_probe.py`: reads the 256 MCNK flags per ADT, splits them
  into the perimeter ring and interior, and reports the water-flag rate. First run over the
  development corpus (352 tiles with 256 MCNKs) found **no perimeter-only band**; the 49 tiles with
  perimeter water are fully-water ocean tiles.
- `Pm4MprrAnalyzer` / `MprrTerrainGrid`: MPRR leaf type and rectangle parsing.
- The v60 stores carry `signal_class`, `mcnk_flags_16`, and per-map minimaps.

## Gaps

1. The development MCNK flag value is `0x8000`, not the standard low-byte water bit; the flag
   layout for the split format needs pinning before the band signal is trustworthy.
2. Dungeon maps (DeadminesInstance) are usable only when already present as loose files on hand; no
   client MPQ is read or indexed.
3. No flag/leaf-type correlation and no lineage graph yet.

## Technical approach

### Band detector

1. Pin the MCNK flag offset/value for the development split format and standard LK.
2. Read 256 flags per tile; split the 60-chunk perimeter ring from the 196 interior chunks.
3. Report `perimeterWater`, `interiorWater`, `bandOnly` per tile and aggregate per map.

### Flag/leaf-type correlation

1. For a candidate map pair, build a per-tile feature vector: MCNK flag histogram (256 values) and
   MPRR leaf-type histogram.
2. Correlate the vectors; a parent/child pair should share rare flag/leaf combinations that an
   unrelated pair does not.
3. Controls: shuffled map pairs, wrong-era pairs.

### Lineage manifest

1. Emit `lineage.json` with parent→child edges, the shared-feature evidence, and a confidence band.
2. Never assert an edge without a control comparison.

## Phases

- **Phase 0** — Band detector over the development corpus (done; no band found, flag layout open).
- **Phase 1** — Pin the split-format MCNK flag layout; re-run.
- **Phase 2** — Run the detector on already-extracted loose dungeon/map folders on hand (no MPQ
  reads).
- **Phase 3** — Flag/leaf-type correlation with controls.
- **Phase 4** — Lineage manifest + receipt.

## Validation

- The detector reports per-tile counts over a full map folder.
- A candidate pair separates from an unrelated pair on the shared-feature correlation.
- No mutation of the corpus.

## Risks

- The flag bit layout is version-dependent; a wrong offset invalidates the band signal.
- Copy/paste lineage may be visible only in rare flag/leaf combinations; a weak signal needs
  explicit control comparisons.