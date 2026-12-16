# Handoff — Spec 318 minimap-donor discovery (2026-12-16)

**For**: next fresh chat. **Branch**: `318-wdl-refiner-v7`. **Operator owns**: training, GPU jobs,
viewer proof. **Never**: regenerate depth maps, run training without operator approval.

## Where we are — THE DISCOVERY

**The development map contains whole tiles copied from the donor maps (Azeroth, Kalimdor,
Northrend, and 0.5.3-era maps) with the minimap copied along.** Matching the development minimaps
against the donor minimaps (32×32 RGB normalised correlation, full-resolution degenerate filter)
finds **170 strong matches (corr ≥ 0.8, up to 0.997) — 85 of them BLANK tiles** (first pass; the
blank/real split needs a re-run against the expanded 170-match set). The matches cluster into
**copied regions with a constant per-region offset** (offset = dev tile − donor tile):

| Donor | Offset | Dev tiles | Corr |
|---|---|---|---|
| Northrend (3.3.5) | (+7, +19) | 33_44, 34_44, 35_44, 35_45, 36_43, 36_44, 36_45 (all blank) | 0.92–0.97 |
| Azeroth@0.5.3 zarr | (+33, −50) | 61_1, 61_2, 62_0, 62_1, 62_2 | 0.82–0.90 |
| Azeroth (3.3.5) | (+33, −50) | 63_0, 63_1, 63_2 | 0.94–0.96 |
| Azeroth (3.3.5) | (+7, +1) | 49_27, 49_28, 49_29, 49_30 (all blank) | 0.84–0.88 |
| Azeroth@0.5.3 zarr | (−7, −29) | 22_28, 27_14 | 0.81–0.82 |

Visual proof: `development_36_43.png` == `Northrend_29_24.png` (same image — same snowy terrain,
same red building). The unit of copying is the **tile (and the region)**, not the chunk.

**Key artifacts**:
- Atlas (with legend + region annotations): `output/tmp/v318/atlas/development_match_atlas.png`
  plus per-donor `donor_*_used_atlas.png`.
- Lineage report: [`specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md`](../specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md)
  (how to read the atlas, headline numbers, copied-region table, full 170-match list, narrative).
- Receipt: [`specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md`](../specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md).
- Data: `output/tmp/v318/minimap-donor/minimap-donor-match.parquet` (top-3 per dev tile),
  `minimap-donor-regions.parquet` (offset clusters), `minimap-donor-summary.json`.

## Superseded (do not extend)

- The alpha-atlas chunk query (T057): the `cc0eb189` "macro piece" was a quantisation artifact
  (0.25 quantise collapsed a gradient 0.15–0.28 and a flat 0.267 into one bucket).
- `v318_paste_minimap_corr.py` / `v318_minimap_paste_query.py` (chunk-level paste↔minimap) — kept
  as fallback, superseded by the tile-level discovery.
- The learned minimap→height converter (Spec 114/117/121/139/317) — rejected by the operator.

## Key files

- `data-harvester/scripts/v318_minimap_donor_match.py` — the matcher (`--donor-dirs`,
  `--zarr-archive --zarr-rev-ids` for zarr `minimap_rgb` donors, `--size`, `--min-corr`).
- `data-harvester/scripts/v318_match_atlas.py` — atlas renderer with legend + region annotations.
- `data-harvester/scripts/v318_match_report.py` — lineage report generator.
- Donor minimap sources: `output/tmp/v317-real/minimaps-donor/{Azeroth,Kalimdor,Northrend}` (3.3.5
  client PNGs, partial coverage) + the 0.5.3 zarr `minimap_rgb` (6 maps).
- Development minimaps: `output/tmp/v317-real/minimaps-fixed/development_*.png` (2,132).

## Next plan — bite-sized, one concern per step

1. **T062** — extract the full 3.3.5 minimap set for **all** maps from the client MPQs
   (`extract-minimap-tiles`), re-run the matcher, re-render the atlas + report. Expect many more
   copied regions (the current donor coverage is 3 PNG maps + 6 zarr maps).
2. **T061** — whole-tile terrain transfer for the matched blank tiles: read the donor ADTs from the
   3.3.5 client MPQs (C# owns ADT parsing; the 3.3.5 zarr revision only has Kalimdor), copy
   terrain/alpha/placements at the identified offset, `adt validate` + two-run determinism.
3. **T063** — operator viewer verdict on the transferred tiles.
4. Re-run the blank/real cross-reference against the expanded 170-match set.

## Constraints

- No depth regeneration. No training without operator approval.
- C# owns ADT parsing; Python never reads ADT binaries.
- One concern per step; validate after each step.
- Update `activeContext.md` + `progress.md` at session end.
