# Merged Museum + PM4-restored development map — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only merge + output folder.
**Owning spec:** 306 (`FR-001`, `SC-005`). **Scripts:** `merge_museum_pm4_map.py`,
`verify_merged_map.py`; PM4 ADTs from `inspect pm4-investigation export-folder`.

## Request

Write proper LK ADTs from the PM4 data into a copy of the Museum's map folder, merge the Museum and
our PM4-restored data into one output, inspectable with PM4s intact.

## Method

1. `inspect pm4-investigation export-folder --pm4-dir <development PM4> --out
   output/exports/merged_development_pm4 --map development` → 616 PM4-derived LK ADTs (all
   `Pm4Fallback`, no donor), plus a 616-tile WDT and a WDL.
2. `merge_museum_pm4_map.py`:
   - copy the Museum map folder (`test_data/WoWMuseum/335-dev/World/Maps/development`, 2,994 files,
     2,303 ADTs) to `output/exports/merged_development/`;
   - overlay the 616 PM4-restored ADTs (overwriting Museum ADTs for the 616 PM4 tiles);
   - copy the 616 PM4 files so the result is inspectable with PM4s intact;
   - merge the two WDTs by OR-ing the MAIN `HasAdt` flags (union of tiles);
   - copy the PM4 WDL (the Museum has none).

## Real output

```
output: wow-viewer/output/exports/merged_development
  museum files copied: 2994
  PM4-restored ADTs overlaid: 616
  PM4 files copied: 616
  ADTs in output: 2364
  WDT tiles: museum=2297 pm4=616 union=2361
```

Verification (`verify_merged_map.py`):
```
WDT chunks: ['MVER', 'MPHD', 'MAIN', 'MWMO', 'MODF']
WDT HasAdt tiles: 2361
ADTs in output: 2364
PM4 files in output: 616
PM4 development_14_50.pm4 intact: True (576228 bytes)
```

Sample PM4-restored ADT `development_14_50.adt` (314,563 bytes) passes `inspect adt validate`:
267 chunks, 256 MCNKs, 0 world-model placements.

## Finding

- The merged folder has **2,364 ADTs** (2,303 Museum + 616 PM4-restored − 555 overlap) and a valid
  LK WDT covering **2,361 tiles** (2,297 Museum + 616 PM4, union). The 616 PM4 files are byte-identical
  to the source (SHA-256 match), so the result is inspectable with PM4s intact.
- The PM4 data adds **64 tiles** the Museum is missing (616 PM4 − 552 overlap), and replaces the
  terrain of the 552 overlapping tiles with PM4-derived terrain.

## Tradeoff to note

The PM4-restored ADTs are **terrain-only** (MPRR classification + WDL/MPRL heights); they carry no
object placements. Overwriting the 552 overlapping Museum ADTs therefore **drops the Museum's
MDDF/MODF object placements** for those tiles. The 1,751 Museum-only tiles keep their objects. If the
operator wants to keep the Museum's objects on the overlapping tiles, the merge should either
(a) only add PM4 ADTs for the 64 PM4-only tiles, or (b) do a per-chunk merge (keep MDDF/MODF/MMDX/
MWMO, replace MCNK terrain). This receipt records the current whole-ADT overlay.

## Residual gaps

- 3 ADTs are in the folder but not flagged in either WDT (2,364 vs 2,361) — a minor bookkeeping gap.
- No runtime, visual, FPS, GPU or real-client proof claimed; the ADTs are validated structurally, not
  loaded in a client.
- The PM4-restored terrain is inferred (no donor), not client-authentic.
