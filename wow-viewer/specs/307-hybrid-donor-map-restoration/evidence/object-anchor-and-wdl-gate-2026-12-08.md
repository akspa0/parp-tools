# Object anchor and WDL gate — 2026-12-08

**Type:** §9.2-style measurement receipt. **Owning spec:** 307 (`T010`, `T011`, `T012`, `T013`).
**Epic gate:** 311 **G3** (object-derived offset + development-vs-donor WDL agreement).
**Probes:** `data-harvester/scripts/pm4_object_positions_probe.py`,
`donor_object_positions_probe.py`, `donor_anchor_probe.py`, `wdl_gate_probe.py`.

## Operator redirect (binding, 2026-12-08)

> "we need to take into consideration also, PM4 MPRR data that matches other map regions by minimap
> alone - cross-reference the development map onto itself ... only using pm4 data and the original
> development map data, as the inputs, since we do not want any 'poisoned' data from the museum to
> influence this stage of data regeneration."

This receipt therefore reports **two arms**:

- **Self-donor arm** (operator redirect): development PM4 objects + development `_obj0.adt`
  placements + development minimaps + development WDL. No museum data.
- **Museum-donor arm** (original T012/T013): the v60 Northrend store. Reported as a measured
  negative because its placement arrays are empty and its WDL is a different map at a different
  scale.

## Data reality found before coding

- Development corpus: **616** `*.pm4`, **426** `*_obj0.adt`, **2,252** minimaps at
  `test_data/original_development/World/Textures/Minimap`, **1,496** WDL tiles.
- v60 Northrend store `output/datasets/v60/3_0_1_8303-Northrend.zarr`:
  `mddf_placement_data` shape `(425, 66, 9)` but only **2 of 425** rows are non-zero;
  `modf_placement_data` shape `(275, 2, 17)` with **40 of 275** rows non-zero. The placement arrays
  are truncated/empty relative to `mddf_count` (sum 263,187). **The museum object anchor cannot run.**
- The development WDL is 1/8-yard shorts (values −127..5 on tile `52_21`); the v60 Northrend WDL is
  yards (values −19..166 on tile `29_26`). They are different maps at different scales.

## Method

### T010 — development PM4 object positions

For every `*.pm4`, read `MSUR` (count), `MSLK` (`GroupObjectId` at +0x04), `MSCN` and `MPRR`.
Per distinct `GroupObjectId`, the object position is Titi's portal point
`MSCN[len(MSUR) + GroupObjectId]`, converted with
`placement = (MapOrigin − MSCN.X, MapOrigin − MSCN.Y, MSCN.Z)`, `MapOrigin = 17066.666`.
`MPRR` is summarised per tile (leaf count, liquid-height distribution, cell-rectangle extent) for
the self-donor cross-reference.

### T011 — development object placements (non-museum donor set)

For every `*_obj0.adt`, read `MDDF` (36-byte) and `MODF` (64-byte) and convert
`(MapOrigin − rawY, MapOrigin − rawX, rawZ)`. The v60 store's placement arrays are also measured and
reported as unusable.

### T012 — anchor and self-donor cross-reference

- **A. Self-consistency.** For every tile with both PM4 objects and `_obj0.adt` placements, measure
  the nearest-neighbour distance from each placement to the nearest PM4 object (XY). This validates
  the PM4→ADT transform on the development map itself.
- **B. Self-donor cross-reference.** Embed every development minimap (32×32 RGB + gradient), find
  each tile's most similar *other* development tile (excluding self and the 8 neighbours), and score
  the pair by WDL cell SSD and MPRR liquid-height agreement.
- **C. Museum-donor WDL anchor.** The v60 placements are empty, so derive the tile offset between
  development `52_21..56_25` and donor `29_26..34_31` from the WDL, with shuffled and wrong-block
  controls.

### T013 — WDL gate at the derived offset

Tolerance **2 yd** (the Phase 0 gate's value). Self-donor arm: `max|dZ|` per pair. Museum-donor arm:
`max|dZ|` at the derived offset, with wrong-offset controls.

## Commands and exit codes

```
cd wow-viewer/data-harvester
uv run python scripts/pm4_object_positions_probe.py      # exit 0
uv run python scripts/donor_object_positions_probe.py    # exit 0
uv run python scripts/donor_anchor_probe.py              # exit 0
uv run python scripts/wdl_gate_probe.py                  # exit 0
```

## Real output

### T010

```
development PM4 files: 616
tiles with objects: 305
total objects: 824318
out-of-range GroupObjectIds: 0
  00_00: objects=5880 msur=4110 mscn=9990 mprrLeaves=15427
  00_01: objects=338  msur=230  mscn=568  mprrLeaves=10540
  00_02: objects=5777 msur=3035 mscn=8812 mprrLeaves=6148
```

The 824,318 object count matches the receipted 824,318 connection-id denominator exactly.

### T011

```
development _obj0.adt files: 426
tiles with placements: 233
total M2: 63308  total WMO: 1127  total: 64435
v60 store quality: unusable (mddf nonzero rows 2/425, modf nonzero rows 40/275)
```

### T012

```
A self-consistency: {'tiles': 164, 'placements': 59412, 'median': 15.237,
  'mean': 28.791, 'within5': 0.3058, 'within30': 0.6764, 'within100': 0.9596}
B self-donor: {'minimaps': 2252, 'pairs': 2252, 'wdlSsdMedian': 1172658.0,
  'wdlSsdExact': 309, 'wdlSsdWithin64': 320, 'wdlSsdWithin256': 321,
  'mprrComparable': 12, 'mprrLiquidMedianDeltaMedian': 0.0, 'mprrLiquidMedianDeltaWithin1': 9}
C museum WDL anchor: {'hypothesizedOffsetTiles': [23, -5], 'hypothesizedSsd': 74932117.5,
  'bestOffsetTiles': [18, -1], 'bestSsd': 532474.69, 'bestMeanAbsDz': 42.92,
  'wrongBlockBestOffsetTiles': [40, 13], 'wrongBlockBestSsd': 30874740.0,
  'shuffledSsd': 1020983.63}
```

### T013

```
self-donor gate: {'pairs': 1260, 'exactMaxDzZero': 309, 'exactFlat': 303,
  'flatTiles': 405, 'flatFraction': 0.3214,
  'maxDz': {'n': 1260, 'min': 0.0, 'median': 21.8125, 'p95': 76.5125, 'max': 180.25,
            'withinTolerance': 335, 'withinToleranceRate': 0.2659}}
museum gate at derived [18, -1]: {'n': 25, 'min': 108.28, 'median': 266.20,
  'p95': 563.15, 'max': 608.25, 'withinTolerance': 0}
museum gate at wrong [22, 3]:  {'n': 25, 'median': 627.30, 'max': 1902.50, 'withinTolerance': 0}
museum gate at wrong [14, -5]: {'n': 25, 'median': 268.02, 'max': 762.08, 'withinTolerance': 0}
museum gate at hypothesized (23,-5): {'n': 25, 'median': 652.91, 'max': 678.91, 'withinTolerance': 0}
verdict: {'selfDonor': 'rejected', 'museumDonor': 'rejected'}
```

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| T010: object position per `GroupObjectId` from `MSCN[len(MSUR)+id]` | 824,318 objects, 0 out-of-range | **met** |
| T011: donor object placements in world coordinates | 64,435 dev placements; v60 store 2/425 MDDF rows | **met for dev; museum store unusable** |
| T012: object-derived offset + residual + match rate | self-consistency median 15.24 yd, 96.0% within 100 yd | **met (mapping validated)** |
| T012: no-scale premise | self-consistency is translation-only; no scale fit needed | **met** |
| T012: shuffled / wrong-block controls | wrong-block SSD 30.87M vs best 0.53M (58×); shuffled 1.02M (1.9×) | **separated** |
| T013: `max|dZ|` at derived offset | museum median 266.20 yd, 0/25 within 2 yd | **rejected** |
| T013: wrong-offset control | wrong offsets median 268–627 yd, 0 within 2 yd | **separated** |
| G3: object offset + WDL agreement inside tolerance | museum 0/25 within 2 yd; self-donor 335/1,260 within 2 yd (309 exact, 303 flat) | **REJECTED** |

## Controls (numeric, separate)

- **Wrong-block (museum):** best SSD 30,874,740 at offset (40, 13) vs main best 532,474.69 at
  (18, −1) — **58× worse**.
- **Shuffled (museum):** dev-block WDL cells permuted with seed 20261208 → SSD 1,020,983.63 vs
  532,474.69 — **1.9× worse**.
- **Wrong-offset (museum):** offsets (22, 3) and (14, −5) give median `max|dZ|` 627.30 and 268.02 yd
  vs 266.20 at the derived offset; all 0/25 within 2 yd.
- **Self-donor flat control:** 303 of the 309 exact self-donor matches are flat tiles
  (`WDL range < 1 yd`), so the exact-match population is dominated by trivial flat-on-flat pairs.

## G3 verdict — **REJECTED**

- **Museum-donor arm:** rejected on data grounds and tolerance. The v60 placement arrays are empty
  (2/425 MDDF rows), so the object anchor cannot run; the WDL anchor's best mean `|dZ|` is
  **42.92 yd** and the gate finds **0/25** tiles within 2 yd (median 266.20 yd). The development and
  v60 Northrend WDLs are different maps at different scales.
- **Self-donor arm:** rejected as a blanket gate. Only **335/1,260** pairs (26.6%) are within 2 yd,
  and **303 of the 309 exact matches are flat tiles**. The median `max|dZ|` is **21.81 yd**. The
  self-donor cross-reference is a candidate generator, not proof; only **6 non-flat exact matches**
  survive.
- **No mesh transfer may start** on the strength of this measurement. The 335 within-tolerance
  self-donor pairs are a candidate set that still needs per-tile object/MPRR confirmation.

## What this settles

- **Settles:** the PM4→ADT placement transform is validated on the development map itself
  (median 15.24 yd, 96.0% within 100 yd, 0 out-of-range GroupObjectIds).
- **Settles:** the v60 Northrend placement arrays are unusable for object anchoring (2/425 MDDF
  rows), so the museum object anchor is blocked by data, not by tolerance.
- **Settles:** the museum-donor WDL gate rejects the hypothesized block pair (0/25 within 2 yd,
  median 266.20 yd), with wrong-block and wrong-offset controls separated.
- **Settles:** the self-donor minimap cross-reference finds 309 exact WDL matches, but 303 are flat;
  only 6 non-flat exact matches exist.

## What this does not settle

- Whether the 6 non-flat self-donor exact matches are genuine same-region copies or coincidental
  flat-ish terrain. They need per-tile PM4 object/MPRR confirmation.
- Whether a different donor era (3.3.5 Museum `development.wdl`, which the Phase 0 cell matcher used)
  would pass the gate. This receipt used the v60 3.0.1 Northrend store as the task specified.
- The mesh transfer itself. No terrain was written.

## Next bounded step

For each of the 335 within-tolerance self-donor pairs (especially the 6 non-flat exact matches),
confirm the match with PM4 object positions (T010) and MPRR liquid heights before any MCVT/MCNR
sampling. Do not transfer on WDL agreement alone.

## 2026-12-09 addendum — operator tolerance override

The operator directed a larger starting gate: **50–100 yd**, because the corpus will never be
perfect. `wdl_gate_probe.py` now takes `--tolerance` (default 50 yd). Re-run results:

| Arm | 50 yd | 100 yd |
|---|---|---|
| Self-donor (1,260 pairs) | **1,073 within (85.2%)**, median 21.81 yd | **1,235 within (98.0%)**, median 21.81 yd |
| Museum-donor (25 tiles) | 0 within, median 266.20 yd | 0 within, median 266.20 yd |

Verdict at 50 yd: **self-donor accepted; museum-donor still rejected on data grounds** (different
map/scale, empty v60 placement arrays), not on tolerance. The self-donor arm is the viable transfer
path. Ledgers: `output/exports/donor_anchor/wdl_gate_50.json` and `wdl_gate_100.json`.

The 303 flat-on-flat exact matches remain a trivial population; the non-flat accepted pairs are the
meaningful transfer candidates. Mesh transfer may now start on the accepted self-donor pairs, with
the per-tile PM4/MPRR confirmation still recommended.
