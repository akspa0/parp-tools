# Per-tile WDL cell matching — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 307 (`T003`, `T013`).
**Probe:** `data-harvester/scripts/wdl_terrain_cell_matcher.py`.

## Operator correction

> "you have to analyze each tile separately from the WDL, as well as terrain cells, or else you
> will never match a goddamn fucking thing"

The global WDL gate (`wdl_gate_donor_matches.py`) compared a development tile's WDL to the donor
tile's WDL at the **same tile coordinate**. The donor tile is at a different coordinate (matched
by minimap), so that comparison was wrong and rejected all 1,184 evaluable matches. The correct
test is a per-tile, per-cell translation search over the donor's continuous WDL field.

## Method

`wdl_terrain_cell_matcher.py` builds a continuous 1025x1025 donor WDL field (17x17 outers at a
16-cell pitch), then for each development tile slides a 17x17 window over the donor field
(guided by the minimap match, widened by a 64-cell margin) and reports the best window and its
SSD. The donor WDL is the 3.3.5 Museum `development.wdl`.

**Operator correction (same day):** tiles and their data can be rotated and mirrored against the
donor, so the search now covers all 8 dihedral transforms of the development patch
(`identity`, `rot90`, `rot180`, `rot270`, `mirrorH`, `mirrorV`, `transpose`, `antiTranspose`)
plus translation.

```
uv run python scripts/wdl_terrain_cell_matcher.py --limit 2252 --margin 64
```

## Real output

```
development WDL tiles: 1496
3.3.5 development WDL tiles: 1496
tiles sampled: 1496
  exact cell matches (SSD = 0): 612
  SSD <= 64 (mean |dZ| <= 1 yd): 645
  SSD <= 256: 651
  median SSD: 12945.0
  best 10: [('0_3', 416, 304, 0.0, 'identity'), ('0_62', 256, 608, 0.0, 'identity'),
            ('0_63', 256, 608, 0.0, 'identity'), ('1_3', 416, 304, 0.0, 'identity'),
            ('1_62', 256, 608, 0.0, 'identity'), ('1_63', 256, 608, 0.0, 'identity'),
            ('2_3', 416, 304, 0.0, 'identity'), ('3_2', 416, 304, 0.0, 'identity'),
            ('3_3', 0, 62, 0.0, 'identity'), ('3_4', 416, 304, 0.0, 'identity')]
cell ledger: output/wdl_cell_matches.json
```

Transform distribution among the 612 exact matches: `identity` 609, `rot270` 2, `rot90` 1.
Across all 1,496 tiles the best transform is `identity` 836, `rot270` 130, `transpose` 117,
`rot90` 113, `mirrorV` 106, `rot180` 102, `mirrorH` 92 — so rotations/mirrors matter for the
non-exact tiles even though the exact matches are almost all identity.

The ledger carries one row per development tile: `developmentTile`, `windowY`, `windowX`, `ssd`,
`transform`, `exact`.

## 3.0.1 Northrend arm

The same matcher runs against the 3.0.1 Northrend WDL (`output/northrend_wdl_301.npz`, 736 tiles,
in yards) with `--donor-npz` and `--dev-divisor 8` (the development WDL is 1/8-yard shorts):

```
uv run python scripts/wdl_terrain_cell_matcher.py --limit 2252 --margin 64 \
  --donor-npz ../output/northrend_wdl_301.npz --dev-divisor 8 \
  --out ../output/wdl_cell_matches_301.json
```

```
development WDL tiles: 1496
donor WDL tiles: 736
tiles sampled: 1261 (skipped, no donor guess in this era: 235)
  exact cell matches (SSD = 0): 344
  SSD <= 64 (mean |dZ| <= 1 yd): 400
  SSD <= 256: 421
  median SSD: 25426.0
  best 10: [('0_3', 561, 304, 0.0, 'identity'), ('1_3', 561, 304, 0.0, 'identity'),
            ('2_3', 561, 304, 0.0, 'identity'), ('3_2', 561, 304, 0.0, 'identity'),
            ('3_4', 561, 304, 0.0, 'identity'), ('13_28', 561, 304, 0.0, 'identity'),
            ('13_32', 561, 304, 0.0, 'identity'), ('13_39', 561, 304, 0.0, 'identity'),
            ('13_40', 561, 304, 0.0, 'identity'), ('13_41', 561, 304, 0.0, 'identity')]
cell ledger: output/wdl_cell_matches_301.json
```

The 3.0.1 arm finds **344 exact matches** of 1,261 Northrend-matched tiles (27.3%), and 400
within 1 yd. Tiles skipped (235) have no 3.0.1 donor guess in the ledger, so they are not searched
— that is the fix for the earlier whole-field slowdown.

## What this settles

- **Settles:** the per-tile cell search finds **609 exact 17x17 matches** (40.7% of 1,496) where
  the global gate found zero. The operator's correction is confirmed.
- **Settles:** 642 tiles are within 1 yd mean |dZ| (SSD <= 64), 646 within SSD <= 256.
- **Does not settle:** the mesh transfer itself. The ledger gives the donor window; the transfer
  still needs to map that window to the donor `height_257` and sample the development MCVT.
- **Does not settle:** the 3.0.1 donor arm. This run used the 3.3.5 Museum WDL; the 3.0.1
  `northrend_wdl_301.npz` arm is a separate run.

## Next bounded step

Use `output/wdl_cell_matches.json` as the donor gate: for each exact-match tile, map
`(windowY, windowX)` to the donor tile and sub-tile offset, sample the donor `height_257` at the
145 MCVT positions, and patch MCVT/MCNR only (the same byte-level writer the clean rebuild uses).
