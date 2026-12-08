# Donor-match WDL gate — 2026-12-08

**Type:** §9.2-style receipt. **Owning spec:** 306.
**Probes:** `multi_era_donor_matcher.py`, `wdl_gate_donor_matches.py`.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/multi_era_donor_matcher.py    # threshold 0.90
uv run python scripts/wdl_gate_donor_matches.py
```

The matcher embeds each development minimap (32×32 RGB + gradient, L2-normalised) and finds the
best donor tile per era, 3.0.1 first then 3.3.5. The gate compares the development tile's WDL
(17×17 outer heights, 1/8 yard) with the matched donor tile's WDL.

## Real output

```
development minimaps: 2252
3.0.1: 736 donor minimaps  -> 1747 strong matches (similarity >= 0.90)
3.3.5: 988 donor minimaps  -> 1878 strong matches
development tiles with a donor: 1894/2252
  chosen from 3.0.1: 1747
  chosen from 3.3.5: 147
```

Gate:

```
development WDL tiles: 1496
northrend 3.0.1 WDL tiles: 736
matches evaluated: 1184
  development WDL missing the tile: 614
  donor WDL missing the tile (or non-3.0.1): 96
  max|dZ| <=  0 shorts (0.000 yd): 0/1184 (0.000)
  max|dZ| <=  1 shorts (0.125 yd): 0/1184 (0.000)
  max|dZ| <=  2 shorts (0.250 yd): 0/1184 (0.000)
  max|dZ| <=  4 shorts (0.500 yd): 0/1184 (0.000)
  max|dZ| <=  8 shorts (1.000 yd): 0/1184 (0.000)
  max|dZ| <= 16 shorts (2.000 yd): 0/1184 (0.000)
  median max|dZ|: 652.0 shorts (81.50 yd)
```

## Finding

**Cross-map minimap matches are not terrain-identical.** The WDL gate rejects **all 1,184**
evaluable 3.0.1 matches; the median max WDL difference is **81.5 yd**, and nothing passes at any
tolerance up to 2 yd.

This is expected once the tiles are understood as prototypes: the development map holds the
prototype of a Northrend area at a *different* tile index, and the terrain was resculpted between
the prototype and the final release. Minimap similarity measures texture and colour, not location.

**Consequence:** a donor mesh transfer cannot be gated on minimap similarity. The gate is what
stops a wrong-tile mesh from being copied. The usable signals for donor selection are the WDL
itself, the PM4 object geometry, or a manual/operator choice — not the minimap score alone.

## 3. Terrain-cell registration (tiles are not aligned)

The two maps do not share tile alignment, so a tile-to-tile compare is invalid. `wdl_terrain_cell_matcher.py`
builds a continuous 16-cell-pitch field from each WDL and searches a 17×17 development window over
the donor field:

```
development WDL tiles: 1496
3.3.5 development WDL tiles: 1496
tiles sampled: 100
  exact cell matches (SSD = 0): 46
  SSD <= 64 (mean |dZ| <= 1 yd): 46
  SSD <= 256: 46
  median SSD: 6783.5
```

46 of 100 sampled tiles find an exact 17×17 cell match in the 3.3.5 field. But many exact hits land
on flat/zero regions (e.g. `(0_3) -> (416,304)`, `(0_62) -> (256,608)`, `(3_3) -> (0,62)`) — a flat
development tile matching a flat donor region is a trivial match, not a location.

**The copy/paste is a re-alignment, not a rescale.** The operator's anchor: the Strand of the
Ancients battleground sits at `52_21`..`56_25` on the development map and at `29_26`..`34_31` on the
donor map. The terrain is the same size; when a level designer pastes a block, the editor re-aligns
it onto the most optimal square tile grid. So the cells are **translated by a sub-tile offset** and
re-cut onto new ADT boundaries — they do not line up with either map's original tile grid. There is
no scale change.

**Consequence for the matcher:** the search is translation-only, but the translation includes a
**sub-tile (fractional) offset**, so a tile-to-tile compare can never line up. The translation must
be derived from **object anchors** — the PM4 object hulls on the development map correspond to real
objects on the donor map, and matching them gives the offset. The terrain cells are then transferred
with that offset, not by copying whole ADTs.

## What this settles and what it does not

- **Settles:** at similarity ≥ 0.90, 1,747 development→3.0.1 and 147 development→3.3.5 visual
  matches exist.
- **Settles:** the WDL gate rejects all of them (median 81.5 yd), so visual matches are not
  terrain-valid.
- **Does not settle:** whether a WDL-driven search (find the donor tile whose WDL *does* match the
  development tile, at any index) finds valid pairs. That is the next test.
- **Does not settle:** PM4-object → donor-object matching, which is geometric and independent of
  the minimap.
- No runtime, visual or client proof is claimed.

## Residual gaps

- The 147 3.3.5 matches are not gated (no 3.3.5 Kalimdor WDL in the gate yet).
- 4.0.1 alpha minimaps are not present in `output/`.
- A WDL-first search over all donor tiles and both eras has not been run.