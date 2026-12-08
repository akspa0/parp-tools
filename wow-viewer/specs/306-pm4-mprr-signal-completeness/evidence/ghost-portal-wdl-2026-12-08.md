# Ghost portal Z vs WDL — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 306 (`FR-002`, `FR-005`).
**Code:** `src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalWdlProbe.cs`,
`inspect pm4-investigation ghost-portal-wdl`.

## Question

The operator asked whether the ghost-tile portal points — the only real 3D data we hold for tiles
with no PM4 file — are enough to give a Z-height for the tile, and whether they agree with the WDL
for those tiles.

## Method

```
dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug -- \
  pm4-investigation ghost-portal-wdl \
  --pm4-src test_data/development/World/Maps/development \
  --wdl test_data/development/World/Maps/development/development.wdl
```

For each absent tile, the probe reuses the merger's portal collection (MSLK cross-tile link ->
`MspiFirstIndex`/`MspiIndexCount` window -> MSPI -> MSPV -> `Pm4LocalToAdtPlacement`), takes one
ground sample per portal polygon (centroid XY, minimum Z), samples the WDL at the same XY, and
reports per-tile Z ranges, per-sample mean absolute delta, correlation, and the tile-level
`|portalMin - wdlMin|`.

## Real output

```
referenced absent tiles: 59
  with portal geometry: 44
  without portal geometry: 15
  portal vs WDL within 5 yd (per-sample mean): 7/44
  portal vs WDL r >= 0.5: 11/44
  portal MIN vs WDL MIN within 5 yd: 13/44
```

Selected rows (full table in the command output):

| tile | n | portal Z min..max, mean | WDL Z min..max, mean | meanAbs | r | minDelta |
|---|---|---|---|---|---|---|
| 35_40 | 79 | 34.0..422.9, 331.8 | 34.0..51.0, 39.3 | 292.60 | 0.228 | **0.05** |
| 50_28 | 8 | 99.9..104.2, 101.8 | 100.0..100.0, 100.0 | 1.86 | 0.000 | **0.11** |
| 31_20 | 2 | 219.1..220.3, 219.7 | 219.5..219.5, 219.5 | 0.62 | 0.000 | **0.41** |
| 47_16 | 14 | 447.5..484.3, 460.7 | 447.0..458.0, 453.0 | 10.36 | -0.150 | **0.54** |
| 41_20 | 14 | 0.8..10.1, 3.4 | 0.0..0.0, 0.0 | 3.43 | 0.000 | **0.80** |
| 35_41 | 3 | 0.9..1.3, 1.1 | 0.0..3.0, 1.5 | 1.31 | -0.921 | **0.91** |
| 24_52 | 26 | 57.5..125.9, 92.8 | 56.0..104.5, 83.4 | 9.89 | 0.904 | **1.49** |
| 54_24 | 11 | 83.2..116.7, 95.6 | 81.2..122.1, 91.7 | 14.78 | -0.124 | **1.92** |
| 23_51 | 9 | 97.6..155.3, 110.8 | 95.0..219.9, 133.1 | 22.92 | 0.984 | **2.65** |
| 36_31 | 11 | 25.0..38.0, 34.4 | 22.0..30.4, 25.1 | 9.31 | 0.574 | **2.99** |
| 19_49 | 3 | 3.1..3.7, 3.3 | 0.0..0.0, 0.0 | 3.35 | 0.000 | **3.12** |
| 55_23 | 51 | 9.5..106.0, 36.9 | 5.0..98.0, 16.0 | 20.90 | 0.910 | **4.52** |
| 48_27 | 2 | 163.4..164.3, 163.9 | 168.0..168.0, 168.0 | 4.13 | 0.000 | **4.56** |
| 34_42 | 21 | 258.5..355.1, 330.9 | 0.0..352.0, 134.1 | 196.81 | 0.062 | 258.47 |
| 35_24 | 16 | 79.8..138.4, 109.6 | -99.6..3.0, -44.9 | 154.53 | 0.162 | 179.40 |
| 17_49 | 6 | 189.2..190.2, 189.6 | 18.0..310.0, 186.4 | 123.60 | 0.152 | 171.19 |
| 20_51 | 2 | 76.7..77.7, 77.2 | -73.0..-73.0, -73.0 | 150.20 | 0.000 | 149.69 |
| 37_30 | 2 | 225.2..225.5, 225.3 | 84.0..85.8, 84.9 | 140.43 | 1.000 | 141.15 |

## Finding

**The portal points are a partial Z anchor, not a universal one.**

- The portal polygons are **vertical walls**, so their Z spans a large range. On `35_40` the portal
  Z runs `34..423` while the WDL runs `34..51`: the wall bottom is the ground, the top is the wall.
  That is why the per-sample mean delta is huge (`292.60`) while the tile-level minimum matches
  exactly (`0.05`).
- **The tile-level minimum is the useful statistic.** `|portalMin - wdlMin| <= 5 yd` on **13 of 44**
  tiles (30%). On those tiles the portal bottoms confirm the WDL ground height.
- Per-sample agreement is weaker: only `7/44` within 5 yd and `11/44` with `r >= 0.5`, because the
  wall tops and elevated portals pull the mean away.
- On the other 31 tiles the portal minimum is far from the WDL minimum (up to `258 yd` on `34_42`),
  so either the portal geometry is elevated (bridges, upper floors) or the WDL is wrong for that
  tile. The portal points cannot decide which on their own.

**Practical use:** the portal minimum is a cheap sanity check on the WDL for a ghost tile. Where
they agree (13/44), the WDL is corroborated and can be trusted as the tile's Z base. Where they
disagree, the tile needs a real source; the portal points alone are not enough to reconstruct the
interior.

## What this settles and what it does not

- **Settles:** the portal minimum Z agrees with the WDL minimum within 5 yd on 13/44 ghost tiles.
- **Settles:** the portal polygons are walls, so their mean/max are not ground and must not be used
  as a tile Z.
- **Does not settle:** which source is right on the 31 disagreeing tiles.
- **Does not settle:** the 15 ghost tiles with no portal geometry at all.
- No runtime, visual or client proof is claimed.

## Residual gaps

- The probe compares only the WDL; it does not compare against the Museum ADT for the same tile.
- The 15 geometry-less ghost tiles have no portal Z at all.
