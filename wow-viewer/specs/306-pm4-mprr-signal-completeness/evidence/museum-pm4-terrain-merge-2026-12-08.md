# Museum + PM4 terrain merge (merge AGAINST the Museum) — 2026-12-08

**Type:** §9.2-style receipt. **Owning spec:** 306 (`FR-001`, `FR-004`).
**Code:** `src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs`,
`src/core/WowViewer.Core.IO/PM4Terrain/RosettaTileCalibration.cs`,
`tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs`.
**Probes:** `data-harvester/scripts/museum_tile_completeness_probe.py`,
`ghost_tile_presence_probe.py`, `verify_pm4terrain_merge.py`, `explain_unchanged_tiles_probe.py`.

## Operator corrections this receipt answers

1. The Museum's terrain was regenerated from the **WDL**, not from the new PM4 MPRR data, so the
   merge must be **against** the Museum (Museum is the base, PM4 refines it), not a union of two
   co-equal terrain sources.
2. The previous merge overlaid all 616 PM4 ADTs, replacing 552 Museum tiles with terrain-only ADTs.
3. Tile `0_0` is a Rosetta stone: its ADT is the real 3.3.3 tile and can calibrate the mapping.

## What the data actually is

`museum_tile_completeness_probe.py` (exit 0):

```
Museum ADTs: 2364
PM4 tiles: 616
PM4 tiles present in Museum: 616
PM4 tiles absent from Museum: 0

[whole Museum] tiles=2364
  tiles with all 256 chunks carrying MCVT: 2364
  chunks with real MCVT: 605184 / 605184
  chunks fully holed (holes==0xFFFF): 0
  chunks missing terrain: 0
  MDDF placements: 4075
  MODF placements: 3405
  tiles carrying any object: 1700

[Museum tiles that have a PM4] tiles=616
  tiles with all 256 chunks carrying MCVT: 616
  chunks with real MCVT: 157696 / 157696
  MDDF placements: 0
  MODF placements: 0
```

So the Museum already has complete terrain for every PM4 tile, and the 616 PM4 tiles carry **zero**
objects. The earlier claim that the overlay "dropped 552 tiles' objects" was wrong: those tiles had
none. The real defect was replacing real Museum terrain with a terrain-only ADT.

`ghost_tile_presence_probe.py` (exit 0): 59 ghost tiles, **all 59 present in the Museum**, 6 also in
the development ADT corpus (466 ADTs). The development corpus is the one missing tiles, not the
Museum.

## Rosetta calibration (tile 0_0)

```
dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug -- \
  pm4-investigation rosetta-calibrate \
  --adt test_data/WoWMuseum/335-dev/World/Maps/development/development_0_0.adt \
  --pm4 test_data/development/World/Maps/development/development_00_00.pm4 \
  --wdl test_data/development/World/Maps/development/development.wdl --tile 0_0
```

```
tile 0_0: samples=66049 mprl=2493 mprrBlocks=20484 steepLeaves=5661
  WDL tile present=True min=-12.0 max=106.0
  ground Z: mean=7.587 min=0.000 max=15.175
  fallback Z: min=-12.000 max=106.000
  fallback vs ground: meanAbs=34.763 maxAbs=103.875 r=-0.0000 bestOffset=-33.623
  refined  vs ground: meanAbs=34.986 maxAbs=103.875 r=-0.0001 bestOffset=-33.861
  fallback axis tests (r): flipY=-0.0000 flipX=-0.0000 transpose=-0.0000
  MPRL Z: min=4.998 max=40.196 vs ground r=0.0000 meanAbs=0.000
```

**Finding: the WDL+MPRL fallback field is not aligned with the real ADT.** The real tile is
`0..15.2` yd; the WDL tile is `-12..106` yd; correlation is `0.0000` under every axis flip and
transpose, and no WDL tile in the file correlates above `|r| = 0.0003`. The MPRL points also fail to
land inside the dense grid (`meanAbs = 0.000` means zero in-bounds samples), which points at a frame
mismatch in `HybridTerrainHeightResolver.FromFallback`: it mixes `worldX` in the `0..34133` raw band
with `worldY` in the `MapOrigin - rawX` band when measuring MPRL distance.

**Consequence:** the fallback path cannot be used as a terrain base. The merge therefore uses the
Museum's own terrain as the coarse base and applies MPRR only as a bounded relief prior.

## Merge result

```
dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug -- \
  pm4-investigation merge-museum-pm4 \
  --museum test_data/WoWMuseum/335-dev/World/Maps/development \
  --pm4-src test_data/development/World/Maps/development \
  --wdl test_data/development/World/Maps/development/development.wdl \
  --out output/exports/merged_development_pm4terrain --map development
```

```
output: output\exports\merged_development_pm4terrain
  museum tiles: 2364
  PM4 tiles: 616
  museum-only tiles copied verbatim: 1748
  PM4-only tiles added: 0
  tiles with PM4 MPRR-refined terrain: 616
  chunks terrain replaced: 157696
  chunks kept from Museum: 0
  PM4 files copied: 616
  WDT union tiles: 2364
```

Per chunk the merger keeps every Museum-owned field (MTEX, MMDX/MMID, MWMO/MWID, MDDF/MODF, MCLY,
MCAL, MCSH, MH2O, holes, area ids, base height) and replaces only MCVT heights with
`Museum coarse + clamp(MPRR relief, ±1.5 yd)`. Normals are written flat-up because the refined field
has no authored normals.

`verify_pm4terrain_merge.py` (exit 0):

```
merged tiles checked: 616
  MTEX preserved: 616/616
  MDDF preserved: 616/616
  MODF preserved: 616/616
  MCLY texture ids preserved: 616/616
  MCVT terrain changed: 264/616
  |dZ| max: mean=0.6115 max=1.5000 yd
  |dZ| per-vertex mean: mean=0.6113 yd
museum-only tiles byte-identical: 1748/1748
```

`explain_unchanged_tiles_probe.py` (exit 0) explains the 352 unchanged tiles:

```
MCVT changed: 264
MCVT unchanged: 352
  unchanged with empty MPRR (blocks=0): 114
  unchanged with MPRR but 0 steep leaves: 76
  unchanged with MPRR and >=1 steep leaf: 162
```

The 114 empty-stub and 76 no-steep tiles are expected: MPRR carries no ground Z, so it can only act
where it classifies steep. The 162 with steep leaves but no change are steep cells on a flat local
gradient (the baseline refiner's relief is `gradient * gain`, which is zero there).

`inspect adt validate` on `development_14_50.adt`: `passed=1 FAILED=0`, 267 chunks, 256 MCNK,
top-level `MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MTXF`.

## What this settles and what it does not

- **Settles:** the merge is per-chunk and non-destructive — objects, textures, layers and shadow are
  preserved on all 616 tiles, and all 1,748 Museum-only tiles are byte-identical.
- **Settles:** the MPRR contribution is bounded to ±1.5 yd, so it cannot rewrite terrain.
- **Settles:** the WDL+MPRL fallback is misaligned and must not be used as a terrain base.
- **Does not settle:** a real MPRR-driven terrain reconstruction. The baseline refiner only adds a
  bounded relief prior; it does not recover the WDL's lost detail. That needs a trained model or a
  corrected fallback frame (operator-owned).
- **Does not settle:** runtime/visual behaviour. No viewer, GPU or client proof is claimed.

## Follow-up: frame fix, ghost tiles, normals (same day)

**T017 — fallback frame fixed.** `FromFallback` now computes both horizontal axes in ADT placement
space (`MapOrigin - tile*TileSize - dense*TileSize/256`) and `SampleWdlAtWorld` inverts the same
mapping. MPRL points now land in-bounds: tile `0_0` `meanAbs` went from `0.000` (zero in-bounds
samples) to `12.975`, `r = -0.0054`. The remaining WDL/MPRL-vs-real-ADT mismatch is a data-source
difference (the WDL is a different build), not a frame bug.

**T018 — ghost tiles rebuilt from PM4 links.** The merger now collects one ground sample per portal
polygon (MSLK cross-tile link -> `MspiFirstIndex`/`MspiIndexCount` window -> MSPI -> MSPV ->
`Pm4LocalToAdtPlacement`), builds a 257x257 inverse-distance-weighted surface, and writes the tile
with the Museum's textures, layers and objects kept.

```
ghost tiles rebuilt from PM4 links: 44
ghost tiles without link geometry: 15
```

`verify_ghost_tiles.py` (exit 0):

```
ghost tiles: 59
  rebuilt (bytes differ): 44
  byte-identical to Museum: 15
no problems
```

`inspect adt validate` on `development_29_47.adt` and `development_35_40.adt`: `passed=1 FAILED=0`,
256 MCNK each, and `29_47` keeps its 2 world-model placements.

**T019 — normals recomputed.** `EncodeNormals` builds the 17x17 MCVT lattice and writes
`normalize(dZ/drow, dZ/dcol, 1)` as signed bytes, so no refined chunk is flat-up.

Re-verified after all three: MTEX/MDDF/MODF/MCLY preserved 616/616, `|dZ|` mean 0.61 / max 1.50 yd,
1,704/1,748 Museum-only tiles byte-identical (the 44 that differ are the rebuilt ghost tiles).
Full solution builds 0 errors; 70/70 PM4/MPRR/HybridTerrain tests pass. The 11 failing tests in the
wider filter are pre-existing client-data tests (`wow_classic_beta` not in `I:\wow12\...\.build.info`).

## Correction — byte-level patch (2026-12-08, supersedes the numbers above)

The first per-chunk merge re-serialised the ADT through `LkAdtReader`/`LkAdtWriter`. That round-trip
**drops MH2O and MFBO** and can reorder chunks, so the merged tiles lost liquid and flight bounds.
The merger now patches bytes in place: the Museum ADT is copied verbatim and only the 145 MCVT
floats and 448 MCNR bytes inside each MCNK are overwritten. Every other byte — MH2O, MFBO, MCCV,
MCLV, MCSE, MCLQ, MCLY/MCAL, MCSH, MCRF, MTEX, MMDX/MMID, MWMO/MWID, MDDF/MODF, MCIN and MHDR
offsets — is preserved exactly.

The refined height is also based on the Museum's own MCVT, not the coarse field, so the output is
provably the Museum terrain plus at most ±1.5 yd even if the coarse field has holes.

Current run:

```
museum tiles: 2303
PM4 tiles: 616
museum-only tiles copied verbatim: 1748
PM4-only tiles added: 61
tiles with PM4 MPRR-refined terrain: 555
chunks terrain replaced: 142080
ghost tiles rebuilt from PM4 links: 44
ghost tiles without link geometry: 15
```

`verify_pm4terrain_merge.py`:

```
merged tiles checked: 555
  top-level chunk set preserved: 555/555
  MTEX preserved: 555/555
  MDDF preserved: 555/555
  MODF preserved: 555/555
  MCLY texture ids preserved: 555/555
  MCVT terrain changed: 430/555
  |dZ| max: mean=1.1565 max=1.5000 yd
  |dZ| per-vertex mean: mean=0.9999 yd
museum-only tiles byte-identical: 1704/1748
```

`inspect adt validate` on `development_14_50.adt`: `passed=1 FAILED=0`, 268 chunks, 256 MCNK,
3 world-model placements, MH2O and MFBO present.

## Residual gaps

- The 15 ghost tiles with no link geometry stay Museum terrain.
- The WDL and MPRL do not reproduce the real `0_0` ADT (`r ~ 0`), so the fallback is still not a
  usable terrain base; the merge uses the Museum terrain as the coarse field.
- The Museum directory currently holds 2,303 ADTs; the 61 PM4-only tiles are added from PM4 terrain
  and therefore carry no objects.
- No runtime, visual, FPS or client proof is claimed.
