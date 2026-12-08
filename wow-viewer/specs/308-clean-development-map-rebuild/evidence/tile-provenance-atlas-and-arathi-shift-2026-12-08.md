# Tile provenance atlas + Arathi Basin shift — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 308.
**Probes:** `data-harvester/scripts/tile_provenance_atlas.py`,
`arathi_shift_probe.py`, `arathi_z_match_shift_probe.py`, `debug_pm4_frame.py`.

## 1. Provenance atlas

`tile_provenance_atlas.py` (exit 0) classifies every development tile by the source the clean
rebuild used and renders a 64x64 atlas over the development minimap:

```
development ADTs: 466
museum ADTs: 2303
absent (ghost) tiles: 59 (with portal geometry: 44)
source counts:
  arathi-basin: 16
  corrupt-padding: 9
  dev-adt: 466
  ghost-no-geometry: 15
  ghost-rebuilt: 37
  museum: 1821
atlas: output/exports/atlas/development_tile_provenance.png
manifest: output/exports/atlas/development_tile_provenance.json
```

Colours: `dev-adt` green, `museum` grey, `ghost-rebuilt` orange, `ghost-no-geometry` red,
`corrupt-padding` magenta, `arathi-basin` cyan. The JSON manifest carries one row per tile.

## 2. Arathi Basin source

All 16 Arathi tiles (`39..42 x 40..43`) are **Museum-only**: none has a development root ADT.
9 of the 16 have a PM4 file. So the Arathi terrain and objects in the clean map come from the
Museum ADTs, not from the development corpus.

```
39_40 devAdt=False museum=True pm4=False
39_41 devAdt=False museum=True pm4=False
39_42 devAdt=False museum=True pm4=False
39_43 devAdt=False museum=True pm4=True
40_40 devAdt=False museum=True pm4=False
40_41 devAdt=False museum=True pm4=True
40_42 devAdt=False museum=True pm4=True
40_43 devAdt=False museum=True pm4=False
41_40 devAdt=False museum=True pm4=False
41_41 devAdt=False museum=True pm4=True
41_42 devAdt=False museum=True pm4=True
41_43 devAdt=False museum=True pm4=True
42_40 devAdt=False museum=True pm4=False
42_41 devAdt=False museum=True pm4=True
42_42 devAdt=False museum=True pm4=True
42_43 devAdt=False museum=True pm4=True
```

## 3. Object shift measurement

`arathi_z_match_shift_probe.py` pairs each PM4 `MSUR` surface (placement Z at `+0x1C`) to the
Museum placement with the same height, then measures the XY offset `(museum - pm4)`:

```
40_41: surfaces=725 placements=792 zMatches=725
  median (museum - pm4): dx=-520.19 dy=282.06 yd  chunks=(-15.61,8.46)  tiles=(-0.98,0.53)
41_41: surfaces=687 placements=752 zMatches=443
  median (museum - pm4): dx=-160.89 dy=-128.11 yd  chunks=(-4.83,-3.84)  tiles=(-0.30,-0.24)
41_42: surfaces=634 placements=1089 zMatches=447
  median (museum - pm4): dx=-585.41 dy=282.85 yd  chunks=(-17.56,8.49)  tiles=(-1.10,0.53)
```

The direction is consistent with the operator's "northwest" report (museum is west/north of the
PM4 data on `40_41` and `41_42`), but the magnitude is **per-tile and varies** (-161..-585 yd in
X, -128..+283 yd in Y), not a constant 4x4 chunks. The nearest-neighbour probe
(`arathi_shift_probe.py`) gives the same direction with a noisier magnitude.

## 4. Terrain

The Museum `42_43` terrain is a normal 14.4 yd range (`128.73..143.13`), and the PM4 `MSVT` Z
range is `-72.6..133.0`. The terrain is plausible; the spiky appearance in the viewer is most
likely the PM4 collision overlay (the PM4 layer is enabled in the screenshot), not the terrain
mesh.

## What this settles

- **Settles:** the provenance atlas exists and every tile's source is recorded.
- **Settles:** the Arathi tiles are Museum-only; there is no development ADT to blame.
- **Settles:** the Museum objects are shifted relative to the PM4 collision mesh, direction
  northwest, magnitude per-tile.
- **Does not settle:** the exact per-tile shift (the Z-match is noisy where many placements share
  a height), and whether the terrain itself is shifted.
- No runtime/visual proof claimed.

## Next bounded step

Choose one:
1. **Per-tile object shift:** fit the translation that maximises PM4-footprint / Museum-placement
   agreement per Arathi tile, then shift MDDF/MODF in place via `AdtPlacementEditor`.
2. **Donor replacement:** replace the Arathi terrain + objects from the PVPZone03 v60 store
   (`3_0_1_8303-PVPZone03.zarr`, 16 tiles at `27..30 x 27..30`), keeping the snow textures.
3. **Atlas only:** keep the atlas and shift report as the deliverable for now.
