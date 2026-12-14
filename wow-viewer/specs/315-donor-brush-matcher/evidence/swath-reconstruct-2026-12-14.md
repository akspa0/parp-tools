# Whole-tile / multi-tile swath reconstruction (2026-12-14)

## MCCV / texture fix (2026-12-14, after operator review)

The first swath output was gray in the viewer. Two causes:

1. **The viewer was showing the base development map**, not the output folder. The base tiles are
   untextured and uncoloured; the white boxes are the base's WMO/doodad placements.
2. **The output had no MCCV.** The `original_development` roots are Cataclysm split roots: terrain
   in the root, MTEX/MCLY/MCAL in `_tex0`, objects in `_obj0`, and no MCCV. A byte-copy preserved
   the split format but the viewer cannot resolve the donor MTEX names to client BLPs, so the
   terrain stayed gray.

Fix: rebuild the donor through `LkAdtReader` (merges root + `_tex0` + `_obj0`) and `LkAdtWriter`
(one LK ADT with MCIN), then bake the development minimap into MCCV with
`MccvMinimapBaker.BakeTileFile(..., MccvBrightnessMode.Full, ...)`. The same MCCV bake now runs on
preserved and unmatched tiles too, so every output tile is coloured.

Verified on the full map (`swath-rebuild-mccv-full-2026-12-14`):

| Tile | Action | Bytes | MCCV | MTEX | MDDF |
|---|---|---|---|---|---|
| `29_14` | preserved | 465,091 | yes | yes | yes |
| `3_3` | swath-paste (`original_development` `56_61`) | 501,422 | yes | yes | yes |
| `13_52` | swath-paste (`original_development` `14_52`) | 490,432 | yes | yes | yes |

**Point the viewer at `wow-viewer/output/exports/donor-brush-matcher/swath-rebuild-mccv-full-2026-12-14`.**
The base map at `test_data/.../development` is the gray one in the screenshot.

**Operator directive:** stop the per-chunk brush patchwork. Use `original_development` first
(self-donor), then 0.5.3, then 3.0.1; match whole tiles / multi-tile swaths and paste them onto the
development map; paste over blank tiles only, preserve real base terrain.

## What was built

New `development-swath-reconstruct` verb
([`DevelopmentSwathReconstructSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DevelopmentSwathReconstructSupport.cs)):

- **Donor index, priority order:** `original_development` loose ADTs (the map's own past) first,
  then 0.5.3 (`01M9Q6PN7KG4SZ52Q2EQY2XEXE`), then 3.0.1 (`01M9QRGXMW9T126DWCSXC910ZB`,
  `01M9RAY7X5AE9RRR8CTEP8HMWA`). A lower-priority source only wins if it beats the higher-priority
  source's best MAE by more than 5%.
- **Two signals:** `--signal wdl` matches the centred 545-value WDL shape; `--signal minimap`
  matches a 16×16 grayscale signature of the development minimap. The minimap signal is required
  for blank tiles whose WDL is flat.
- **Swath grouping:** 4-connected target tiles that resolve to the same donor translation
  `(donorX - targetX, donorY - targetY)` are grouped and pasted with one Z offset.
- **Paste:** `original_development` donors are read root + `_tex0` + `_obj0` through
  `LkAdtReader`/`LkAdtWriter`; 0.5.3 donors go through `AlphaDonorTransferSupport` (height_257 →
  `AlphaToLkConverter`, converted MCAL); 3.0.1 donors go through
  `DonorArchiveTransferSupport.TransferTile`.
- **Preserve:** a base tile with terrain span ≥ 1 yd is copied byte-for-byte.

## Bounded proof

`--tiles 0_3,2_3,3_3,3_4,22_14,23_14,38_14,39_14 --signal minimap --revs 01M9Q6PN7KG4SZ52Q2EQY2XEXE`:

```
tiles_attempted=8 preserved=1 swath_pasted=5 unmatched=2 failed=0
by_source: 0_5_3_3368=4, original_development=1
```

| Target | Source | Donor | MAE | Bytes |
|---|---|---|---|---|
| `3_3` | `original_development` | `56_61` | 21.70 | 370,886 |
| `2_3` | 0.5.3 | `37_21` | 2.69 | 318,316 |
| `3_4` | 0.5.3 | `37_21` | 2.85 | 318,316 |
| `22_14` | 0.5.3 | `39_19` | 6.98 | 380,545 |
| `23_14` | 0.5.3 | `39_19` | 6.70 | 380,545 |

`3_3` renders as a cohesive whole donor tile with a lake and hills
([`render_3_3.png`](../../../output/exports/donor-brush-matcher/swath-minimap-2026-12-14/render_3_3.png)).
`2_3` is flat because the 0.5.3 donor `37_21` itself is flat (span 2.8 yd), not a writer defect.

## Full map

`--signal minimap` over all 1,496 tiles:

```
tiles_attempted=1496 preserved=976 swath_pasted=258 unmatched=262 failed=0
swaths=251 largest_swath=2
by_source: 0_5_3_3368=158, original_development=100
mae_min=0 mae_median=0 mae_max=59.35
```

Output: [`swath-minimap-full-2026-12-14/`](../../../output/exports/donor-brush-matcher/swath-minimap-full-2026-12-14).

## Honest limits

- **Swaths are mostly single-tile** (`largest_swath=2`). The matcher picks the best donor per tile;
  adjacent tiles rarely resolve to the same translation. A true block/translation matcher (search a
  shared offset for an N×N target block) is the next step for big swaths.
- **262 blank tiles unmatched** — their minimaps are flat (ocean/void) or no donor cleared the gate.
- **Some Z offsets are large** (e.g. `25_43` −1030 yd, `23_43` −663 yd). The Z-fit uses the WDL mean
  difference, which is unreliable for cross-era donors; those rows need review or a per-tile
  minimap-anchored Z fit.
- No runtime/visual/FPS/client-load claim. The heightmap renders show terrain shape, not textures.
