# Arathi Basin per-tile object shift — 2026-12-08

**Type:** §9.2-style receipt. **Owning spec:** 308.
**Code:** `tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs`
(`arathi-object-shift`), `WowViewer.Core.IO.Maps.AdtPlacementEditor` (move edits).
**Probes:** `arathi_shift_fit_probe.py`, `arathi_z_match_shift_probe.py`,
`arathi_shift_probe.py`, `debug_pm4_frame.py`.

## Operator decision

Option A: fit the per-tile translation that maximises PM4-footprint / Museum-placement
agreement, then shift MDDF/MODF in place via `AdtPlacementEditor` (keeps snow textures and
terrain).

## Method

1. `arathi_shift_fit_probe.py` pairs each PM4 `MSUR` surface (placement Z at `+0x1C`) to the
   Museum placement with the same height, then grid-searches `(dx, dy)` in `[-800, 800]` yd at
   10 yd steps for the translation that puts the most pairs within 5 yd.
2. `arathi-object-shift` reads the fit JSON, reads each tile's placements via
   `AdtPlacementReader`, and applies `AdtPlacementMoveEdit` to every MDDF/MODF row. The renderer
   frame is `(MapOrigin - rawY, MapOrigin - rawX, rawZ)`, so a raw shift `(dx, dy)` becomes
   `(-dy, -dx)` in the renderer frame. MODF bounds move with the placement.

## Fit (before)

```
40_41: pairs=725 best dx=540.0 dy=-300.0 hits=46 (0.063)
41_41: pairs=443 best dx=110.0 dy=160.0 hits=20 (0.045)
41_42: pairs=447 best dx=590.0 dy=-290.0 hits=36 (0.081)
```

The other 13 Arathi tiles have no PM4 or no Z-matched pairs, so they are unchanged.

## Shift run

```
dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug --no-build -- \
  pm4-investigation arathi-object-shift \
  --in output/exports/clean_development \
  --fit output/exports/atlas/arathi_shift_fit.json \
  --out output/exports/clean_development_arathi --map development
```

```
  40_41: dx=540.0 dy=-300.0 models=787 wmos=5
  41_41: dx=110.0 dy=160.0 models=749 wmos=3
  41_42: dx=590.0 dy=-290.0 models=1082 wmos=7
output: output/exports/clean_development_arathi
  tiles shifted: 3
  MDDF placements shifted: 2618
  MODF placements shifted: 15
```

## Verification

- `inspect adt validate --input output/exports/clean_development_arathi`:
  `files=2303 passed=2303 FAILED=0`.
- Re-fit against the shifted folder: `best dx=0.0 dy=0.0` on all three tiles, i.e. the applied
  shift is the fitted optimum.
- Hit rate is unchanged (46/725, 20/443, 36/447) because the Z-match pairing is ambiguous where
  many placements share a height; the shift aligns the median, not every pair.

## What this settles

- **Settles:** the per-tile shift is applied to the 3 Arathi tiles with PM4 + Z-pairs, the ADTs
  validate, and the fitted optimum is now zero.
- **Does not settle:** a perfect object alignment. The Z-match hit rate is low (4.5–8.1%), so the
  shift is a best-effort median, not a proof. Visual confirmation is operator-owned.
- **Does not settle:** the 13 Arathi tiles without PM4/Z-pairs; they keep the Museum placements.

## Residual gaps

- A better pairing metric (footprint containment or model-name match) would raise the hit rate.
- The terrain itself was not shifted; only MDDF/MODF.
- No runtime/visual proof claimed.
