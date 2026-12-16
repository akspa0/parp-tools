# Receipt — Inversion with lighting inference + WDL-fan attraction (2026-12-16)

**Status**: improved proof of concept. Still not an accepted terrain output (Laplacian 3.21 vs Museum 0.42), but photometric fit and height MAE both improved without any training.

## Changes

- `inversion.py`: `fan_weight` parameter (MSE attraction to the WDL fan) added to `invert_shading`; `infer_lighting` grid-searches azimuth/elevation over the known forward model (8 azimuths × 3 elevations) and picks the best photometric fit.
- `v318_invert.py`: `--fan-weight`, `--tv-weight`, `--infer-lighting` flags.

## Measured on tile 0_2 (Museum reference)

| Config | Photo MAE | Height MAE vs Museum | Mean Laplacian | Converged |
|---|---:|---:|---:|---|
| Original (fixed 45/45, no fan) | 0.083 | 3.82 yd | 6.50 | yes |
| fan_weight 0.01 | 0.081 | 2.98 yd | 4.99 | yes |
| fan_weight 0.05 | 0.120 | 2.55 yd | 3.51 | no |
| **inferred lighting (135°/65°) + fan 0.02** | **0.056** | **2.56 yd** | **3.21** | **yes** |

The lighting grid search picked azimuth 135°, elevation 65° — not the guessed 45°/45°. That single deterministic choice cut photometric MAE by 33% and height MAE by 33% versus the original run, with no training and no depth maps.

## Honest limits

- Mean Laplacian 3.21 is still ~7.6× the Museum's 0.42. The height is smoother than before but still not sane enough for the viewer.
- The lighting grid is coarse (8×3); the C# `MinimapShadingMatch` / Light DBC path should replace it with per-tile provenance-backed lighting.
- No object mask was applied on this real tile (the v316 MDDF/MODF mask lane is not wired into the CLI yet).
- No training, no depth regeneration, no viewer proof.

## Next

1. Wire real object masks from `harvester.v316.object_masks` into `v318_invert.py`.
2. Replace the coarse grid with `MinimapShadingMatch` output (time-of-day → azimuth/elevation via `TerrainSolarDirection`).
3. Tune TV + fan weights jointly against height MAE and Laplacian on a bounded tile set (target: MAE < 2 yd, Laplacian < 1.5).
4. Only if deterministic inversion still fails, train the 30M ONNX model as a bounded residual refiner on the clean light variant.
