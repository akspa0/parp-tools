# Receipt — Phase B bounded deterministic proof (2026-12-16)

**Status**: Phase B gate **FAILED** on roughness. The deterministic inversion with real lighting
provenance + MCCV albedo division recovers the right overall height (mean MAE vs Museum 1.24 yd)
but the height is far too rough (mean Laplacian 2.57 vs Museum 0.20). Per the handoff, proceed to
Phase C (learned refiner, operator-owned training). No training was run; no depth regeneration;
no viewer proof.

## Method

- 8 development tiles with authored MCCV in the Museum ADT: `1_1, 3_0, 3_3, 60_1, 62_3, 62_4,
  62_5, 63_5` (found by scanning the Museum ADTs for the `MCCV` chunk; the Museum files are
  byte-swapped so the fourcc appears as `VCCM`).
- Per tile: `inspect adt mccv-dump` → `mccv_<tile>.rgb`; `inspect adt lighting-match` →
  `lighting_<tile>.json`; `development-ab --rebuilt-dir <museum> --museum-dir <museum> --tiles ...`
  → `museum_<tile>.f32` (the Museum height lattice).
- Inversion: `divide_albedo(clean_minimap_luma(minimap), mccv_luma)`, `invert_shading` with the
  lighting JSON azimuth/elevation, `fan_weight=0.02`, `iterations=300`, CPU.
- Artifacts: `output/tmp/v318/phaseB/` (`mccv_*.rgb`, `lighting_*.json`, `museum/*.f32`,
  `phaseB-summary.json`, `run_phaseB.py`).

## Per-tile results

| Tile | Azimuth | Elevation | Lighting source | Photo MAE | Height MAE vs Museum (yd) | Mean Laplacian | Converged |
|---|---:|---:|---|---:|---:|---:|---|
| 1_1 | 225° | 24.25° | azimuth_sweep | 0.0673 | 1.92 | 1.62 | yes |
| 3_0 | 150° | 37° | azimuth_sweep | 0.1597 | 1.11 | 2.69 | no |
| 3_3 | 0° | 25° | fallback_inferred_grid | 0.3351 | 0.00* | 0.00* | no |
| 60_1 | 225° | 37° | azimuth_sweep | 0.0937 | 1.39 | 3.07 | yes |
| 62_3 | 0° | 25° | fallback_inferred_grid | 0.0000 | 0.00* | 0.00* | yes |
| 62_4 | 240° | 37° | azimuth_sweep | 0.1180 | 0.99 | 2.19 | yes |
| 62_5 | 0° | 20° | azimuth_sweep | 0.2162 | 0.83 | 1.66 | no |
| 63_5 | 225° | 37° | azimuth_sweep | 0.1842 | 1.18 | 4.18 | no |

\* `3_3` and `62_3` have a flat/blank Museum height lattice (std 0.0), so their height MAE and
Laplacian are degenerate and excluded from the summary below. `3_3`'s sweep was not evaluable
(flat terrain), so it fell back to the coarse grid; `62_3`'s sweep was also not evaluable.

## Summary (6 real-terrain tiles)

| Metric | Value | Gate | Result |
|---|---:|---|---|
| Mean photo MAE | 0.1399 | — | — |
| Mean height MAE vs Museum | **1.24 yd** | < 2 yd | pass |
| Mean Laplacian | **2.57** | < 1.5 | **fail** |
| Museum mean Laplacian | 0.20 | — | — |
| Converged | 3 / 6 | — | — |

The height MAE is low because the WDL fan (the initial condition, anchored to the 545 WDL
anchors) is already close to the Museum on these tiles; the inversion adds high-frequency
roughness on top (Laplacian 2.57 vs Museum 0.20, ~13×). The roughness gate fails.

## Honest limits

- The lighting sweep is not evaluable on flat/blank tiles (`3_3`, `62_3`); those fell back to the
  coarse grid and are excluded from the height/Laplacian summary.
- The sweep correlates against the raw authored minimap luma, not the albedo-divided target; the
  Python forward model (analytic normals from height) and the C# compositor (MCNR normals) are
  different forward models.
- No object mask was applied.
- No training, no depth regeneration, no viewer proof.

## Decision

Phase B gate failed (mean Laplacian 2.57 > 1.5). Proceed to **Phase C**: amend `spec.md` with the
measured Phase B failure and the refiner scope (input = clean light variant + lighting + WDL;
output = bounded residual), extend the `v318` corpus builder to store `clean_light_variant` and
lighting params per sample, and prepare the operator-owned GPU training command. The agent does
not run training.
