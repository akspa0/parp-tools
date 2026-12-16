# Correction — MCCV albedo division result (2026-12-16)

**Status**: the earlier "breakthrough" receipt (`mccv-albedo-division-2026-12-16.md`) was WRONG. Corrected here.

## What was wrong

The first `divide_albedo` clipped `minimap_luma / mccv_luma` to [0,1]. On real tiles the quotient is mostly >1 (the minimap carries its own exposure), so the "clean" target saturated at 1.0 on 99% of pixels. A flat target trivially fits a flat height: photo MAE 0.0012 and Laplacian 0.12 were artifacts of a degenerate target, not evidence that albedo division works.

## Fix

`divide_albedo` now normalises the quotient by its 2nd..98th percentile before clipping, preserving relative hillshade variation. Real tile 1_1 clean target: mean 0.587, std 0.203, 1% saturated (was mean 0.999, std 0.009, 99% saturated).

## Corrected result (tile 1_1)

| Target | Photo MAE | Height range | Mean Laplacian | Converged |
|---|---:|---:|---:|---|
| Raw minimap luma | **0.0296** | 11.9…83.0 yd | **1.29** | yes |
| Albedo-divided (MCCV, corrected) | 0.0473 | 11.7…83.0 yd | 1.89 | yes |

With a non-degenerate target, albedo division is **slightly worse** than raw luma on this tile. The earlier claim is retracted.

## What this means

The deterministic inversion still does not produce a viewer-ready height. The MCCV signal alone does not fix the underdetermined inverse problem. The honest options now are:

1. Use the C# `MinimapShadingMatch` / Light DBC provenance for real per-tile lighting instead of the coarse grid (the grid picked 225°/65° for tile 1_1, which may be wrong).
2. Add the v60 domain-translation clean hillshade (needs a trained checkpoint — none exists yet).
3. Train the 30M ONNX model as a bounded residual refiner on the clean light variant.

No training was run; no depth maps were regenerated; no viewer proof.
