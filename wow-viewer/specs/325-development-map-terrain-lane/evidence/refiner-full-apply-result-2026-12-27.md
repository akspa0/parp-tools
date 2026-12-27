# Full 1,241-Tile Refiner Apply + Full ADT Build — Operator Result (2026-12-27)

**Operator-owned runs completed:** (a) `v325_apply_refiner_full.py --device cuda --batch-size 8` over all 1,241 WDL-backed `original_development` tiles, and (b) `MinimapLab build-map --pred-dir dev-pred-trestle-residual-t6 --map development --out dev-map-trestle-residual-t6` with the verified Spec 328 flags (no `--donor-lock-manifest`, so `lock_transfer: null`). Commands: [`refiner-full-apply-2026-12-27.md`](refiner-full-apply-2026-12-27.md:56).

## (a) Refiner apply metrics — `output/minimap-lab/dev-pred-trestle-residual-t6-metrics.json`

| Metric | Value |
|---|---:|
| `tile_count` / `discovered_wdl_tiles` | 1,241 / 1,241 |
| `gt_tiles` (real `h_mcvt` comparison) | 292 |
| `total_pred_tiles` (1,241 refined + 649 unrefined copied) | 1,890 |
| `sibling_files_copied` | 8,687 |
| `finite_heights` | `true` |
| `mae_mean` / `mae_median` (292 GT tiles) | **3.8842 / 3.7035 yd** |
| `r_mean` / `r_median` | 0.8489 / 0.9734 |
| `anchor_mae` / `anchor_max_abs` / `anchor_exact` | **0.0 / 0.0 / `true`** |
| `spike_tiles` / `wdl_spike_tiles` / `model_added_spike_tiles` | 480 / 479 / **8** (of 1,241) |
| `roughness_ratio_mean` | `Infinity` (flat-GT denominator artifact) |

`roughness_ratio_mean = Infinity` comes from GT tiles with zero roughness in the denominator, not from infinite predicted relief; `finite_heights: true` confirms every output height is finite. 8 of 1,241 tiles (0.6%) gained a Laplacian spike beyond the 479 WDL-inherent spike tiles — recorded honestly, not suppressed post hoc.

## (b) Full ADT build — `output/minimap-lab/dev-map-trestle-residual-t6/guide-report.json`

| Metric | Value |
|---|---:|
| `tiles_written` / `mccv_tiles_written` / `skipped_count` | **2,145 / 1,911 / 0** |
| `minimap_hole_chunks` / `max_mccv_seam_diff` | 0 / 0.000 |
| `height` range (yd) | −1193.17 … 1171.84 |
| `wdl_evaluated_tile_count` / `wdl_mean_abs_error_yards` / `wdl_p95_abs_error_yards` | 1,144 / **1.79** / 5.80 (max 1087.00 yd outlier) |
| `tier1_real_adt_count` / `tier1_5_donor_adt_count` / `tier2_wdl_plus_minimap_count` / `tier2b_guide_only_count` / `tier4_minimap_only_count` | 352 / 1,256 / 215 / 177 / 145 |
| `object_transfer` | `tier1=233`, `tier1_propagated_wmos=76`, `tier2=702`, `tier3=57`, `mddf=123,530`, `modf=1,854`, `skipped_mirrored_donors=6,266`, `suppressed_tier1_conflict_wmos=170`, `suppressed_locked_area_objects=0` |
| `surface_transfer` | `tier1_textured_tiles=81`, `tier1_liquid_tiles=151`, `tier2_whole_tiles=281`, `tex_chunks=79,908`, `liq_chunks=9,768`, `skipped_zero_texture_donors=32`, `rejected_floating_liquid_chunks=21,280`, `texture_mccv_dropouts=0` |
| `copied_pm4_overlays` / `copied_wl_overlays` | 616 / 70 |
| `anchored_component_tiles` / `isolated_component_tiles` | 2,045 / 100 |
| `max_post_stitch_seam_error` / `median_tile_seam_kink` / `median_chunk_crease_ratio` | 0.00000 yd / 0.797 / 1.604 |

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| All 1,241 WDL-backed tiles refined with exact WDL anchors | `tile_count: 1241`, `anchor_exact: true`, `finite_heights: true` | PASS |
| Refined heights feed full ADT build without losing base fields | `tiles_written: 2145`, `mccv_tiles_written: 1911`, `texture_mccv_dropouts: 0`, `mddf=123,530`, `modf=1,854`, `copied_pm4_overlays=616`, `copied_wl_overlays=70` | PASS |
| WDL fidelity of built map | `wdl_mean_abs_error_yards: 1.79`, `p95: 5.80` over 1,144 tiles | PASS (1,087 yd max outlier noted) |
| Zero minimap holes / zero MCCV seam diff | `minimap_hole_chunks: 0`, `max_mccv_seam_diff: 0.000` | PASS |
| Floating donor liquid rejected | `rejected_floating_liquid_chunks: 21,280` | PASS (gate active) |

**Proof boundary:** operator GPU apply + C# `build-map` output. No viewer, visual, FPS, audio, or real-client proof is claimed. Output map: `wow-viewer/output/minimap-lab/dev-map-trestle-residual-t6/World/Maps/development/`.
