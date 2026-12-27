# Amendment A2 (2026-12-27) — WDL-Trestle Residual Refiner: What v7 Got Right

**Operator directive:** "the v7 model didn't have an efficient trainer, so I don't suggest we use the training code, but figure out what we did right, and move that forwards. use whatever skills you think will help us here, to plan things out and get things solved." Also: use grayscale minimap (not albedo); consider inverted normals / min-max of normals instead of a wide-bandwidth problem.

This amendment supersedes the Stage 2 minimap→shade→Poisson lane as the primary height reconstruction path. Evidence: [`v7-trestle-comparison-2026-12-27.md`](evidence/v7-trestle-comparison-2026-12-27.md).

## 1. What v7 got right (measured, not folklore)

| Principle | Evidence | Carry forward |
|---|---|---|
| **WDL trestle as input, not target** | `h_wdl_257` alone on 266 authentic `original_development` tiles: **r = 0.9331 mean / 0.9756 median, MAE 5.23 yd**, 93.6% ≥ 0.7. v7/TrestleElevationUNet predicted `Z = Z_trestle + ΔZ`. | Hard requirement: every model consumes the WDL trestle and predicts a bounded residual. Never regress absolute Z from minimap alone. |
| **Grayscale photometric normals, not RGB albedo** | `trestle_dataset.py::compute_photometric_normals` uses luma `0.299R+0.587G+0.114B`, σ=1, `nx=-gx*3, ny=-gy*3`. Spec 264: 78–82% of minimap luminance contrast is MCAL albedo. | Input is grayscale luma ×3 + WDL trestle + grayscale photometric normals (6 channels). No RGB albedo head. |
| **One consistent normal frame** | `n_mcnr.npy` is ADT grid `(nx,ny,nz)`; `minimap_lab/dataset.py` uses renderer `nw=(-ny,-nx,nz)`. Mixing them swaps/negates X/Y (operator's red↔blue inverted normal image). | Single documented normal convention end-to-end; unit test asserts sign consistency against `integrate_normals_poisson`. |
| **Bounds / min-max constraint instead of wide-band regression** | `TrestleElevationUNet` bounds head `[Z_min, Z_max]` + residual ΔZ; Spec 266 MAE 4.62–5.20 yd, r=0.88, span ratio 1.05–1.06. | Auxiliary bounds head + residual clipping to `[Z_min, Z_max]`; loss weights L1(ΔZ) + 0.5·grad + 0.1·bounds. |
| **Spike / roughness gate** | Spec 318 v7 lineage used a Laplacian spike gate; our end-to-end Poisson probe showed shape r=0.5659 but under-scaled relief (scale_ratio 0.405 median). | Reject predictions whose Laplacian or roughness ratio exceeds the authentic `original_development` MCVT distribution. |

## 2. What to leave behind

- Old v7 training code (`MultiChannelUNetV7`, 117M params, 13 channels, dirty upscaled targets) — **do not reuse**.
- Stage 2 minimap→shade→Poisson as a *standalone* height oracle — it has no WDL prior and cannot recover absolute macro elevation (raw luma vs height r = −0.13). Its shade head remains useful as a soft detail guide only.
- RGB albedo reconstruction as a training objective — fights zone/LIT light color grading and wastes capacity.

## 3. Modern efficient design (deep module seam)

**Single module:** `v325_trestle_residual.py` (already landed as a 1-epoch CPU smoke; 4,698,387 params, 213 train / 53 val tiles from `dev-guide-packs/development` with strict `original_development` provenance guard).

- **Input contract** `(6, 256, 256)`: grayscale luma ×3, `(w256 - 150)/350`, grayscale photometric normals `(nx, ny)`.
- **Output contract**: `delta_z (257, 257)` yards, `bounds (2,)` `[Z_min, Z_max]`; `Z_final = w257 + delta_z`.
- **Trainer features to add (bounded slices, in order):**
  1. AMP bf16 + `torch.compile` (eager fallback) + EMA + warmup/cosine + resume (`last.pt`) + deterministic spatial-block split (4×4 blocks, leak-free) — reuse the proven patterns from `minimap_lab/trainer.py`, not the old v7 trainer.
  2. Laplacian spike gate + roughness-ratio evaluation against `original_development` MCVT; WDL anchor exactness check on the 17×17 lattice.
  3. Optional Stage 2 shade as a 7th soft-guidance channel (ablation only, gated on slice 1+2 passing).
- **Evaluation gate:** beat the WDL-trestle-only baseline **MAE 5.2282 yd mean / 4.7214 yd median** on held-out spatial blocks without degrading r below 0.9331 or introducing Laplacian spikes. If it cannot beat the trestle alone, ship the trestle + deterministic smoothing, not the network.

## P1/P2 implementation status (2026-12-27)

`v325_trestle_residual.py` now includes: 4×4 spatial-block leak-free split, AMP bf16, EMA, warmup+cosine LR, `--resume` from `last.pt`, Laplacian penalty in the loss (`0.25·L1(lap(ΔZ))`), and `evaluate_predictions` (MAE, r, spike count, roughness ratio, WDL 17×17 anchor MAE). Tests: `test_v325_trestle_residual.py` 5/5, `ruff` clean.

1-epoch CPU smoke (212 train / 54 val, 4,698,387 params): `mae_mean=4.38 yd`, `r_mean=0.9095`, `spike_tiles=39/54`, `roughness_ratio_mean=8.12`, `wdl_anchor_mae=0.90 yd`. Already below the WDL-trestle-only MAE (5.23 yd) after one epoch, but spikes remain high — the Laplacian penalty reduced them from 43 → 39 and roughness 9.92 → 8.12; full GPU training is required to converge them out.

GPU command (operator-owned):

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python -u scripts/v325_trestle_residual.py --epochs 60 --batch-size 8 --device cuda `
  --out ..\output\minimap-lab\runs\trestle-residual-dev-v1
```

## 4. Phased tasks

| Phase | Deliverable | Gate |
|---|---|---|
| P1 | Modern trainer features (AMP/EMA/resume/leak-free split) + tests | 1-epoch GPU smoke, resume byte-identical, split leak=0 |
| P2 | Spike gate + WDL anchor + roughness evaluation | Held-out MAE < 5.2282 yd, r ≥ 0.9331, 0 spikes |
| P3 | Operator-owned full GPU run + visual acceptance in `WoWViewer` | §9.2 receipt with real output + viewer verdict |
| P4 (optional) | Stage 2 shade 7th-channel ablation | Beats P2 on held-out MAE by ≥ 0.5 yd |

## 5. Proof boundary

P1/P2 are agent-doable (build, focused tests, bounded smoke). P3 GPU training and viewer acceptance are operator-owned. All inputs come from `test_data/original_development` via `dev-guide-packs/development` (`meta.json` `source_adt` guard); no client-root loose `development` files, no new datastore.
