# End-to-End Minimap → Height Proof — 2026-12-26

Operator eval (`eval_metrics.json`, 70 tiles): `shade_pearson_r = 0.5508`, `shade_hp_r = 0.4610`, `normal_ang_deg = 12.11`, `albedo_psnr = 22.26`, `loss_total = 0.3963`. Consistent with the independent 218-tile held-out shade check (`0.6284` mean / `0.7259` median).

## Normal → height integration

`v325_end_to_end_height.py` feeds the Stage 2 `normal` head (ADT MCNR frame) into `minimap_lab.height_recovery.integrate_normals_poisson` and scores zero-mean shape against true MCVT height via `evaluate_height_recovery`. Ground-truth `n_mcnr.npy` integration was verified first: `as_is` r = **+0.9774** (median +0.9898), so the normal/Poisson convention is correct.

| Checkpoint | Tiles | Height shape r (mean / median) | Shape MAE yd (mean / median) |
|---|---:|---:|---:|
| `stage2-curated-v3/best.pt` (zero-shot, first 40 paired) | 18 | −0.2566 / −0.3154 | 28.46 / 17.63 |
| **`stage2-development-v1/best.pt` (first 40 paired)** | 18 | **+0.7021 / +0.9103** | **11.77 / 3.06** |
| **`stage2-development-v1/best.pt` (full corpus, non-blank)** | 260 | **+0.5659 / +0.6690** | **33.57 / 22.81** |

Zero-shot normals were anti-correlated with development terrain; target-domain fine-tuning was essential. Global Z-scale calibration (`diag_325_zscale.py`: scale 1.4558) does not improve shape MAE (79.51 → 80.23 yd uncentered; per-tile oracle 79.29), so the residual is shape mismatch, not amplitude. Poisson returns zero-mean height — absolute Z still requires MCNK ocean-flag / WDL anchors.

## Failure analysis (273 non-flat tiles)

- **13 blank minimaps** (`luma_std < 0.01`): `(15,34) (16,34) (17,34) (18,34) (18,35) (30,38) (48,17) (48,18) (48,19) (49,17) (49,18) (49,19) (53,40)` — no signal to invert; includes the known pre-alpha blank tiles.
- **13 negative-r tiles** in two spatial clusters: `(51,39..42) (53,42) (54,42)` and `(48..49,18..19)` plus `(15,44) (30,38) (47,24)` — stale bakes from different terrain versions or different lights.
- Excluding blank minimaps (`luma_std ≥ 0.01`, 260 tiles): shade r = **0.6468** mean / **0.7450** median, 58.1% ≥ 0.7.
- Weakest correlations with failure: `alpha_std −0.1164`, `relief +0.1263`, `h_std +0.1763`, `luma_std +0.1895`, `obj_frac +0.0645`; `has_alpha` and `has_obj0` make little difference (0.603 vs 0.654 and 0.616 vs 0.634). Failure is dominated by blank/stale bakes, not by texture or object coverage.

## Commands and exit status

| Command | Exit | Real output |
|---|---:|---|
| `uv run python -u scripts/v325_end_to_end_height.py --checkpoint ../output/minimap-lab/runs/stage2-development-v1/best.pt --limit 40` | 0 | `measured=18`, `height_r mean=0.7020701180863591`, `median=0.9102550692723056`, `height_mae_yd mean=11.766`, `median=3.060` |
| `uv run python -u scripts/v325_end_to_end_height.py --checkpoint ../output/minimap-lab/runs/stage2-development-v1/best.pt --out-json ../output/tmp/v325-end-to-end-development-v1.json` | 0 | `measured=260`, `height_r mean=0.5659213834472457`, `median=0.6689503120470766`, `height_mae_yd mean=33.574`, `median=22.813` |
| `uv run pytest tests/v60 -q` | 0 | `340 passed, 1 skipped` |
| `uv run ruff check scripts/v325_end_to_end_height.py tests/v60/test_v325_end_to_end_height.py` | 0 | `All checks passed!` |

Proof boundary: read-only inference + focused tests. No training, GPU job, or viewer proof in this slice.
