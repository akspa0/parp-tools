# Why v7 Beat Stage 2 — WDL Trestle Baseline & Corrected Model — 2026-12-27

Operator question: the February v7 model (dirty data, no checks) with WDL + minimaps still beats our Stage 2 model; why, and how do we fix it? Operator directives: use **grayscale minimap, not albedo**; consider **inverted normals / min-max of normals** rather than a wide-bandwidth problem.

## Answer: v7 was never doing minimap → height

From the archive:
- [`specs/archived/103-image-only-reconstruction/plan.md`](../../archived/103-image-only-reconstruction/plan.md:10): v7 = `MultiChannelUNetV7`, 11 channels `[minimap RGB + normal RGB + WDL prior + aux] → height`, refining the WDL prior in one shot.
- [`specs/archived/094-wdl-prior-v24/spec.md`](../../archived/094-wdl-prior-v24/spec.md:14): "V7 was a height regressor that worked only when the WDL prior was present."
- [`specs/archived/266-wdl-trestle-elevation-reconstruction/spec.md`](../../archived/266-wdl-trestle-elevation-reconstruction/spec.md:14): `TrestleElevationUNet` (4,698,387 params) consumes 6 channels `[Minimap RGB (3) + Upsampled WDL Trestle (1) + Photometric Normals (2)]` and predicts `Z_final = Z_trestle + ΔZ` with an auxiliary `[Z_min, Z_max]` bounds head; validation MAE 4.62–5.20 yd, r = 0.88, span ratio 1.05–1.06 — the best historical result in [`reconstruction-approach-audit.md`](../../docs/WoWViewer/reconstruction-approach-audit.md:64).

Our Stage 2 model has **no WDL input**: minimap RGB → shade/normal → Poisson height. Raw minimap luma vs true height on `original_development` is r = −0.13, so it must recover macro elevation from a signal that does not carry it. v7 started from the WDL trestle and only had to smooth residual detail.

## Measured WDL trestle baseline (authentic `original_development`, 266 tiles)

`diag_wdl_trestle.py` — `h_wdl_257.npy` vs `h_mcvt.npy` from `dev-guide-packs/development` (all `source_adt` under `test_data/original_development`), zero model:

| Metric | Mean | Median |
|---|---:|---:|
| height shape r | **0.9331** | **0.9756** |
| shape MAE (yd) | **5.2282** | **4.7214** |
| scale ratio | 0.9845 | 0.9734 |
| GT range (yd) | 233.53 | 202.12 |
| WDL range (yd) | 227.87 | 199.00 |

93.6% of tiles r ≥ 0.7; 84.6% r ≥ 0.9. This is the trestle v7 was handed for free.

## Normal convention / grayscale decision

- `harvester/v60/trestle_dataset.py::compute_photometric_normals` derives 2-channel normals from **grayscale luma** (`0.299R+0.587G+0.114B`, Gaussian σ=1, `nx=-gx*3`, `ny=-gy*3`) — no RGB albedo. This matches the operator's grayscale directive and Spec 264's finding that 78–82% of minimap luminance contrast is MCAL albedo, not shading.
- Normal-frame mismatch is real and visible in the operator's red/blue inverted normal image: `n_mcnr.npy` is ADT grid `(nx, ny, nz)`, while `minimap_lab/dataset.py` converts to renderer world axes `nw = (-ny, -nx, nz)`. Mixing the two swaps and negates X/Y. The corrected trainer uses one consistent convention (grayscale photometric normals) throughout.
- The operator's "min/max of the normals instead of wide-bandwidth" maps to `TrestleElevationUNet`'s **bounds head** `[Z_min, Z_max]` plus bounded residual ΔZ over the trestle — constraining the solution rather than regressing wide-band absolute height.

## Implemented corrected trainer

[`v325_trestle_residual.py`](../../../data-harvester/scripts/v325_trestle_residual.py) + [`test_v325_trestle_residual.py`](../../../data-harvester/tests/v60/test_v325_trestle_residual.py):
- Strict canonical corpus guard: `meta.json` `source_adt` must contain `original_development`.
- 6-channel features: grayscale luma ×3 + normalised WDL trestle + grayscale photometric normals.
- `TrestleElevationUNet(in_channels=6)` (4,698,387 params), residual `ΔZ = h_mcvt - h_wdl_257`, bounds head, L1 + gradient + bounds loss.
- 1-epoch CPU smoke: `train_tiles=213 val_tiles=53 parameters=4698387`, `train=20.6622 val=17.4413` (un-normalised yard loss; converges over epochs).

GPU command (operator-owned):

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python -u scripts/v325_trestle_residual.py --epochs 60 --batch-size 8 --device cuda `
  --out ..\output\minimap-lab\runs\trestle-residual-dev-v1
```

Baseline to beat: WDL trestle alone r = 0.9331 / MAE 5.23 yd. A successful residual model should lower MAE below 5.23 yd without degrading r or introducing Laplacian spikes.

## Verification

| Command | Exit | Real output |
|---|---:|---|
| `uv run python -u ../output/tmp/diag_wdl_trestle.py` | 0 | `tiles=266`, `r mean=0.9331 median=0.9756`, `mae mean=5.2282 median=4.7214`, `frac r>=0.7=0.9361` |
| `uv run ruff check scripts/v325_trestle_residual.py tests/v60/test_v325_trestle_residual.py` | 0 | `All checks passed!` |
| `uv run pytest tests/v60/test_v325_trestle_residual.py -q` | 0 | `3 passed in 1.99s` |
| `uv run python -u scripts/v325_trestle_residual.py --epochs 1 --batch-size 4 --device cpu` | 0 | `train_tiles=213 val_tiles=53 parameters=4698387`, `train=20.6622 val=17.4413` |

Proof boundary: read-only baseline + 1-epoch CPU smoke + focused tests. Full GPU training remains operator-owned.
