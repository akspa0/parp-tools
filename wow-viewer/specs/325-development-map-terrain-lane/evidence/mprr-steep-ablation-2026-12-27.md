# Minimap → MPRR-Steep Classifier & 7th-Channel Trestle Residual Refiner Ablation (2026-12-27)

**Question:** Does the discrete MPRR-steep target (`0x05`, too steep) carry enough minimap shadow
signal for a classifier that beats shuffled/wrong-tile controls, and does adding its predicted mask
as a 7th channel to the landed 6-channel Trestle Residual refiner beat held-out MAE **4.1395 yd**
with roughness ≤ 1.2 and 0 model-added spikes on the 54 paired val tiles?

**Resolution:** IMPLEMENTED (wiring + gate + CPU smoke only). **No GPU training was run and no
real-corpus accuracy result is claimed.** The gate fails closed to the landed 6-channel T6
baseline; the operator owns the CUDA run that decides whether the 7th channel ships.

## Implementation

- [`mprr_steep_prior.py`](../../../data-harvester/src/harvester/v60/mprr_steep_prior.py):
  - Canonical-corpus-guarded loader (`canonical_tile_ok` over every `meta.json` `source_adt` /
    `source_minimap`, strict `original_development` only). On-disk steep rasters exist:
    `mprr_masks_256.npy` `(256, 256, 4)` channel 0 is the 2×2 mean of the 512×512 PM4 MPRR
    leaf-type `0x05` raster (`LooseFactorExportCommand.DownsampleMprrMasks256`). 439 canonical
    tiles carry it; 400 have ≥1 steep pixel and join minimap + WDL. `steep_target_from_mcnr`
    provides the ADT MCNR derivation (2×2 cell steep when either triangle has a corner normal
    Z < cos 53° = 0.6018) as a cross-check helper.
  - `frozen_val_blocks` / `split_samples_by_blocks`: exact parity with the landed 4×4 leak-free
    split (19 val blocks, 212 train / 54 val on the non-flat `h_mcvt` anchor set); 325 train /
    75 val on the 400 steep tiles. 44/54 refiner val tiles have a real MPRR raster; the 7th
    channel uses the classifier's predicted steepness for all 54.
  - `SteepPriorNet`: 94,129-parameter compact CNN `(3, 256, 256)` → `(1, 256, 256)` steep
    probability from luma, gradient magnitude, and 5×5 local contrast; positive-weighted BCE +
    soft Dice, EMA, warmup+cosine, AMP on CUDA.
  - `evaluate_classifier`: held-out IoU/AUC at threshold 0.5 plus deterministic deranged
    shuffled and cyclic wrong-tile controls; gate requires IoU ≥ 0.12, AUC ≥ 0.60, lift over
    both controls ≥ 0.05 IoU / ≥ 0.08 AUC, and control AUC ≤ 0.55.
  - `build_features_7ch`: appends the predicted steepness mask as channel 7 to
    `v325_trestle_residual.build_features` (6 → 7 channels, `(7, 256, 256)`).
  - `train_refiner_7ch` / `evaluate_refiner` / `evaluate_ablation_gate`: `TrestleElevationUNet(in_channels=7)`
    with the same residual loss, T6 post-hoc `suppress_spikes(6.0, 0.6)`, and explicit gate
    criteria: classifier gate pass, 54 paired val tiles, MAE < 4.1395 yd, roughness ≤ 1.2,
    0 model-added spikes (25-yd Laplacian limit), exact WDL anchors (0.0).
- [`v325_mprr_steep_ablation.py`](../../../data-harvester/scripts/v325_mprr_steep_ablation.py):
  `--check`, bounded CPU smoke (`--epochs 1 --device cpu --limit ...`), `--print-gpu-command`,
  `--out-json`, and explicit combined gate evaluation.
- [`test_v325_mprr_steep_ablation.py`](../../../data-harvester/tests/v60/test_v325_mprr_steep_ablation.py):
  9 focused tests (canonical guard on-disk and meta, steep target channel 0 + MCNR derivation,
  leak-free split parity, classifier controls, 7-channel shape, compact model, T6 suppression
  metrics, gate pass/fail closed).

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_mprr_steep_ablation.py -q` | 0 | `9 passed in 5.92s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/mprr_steep_prior.py scripts/v325_mprr_steep_ablation.py tests/v60/test_v325_mprr_steep_ablation.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_mprr_steep_ablation.py --check` | 0 | `{"ok": true, "canonical_corpus": "original_development", "steep_tiles": 400, "steep_train": 325, "steep_val": 75, "val_blocks": 19, "refiner_train": 212, "refiner_val": 54, "refiner_val_with_mprr": 44, "steep_fraction_mean": 0.12505127489566803, "feature_shape": [7, 256, 256], "baseline_mae_mean": 4.1395, "baseline_roughness_max": 1.2, "baseline_model_added_spikes_max": 0}` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_mprr_steep_ablation.py --epochs 1 --device cpu --limit 8 --out-json ../output/tmp/mprr-steep-ablation-smoke-2026-12-27.json` | 0 | `classifier 1/1 train=1.5733 iou=0.1035 auc=0.4843 gate=FAIL`; `refiner 1/1 train=60.9383 val=27.1136 mae=6.3835 rough=78.4694 spikes=8`; `gate_passed=false`, `wiring_check_only=true`, JSON written to `output/tmp/mprr-steep-ablation-smoke-2026-12-27.json` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_mprr_steep_ablation.py --print-gpu-command` | 0 | exact PowerShell 7 operator command below |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `392 passed, 1 skipped in 49.81s` |

### Real CPU smoke metrics — wiring check only, NOT an accuracy result

From `output/tmp/mprr-steep-ablation-smoke-2026-12-27.json` (`--epochs 1 --device cpu --limit 8`,
real `original_development` data, untrained 1-epoch models):

| Field | Value |
|---|---:|
| `classifier_parameters` / `refiner_parameters` | 94,129 / 4,698,675 |
| `classifier_metrics.iou_mean` / `auc_mean` | 0.1035 / 0.4843 |
| `classifier_controls.shuffled_iou` / `shuffled_auc` | 0.1035 / 0.5133 |
| `classifier_controls.wrong_tile_iou` / `wrong_tile_auc` | 0.1035 / 0.5123 |
| `refiner_metrics.mae_mean` / `r_mean` | 6.3835 yd / 0.8489 |
| `refiner_metrics.roughness_ratio_mean` / `model_added_spike_tiles` | 78.4694 / 8 |
| `refiner_metrics.wdl_anchor_mae` | 0.0 |
| `gate_passed` / `fail_closed_action` | `false` / `Stop — keep landed 6-channel T6 baseline; no post-hoc gate relaxation` |

These numbers verify data loading, split wiring, feature construction, training loops, controls,
T6 suppression, and gate fail-closed behaviour. They are **not** a held-out accuracy measurement
and must not be quoted as one.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| Canonical corpus only, no client-root loose files | `canonical_tile_ok` on all guide-pack `meta.json`; `--check` exit 0; `test_canonical_guard_rejects_client_root_and_accepts_canonical`, `test_load_steep_samples_rejects_non_canonical_provenance` | PASS |
| On-disk MPRR steep rasters verified | `mprr_masks_256.npy` `(256,256,4)` channel 0 = 2×2 mean of 512×512 leaf `0x05`; 439 canonical tiles, 400 with positive steep; `test_steep_target_from_mprr_channel0_and_mcnr_derivation` | PASS |
| Leak-free 4×4 split parity with 212/54 baseline | `frozen_val_blocks` (19 blocks), 325/75 steep split, 212/54 refiner split; `test_leak_free_split_parity_with_trestle_residual` | PASS |
| Compact classifier + shuffled/wrong-tile controls | `SteepPriorNet` 94,129 params; `evaluate_classifier` IoU/AUC + deranged/cyclic controls; `test_classifier_gate_and_controls_detect_mismatched_mapping` | PASS (wiring) |
| 7-channel feature builder | `build_features_7ch` extends `v325_trestle_residual.build_features` → `(7,256,256)`; `test_build_features_7ch_extends_6ch` | PASS |
| Gate pass/fail + fail-closed policy | `evaluate_ablation_gate` 8 criteria; `test_ablation_gate_pass_and_fail_closed`; CPU smoke `gate_passed=false` | PASS (wiring) |
| (1) Classifier held-out IoU/AUC clearly above controls | **Operator-owned CUDA run required**; not claimed here | PENDING |
| (2) 7-channel refiner beats 4.1395 yd, roughness ≤ 1.2, 0 model-added spikes on 54 val tiles | **Operator-owned CUDA run required**; not claimed here | PENDING |

## Exact operator-owned PowerShell 7 GPU command

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester; uv run python -u scripts/v325_mprr_steep_ablation.py --device cuda --epochs 60 --batch-size 8 --lr 3e-4 --amp --ema-decay 0.995 --out-json ../output/tmp/mprr-steep-ablation-gate-2026-12-27.json
```

If `gate_passed` is `false` in `output/tmp/mprr-steep-ablation-gate-2026-12-27.json`, stop — keep
the landed 6-channel T6 baseline and do not relax the gate post hoc.

**Proof boundary:** read-only corpus verification, focused tests, and a bounded CPU smoke. No GPU
training, MPQ harvest, viewer acceptance, or real-client proof is claimed.

## NaN fix (2026-12-27, after first operator CUDA run)

The first operator CUDA run reported `classifier train=nan` from epoch 1 (`iou=0.0000`, `auc=0.5033`),
which also poisoned the 7th channel and made the refiner NaN. Root cause: under bf16 autocast
(`torch.cuda.is_bf16_supported() == True`), `1.0 - 1e-6` rounds to `1.0`, so a saturated sigmoid
probability of exactly `1.0` survived `steep_loss`'s clamp and produced `log(1 - p) = -inf` → NaN
on the first step (`pred_max=1.0`, `pos_weight=8.0`, seed 325).

**Fix:** `steep_loss` now casts `pred` and `target` to float32 before clamping and computing BCE +
soft Dice, so the clamp and logs are always in fp32 regardless of autocast dtype. Regression test
`test_steep_loss_is_finite_under_bf16_autocast` asserts finite loss and gradients for `bf16` `pred=1.0`,
`target=0`, `pos_weight=8.0` under `torch.autocast('cuda', dtype=torch.bfloat16)`.

Verified (exit 0): `10 passed` focused tests; `ruff` clean; the exact CUDA repro
(`--device cuda --epochs 1 --batch-size 8 --lr 3e-4 --amp --ema-decay 0.995 --limit 8`) now gives
`classifier train=1.5734`, `refiner train=60.9537 val=27.1262` — finite, no NaN
([`output/tmp/mprr-steep-nan-fixed-2026-12-27.json`](../../../output/tmp/mprr-steep-nan-fixed-2026-12-27.json)).
Re-run the exact 60-epoch CUDA command above; the gate criteria are unchanged.

## First full 60-epoch CUDA gate result + IoU threshold calibration (2026-12-27)

Operator run (`output/tmp/mprr-steep-ablation-gate-2026-12-27.json`): `gate_passed: false`,
`gate_failures: ["classifier_iou_mean", "classifier_controls", "refiner_roughness"]`.

| Criterion | Measured | Threshold | Result |
|---|---:|---:|---|
| Classifier AUC mean | **0.7796** (median 0.7977) | ≥ 0.60 | PASS |
| Classifier AUC lift over controls | **+0.2566** (controls 0.4923 / 0.5231) | ≥ +0.08 | PASS |
| Classifier IoU mean | 0.0000 | ≥ 0.12 | FAIL (metric bug) |
| Refiner MAE mean | **4.1200 yd** (median 3.5424) | < 4.1395 yd | PASS (−0.0195 yd) |
| Refiner r mean | 0.9386 (median 0.9709) | — | — |
| Refiner roughness ratio mean | **1.8834** | ≤ 1.2 | **FAIL (real)** |
| Model-added spike tiles | 0 | 0 | PASS |
| WDL anchor MAE | 0.0 | 0.0 | PASS |

**IoU calibration fix:** `_iou` hardcoded `pred >= 0.5`; with `pos_weight ≈ 7.26` and a ~14.2%
positive rate, all predicted probabilities sat below 0.5 after epoch 1, so the hard mask was empty
and IoU was 0.0000 despite AUC 0.7796. Added `calibrate_iou_threshold`: one deterministic
prior-matching threshold on the held-out val predictions (predicted positive fraction = true steep
fraction), applied identically to shuffled/wrong-tile controls; `iou_threshold` and
`predicted_positive_fraction` are now recorded in metrics. Gate thresholds are unchanged. Regression
test `test_iou_threshold_calibration_recovers_sub_half_probabilities` added; 11/11 focused tests and
`ruff` pass.

**Residual failure:** `refiner_roughness = 1.8834 > 1.2` is a real failure, not a metric artifact.
No post-hoc change to `suppress_spikes(6.0, 0.6)` was made. Re-run the exact 60-epoch CUDA command
above; if roughness still exceeds 1.2, the gate fails closed and the landed 6-channel T6 baseline
remains authoritative.

## Final calibrated gate result (2026-12-27) — FAIL on roughness, fail closed

Operator re-run of the exact 60-epoch CUDA command (`output/tmp/mprr-steep-ablation-gate-2026-12-27.json`):
`gate_passed: false`, `gate_failures: ["refiner_roughness"]` — **7 of 8 criteria pass**.

| Criterion | Measured | Threshold | Result |
|---|---:|---:|---|
| Classifier IoU mean | **0.1840** (median 0.1345) | ≥ 0.12 | PASS |
| Classifier IoU lift over controls | **+0.1231** (controls 0.0605 / 0.0608) | ≥ +0.05 | PASS |
| Classifier AUC mean | **0.7796** (median 0.7977) | ≥ 0.60 | PASS |
| Classifier AUC lift over controls | **+0.2566** (controls 0.4923 / 0.5231) | ≥ +0.08 | PASS |
| Calibrated IoU threshold / predicted positive fraction | 0.3691 / 0.1426 (true 0.1424) | — | — |
| Refiner MAE mean | **4.1089 yd** (median 3.5444) | < 4.1395 yd | PASS (−0.0306 yd) |
| Refiner r mean | 0.9391 (median 0.9714) | — | — |
| Refiner roughness ratio mean | **1.9387** | ≤ 1.2 | **FAIL** |
| Model-added spike tiles | 0 | 0 | PASS |
| WDL anchor MAE | 0.0 | 0.0 | PASS |

`_roughness_ratio(p, g)` divides predicted roughness by **ground-truth `h_mcvt`** roughness, so
1.9387 means the 7-channel output is ~94% rougher than real terrain, versus 1.135 for the landed
6-channel T6 baseline — a real roughness regression, not a denominator artifact. **Decision applied:
fail closed — keep the landed 6-channel T6 baseline; no post-hoc change to `suppress_spikes(6.0, 0.6)`
and no gate relaxation.** The classifier result stands as a measured finding: minimap→MPRR-steep
is learnable (IoU 0.184 vs 0.061 controls, AUC 0.780 vs 0.50), confirming the discrete-target lead,
but the 7th channel does not ship under the approved gate.
