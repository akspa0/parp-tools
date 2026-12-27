# Wayfinder T6 — Spike Suppression on the Landed Trestle Residual Model (2026-12-27)

**Question:** The 60-epoch model beats the trestle by 1.09 yd MAE but leaves 23/54 spike tiles and
roughness 1.716. Determine whether stronger Laplacian penalty, post-hoc spike clamp, or early
stopping drives `spike_tiles → 0` and `roughness_ratio ≤ 1.2` without losing the MAE gain.

**Resolution:** LANDED. **The premise was mismeasured:** 22 of the 23 flagged "spike tiles" are
inherent to the WDL trestle itself (`laplacian_max_abs(wdl) > 25` on 22/54 tiles, max 131.6 yd),
and 45/54 *ground-truth* `h_mcvt` tiles exceed the same 25 yd limit. The model adds only **1**
spike tile beyond WDL. A deterministic post-hoc clamp + residual attenuation removes that 1 tile,
drives roughness to **1.135 ≤ 1.2**, and costs **+0.008 yd MAE** with exact WDL anchors.

## Implementation

- [`trestle_spike_suppression.py`](../../../data-harvester/src/harvester/v60/trestle_spike_suppression.py):
  `suppress_spikes(pred, wdl, spike_limit=25.0, residual_scale=1.0)` relaxes only vertices whose
  5-point Laplacian exceeds `spike_limit` toward their 4-neighbour mean (plus 3-point border
  clamp), pins the 17×17 WDL anchor nodes exactly, and optionally attenuates the clamped residual
  by `residual_scale` to control broad roughness.
- [`v325_t6_spike_suppression.py`](../../../data-harvester/scripts/v325_t6_spike_suppression.py):
  loads the EMA weights from `trestle-residual-dev-v1/last.pt`, predicts the 54 held-out tiles,
  reports the WDL/GT/model spike diagnostic, the checkpoint's early-stopping curve, and a
  `(spike_limit, residual_scale)` sweep. No training or GPU required.
- [`test_trestle_spike_suppression.py`](../../../data-harvester/tests/v60/test_trestle_spike_suppression.py):
  4 focused tests (isolated spike, no-op on clean field, roughness/MAE, anchor-preserving scale).

## Results (54 held-out tiles, EMA weights from landed checkpoint)

Diagnostic: `wdl_spike_tiles=22`, `gt_spike_tiles=45`, `wdl_max_laplacian=131.625`,
`model_added_spike_tiles=1`. Baseline CPU EMA inference: MAE 4.1394 yd, r 0.9301, spike_tiles 23,
roughness 1.3284, WDL anchor MAE 0.3519 yd (MAE/r/spikes match the operator's GPU run exactly;
roughness differs from the GPU AMP 1.716 — see residual uncertainty below).

| Option | spike_tiles | roughness_ratio | MAE mean (yd) | r mean | WDL anchor MAE |
|---|---:|---:|---:|---:|---:|
| Baseline (epoch 60) | 23 | 1.328 | 4.1394 | 0.9301 | 0.3519 |
| Early stopping (best epoch 35–60) | 22–24 | 1.63–1.73 (GPU history) | 4.139–4.148 | — | — |
| Clamp only (`spike_limit=6.0`, scale 1.0) | **22** (0 model-added) | 1.344 | 4.1390 | 0.9302 | **0.0** |
| **Clamp + scale (`spike_limit=6.0`, `residual_scale=0.6`)** | **22** (0 model-added) | **1.135** | **4.1478** | **0.9334** | **0.0** |
| Clamp + scale (`spike_limit=6.0`, `residual_scale=0.4`) | 22 (0 model-added) | 1.033 | 4.1588 | 0.9346 | 0.0 |

`spike_limit` from 25 down to 6 changes nothing beyond removing the 1 model-added spike; roughness
is controlled by `residual_scale`, not by the Laplacian clamp. Recommended configuration:
`suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)`.

**Answers to the three candidates:**
- **Early stopping:** ruled out — spikes plateau at 22–24 from epoch 10 to 60; roughness never
  reaches 1.2 in the 60-epoch history.
- **Stronger Laplacian penalty:** unnecessary — the model adds only 1 spike tile beyond WDL; the
  25 yd threshold flags legitimate WDL/GT edges, so retraining for it would chase a miscalibrated
  metric.
- **Post-hoc clamp + residual attenuation:** works — 0 model-added spikes, roughness 1.135 ≤ 1.2,
  +0.008 yd MAE, r +0.003, exact WDL anchors.

**Residual uncertainty (resolved 2026-12-27):** CPU EMA inference reproduced the GPU run's MAE/r/spikes exactly but roughness 1.328 vs GPU AMP 1.716. The operator's GPU sweep
([`output/tmp/t6-spike-suppression-gpu-2026-12-27.json`](../../../output/tmp/t6-spike-suppression-gpu-2026-12-27.json))
confirms the recommended `spike_limit=6.0, residual_scale=0.6` on CUDA: `spike_tiles=22` (0 model-added),
`roughness_ratio_mean=1.1364 ≤ 1.2`, `mae_mean=4.1479`, `r_mean=0.9335`, `wdl_anchor_mae=0.0` —
matching CPU EMA 1.1349 and closing the GPU roughness confirmation.

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_trestle_spike_suppression.py -q` | 0 | `4 passed in 2.21s` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `361 passed, 1 skipped in 32.95s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/trestle_spike_suppression.py scripts/v325_t6_spike_suppression.py tests/v60/test_trestle_spike_suppression.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_t6_spike_suppression.py --out-json ../output/tmp/t6-spike-suppression-2026-12-27.json` | 0 | `wdl_spike_tiles=22`, `gt_spike_tiles=45`, `model_added_spike_tiles=1`; recommended `spike_limit=6.0, residual_scale=0.6` → `spike_tiles=22`, `roughness_ratio_mean=1.1349`, `mae_mean=4.1478`, `wdl_anchor_mae=0.0` |

| Criterion | Evidence | Result |
|---|---|---|
| Identify source of 23/54 spike tiles | `diagnostic` in `output/tmp/t6-spike-suppression-2026-12-27.json` | PASS (22 WDL-inherent, 1 model-added) |
| `spike_tiles → 0` (model-added) | clamp `spike_limit=6.0` → 22 = WDL baseline | PASS |
| `roughness_ratio ≤ 1.2` without losing MAE gain | `residual_scale=0.6` → 1.135, MAE +0.008 yd | PASS (CPU EMA; GPU confirmation owed) |
| Early stopping / stronger Laplacian penalty | checkpoint history + sweep | RULED OUT |

Proof boundary: read-only evaluation of the landed checkpoint + focused tests. No new training,
GPU job, viewer, or real-client proof is claimed.
