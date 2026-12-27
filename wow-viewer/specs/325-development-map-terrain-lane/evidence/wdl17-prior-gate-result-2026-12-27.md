# Wayfinder T4 / Q7 — WDL17 Prior Gate Result: FAIL, Fail-Closed Applied (2026-12-27)

**Operator-owned 60-epoch CUDA run** of the exact command in [`wdl17-prior-implementation-2026-12-27.md`](wdl17-prior-implementation-2026-12-27.md:73). Raw output: [`output/tmp/wdl17-prior-gate-2026-12-27.json`](../../../output/tmp/wdl17-prior-gate-2026-12-27.json).

```json
{
  "benchmark_version": "no-wdl-v1",
  "canonical_corpus": "original_development",
  "device": "cuda",
  "amp": true,
  "smoke": false,
  "train_tiles": 962,
  "val_tiles": 210,
  "parameters": 88737,
  "epochs": 60,
  "gate_metrics": {
    "tile_count": 210,
    "wdl17_r_mean": -0.049622705590874686,
    "wdl17_r_median": -0.027958691088978953,
    "wdl17_mae_mean": 124.32386596316383,
    "wdl17_mae_median": 94.49496841430664,
    "roughness_ratio_mean": 38096.17724560299,
    "model_added_spike_tiles": 32,
    "wdl_anchor_mae": 0.0
  },
  "gate_controls": {
    "shuffled_control_r": -0.033193923475374185,
    "wrong_tile_control_r": -0.03932544451380233
  },
  "gate_diagnostics": {
    "wdl_inherent_spike_tiles": 112,
    "raw_model_added_spike_tiles": 0,
    "roughness_ratio_257_vs_mcvt_mean": 95.73644835086743,
    "roughness_ratio_257_vs_mcvt_tiles": 54,
    "suppress_spike_limit": 6.0,
    "suppress_residual_scale": 0.6
  },
  "gate_passed": false,
  "gate_failures": [
    "wdl17_r_mean",
    "wdl17_mae_mean",
    "model_added_spike_tiles",
    "roughness_ratio_mean"
  ],
  "fail_closed_action": "Museum/rebuild fallback (Tier 2 stopped)",
  "suppression": {
    "spike_limit": 6.0,
    "residual_scale": 0.6
  }
}
```

## Criterion → evidence

| Criterion | Threshold | Measured | Result |
|---|---:|---:|---|
| Held-out WDL17 r mean | ≥ 0.7 | −0.0496 (median −0.0280) | FAIL |
| Held-out WDL17 MAE mean | ≤ 25 yd | 124.32 yd (median 94.49 yd) | FAIL |
| Model-added spike tiles | 0 | 32 (raw 0) | FAIL |
| 17×17 roughness ratio mean | ≤ 1.2 | 38,096.18 | FAIL |
| WDL anchor MAE | 0.0 | 0.0 | PASS |
| Shuffled control \|r\| | ≤ 0.05 | 0.0332 | PASS |
| Wrong-tile control \|r\| | ≤ 0.05 | 0.0393 | PASS |

## Decision applied

**Tier 2 stopped; fail-closed Museum/rebuild fallback for the 563 non-blank zero-neighbor tiles**, keeping PM4 Z calibration on the 19 anchor-rich tiles and the cross-cutting Blank Minimap Exclusion (107 tiles / 38 no-WDL). No post-hoc gate relaxation, no below-gate prior shipped. This follows the operator-approved Q4 policy in [Amendment A3](../AMENDMENT-2026-12-27-no-wdl-route.md) and [ADR 0002](../../../docs/adr/0002-no-wdl-terrain-route.md).

The model's held-out correlation is indistinguishable from the shuffled/wrong-tile controls (−0.0496 vs −0.0332 / −0.0393) with 5× the MAE ceiling, so the minimap→WDL17 regression itself failed to learn the mapping; the gate decision does not depend on the two diagnostic anomalies below.

**Diagnostic anomalies (recorded once, not a basis to reopen the decision):**
1. `roughness_ratio_mean = 38,096` is the 17×17 `roughness_ratio(p17, t17)` capped at `1e6` per tile ([`wdl17_prior.py:543`](../../../data-harvester/src/harvester/v60/wdl17_prior.py:543)); ~8 of 210 held-out tiles have a near-flat real WDL17 denominator (`ref_rough < 1e-6`), which returns `inf` and dominates the mean. The 257×257 roughness vs `h_mcvt` diagnostic is 95.74 over 54 tiles — also far above 1.2, consistent with a failed prediction.
2. `model_added_spike_tiles = 32` while `raw_model_added_spike_tiles = 0`: the delivered path (`clamp_lattice_spikes` + `_ANCHOR_WINDOW` + `suppress_spikes`) introduces spikes that the raw bilinear upsample did not. Both are consequences of the uncorrelated prediction; no suppression tuning can rescue r = −0.0496 / MAE 124.32 yd.

**Proof boundary:** operator GPU gate run on the frozen `no-wdl-v1` split. No viewer, visual, or real-client proof is claimed.
