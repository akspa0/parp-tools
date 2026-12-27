# Tier 1 Refiner Apply — Full 48-Tile CUDA Result & Roughness Diagnostic (2026-12-27)

**Operator run:** full 48-tile CUDA apply (`v325_tier1_apply_refiner.py --device cuda`) and `MinimapLab build-wdl` from [`tier1-refiner-apply-2026-12-27.md`](tier1-refiner-apply-2026-12-27.md:75). Raw metrics: [`output/tmp/tier1-refiner-apply-2026-12-27.json`](../../../output/tmp/tier1-refiner-apply-2026-12-27.json); per-tile diagnostic: [`output/tmp/tier1-roughness-diag-2026-12-27.json`](../../../output/tmp/tier1-roughness-diag-2026-12-27.json). Output: 48 `<x>_<y>/h_mcvt_pred.npy` folders under `output/tmp/tier1-refiner-heights-2026-12-27/` and `output/tmp/tier1-refiner-development.wdl`.

## Criterion → evidence

| Criterion | Threshold | Measured (48 tiles / 51 edges) | Result |
|---|---:|---:|---|
| Edge continuity ΔZ (operator-approved Q8 gate) | ≤ 2 yd | **0.0 yd** max/mean/median/p95/p99; all 48 `per_tile_max` = 0.0 | PASS |
| Model-added spike tiles | 0 | **0** (max Laplacian 3.4137 yd) | PASS |
| WDL anchor MAE | 0.0 | **0.0 yd** | PASS |
| Blank Minimap Exclusion | 0 fabricated tiles | 11 excluded, 48 written | PASS |
| Canonical corpus guard | `original_development` | `original_development` | PASS |
| Roughness ratio (implementation-added T6-style criterion) | ≤ 1.2 | **1.6597 mean / 1.0279 median / 6.0825 max** over 26 non-flat-reference tiles (22 flat excluded) | **FAIL** |

`gate_passed: false`, `gate_failures: ["roughness_ratio"]`. All 48 heights and the WDL were written.

## Roughness failure is a near-flat denominator artifact

Per-tile measurement over the 48 trestle/refined pairs shows all 7 tiles exceeding 1.2 have tiny trestle roughness denominators (0.0040–0.1367 yd) and tiny absolute added roughness (0.0208–0.1768 yd; max ΔZ ≤ 2.68 yd):

| Tile | Trestle roughness (yd) | Refined roughness (yd) | Ratio | Max ΔZ (yd) |
|---|---:|---:|---:|---:|
| `31_13` | 0.00405 | 0.02461 | 6.083 | 1.075 |
| `21_18` | 0.00915 | 0.04950 | 5.409 | 1.780 |
| `28_13` | 0.00579 | 0.02077 | 3.587 | 1.194 |
| `29_13` | 0.00755 | 0.02575 | 3.410 | 1.411 |
| `46_13` | 0.02992 | 0.07450 | 2.490 | 1.959 |
| `21_17` | 0.13673 | 0.17678 | 1.293 | 2.679 |
| `51_49` | 0.02346 | 0.02849 | 1.215 | 0.720 |

Corpus-wide absolute roughness is 0.2270 yd mean / 0.0252 yd median / 1.2805 yd max; 0 model-added spikes and max Laplacian 3.4137 yd. This is the same class of miscalibrated metric as T6's spike premise (22/23 flagged spikes were WDL-inherent): the ratio divides a small refiner residual by a near-flat harmonic trestle. The operator-approved Tier 1 gate (Q8, ΔZ ≤ 2 yd) passed exactly; the failing criterion was added by the implementation slice, not by the operator's decision.

**Decision owed (scope freeze §9):** whether to accept Tier 1 on its approved ΔZ ≤ 2 yd gate with the roughness ratio recorded as a diagnostic (recommended), or to amend the criterion to an absolute-roughness ceiling / stronger attenuation and re-run. No gate criterion changed in this receipt.

**Proof boundary:** operator GPU apply + read-only per-tile diagnostic. No viewer, visual, or real-client proof is claimed.
