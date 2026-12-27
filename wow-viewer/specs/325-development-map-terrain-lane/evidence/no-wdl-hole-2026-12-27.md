# Trestle Residual Result & The No-WDL Hole — 2026-12-27

## 1. Trestle residual model works on MAE (operator GPU run, 60 epochs)

`v325_trestle_residual.py --epochs 60 --batch-size 8 --device cuda` (212 train / 54 val, 4×4 leak-free split, 4,698,387 params, AMP bf16, EMA, cosine, Laplacian penalty):

| Metric | WDL trestle alone | Trestle residual (epoch 60) | Delta |
|---|---:|---:|---:|
| MAE mean (yd) | 5.2282 | **4.1395** | **−1.0887** |
| MAE median (yd) | 4.7214 | **3.5128** | **−1.2086** |
| r mean | 0.9331 | 0.9302 | −0.0029 |
| r median | 0.9756 | 0.9710 | −0.0046 |
| spike tiles | 0 | 23 / 54 | needs suppression |
| roughness ratio | 1.0 | 1.7157 | needs suppression |
| WDL anchor MAE (yd) | 0.0 | 0.3515 | small |

Train loss 9.784 vs val 13.650 (overfitting gap). **Verdict: the v7 principle transfers — the residual model beats the trestle by ~1.1 yd MAE.** Remaining work: stronger Laplacian penalty / post-hoc spike clamp to drive `spike_tiles` and `roughness_ratio` toward 0 / 1.0, plus regularization for the train/val gap.

## 2. The no-WDL hole — measured, not assumed

| Measurement | Result |
|---|---|
| Real WDL tiles in `dev-guide-packs/development` (`h_wdl_257.npy`) | **1,241** |
| Minimap tiles (`i_real.png`) | **1,890** |
| Minimap tiles with **no real WDL** | **649** |
| Of those 649, cardinal WDL neighbors = 0 / 1 / 2 / 3 / 4 | **590 / 56 / 2 / 1 / 0** |
| `development_synthesized_wdl.npz` (2,035 lineage-transferred tiles, similarity ≥ 0.85) vs real WDL on 376 comparable tiles | **r = −0.0079, MAE = 280.97 yd** → **unusable as a height prior** |
| Grayscale luma17 vs real WDL17 on 1,033 tiles | \|r\| mean **0.3866**, median 0.3589; 32.9% \|r\| > 0.5, 15.4% \|r\| > 0.7; sign predominantly **negative** (26.4% r < −0.5 vs 6.5% r > 0.5) |

The lineage-synthesized WDL that we assumed covered 2,035 tiles is uncorrelated with real WDL — the minimap-similarity match selected the wrong terrain/Z frame. Neighbor-WDL continuation can cover only 59/649 no-WDL tiles (9%). **590 tiles have neither real WDL, usable lineage WDL, nor a WDL neighbor.** This is the big hole.

The luma↔WDL signal is real on a substantial subset (|r| > 0.5 on 33% of tiles) but has a **tile-dependent sign** — consistent with the operator's red↔blue inverted normal observation and different bake sessions/lights. A model with spatial context can learn the sign from neighboring tiles.

## 2b. PM4 / MPRR / MPRL as a Z anchor (operator hypothesis, measured)

Operator suggested PM4 MPRR + MPRL object Z placements imply relative Z for ghost tiles. Measured on the authentic corpus:

- **MPRR cell types are not a terrain-height signal** ([Spec 324 US7 receipt](../324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)): MPRR steep vs ADT terrain mesh `r = −0.0240`, vs MCNR normal Z `r = −0.0290`, vs minimap gradient `r = +0.1771` (shuffled 0.0001, wrong-tile 0.0159); MPRR object-covered vs `_obj0` placements `frac = 0.0342` vs shuffled `0.0473`. MPRR is a navmesh classification, not a heightmap.
- **MPRL / WMO Z placements ARE a coarse tile-level Z anchor.** From `dev-pm4-placements.json` (546 PM4-derived WMO placements over 70 tiles), on the 25 tiles with paired `h_mcvt.npy`: median `BoundsMinZ` vs tile terrain mean Z **r = +0.6334** (MAE 52.03 yd); median `PositionZ` vs terrain mean Z **r = +0.6170** (MAE 51.37 yd). Corpus-wide `MPRL Z − terrain Z` medianAbs = 24.72 yd ([Spec 324 US3](../324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)).

Verdict: not straws — PM4 WMO Z pins the **absolute Z ballpark** for 70 ghost/no-ADT tiles (mean Z within ~50 yd), while minimap luma/gradient carries **shape** (|r| = 0.387 with tile-dependent sign). Together they are a two-anchor prior for a subset of no-WDL tiles, not a full heightmap source.

## 3. Concrete three-tier plan for no-WDL tiles

| Tier | Tiles | Method | Gate |
|---|---:|---|---|
| 1 | 59 | Neighbor-WDL harmonic/Coons continuation from 1–3 cardinal real WDL neighbors → feed trestle residual model | Edge continuity ΔZ ≤ 2 yd |
| 2 | 590 | **Minimap → WDL17 prior model** trained on the 1,241 real paired tiles: grayscale luma + sign-invariant gradient magnitude + 3×3 tile neighborhood context (learns the sign inversion), plus PM4 WMO `BoundsMinZ` mean-Z anchor where available (70 tiles, r = +0.6334); feed predicted trestle into the residual model | Held-out WDL17 r ≥ 0.7, MAE ≤ 25 yd on spatial-block split |
| 3 | 13 blank + 13 stale minimaps | Museum base + Spec 317 rebuild fallback (no minimap signal to invert) | No fabricated relief |

Tier 2 is the "Stage A" from [`specs/archived/103-image-only-reconstruction/plan.md`](../../archived/103-image-only-reconstruction/plan.md:119) and Spec 121's "minimap-to-WDL prior model", now with the authentic `original_development` paired supervision (1,241 tiles) that was missing then.

## 4. Immediate next bounded steps

1. **Spike suppression on the landed trestle residual model** (agent-doable): raise Laplacian penalty weight, add post-hoc spike clamp, evaluate on the 54 held-out tiles; target `spike_tiles = 0`, `roughness_ratio ≤ 1.2`, MAE ≤ 4.14 yd.
2. **Tier 1 neighbor-WDL continuation** (agent-doable): implement + test on the 59 tiles with real WDL neighbors.
3. **Tier 2 minimap→WDL17 prior model** (agent-doable implementation + operator-owned GPU run): dataset from `dev-guide-packs/development` (strict `original_development` guard), small U-Net/MLP with 3×3 tile context, held-out spatial-block gate r ≥ 0.7 / MAE ≤ 25 yd.

Proof boundary: read-only measurements + operator GPU training output. No viewer proof.
