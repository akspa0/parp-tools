# Amendment A3 (2026-12-27) — No-WDL Terrain Route: Gated WDL17 Prior with Fail-Closed Fallback

**Operator decision (Wayfinder T4, 3 grilling rounds, Q1–Q8 confirmed 2026-12-27).** This amendment resolves the route for the **649 development tiles that have a minimap but no real WDL** (out of 1,890 canonical minimap tiles in [`no-wdl-v1`](evidence/t5-canonical-benchmark-2026-12-27.md)), and records the acceptance gate and failure policy. Decision rationale is in [ADR 0002](../../docs/adr/0002-no-wdl-terrain-route.md); the decision map is [`wayfinder-no-wdl.md`](wayfinder-no-wdl.md).

## 1. Tier precedence (full 649-tile hole)

Precedence is evaluated in order; the **Blank Minimap Exclusion** is a cross-cutting override, not an additive third tier. Counts are from the frozen `no-wdl-v1` manifest (1,890 tiles; 1,241 real paired WDL; 649 without WDL; 107 blank minimaps, 38 of them without WDL).

| Order | Rule | Tiles | Method | Gate |
|---:|---|---:|---|---|
| 0 | **Blank Minimap Exclusion** (`luma_std < 0.01`) | 107 total / 38 no-WDL | Museum base + Spec 317 rebuild fallback; no fabricated relief | No minimap signal to invert |
| 1 | **Tier 1 — neighbor continuation** | 59 (48 non-blank) | Deterministic harmonic/Coons continuation from 1–3 cardinal real WDL neighbors → Trestle Residual refiner | Edge continuity ΔZ ≤ 2 yd; no separate model training |
| 2 | **Tier 2 — WDL17 Prior** | 590 (563 non-blank) | Minimap→WDL17 prior model with 3×3 tile neighborhood context trained on the 1,241 real paired tiles of `no-wdl-v1`; `suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)`; predicted trestle fed to the Trestle Residual refiner | Held-out WDL17 r ≥ 0.7 mean, MAE ≤ 25 yd on the frozen 4×4 spatial-block split, 0 model-added spike tiles, roughness ratio ≤ 1.2, exact WDL anchors where present, shuffled/wrong-tile controls \|r\| ≤ 0.05 |
| 2a | **PM4 Z anchor calibration** | 19 / 590 (3.2%) | MPRL / walkable MSUR / WMO `BoundsMinZ` absolute-Z calibration where anchors exist (MPRL MAE 1.816 yd on 4,918 XY-sampled residuals) | Calibration tier only; never a primary shape route |

## 2. Fail-closed policy

If the Tier 2 **WDL17 Prior** misses any part of the gate on `no-wdl-v1`, **stop Tier 2** and use Museum/rebuild fallback for the 563 non-blank zero-neighbor tiles (keeping PM4 Z calibration on anchor-rich tiles). No post-hoc gate relaxation and no shipping of a below-gate prior. Tier 1 neighbor-continuation implementation is deferred until the Tier 2 gate result is known.

## 3. Routes ruled out by measurement

| Route | Measured result | Verdict |
|---|---|---|
| DXT1 endpoint contrast as primary shape cue ([T1](evidence/t1-dxt1-endpoints-implementation-2026-12-27.md)) | 1,012 non-flat tiles: contrast mean \|r\| 0.302 vs luma 0.353; held-out ridge fusion −0.155 \|r\|; 35.3% sign flips | NO |
| Donor real ADT heights as trestle library ([T3](evidence/t3-donor-adt-heights-implementation-2026-12-27.md)) | 853 paired tiles: mean r −0.0023, shape r 0.0006, affine MAE 48.38 yd; ≥0.95 similarity bin +0.0119 | NO — the lineage match itself is wrong for height |
| PM4 Z anchors as primary route ([T2](evidence/t2-pm4-z-anchors-2026-12-27.md)) | 19/590 (3.2%) zero-neighbor tiles have ≥1 anchor | Calibration tier only |
| `development_synthesized_wdl.npz` as height prior ([hole measurement](evidence/no-wdl-hole-2026-12-27.md)) | r −0.0079, MAE 280.97 yd on 376 comparable tiles | Unusable; out of scope |
| Early stopping / stronger Laplacian penalty for spikes ([T6](evidence/t6-spike-suppression-2026-12-27.md)) | 22/23 flagged spikes are WDL-inherent; model adds 1; clamp+scale `suppress_spikes(6.0, 0.6)` → 0 model-added spikes, roughness 1.135, MAE +0.008 yd | Ruled out; post-hoc clamp+scale adopted |

## 4. Next bounded step and proof boundary

- **Agent slice (Q7):** implement the WDL17 Prior dataset from `no-wdl-v1` (1,241 paired tiles, 3×3 tile context), model, gate evaluation with shuffled/wrong-tile controls, CPU smoke and focused tests; prepare exact operator-owned GPU training commands.
- **Operator-owned:** GPU training run, MPQ harvests, viewer acceptance. Builds and unit tests never prove runtime, visual, FPS, audio or data accuracy (§9.2).
- **Canonical corpus:** `wow-viewer/test_data/original_development` only; BLP textures from client MPQs via `MpqArchiveCatalog`; no new datastores; no client-root loose `development` files.

## 5. Gate result (2026-12-27) — FAIL, fail-closed applied

The operator's 60-epoch CUDA run of the WDL17 Prior ([receipt](evidence/wdl17-prior-gate-result-2026-12-27.md)) failed four criteria on 210 held-out tiles: WDL17 r mean **−0.0496** (controls −0.0332 / −0.0393), MAE **124.32 yd**, model-added spikes **32**, roughness ratio **38,096.18**; WDL anchor MAE 0.0 and controls passed. **Tier 2 is stopped** and the fail-closed **Museum/rebuild fallback** applies to the 563 non-blank zero-neighbor tiles, keeping PM4 Z calibration on the 19 anchor-rich tiles. No post-hoc gate relaxation. Tier 1 neighbor-continuation implementation is now the remaining bounded route for the 59 tiles with cardinal WDL neighbors.

**Tier 1 PASS (2026-12-27):** [receipt](evidence/tier1-neighbor-continuation-2026-12-27.md). Coons + red-black SOR harmonic continuation over the 48 non-blank Tier 1 tiles (51 continuation-controlled cardinal edges) gives **ΔZ = 0.0 yd** max/mean/median/p95/p99 (gate ≤ 2 yd), harmonic residual max 0.0099996 yd, 11 blank-minimap Tier 1 tiles excluded, 48 finite 257×257 trestles written. Two pre-existing real-WDL corner seams on `03_01` (NW 60.0 yd, SW 11.0 yd) are corpus seams, not continuation error. Ready to feed the landed Trestle Residual refiner with `suppress_spikes(6.0, 0.6)`; no ADT/WDL write or viewer proof claimed.

**Tier 1 refiner apply CLI LANDED (2026-12-27):** [receipt](evidence/tier1-refiner-apply-2026-12-27.md). `v325_tier1_apply_refiner.py` applies the landed Trestle Residual EMA weights with a `sin²` edge-anchor window (zero slope at every 17×17 lattice node and border) + `suppress_spikes(6.0, 0.6)`, writing `<x>_<y>/h_mcvt_pred.npy` (257×257 `<f4`) for `MinimapLab build-wdl`. 2-tile CPU smoke: refined gate ΔZ 0.0 yd, 0 model-added spikes, roughness ratio 1.0036, anchor MAE 0.0; 6/6 tests, `ruff` clean, `--check` exit 0. Full 48-tile CUDA apply + `build-wdl` are operator-owned commands in the receipt. T6 GPU roughness confirmation also landed: 1.1364 ≤ 1.2 ([T6 receipt](evidence/t6-spike-suppression-2026-12-27.md:55)).

## 6. Operator scope call (2026-12-27) — full Museum/rebuild fallback for all 649 no-WDL tiles

After the full 48-tile CUDA apply ([result](evidence/tier1-refiner-apply-gate-2026-12-27.md)), the operator directed: **stop Tier 1 too and use Museum/rebuild fallback for all 649 no-WDL tiles.** Both Tier 1 and Tier 2 are stopped; no generated trestle, height NPZ, or WDL from this lane is integrated into the development map. `output/tmp/tier1-neighbor-trestles-2026-12-27/`, `output/tmp/tier1-refiner-heights-2026-12-27/`, and `output/tmp/tier1-refiner-development.wdl` are diagnostic artifacts only.

**One noted risk:** the 48 Tier 1 tiles had exact continuation-controlled edge continuity (ΔZ = 0.0 yd on all 51 edges) and 0 model-added spikes; the failing roughness-ratio criterion was traced to near-flat trestle denominators (0.004–0.137 yd) with ≤ 2.68 yd max ΔZ. Museum/rebuild fallback on those 48 tiles may not match the adjacent real WDL edges exactly. Operator scope call stands.
