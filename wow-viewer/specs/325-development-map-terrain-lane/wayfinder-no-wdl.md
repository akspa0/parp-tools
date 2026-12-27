# Wayfinder Map — Resolving the No-WDL Development Tiles

`wayfinder:map` · local-markdown tracker · charted 2026-12-27 · **charting only, no tickets resolved in this session**

## Destination

A validated, operator-approved decision on how to produce usable terrain for the **590 development tiles that have a minimap but no real WDL, no usable lineage WDL, and no WDL neighbor**, without losing any of the measured findings from Specs 324–328.

## Notes

- Canonical corpus is `wow-viewer/test_data/original_development` only; never loose `development` files inside a client root. BLP textures from client MPQs via `MpqArchiveCatalog`.
- Consult [`AGENTS.md`](../../../AGENTS.md), [`activeContext.md`](../../memory-bank/activeContext.md), [`no-wdl-hole-2026-12-27.md`](evidence/no-wdl-hole-2026-12-27.md), [`out-of-left-field-research-2026-12-27.md`](evidence/out-of-left-field-research-2026-12-27.md), and [`titi-upstream-delta-2026-12-27.md`](../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-27.md) at the start of every session.
- Binding: check Titi's PM4.md upstream at the start of every hour of PM4 work and every new PM4 task; record deltas under `specs/279-decode-pm4-format/evidence/`.
- Operator owns GPU training, MPQ harvests, and viewer proof. Agent produces decisions, implementations, and bounded read-only measurements.
- Never resolve more than one ticket per session (research tickets excepted).

## Decisions so far

- [T4 — No-WDL terrain route](AMENDMENT-2026-12-27-no-wdl-route.md) · [ADR 0002](../../../docs/adr/0002-no-wdl-terrain-route.md): gated **WDL17 Prior** for 590 zero-neighbor tiles, deterministic neighbor continuation for 59, cross-cutting Blank Minimap Exclusion, PM4 Z calibration on 19 anchor-rich tiles, fail-closed Museum/rebuild fallback. **Final outcome 2026-12-27:** Tier 2 gate FAILED (r −0.0496, MAE 124.32 yd); Tier 1 passed ΔZ ≤ 2 yd (0.0 yd on 51 edges) but its 48-tile refiner apply failed the implementation-added roughness-ratio criterion (1.6597 mean, 7 near-flat-denominator tiles). **Operator scope call: stop both tiers; Museum/rebuild fallback for all 649 no-WDL tiles.** No generated trestle/height/WDL integrated. [Tier 2 result](evidence/wdl17-prior-gate-result-2026-12-27.md) · [Tier 1 apply result](evidence/tier1-refiner-apply-gate-2026-12-27.md)
- [Why v7 beat Stage 2](evidence/v7-trestle-comparison-2026-12-27.md): v7 consumed the WDL trestle as input; trestle alone gives r = 0.9331 / MAE 5.23 yd on 266 authentic tiles. Stage 2 had no WDL.
- [Trestle residual works](evidence/no-wdl-hole-2026-12-27.md): 60-epoch GPU run MAE 4.1395 / 3.5128 yd (−1.09 / −1.21 yd vs trestle), r 0.9302, 23/54 spike tiles, roughness 1.716, WDL anchor MAE 0.351 yd.
- [No-WDL hole measured](evidence/no-wdl-hole-2026-12-27.md): 1,241 real WDL vs 1,890 minimap tiles → 649 without WDL, 590 with zero cardinal WDL neighbors; `development_synthesized_wdl.npz` is r = −0.0079 / MAE 280.97 yd (unusable); luma17↔WDL17 |r| = 0.3866 with tile-dependent sign inversion.
- [PM4 Z anchor measured](evidence/no-wdl-hole-2026-12-27.md): MPRR is not a height signal (r = −0.024 vs mesh), but PM4 WMO `BoundsMinZ` median vs terrain mean Z is r = +0.6334 (MAE 52 yd) over 70 tiles.
- [RDAH-Net framing confirmed](evidence/out-of-left-field-research-2026-12-27.md): 2026 remote-sensing SOTA independently converged on relative-depth prior + sparse absolute-height anchors + appearance-conditioned fusion — the same structure as our trestle residual model.
- [Authoritative factor export](evidence/authoritative-factor-export-2026-12-27.md): 292-tile true BLP-composite pack built from `original_development` + MPQ BLPs; `--no-curate` required.

## Not yet specified

None — no open decision tickets; the map is closed under the 2026-12-27 full-fallback scope call.

## Out of scope

- Reusing the old v7 trainer (`MultiChannelUNetV7`, 117M params, dirty targets) — operator ruled out.
- `development_synthesized_wdl.npz` as a height prior — measured unusable (r = −0.0079, MAE 280.97 yd).
- Client-root loose `development` files — canonical corpus rule.
- Generative hallucination of relief on blank/stale minimaps (26 tiles) — Museum/rebuild fallback instead.
- Integrating Tier 1 / Tier 2 generated trestles, height NPZs, or `tier1-refiner-development.wdl` — operator scope call 2026-12-27: Museum/rebuild fallback for all 649 no-WDL tiles; those outputs are diagnostic artifacts only.

## Decision tickets (frontier)

### T0 — FIRST: wire Titi's bit-exact PM4 placement math into M2 matching (`wayfinder:task`, **LANDED 2026-12-27**)

**Question:** `Pm4TitiPlacementMath.cs` (6/6 tests) implements the 2026-12-27 upstream rules but is not yet wired into `Pm4ModelMatcherCommand`, `Pm4PlacementMath`, or `Pm4MatchSupport`. Wire the float32 placement matrix, M2 corner-0 vs corner-1/2 addition order, `BakeScale`/`BakeScalePlusOne`, and MSCN dual summation + `MIN_CROSS` into the matching path; validate bit-exact against the upstream 48,999/48,999 tilted M2 corners and 22,849/22,889 WMO vertices. **This is first because reading PM4 right is prerequisite to matching objects properly, especially M2s.**

**Resolution:** [Receipt](evidence/t0-titi-placement-wiring-2026-12-27.md). Fixed the `BuildPlacementMatrix` component mapping and `BakeScalePlusOne`; added `ScaleOf` + stored/world placement helpers; wired `Pm4TitiPlacementAdapter` into all three `WowViewer.Tool.Inspect` M2/WMO matching supports (replacing duplicated `Matrix4x4` chains). `Pm4ModelMatcherCommand`/`Pm4PlacementMath` consume already-placed MSVT and needed no change; MSCN dual summation is implemented but not on the matching path. 13/13 focused tests, 6,174/6,174 tilted corners bit-exact vs an independent Titi-law oracle; 491/491 `Core.PM4.Tests`, 200/200 `MinimapLab.Tests`. Upstream corpus counts and real-tile `pm4 match` smoke remain operator-owned.

### T1 — Does the raw DXT1 endpoint field carry WDL signal that decoded RGB loses? (`wayfinder:research`, **RESOLVED 2026-12-27 — NO**)

**Question:** Extract raw mip-0 DXT1 blocks via `Dxt1TileCodec.ExtractRawDxt1Blocks` for the 1,241 paired `original_development` tiles; build the 64×64 endpoint-pair field (c0, c1 RGB565, endpoint contrast, index entropy) and measure correlation with the 17×17 WDL lattice against the grayscale luma17 baseline (|r| = 0.3866). Does endpoint contrast improve |r| or resolve the sign inversion?

**Answer:** [Receipt](evidence/t1-dxt1-endpoints-implementation-2026-12-27.md). **NO.** All 1,241 paired minimaps are `BLP2/DXTC/alpha0/256x256/0mip/noalpha` (DXT1, `alphaDepth=0`); 1,012 non-flat tiles measured. Endpoint contrast mean \|r\| = 0.302 vs luma baseline 0.353, degrades held-out ridge fusion by −0.155 \|r\|, and does not resolve the sign inversion (35.3% sign flips on strong-luma tiles). Index entropy is mildly complementary (mean r +0.220, +0.013 fusion gain) but far below the 0.7 gate. DXT1 endpoints ruled out as a primary shape route for T4.
**Blocks:** T4.

### T2 — How many absolute-Z anchors do PM4 MSCN polygons + MPRL/WMO Z provide for no-WDL tiles? (`wayfinder:research`, **RESOLVED 2026-12-27**)

**Question:** Using Titi's 2026-12-27 bit-exact placement and MSCN polygon rules, extract walkable-surface Z and WMO `BoundsMinZ` for the 590 no-WDL tiles. How many tiles get ≥1, ≥3, ≥10 anchors, and what is the anchor-to-terrain-Z residual distribution on the 25+ paired calibration tiles?

**Answer:** [Findings](evidence/t2-pm4-z-anchors-2026-12-27.md). MPRL is a high-precision absolute-Z anchor (**4,918 XY-sampled residuals, MAE 1.816 yd**, median +0.179 yd, P10 −2.571 / P90 +2.062); walkable MSUR surfaces sit above terrain (median +7.12 WMO / +5.01 M2 yd, MAE ~16.3 yd). But combined anchors cover only **19/590 (3.2%)** of the zero-neighbor no-WDL tiles (17 with ≥10). PM4 is a calibration tier for anchor-rich tiles, not a primary route for the 590-tile hole. Implemented `inspect pm4 z-anchors` + `Pm4ZAnchorProbe` (16/16 focused tests).
**Blocks:** T4.

### T3 — Can donor real ADT heights from the minimap-similarity ledger serve as a trestle library? (`wayfinder:research`, **RESOLVED 2026-12-27 — NO, match itself wrong**)

**Question:** The lineage ledger matched development minimaps to 3.0.1 Northrend tiles at similarity ≥ 0.85, but the transferred WDL was uncorrelated (r = −0.0079). Read the *matched donors' real ADT heights* from the 3.0.1 MPQs via `MpqArchiveCatalog` and measure their correlation with real `h_wdl_257` on the paired tiles. Is the match visually valid but the WDL transfer buggy, or is the match itself wrong?

**Answer:** [Receipt](evidence/t3-donor-adt-heights-implementation-2026-12-27.md). **The match itself is wrong** for terrain height. 2,035/2,035 donor heights extracted from 160 unique 3.0.1.8303 Northrend ADTs; 853 paired tiles measured. Donor real ADT17 vs real WDL17: mean r = **−0.0023**, shape r = 0.0006, affine MAE 48.38 yd, raw MAE 533.39 yd, Z offset +369.81 yd; controls shuffled −0.0130 / wrong-donor −0.0116. Even the ≥0.95 similarity bin (n=385) gives mean r +0.0119. Reproduces the earlier synthesized-WDL r = −0.0079 with real donor heights, ruling out a WDL-transfer bug. Donor real ADT heights cannot serve as a trestle library.
**Blocks:** T4.

### T4 — Which route resolves the 590 no-WDL tiles, and at what acceptance gate? (`wayfinder:grilling`, HITL, **RESOLVED 2026-12-27**)

**Question:** With T1–T3 and the shared benchmark T5 in hand, choose the primary route (minimap→WDL17 prior with 3×3 context / DXT1 endpoints / PM4 Z anchors / donor trestle library / mixture), define the held-out gate (WDL17 r, MAE, spike count), and record the decision as a dated amendment + ADR.

**Resolution:** [Amendment A3](AMENDMENT-2026-12-27-no-wdl-route.md) · [ADR 0002](../../../docs/adr/0002-no-wdl-terrain-route.md). Three grilling rounds (Q1–Q8) confirmed: **WDL17 Prior** with 3×3 tile context + `suppress_spikes(6.0, 0.6)` for the 590 zero-neighbor tiles; deterministic neighbor continuation (ΔZ ≤ 2 yd) for 59; cross-cutting **Blank Minimap Exclusion** (`luma_std < 0.01`, 107 tiles / 38 no-WDL); PM4 Z calibration on 19 anchor-rich tiles; **fail-closed** Museum/rebuild fallback if the gate is missed. Gate on frozen `no-wdl-v1`: held-out WDL17 r ≥ 0.7 mean, MAE ≤ 25 yd, 0 model-added spikes, roughness ≤ 1.2, exact WDL anchors, shuffled/wrong-tile controls |r| ≤ 0.05. Implementation landed ([receipt](evidence/wdl17-prior-implementation-2026-12-27.md)); operator 60-epoch CUDA gate run **FAILED** ([result](evidence/wdl17-prior-gate-result-2026-12-27.md): r −0.0496, MAE 124.32 yd, 32 model-added spikes, roughness 38,096.18) → **Tier 2 stopped, Museum/rebuild fallback applied**. Tier 1 neighbor continuation is the remaining bounded route for the 59 tiles with cardinal WDL neighbors.
### T5 — Build a canonical paired benchmark for all no-WDL candidates (`wayfinder:task`, **LANDED 2026-12-27**)

**Question:** Freeze a 4×4 spatial-block train/val split over the 1,241 real paired tiles plus a pseudo-WDL evaluation set derived from the 266 real `h_mcvt` tiles, with a manifest of PM4 Z anchors and DXT1 endpoint files, so T1–T4 compare on identical data.

**Resolution:** [Receipt](evidence/t5-canonical-benchmark-2026-12-27.md). Frozen `no-wdl-v1` at `output/minimap-lab/benchmarks/no-wdl-v1/`: 1,890 canonical tiles, 19 val blocks (1,657 train / 233 val), exact 212/54 parity on the 266 non-flat `h_mcvt` split anchor, 1,241 paired WDL, 266 pseudo-WDL eval, 611 no-WDL targets (48 tier-1 / 563 tier-2), 107 blank minimaps. Includes verbatim T2 `pm4_z_anchors.json` and a 1,241-path `dxt1_endpoints.manifest.json` (`pending_t1`). 6/6 focused tests, `ruff` clean, `--check` exit 0. T1 must write its endpoint fields to the frozen paths; T4 is now unblocked by T5.

**Blocks:** T4.

### T6 — Suppress spikes in the landed trestle residual model (`wayfinder:task`, **RESOLVED 2026-12-27**)

**Question:** The 60-epoch model beats the trestle by 1.09 yd MAE but leaves 23/54 spike tiles and roughness 1.716. Determine whether stronger Laplacian penalty, post-hoc spike clamp, or early stopping drives `spike_tiles → 0` and `roughness_ratio ≤ 1.2` without losing the MAE gain.

**Resolution:** [Receipt](evidence/t6-spike-suppression-2026-12-27.md). **Premise mismeasured:** 22/23 flagged spike tiles are WDL-trestle-inherent (`laplacian_max_abs(wdl) > 25` on 22/54, max 131.6 yd) and 45/54 GT tiles exceed the same limit; the model adds only **1** spike tile. Early stopping (22–24 spikes, roughness 1.63–1.73 across epochs 10–60) and stronger Laplacian penalty are ruled out. `suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)` removes the 1 model-added spike, gives roughness **1.135 ≤ 1.2**, MAE 4.1478 (+0.008 yd), r 0.9334, exact WDL anchors. CPU EMA inference; GPU roughness confirmation operator-owned.
**Blocks:** T4 (a no-WDL trestle must be spike-free before it can be trusted).
