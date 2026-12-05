# Progress — wow-viewer

Newest first, one compact entry per phase. Older detail:
[`archive/2026-12-05-pre-harness-consolidation-progress.md`](archive/2026-12-05-pre-harness-consolidation-progress.md)
and earlier dated files in `archive/`.

## 2026-12-05 — Harness consolidation

Rewrote root `AGENTS.md` as a lean router with OpenRouter DeepSeek sub-agent defaults; added detail docs under `docs/agent/`; archived 31 completed specs; adopted weekly reconciliation. No runtime proof claimed.

## 2026-12-05 — Spec 305 A3 / A2 fixes

Titi-derived MPRL contact refinement (±1.6 yd) re-exported `a2-output/`; 6/6 focused tests. Fixed A2 chunk positions (256/256 match donor within 0.01 yd) and chunk seams (2 seam regressions, 2,160 seams each). Receipts: `amendment-a3-receipt.md`, `amendment-a2-chunk-position-fix.md`, `amendment-a2-seam-fix.md`.

## 2026-12-05 — Spec 305 A2 / A1 / US1–US3

PM4 → LK ADT/WDT/WDL folder exporter (4 real tiles, 2 patched/2 inferred); translucent overlay + deterministic MPRR refiner; source/topology, field hypotheses and M2 footprint services with real fixtures. Focused tests 11/11, 3/3, 4/4; builds 0 errors. Receipts in `specs/305-pm4-investigation-regeneration/evidence/`.

## 2026-12-05 — Spec 304 Phase 4E / 4D / 4C follow-ups

Independent PM4 Terrain load/draw pass (37,120 ADT vertex heights matched); Scene Maintenance hitch moved to load worker (2.21 ms publish); memory-leak and terrain-path regressions fixed; WL* world-alignment regression fixed; MPRR terrain reconstruction + complete ADT export (280/280 tiles). Builds 0 errors; focused suites pass. T073 live proof still owed. Receipts in `specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/`.

## 2026-12-05 — Spec 304 Phases 0–3

Read-only PM4/WL* forensic probes (616 PM4, 70 WL*); gate MET (M2 containment 98.37%/100%, W1 100% vs 5.77% shuffled). Phase 1: `MprrBlock16` quadtree parser, canonical `WlFileDocument`, byte-exact `WlFileWriter` (70/70), LIT v2 fixes. Phase 2: PD4 routing, MSLK/MPRL joins, wall geometry isolation. Phase 3: WoW-aligned WL*, weld/unweld editor, 51/60 ADT overlap. Receipts in the spec's `evidence/`.

## 2026-12-04 — Documentation sync

Rewrote `docs/wowdev-wiki/` drafts with wowdev.wiki citations and standalone rendering pipelines; synced READMEs, CLI docs, USERGUIDE and `specs/STATUS.md` to v0.7.1.

## 2026-11-30 — v0.7.1 hotfix

Fixed standalone startup `STATUS_STACK_OVERFLOW` in `SqlSpawnStreamingService` ↔ `EnsureDatasetRootConfigured` recursion; 11/11 regression tests; isolated-directory launch verified; release published.

## 2026-11-28 — Spec 275 CASC/streaming

Two-lane prefetch, in-flight read coalescing, O(1) MAID continent resolution, off-thread M2/WMO decode and shared DXT WMO materials. 27/27 focused tests; receipt in spec evidence.

## 2026-11-27 — v0.7.0 UI refactor + Spec 286 U3/U4

Action-rail/workspace routing restored; `Esc`/`I`/`P` fixes; contextual selection header and shared category palette; gossip/quest flavor restored; UI reference 194/194. Receipt in `specs/286-view-controls-userguide/evidence/`.

## 2026-11-05 to 2026-11-09 — Specs 292–303

PM4 shape library, pairing harvester, telemetry/GLB export, map-wide propagation, whole-object assembly, cross-tile MSCN/MSPV stitching, semantic colors and null-safety fix. All complete with receipts; specs archived 2026-12-05.
