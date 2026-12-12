# Tasks: 315 — Donor Brush / Prefab Terrain Matcher

**Input**: [`plan.md`](plan.md) · [`spec.md`](spec.md) · [`data-model.md`](data-model.md) ·
[`contracts/cli.md`](contracts/cli.md) · [`research.md`](research.md)

**Tests**: requested — every phase carries focused `dotnet test` tasks; runtime/visual claims stay
operator-owned (§9.2 receipts).

## Phase 1 — Setup

- [ ] T001 Create `specs/315-donor-brush-matcher/evidence/` and the output root convention `output/exports/donor-brush-matcher/` documented in `contracts/cli.md`
- [ ] T002 [P] Add ledger determinism contract test skeleton in `tests/WowViewer.Core.Tests/DonorBrushMatcherTests.cs` (two-run byte-identical JSON, no timestamps — same contract as the T014a ledger)

## Phase 2 — Foundational (blocking prerequisites)

- [ ] T003 Implement `DonorSignalResolver` interface + file/MPQ implementation over the T014 inventory in `src/core/WowViewer.Core.IO/Maps/DonorSignalResolver.cs` (per [`data-model.md`](../315-donor-brush-matcher/data-model.md) `DonorSignalRecord`; Spec 313 reader plugs in behind the same interface later)
- [ ] T004 [P] Unit-test the resolver against the existing donor inventory fixtures in `tests/WowViewer.Core.Tests/DonorSignalResolverTests.cs` (heights, WDL anchors, MCLY ids for converted LK donors)
- [ ] T005 Extend `WdlCellMatcher` candidate enumeration with pluggable scoring in `src/core/WowViewer.Core.IO/Maps/WdlCellMatcher.cs` without changing T014a behavior (existing `WdlCellMatcherTests` must stay green)

## Phase 3 — US1: Operator runs a transform-aware corpus match sweep (P0–P2, P4)

**Goal**: the sweep finds matches under all 8 D4 transforms with Z-scale fit, at cell and section
granularity, ranked with optional MCLY signals; ledger + histogram emitted.

**Independent test**: run `brush-match` on the corpus; ledger validates against
`data-model.md` `CellMatch` field rules; two runs byte-identical; Stonetalon harness (S1) reports
`flipx` dominance with ≤1 yd anchor MAE; unique-match count ≥ T014a's 17,711 baseline (S2).

- [ ] T006 [US1] Implement Z-scale anchor fit (least squares over the 5 anchors, residual ≤0.5 yd, `zScale ∈ [0.25, 4]` per `data-model.md` `CellMatch.zScale`/`CellMatch.zOffset`) in `src/core/WowViewer.Core.IO/Maps/DonorBrushMatcher.cs`
- [ ] T007 [P] [US1] Unit-test the Z-scale fit (exact scale, scaled+mirrored fixture, rejection cases) in `tests/WowViewer.Core.Tests/DonorBrushMatcherTests.cs`
- [ ] T008 [US1] Implement the full-corpus sweep CLI `brush-match` per `contracts/cli.md` in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushMatchSupport.cs` (Program.cs wiring; `--sections cell|half|quarter`, `--texture-weight`, `--transform`)
- [ ] T009 [US1] Implement section windows (half/quarter-cell, same-parity vertices only per the spike-fix invariant in `data-model.md`) in `src/core/WowViewer.Core.IO/Maps/DonorSectionMatcher.cs`
- [ ] T010 [P] [US1] Unit-test section matching incl. one-source→many-rotated-targets fan-out detection (`CellMatch.section`/`CellMatch.donorSection`) in `tests/WowViewer.Core.Tests/DonorSectionMatcherTests.cs`
- [ ] T011 [US1] Implement MCLY/MCAL texture-signal scoring (Jaccard over texture ids + alpha-flag agreement, weight `--texture-weight` per `data-model.md` `CellMatch.textureScore`) in `src/core/WowViewer.Core.IO/Maps/DonorTextureSignal.cs`; converted monolithic LK donors only (T042 rule)
- [ ] T012 [US1] Emit `cell-matches.json` + `transform-histogram.json` with per-transform counts and the T014a-baseline comparator in the sweep output
- [ ] T013 [US1] P0 acceptance harness: Stonetalon↔Wetlands/Grim Batol region sweep; receipt with transform histogram + anchor MAE under `specs/315-donor-brush-matcher/evidence/p0-mirror-pair-*.md` (S1)
- [ ] T014 [US1] Full-corpus sweep run + receipt comparing unique counts per transform vs T014a's 17,711 (S2)

## Phase 4 — US2: Operator reviews and accepts matches; transfer + brush library (P3, P5)

**Goal**: accepted cell/section matches transfer through the proven review-gated writers with Z
scale applied; brushes grouped, persisted, re-appliable; all gates pass.

**Independent test**: `brush-group` then `brush-apply --accept` on a bounded tile set; outputs pass
`adt validate` 100%, `adt mcvt-dump` shows zero inner-zero signatures/non-finite, two-run SHA-256
identical (S3); re-applying an accepted brush to a clean target reproduces heights within the match
band (S4).

- [ ] T015 [US2] Implement brush grouping (connected components over agreeing source-region+transform+Z-scale with 0.0001 yd edge continuity per `data-model.md` `BrushInstance.edgeContinuity`) in `src/core/WowViewer.Core.IO/Maps/DonorBrushGrouper.cs`
- [ ] T016 [P] [US2] Unit-test grouping (promotion ≥2 chunks, over-grouping rejection on flat cells) in `tests/WowViewer.Core.Tests/DonorBrushGrouperTests.cs`
- [ ] T017 [US2] Implement `brush-group` CLI per `contracts/cli.md` emitting `brush-library.json` (`proposed` state) in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushGroupSupport.cs`
- [ ] T018 [US2] Implement `brush-apply` CLI with `--accept` review gate, Z-scale application in transfer, reusing `WdlCellTransfer`/`PatchTileTerrainFromHeight257` (no writer forks) in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs`
- [ ] T019 [US2] Wire the automatic gates into `brush-apply` (adt validate, adt mcvt-dump inner-zero/non-finite check, two-run SHA-256) with exit 1 + named file on failure
- [ ] T020 [US2] Implement brush re-application proof (S4): apply an accepted `BrushInstance` to a clean target and diff heights in `src/core/WowViewer.Core.IO/Maps/DonorBrushReplay.cs` + test
- [ ] T021 [US2] Bounded real run (≤16 tiles): group → review → apply → gates; receipt under `specs/315-donor-brush-matcher/evidence/p5-transfer-*.md`; lineage/atlas provenance rows extended per `data-model.md` (`BrushInstance.provenanceLevel`)

## Phase 5 — US3: Operator reconstructs a no-donor region (P6, P7)

**Goal**: unmatched blanks fill from the 0.5.3 zarr corpus first; fractal seed candidates are
opt-in, threshold-gated, heights-only.

**Independent test**: `brush-fill` resolves `absent` cells with provenance `corpus-fill` and passes
the same gates; `brush-fractal` emits candidates only, rejecting those above `--threshold-mae`, and
writes no ADT without review.

- [ ] T022 [US3] Implement `brush-fill` CLI resolving `absent` cells from the zarr corpus behind `--from-datastore` (Spec 313 reader; file fallback only for tests) per `contracts/cli.md` in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushFillSupport.cs`
- [ ] T023 [P] [US3] Unit-test fill provenance labelling (`corpus-fill`) and gate integration in `tests/WowViewer.Core.Tests/DonorBrushFillTests.cs`
- [ ] T024 [US3] Implement `brush-fractal` candidate fitting (fBm/ridged/domain-warp family, seed + params, reconstruction MAE vs WDL anchors + minimap luminance proxy per `data-model.md` `FractalCandidate`) in `src/core/WowViewer.Core.IO/Maps/DonorFractalFitter.cs`; heights-only, no liquid/objects/textures
- [ ] T025 [P] [US3] Unit-test the fitter (analytic plane/curvature reconstruction, threshold rejection) in `tests/WowViewer.Core.Tests/DonorFractalFitterTests.cs`
- [ ] T026 [US3] Bounded no-donor region run + receipt; candidates above threshold rejected, never fabricated

## Phase 6 — Polish & cross-cutting

- [ ] T027 Wire `--from-datastore` end-to-end once Spec 313's C# Zarr reader lands; re-run P1 sweep through the datastore and record throughput vs the file/MPQ path (S5) in `specs/315-donor-brush-matcher/evidence/`
- [ ] T028 [P] Update [`../STATUS.md`](../STATUS.md) and the Epic 311 row with 315 phase receipts as they land
- [ ] T029 Determinism audit: full two-run SHA-256 over ledger, library and transferred ADTs; receipt
- [ ] T030 Operator handoff: G5 viewer proof checklist for transferred tiles (operator-owned; never claimed from builds/tests)

## Dependencies

- T003–T005 block all user-story phases.
- US1 (T006–T014) blocks US2 transfer (T018 needs the ledger) and US3 fill (T022 needs `absent` rows).
- T015–T017 (grouping) depend on US1's ledger; T018–T021 depend on grouping for brush-level apply
  but cell-level apply can proceed after T014 review.
- T022 (fill) and T024–T025 (fractal) are independent of each other; T024 requires T022's
  coverage report to define no-donor regions.
- T027 blocks on the external Spec 313 reader milestone.

## Parallel execution examples

- Phase 2: T004 ∥ T005 (different files, both after T003).
- US1: T007 ∥ T009/T010 ∥ T011 (scoring, sections, texture signals are disjoint files).
- US2: T016 ∥ T017 after T015; T020 ∥ T021 after T018/T019.
- US3: T023 ∥ T025 after T022/T024 respectively.

## Implementation strategy

MVP = US1 (T006–T014): the transform- and Z-scale-aware sweep with the S1 mirror-pair proof
delivers operator value alone — bigger match coverage with zero transfer risk. US2 adds the
review-gated transfer and the brush library. US3 is last: corpus fill-in, then the opt-in fractal
lane. Every phase ends with a §9.2 receipt; no runtime/visual claims from builds/tests.
