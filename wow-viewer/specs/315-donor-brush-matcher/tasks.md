# Tasks: 315 — Donor Brush / Prefab Terrain Matcher

**Input**: [`plan.md`](plan.md) · [`spec.md`](spec.md) · [`data-model.md`](data-model.md) ·
[`contracts/cli.md`](contracts/cli.md) · [`research.md`](research.md)

**Tests**: requested — every phase carries focused `dotnet test` tasks; runtime/visual claims stay
operator-owned (§9.2 receipts).

## Phase 1 — Setup

- [x] T001 Create `specs/315-donor-brush-matcher/evidence/` and the output root convention `output/exports/donor-brush-matcher/` documented in `contracts/cli.md`
- [x] T002 [P] Add ledger determinism contract test skeleton in `tests/WowViewer.Core.Tests/DonorBrushMatcherTests.cs` (two-run byte-identical JSON, no timestamps — same contract as the T014a ledger)

## Phase 2 — Foundational (blocking prerequisites)

- [x] T003 Implement `DonorSignalResolver` interface + file/MPQ implementation over the T014 inventory in `src/core/WowViewer.Core.IO/Maps/DonorSignalResolver.cs` (per [`data-model.md`](../315-donor-brush-matcher/data-model.md) `DonorSignalRecord`; Spec 313 reader plugs in behind the same interface later)
- [x] T004 [P] Unit-test the resolver against the existing donor inventory fixtures in `tests/WowViewer.Core.Tests/DonorSignalResolverTests.cs` (heights, WDL anchors, MCLY ids for converted LK donors)
- [x] T005 Extend `WdlCellMatcher` candidate enumeration with pluggable scoring in `src/core/WowViewer.Core.IO/Maps/WdlCellMatcher.cs` without changing T014a behavior (existing `WdlCellMatcherTests` must stay green)

**Phase 1–2 receipt (2026-12-12):** `dotnet build WowViewer.slnx -c Debug` exit 0, 0 errors; focused `dotnet test` filter `DonorBrushMatcher|DonorSignalResolver|WdlCellMatcher` → 23 passed / 0 failed. Files: `evidence/README.md`, `contracts/cli.md`, `DonorBrushMatcherTests.cs`, `DonorSignalResolver.cs`, `DonorSignalResolverTests.cs`, `WdlCellMatcher.cs`, `WdlCellMatcherTests.cs`. T004's MCLY-id fixture is deferred with the MCLY lane (T011); the resolver seam and height/WDL-anchor tests landed.

## Phase 3 — US1: Operator runs a transform-aware corpus match sweep (P0–P2, P4)

**Goal**: the sweep finds matches under all 8 D4 transforms with Z-scale fit, at cell and section
granularity, ranked with optional MCLY signals; ledger + histogram emitted.

**Independent test**: run `brush-match` on the corpus; ledger validates against
`data-model.md` `CellMatch` field rules; two runs byte-identical; Stonetalon harness (S1) reports
`flipx` dominance with ≤1 yd anchor MAE; unique-match count ≥ T014a's 17,711 baseline (S2).

- [x] T006 [US1] Implement Z-scale anchor fit (least squares over the 5 anchors, residual ≤0.5 yd, `zScale ∈ [0.25, 4]` per `data-model.md` `CellMatch.zScale`/`CellMatch.zOffset`) in `src/core/WowViewer.Core.IO/Maps/DonorBrushMatcher.cs`
- [x] T007 [P] [US1] Unit-test the Z-scale fit (exact scale, scaled+mirrored fixture, rejection cases) in `tests/WowViewer.Core.Tests/DonorBrushMatcherTests.cs`
- [x] T008 [US1] Implement the full-corpus sweep CLI `brush-match` per `contracts/cli.md` in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushMatchSupport.cs` (Program.cs wiring; `--sections cell|half|quarter`, `--texture-weight`, `--transform`)
- [x] T009 [US1] Implement section windows (half/quarter-cell, same-parity vertices only per the spike-fix invariant in `data-model.md`) in `src/core/WowViewer.Core.IO/Maps/DonorSectionMatcher.cs`
- [x] T010 [P] [US1] Unit-test section matching incl. one-source→many-rotated-targets fan-out detection (`CellMatch.section`/`CellMatch.donorSection`) in `tests/WowViewer.Core.Tests/DonorSectionMatcherTests.cs`
- [x] T011 [US1] Implement MCLY/MCAL texture-signal scoring (Jaccard over texture ids + alpha-flag agreement, weight `--texture-weight` per `data-model.md` `CellMatch.textureScore`) in `src/core/WowViewer.Core.IO/Maps/DonorTextureSignal.cs`; converted monolithic LK donors only (T042 rule)
- [x] T012 [US1] Emit `cell-matches.json` + `transform-histogram.json` with per-transform counts and the T014a-baseline comparator in the sweep output
- [x] T013 [US1] P0 acceptance harness: Stonetalon↔Wetlands/Grim Batol region sweep; receipt with transform histogram + anchor MAE under `specs/315-donor-brush-matcher/evidence/p0-mirror-pair-*.md` (S1)
- [x] T014 [US1] Full-corpus sweep run + receipt comparing unique counts per transform vs T014a's 17,711 (S2)

**Phase 3 / US1 receipt (2026-12-12):** [`p0-mirror-pair-2026-12-12.md`](evidence/p0-mirror-pair-2026-12-12.md) (S1) and [`full-corpus-sweep-2026-12-12.md`](evidence/full-corpus-sweep-2026-12-12.md) (S2). Build exit 0; focused tests 40/40; two-run SHA-256 identical. T011's scoring function is implemented and unit-tested but MCLY/MCAL decoding is not wired, so `textureScore` is `null` on real rows — the T042-converted donor decode is a later slice.

## Next bounded slice — US2 (operator-selected 2026-12-12)

**Goal:** prove the pipeline end to end on a bounded tile set: group matches into brushes, use
neighbour agreement to disambiguate, transfer through the review-gated writers with Z-scale, and
pass `adt validate` + `adt mcvt-dump` + two-run SHA-256. This is the first slice that writes real
ADTs; it attacks the 79,606 ambiguous cells rather than only the 24,053 unique ones.

**Bounded tile set (8 tiles with a base ADT and high unique coverage):**
`50_14, 26_35, 28_38, 35_21, 2_0, 41_46, 36_21, 27_50` (161/136/123/122/104/98/95/92 unique
matches respectively). The S1 mirror pair is proven separately in
[`evidence/p0-mirror-pair-2026-12-12.md`](evidence/p0-mirror-pair-2026-12-12.md); its flipx matches
are sparse per tile (≤6), so the transfer proof uses the highest-coverage base tiles instead.

**Step 1 — grouping + disambiguation (T015–T017):**
- Extend `brush-match` with `--tiles <tx_ty,...>` (bounded sweep) and `--emit-candidates <n>`
  (top-N candidates per ambiguous row, so the grouper can disambiguate).
- `DonorBrushGrouper`: connected components over rows agreeing on (donorMap, donorTile, transform,
  zScale within tolerance) with edge continuity ≤0.0001 yd; promote groups spanning ≥2 chunks to
  `BrushInstance`; disambiguate an ambiguous cell when its candidate set contains the brush's
  (donor, transform, zScale).
- `brush-group` CLI emits `brush-library.json` (`proposed`) and stamps `brushId` on ledger rows.
- Tests: promotion ≥2 chunks, over-grouping rejection on flat cells, disambiguation.

**Step 2 — transfer + gates (T018–T021):**
- `OriginalDonorReview.Resolve(CellCandidate)` overload: D4 transform + `zScale·donor + zOffset`.
- `DonorBrushTransfer`: write accepted matches into base ADTs via `AdtTerrainWriter.ApplyHeightmap`,
  reusing the edge-conflict logic; no writer forks.
- `brush-apply` CLI with `--accept` review gate; automatic `adt validate`, `adt mcvt-dump`
  (zero inner-zero/non-finite), two-run SHA-256; exit 1 + named file on failure.
- Bounded real run on the 8 tiles; receipt under `evidence/p5-transfer-*.md`; provenance rows
  extended per `data-model.md`.

**Step 2 status (2026-12-12, COMPLETE):** the paused handoff's single failing test was a fixture defect — each chunk's 145 vertices were built independently, so shared chunk edges disagreed and re-sampling rewrote a non-target chunk. Rebuilt from one consistent global lattice; the production path was correct. Bounded 8-tile run + gates passed; receipt [`evidence/p5-transfer-2026-12-12.md`](evidence/p5-transfer-2026-12-12.md). Focused tests 58/58. Handoff retained as history: [`output/tmp/handoffs/2026-12-12-spec315-us2-step2-paused.md`](../../output/tmp/handoffs/2026-12-12-spec315-us2-step2-paused.md).

**Deferred:** MCLY/MCAL decode (texture disambiguation), `--from-datastore` (Spec 313),
full-corpus transfer. The fractal lane landed in Phase 5 (T024–T026). See
[`adr-315-brush-matching-2026-12-12.md`](../../docs/architecture/adr-315-brush-matching-2026-12-12.md).

## Phase 4 — US2: Operator reviews and accepts matches; transfer + brush library (P3, P5)

**Goal**: accepted cell/section matches transfer through the proven review-gated writers with Z
scale applied; brushes grouped, persisted, re-appliable; all gates pass.

**Independent test**: `brush-group` then `brush-apply --accept` on a bounded tile set; outputs pass
`adt validate` 100%, `adt mcvt-dump` shows zero inner-zero signatures/non-finite, two-run SHA-256
identical (S3); re-applying an accepted brush to a clean target reproduces heights within the match
band (S4).

- [x] T015 [US2] Implement brush grouping (connected components over agreeing source-region+transform+Z-scale with 0.0001 yd edge continuity per `data-model.md` `BrushInstance.edgeContinuity`) in `src/core/WowViewer.Core.IO/Maps/DonorBrushGrouper.cs`
- [x] T016 [P] [US2] Unit-test grouping (promotion ≥2 chunks, over-grouping rejection on flat cells) in `tests/WowViewer.Core.Tests/DonorBrushGrouperTests.cs`
- [x] T017 [US2] Implement `brush-group` CLI per `contracts/cli.md` emitting `brush-library.json` (`proposed` state) in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushGroupSupport.cs`
- [x] T018 [US2] Implement `brush-apply` CLI with `--accept` review gate, Z-scale application in transfer, reusing `WdlCellTransfer`/`PatchTileTerrainFromHeight257` (no writer forks) in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs`
- [x] T019 [US2] Wire the automatic gates into `brush-apply` (adt validate, adt mcvt-dump inner-zero/non-finite check, two-run SHA-256) with exit 1 + named file on failure
- [x] T020 [US2] Implement brush re-application proof (S4): apply an accepted `BrushInstance` to a clean target and diff heights in `src/core/WowViewer.Core.IO/Maps/DonorBrushReplay.cs` + test
- [x] T021 [US2] Bounded real run (≤16 tiles): group → review → apply → gates; receipt under `specs/315-donor-brush-matcher/evidence/p5-transfer-*.md`; lineage/atlas provenance rows extended per `data-model.md` (`BrushInstance.provenanceLevel`)

**Phase 4 / US2 receipt (2026-12-12):** [`p5-transfer-2026-12-12.md`](evidence/p5-transfer-2026-12-12.md). Bounded 8-tile run: 32 brushes / 949 members / 85 disambiguated; 945 matches written; validate 8/8; mcvt newInnerZero=0 (62 pre-existing base inner-zero preserved); determinism 10/10 identical; 5/8 tiles changed. Build 0 errors; focused tests 58/58. T020's S4 proof is unit-level (clean-target replay); corpus-level replay and lineage/atlas provenance rows remain open. Operator G5 viewer proof owed.

**Phase 4 amendment (2026-12-12) — non-vacuous no-ADT transfer proof.** The US2 8-tile run used tiles that all already had real development ADTs, so it proved the writer, not that matching recovers missing terrain. This amendment adds `brush-apply --tiles` and `--blank-missing` (blank LK base via `BlankAdtFactory.CreateBlank` + `LkAdtWriter.Build`, never silent) and runs 10 tiles with **no base ADT at all** (`36_20, 38_42, 15_38, 22_20, 35_20, 41_41, 26_36, 27_36, 35_43, 36_19`; 2,169 unique / 16 non-identity matches). Result: 25 brushes / 2,206 members / 59 disambiguated; **2,196 matches written**, 26 edge-conflict skips; every tile non-flat (span 279.278–1188.212 yd, blank baseline 0.000 yd); 3 written non-identity matches (`flipx` 2, `rot90` 1); `adt validate` 10/10; mcvt newInnerZero=0 (gate extended to check only written chunks on a blank base); two-run SHA-256 10/10 identical. The 85 null-field rows in the US2 grouped ledger resolve 85/85 through brush identity — no grouper fix needed. Receipt [`p5b-no-adt-transfer-2026-12-12.md`](evidence/p5b-no-adt-transfer-2026-12-12.md). Build 0 errors; focused tests 68/68 (66 baseline + 2 new). Operator G5 viewer proof owed.

## Phase 5 — US3: Operator reconstructs a no-donor region (P6, P7)

**Goal**: unmatched blanks fill from the 0.5.3 zarr corpus first; fractal seed candidates are
opt-in, threshold-gated, heights-only.

**Independent test**: `brush-fill` resolves `absent` cells with provenance `corpus-fill` and passes
the same gates; `brush-fractal` emits candidates only, rejecting those above `--threshold-mae`, and
writes no ADT without review.

- [x] T022 [US3] Implement `brush-fill` CLI resolving `absent` cells from the zarr corpus behind `--from-datastore` (Spec 313 reader; file fallback only for tests) per `contracts/cli.md` in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushFillSupport.cs` — receipt [`datastore-fill-2026-12-13.md`](evidence/datastore-fill-2026-12-13.md)
- [x] T023 [P] [US3] Unit-test fill provenance labelling (`corpus-fill`) and gate integration in `tests/WowViewer.Core.Tests/DonorBrushFillTests.cs` — 7/7 green; receipt [`datastore-fill-2026-12-13.md`](evidence/datastore-fill-2026-12-13.md)
- [x] T024 [US3] Implement `brush-fractal` candidate fitting (fBm/ridged/domain-warp family, seed + params, reconstruction MAE vs WDL anchors + minimap luminance proxy per `data-model.md` `FractalCandidate`) in `src/core/WowViewer.Core.IO/Maps/DonorFractalFitter.cs`; heights-only, no liquid/objects/textures
- [x] T025 [P] [US3] Unit-test the fitter (analytic plane/curvature reconstruction, threshold rejection) in `tests/WowViewer.Core.Tests/DonorFractalFitterTests.cs`
- [x] T026 [US3] Bounded no-donor region run + receipt; candidates above threshold rejected, never fabricated

**Phase 5 / US3 receipt (2026-12-12):** [`p7-fractal-2026-12-12.md`](evidence/p7-fractal-2026-12-12.md). T024–T026 landed: `DonorFractalFitter` (fbm/ridged/domainwarp-fbm, 13-candidate fixed grid, least-squares `a·field + b + c·u + d·v` fit, WDL-anchor MAE + minimap luminance proxy), 8/8 `DonorFractal` tests, `brush-fractal` CLI emitting `fractal-candidates.json` only. Bounded run on `32_24, 41_23, 62_63, 36_22` (highest-`absent` tiles with a base ADT): 52 candidates, 0 accepted / 52 rejected at the default 8 yd threshold (best 31.168 yd on `62_63`); 13 accepted / 39 rejected at 40 yd. Two-run SHA-256 identical (`6D74FA05…DAE8F7`); zero `.adt` written; base ADT hashes unchanged. Build 0 errors; US2 filter 58/58. Operator G5 viewer proof owed.

**Phase 5 / US3 fill receipt (2026-12-13):** [`datastore-fill-2026-12-13.md`](evidence/datastore-fill-2026-12-13.md). T022/T023 unblocked by the working Spec 316 `DonorArchiveReader` (gzip Zarr v3 plain-file reader); the obsolete Blosc+Zstd `ZarrTileDatasetLoader` is not used. Bounded real run on the two-tile Kalimdor 3.3.5 archive (`01M9Q1T2X2Z618MXHT8K6KT0GF`): 126 `absent` cells filled (96 on `0_0`, 30 on `1_0`), every row `corpus-fill`, validate 2/2, mcvt nonFinite=0, determinism 4/4. Build 0 errors; focused fill tests 7/7; `pytest tests/v316` 142/142. Operator G5 viewer proof owed.

**Writer amendment (2026-12-14) — neighbour feather + donor texturing.** Operator found the
"chunk spike" cause: `DonorBrushTransfer` writes each chunk into the shared 257×257 lattice, so a
written chunk's perimeter is also its eight neighbours' perimeter, and
`PatchTileTerrainFromHeight257` rewrote each neighbour with the donor edge + base interior. The old
test skipped chunks `1,16,17` and never checked normals. `FeatherNeighbourRing` now keeps written
chunks fixed and rebuilds each non-written ring chunk's interior as a Coons patch (shared edge =
donor, far edge = base, no cascade). New `DonorBrushTextureTransfer` rebuilds written chunks with
the donor's MCLY/MCAL/MTEX (the terrain writer preserves non-mesh bytes, so written chunks were
keeping the base's absent textures and rendering gray); wired into `brush-apply --from-datastore`
and `brush-fill --from-datastore`. New tests `ApplyFeathersEveryNeighbourAndKeepsSeamsManifold`
(all 8 neighbours, heights + normals, far-edge stability) and
`TextureTransferRebuildsWrittenChunkWithDonorLayers`. Verified: focused `DonorBrush` 45/45, tool
build 0 errors; solution build blocked only by the operator's running viewer holding DLLs. Receipt
[`neighbour-feather-and-texture-2026-12-14.md`](evidence/neighbour-feather-and-texture-2026-12-14.md).
Operator G5 viewer proof still owed.

## Phase 6 — Polish & cross-cutting

- [x] T027 Wire `--from-datastore` end-to-end once Spec 313's C# Zarr reader lands; re-run P1 sweep through the datastore and record throughput vs the file/MPQ path (S5) in `specs/315-donor-brush-matcher/evidence/` — receipt [`datastore-fill-2026-12-13.md`](evidence/datastore-fill-2026-12-13.md): datastore 210.00 chunks/s vs loose-file 398.73 chunks/s on the same 126 cells
- [ ] T028 [P] Update [`../STATUS.md`](../STATUS.md) and the Epic 311 row with 315 phase receipts as they land
- [ ] T029 Determinism audit: full two-run SHA-256 over ledger, library and transferred ADTs; receipt
- [x] T030 Operator handoff: G5 viewer proof checklist for transferred tiles (operator-owned; never claimed from builds/tests)

**T030 receipt (2026-12-12):** [`evidence/t030-operator-g5-checklist-2026-12-12.md`](evidence/t030-operator-g5-checklist-2026-12-12.md). The checklist points the G5 proof at `us2b-no-adt-transfer/` (10 tiles that had no base ADT) and explicitly demotes `us2-transfer/` to a writer/gate regression fixture, because all 8 of its tiles already had real development ADTs. It carries the per-tile expected height spans, the three non-identity chunks to inspect, the 26 withheld flat chunks, the falsifiers, and the exact operator-owned full-corpus commands (group the 1,496-tile ledger, then transfer the 1,144 no-ADT tiles with `--blank-missing`). The proof itself remains operator-owned.

## Dependencies

- T003–T005 block all user-story phases.
- US1 (T006–T014) blocks US2 transfer (T018 needs the ledger) and US3 fill (T022 needs `absent` rows).
- T015–T017 (grouping) depend on US1's ledger; T018–T021 depend on grouping for brush-level apply
  but cell-level apply can proceed after T014 review.
- T022 (fill) and T024–T025 (fractal) are independent of each other; T024 requires T022's
  coverage report to define no-donor regions.
- T027 was blocked on the external Spec 313 reader milestone; resolved 2026-12-13 by the Spec 316
  `DonorArchiveReader` (see [`datastore-fill-2026-12-13.md`](evidence/datastore-fill-2026-12-13.md)).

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

## A5 — U2a, match, adjust and paste one terrain selection

The independent check is a before/after byte comparison and adjusted-height readback at
each scale. T031 and T033 can start together. Integrate both before the end-to-end check.

- [ ] T031 [P] [US2] Mask writes to real terrain samples in `src/core/WowViewer.Core.IO/Maps/AdtTerrainWriter.cs` and verify target coverage and finite values.
- [ ] T032 [US2] Apply the mask to accepted chunks in `src/core/WowViewer.Core.IO/Maps/DonorBrushTransfer.cs` and replace synthetic zero surrounds with the target WDL prior in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs`.
- [ ] T033 [P] [US2] Match and adjust [`data-model.md`](data-model.md) `TerrainSelection.unit` and `TerrainSelection.origin` using `src/core/WowViewer.Core.IO/Maps/DonorTerrainPaste.cs` and expose review and acceptance in `tools/inspect/WowViewer.Tool.Inspect/DonorBrushPasteSupport.cs`.
- [ ] T034 [US2] Prove S6 in `tests/WowViewer.Core.Tests/DonorTerrainPasteTests.cs` and `DonorBrushTransferTests.cs`, run bounded file checks and record the commands under `specs/315-donor-brush-matcher/evidence/`.
