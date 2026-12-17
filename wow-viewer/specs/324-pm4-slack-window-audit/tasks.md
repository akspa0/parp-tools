# Tasks: Spec 324 — PM4 Slack, Window and MPRR-Z Audit

**Input**: Design documents from `specs/324-pm4-slack-window-audit/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/probe-contracts.md, quickstart.md

**Tests**: Focused probe tests are required (synthetic PM4 fixtures + the real corpus run).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1–US7)
- Include exact file paths in descriptions

## Path Conventions

- C# probes: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`
- C# tests: `wow-viewer/tests/WowViewer.Core.PM4.Tests/` or `wow-viewer/tests/WowViewer.Core.Tests/`
- Research manifest: `wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json`
- Receipts: `wow-viewer/specs/324-pm4-slack-window-audit/evidence/`
- Corpus: `wow-viewer/test_data/original_development/World/Maps/development` (616 `.pm4` files, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Confirm the corpus and the inputs.

- [x] T001 Confirm the 616-file corpus at `wow-viewer/test_data/original_development/World/Maps/development` (502 non-empty, 114 stub; 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`), `development.wdl` and the minimaps; record the baseline in `specs/324-pm4-slack-window-audit/evidence/baseline.md`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared probe helpers and the manifest registration.

- [x] T002 Add shared probe helpers (corpus enumeration, tile parsing, JSON receipt writer, named skip reasons) in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4AuditProbeCommon.cs`
- [x] T003 Register the new probes (`slack-field-audit`, `chunk-coverage`, `mprr-z`, `msur-window`, `mprr-terrain-signal`) in `wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json` and run `pm4 research validate`

**Checkpoint**: The helpers and the manifest are ready; no user story work can begin until this phase is complete.

---

## Phase 3: User Story 1 — Audit every constant/reserved field for hidden signal (Priority: P1)

**Goal**: State, for every constant/reserved field, whether it is truly constant across the 616 files or carries a repeatable signal.

**Independent Test**: run `pm4 slack-field-audit` over the corpus; the receipt reports each field's offset, width, expected constant, observed distinct values, counts, outliers and disposition.

- [x] T004 [US1] Implement `pm4 slack-field-audit` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4SlackFieldAuditSupport.cs` + `Program.cs` registration; fields per `data-model.md` `SlackFieldAudit` (MSHD five zero `u32`s, MSLK `0x02`, MPRL `0x02`/`0x06`, MSUR `0x03`, MPRR leaf `0x06`, MSHD `a`/`b`/`c`)
- [x] T005 [P] [US1] Add focused tests for the slack-field audit in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4SlackFieldAuditTests.cs` (synthetic PM4 with a constant field and one outlier)
- [x] T006 [US1] Run `pm4 slack-field-audit` over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md`; record every negative in the Spec 279 `Ruled out` register

**Checkpoint**: US1 is independently testable and the receipt is on disk.

---

## Phase 4: User Story 2 — Test for inter-chunk padding and gaps (Priority: P1)

**Goal**: Tell whether any bytes in a PM4 file are not covered by a chunk or a record.

**Independent Test**: run `pm4 chunk-coverage` over the corpus; the receipt reports file size, chunk-covered bytes, uncovered ranges and chunk-size mismatches.

- [x] T007 [US2] Implement `pm4 chunk-coverage` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4ChunkCoverageSupport.cs` + `Program.cs` registration; fields per `data-model.md` `ChunkCoverageReport`
- [x] T008 [P] [US2] Add focused tests in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ChunkCoverageTests.cs` (a synthetic file with a gap and one with a chunk-size mismatch)
- [x] T009 [US2] Run `pm4 chunk-coverage` over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md`; record the negative/positive in the Spec 279 register

**Checkpoint**: US2 is independently testable and the receipt is on disk.

---

## Phase 5: User Story 3 — Confirm MPRR carries no terrain Z and test the placement-Z reconstruction (Priority: P1)

**Goal**: State whether MPRR carries any Z beyond the liquid height, and whether the placement Z is reconstructible from MPRL Z + ADT terrain Z.

**Independent Test**: run `pm4 mprr-z` over the corpus with `--adt-dir`; the receipt reports the MPRR leaf types, liquid heights, MPRL Z vs ADT terrain Z vs placement Z residuals, and the leaf-type height test.

- [x] T010 [US3] Implement `pm4 mprr-z` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4MprrZSupport.cs` + `Program.cs` registration; fields per `data-model.md` `MprrZReport`; test leaf types `0x19`/`0x29`/`0x20`; report `no-companion-adt` per skip
- [x] T011 [P] [US3] Add focused tests in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MprrZTests.cs` (synthetic MPRR/MPRL + a companion ADT height)
- [x] T012 [US3] Run `pm4 mprr-z` over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md`; record the result in the Spec 279 claim ledger / `Ruled out` register

**Checkpoint**: US3 answers the operator's MPRR-Z question with numbers.

---

## Phase 6: User Story 4 — Confirm the MSUR window layout (Priority: P1)

**Goal**: State whether the MSUR → MSVI / MSLK / MSVT windows are contiguous and back-to-back across the 309 object files.

**Independent Test**: run `pm4 msur-window` over the corpus; the receipt reports the MSUR count, MSVI/MSLK contiguity, gaps/overlaps and MSVT first-use order.

- [x] T013 [US4] Implement `pm4 msur-window` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4MsurWindowSupport.cs` + `Program.cs` registration; fields per `data-model.md` `WindowLayoutReport`
- [x] T014 [P] [US4] Add focused tests in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MsurWindowTests.cs` (a synthetic contiguous file and one with a gap)
- [x] T015 [US4] Run `pm4 msur-window` over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md`; record the result in the Spec 279 register

**Checkpoint**: US4 confirms or refutes the "windows" observation with numbers.

---

## Phase 7: User Story 5 — Test the MSHD multi-tile rectangle hypothesis (Priority: P2)

**Goal**: Test Titi's lead that MSHD `a`/`c` behave like the overlap of a multi-tile rectangle with the tile and `b` is constant over a group of neighbouring tiles.

**Independent Test**: run the existing `mshd-rectangle` and `mshd-rectangle-origin` probes over the corpus; the receipt reports the fitted rectangle, residual, object-extent correlation and whether `b` is constant over the group.

- [x] T016 [US5] Run the existing `pm4 mshd-rectangle` and `pm4 mshd-rectangle-origin` probes over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md`; record the disposition

**Checkpoint**: US5 reuses the existing probes; no duplicate implementation.

---

## Phase 8: User Story 6 — Reconcile our claim ledger with Titi's new register (Priority: P2)

**Goal**: Every open question in Titi's *What is left* maps to a Spec 279/306/324 probe or a named disposition; no probe duplicates a *Ruled out* item.

**Independent Test**: the reconciliation table names the owning spec, the probe id (or "none") and the disposition for each item.

- [x] T017 [US6] Write `specs/324-pm4-slack-window-audit/evidence/claim-reconciliation-2026-12-17.md` mapping each of Titi's 11 *What is left* items and each *Ruled out* line that touches our ledger to a probe id or a disposition; fields per `data-model.md` `ClaimReconciliation`

**Checkpoint**: US6 is a table; no code.

---

## Phase 9: User Story 7 — Test MPRR against MCAL/MCLY, minimap, normals and terrain mesh (Priority: P2)

**Goal**: Test whether MPRR cell types correlate with MCAL/MCLY, minimap luminance/gradient, MCNR normals or the terrain mesh, and quantify the MPRR-vs-WDL steep disagreement.

**Independent Test**: run `pm4 mprr-terrain-signal` over the corpus with `--adt-dir`, `--wdl` and `--minimap-dir`; the receipt reports the correlations with shuffled/wrong-tile controls, the steep disagreement and a named rival.

- [x] T018 [US7] Implement `pm4 mprr-terrain-signal` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4MprrTerrainSignalSupport.cs` + `Program.cs` registration; fields per `data-model.md` `MprrTerrainSignalReport`; shuffled and wrong-tile controls
- [x] T019 [P] [US7] Add focused tests in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MprrTerrainSignalTests.cs` (synthetic MPRR + ADT + WDL)
- [x] T020 [US7] Run `pm4 mprr-terrain-signal` over the 616-file corpus; write `specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md`; record the result in the Spec 279 claim ledger / `Ruled out` register

**Checkpoint**: US7 answers the operator's MPRR `steep` observation with numbers.

---

## Phase 10: Polish & Cross-Cutting Concerns

**Purpose**: Register updates and documentation.

- [x] T021 [P] Update the Spec 279 `Ruled out` register and claim ledger with the Spec 324 results
- [x] T022 [P] Update `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/activeContext.md` and `wow-viewer/memory-bank/progress.md` with the Spec 324 result
- [x] T023 Commit the probe code, tests, receipts and doc updates (named files only)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup; blocks all user stories.
- **US1–US4 (Phases 3–6)**: depend on Foundational; independent of each other.
- **US5 (Phase 7)**: depends on Foundational; reuses existing probes.
- **US6 (Phase 8)**: depends on US1–US5 (needs the probe ids).
- **US7 (Phase 9)**: depends on Foundational; independent of US1–US6.
- **Polish (Phase 10)**: depends on US1–US7.

### Parallel Opportunities

- T005, T008, T011, T014, T019 (tests) can run in parallel with their implementation tasks.
- US1, US2, US3, US4, US5 and US7 can run in parallel (different files).
- T021, T022 (docs) can run in parallel.

---

## Implementation Strategy

### MVP First (US1–US4)

1. Complete Phase 1 (Setup) and Phase 2 (Foundational).
2. Complete US1–US4 (the P1 questions: slack fields, padding, MPRR Z, windows).
3. **STOP and VALIDATE**: the receipts answer the operator's MPRR questions.
4. Then US5–US7 (P2) and Polish.

### Incremental Delivery

1. Setup + Foundational → helpers + manifest.
2. US1 → slack-field receipt.
3. US2 → chunk-coverage receipt.
4. US3 → MPRR-Z receipt.
5. US4 → MSUR-window receipt.
6. US5 → MSHD-rectangle receipt.
7. US6 → claim reconciliation.
8. US7 → MPRR-terrain-signal receipt.
9. Polish → register + memory bank + commit.

### Viewer-safety gates

- No viewer change.
- All probes are read-only; they write only under `wow-viewer/output/pm4-research/` and the owning spec's `evidence/`.
- The operator's viewer observation is input, not a gate.
