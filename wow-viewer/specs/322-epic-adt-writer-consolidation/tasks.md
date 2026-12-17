# Tasks: Epic 322 — ADT Writer Consolidation

**Input**: Design documents from `specs/322-epic-adt-writer-consolidation/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/adt-writer.md

**Tests**: The byte-identical regression is required by the spec (FR-005); `adt validate` is the
structural gate.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- C# base writer: `wow-viewer/src/core/WowViewer.Core.IO/Maps/`
- C# adapters: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`
- C# tests: `wow-viewer/tests/WowViewer.Core.Tests/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Inventory the 19 writers and the format byte logic in each.

- [x] T001 Inventory the 19 writers and identify the format byte logic (MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O) in each; record the table in `specs/322-epic-adt-writer-consolidation/evidence/writer-inventory.md` — 19 writers inventoried (3 base, 2 full serializers, 2 separate-format, 4 era converters, 2 brush adapters, 7 development adapters) + 10 additional helpers; duplication summary recorded ([inventory](evidence/writer-inventory.md))

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The base writer's patch hooks and the byte-identical regression scaffold.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T002 Add the MCNK position relocation hook (ADR 319) to `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs` (the post-copy patch hook) — `LkAdtWriter.RelocateMcnkPositions` added; `DevelopmentChunkStitchSupport.RelocateMcnkPositions` delegates to it ([evidence](evidence/foundations-2026-12-17.md))
- [x] T003 [P] Add the byte-preserving mode to `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs` (for the byte-copy donor transfer) — `BuildBytePreserving`/`WriteBytePreserving` added ([evidence](evidence/foundations-2026-12-17.md))
- [x] T004 [P] Create the byte-identical regression test scaffold in `wow-viewer/tests/WowViewer.Core.Tests/AdtWriterByteEqualityTests.cs` (writes a bounded real tile set through the old and new writers; asserts byte equality) — 6 tests pass; real-tile case skips when no client dir is configured ([evidence](evidence/foundations-2026-12-17.md))

**Checkpoint**: The base writer has the hooks; the regression scaffold exists.

---

## Phase 3: User Story 1 — One ADT write path (Priority: P1) 🎯 MVP

**Goal**: The spec-specific writers become thin adapters over the base writer; the format byte
logic lives once.

**Independent Test**: grep the codebase for the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic; it
appears once (in the base writer). The spec-specific writers call the base writer.

### Implementation for User Story 1

- [x] T005 [US1] Migrate `DevelopmentChunkStitchSupport` to a thin adapter over `LkAdtWriter` + `ContiguousRegionWriter` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentChunkStitchSupport.cs` — byte-copy + stitched write paths now use `LkAdtWriter.WriteBytePreserving` ([evidence](evidence/adapters-2026-12-17.md))
- [x] T006 [P] [US1] Migrate `DevelopmentRebuildSupport` to a thin adapter over `LkAdtWriter` + `ContiguousRegionWriter` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` — already thin (CLI over `ContiguousRegionWriter.WriteTile`) ([evidence](evidence/adapters-2026-12-17.md))
- [x] T007 [P] [US1] Migrate `DevelopmentRefinerApplySupport` to a thin adapter over `LkAdtWriter` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` — already thin (delegates to `MuseumPm4MapMerger`/`MccvMinimapBaker`/`DonorBrushTextureTransfer`) ([evidence](evidence/adapters-2026-12-17.md))
- [x] T008 [P] [US1] Migrate `DevelopmentMergeSupport` to a thin adapter over `LkAdtWriter` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentMergeSupport.cs` — already thin (CLI over `MinimapMergeService.MergeDirectory`) ([evidence](evidence/adapters-2026-12-17.md))
- [x] T009 [P] [US1] Migrate `DevelopmentDonorTileTransferSupport` to a thin adapter over the byte-preserving mode in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentDonorTileTransferSupport.cs` — raw byte copy now via `LkAdtWriter.WriteBytePreserving` ([evidence](evidence/adapters-2026-12-17.md))
- [x] T010 [P] [US1] Migrate `DevelopmentWholeTileReconstructSupport` and `DevelopmentSwathReconstructSupport` to thin adapters over `LkAdtWriter` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/` — already thin (delegate to `DonorArchiveTransferSupport`/`LkAdtWriter`/`MccvMinimapBaker`) ([evidence](evidence/adapters-2026-12-17.md))
- [x] T011 [P] [US1] Migrate `DonorBrushTransfer` and `DonorBrushTextureTransfer` to thin adapters over `LkAdtWriter` in `wow-viewer/src/core/WowViewer.Core.IO/Maps/` — already thin (delegate to `MuseumPm4MapMerger`/`LkAdtWriter`) ([evidence](evidence/adapters-2026-12-17.md))

**Checkpoint**: One ADT write path; the adapters are thin.

---

## Phase 4: User Story 2 — Behavior-preserving migration (Priority: P2)

**Goal**: The same inputs produce byte-identical outputs; `adt validate` passes; the viewer renders
identically.

**Independent Test**: the byte-identical regression passes on the bounded real tile set; `adt
validate` passes; the operator's viewer smoke test passes.

### Implementation for User Story 2

- [x] T012 [US2] Run the byte-identical regression on the bounded real tile set and record the result in `specs/322-epic-adt-writer-consolidation/evidence/byte-equality.md` — operator ran on `test_data/original_development/World/Maps/development`: 6/6 passed after fixing the real-tile case to compare the no-relocation byte-preserving path (the real ADTs are Cataclysm split-format, not reversed-KNCM) ([evidence](evidence/byte-equality.md))
- [x] T013 [US2] Run `adt validate` on the outputs and record the result in `specs/322-epic-adt-writer-consolidation/evidence/validate.md` — operator ran on `test_data/original_development/World/Maps/development`: `files=1225 passed=1225 FAILED=0` ([evidence](evidence/validate.md))
- [ ] T014 [US2] Operator-owned viewer smoke: load the outputs in the viewer and confirm they render identically; record the verdict in `specs/322-epic-adt-writer-consolidation/evidence/viewer-smoke.md`

**Checkpoint**: The consolidation is behavior-preserving; the viewer is unchanged.

---

## Phase 5: User Story 3 — Thin adapters (Priority: P3)

**Goal**: Each spec-specific writer is a small adapter (no format byte logic).

**Independent Test**: each spec-specific writer contains no MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O
byte logic.

### Implementation for User Story 3

- [x] T015 [US3] Add the adapter contract test (each adapter builds the model and calls the base writer; no format byte logic) in `wow-viewer/tests/WowViewer.Core.Tests/AdtWriterAdapterTests.cs` — 2 tests pass ([evidence](evidence/adapters-2026-12-17.md))
- [x] T016 [US3] Document the adapter contract in `specs/322-epic-adt-writer-consolidation/contracts/adt-writer.md` (already drafted; link it from the code) — linked from `LkAdtWriter.cs` doc comment ([evidence](evidence/adapters-2026-12-17.md))

**Checkpoint**: The adapters are thin; the contract is documented.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Cleanup and documentation.

- [ ] T017 [P] Update the audit report `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md` with the writer consolidation result
- [ ] T018 [P] Update `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, and `wow-viewer/specs/STATUS.md` with the epic 322 result

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup; blocks all user stories.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on US1.
- **US3 (Phase 5)**: depends on US1.
- **Polish (Phase 6)**: depends on US1–US3.

### Parallel Opportunities

- T003, T004 (byte-preserving mode + regression scaffold) can run in parallel with T002.
- T006–T011 (the adapters) can run in parallel (different files).
- T015, T016 (adapter test + contract) can run in parallel.
- T017, T018 (docs) can run in parallel.

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Complete Phase 1 (Setup) and Phase 2 (Foundational).
2. Complete Phase 3 (US1): one ADT write path; the adapters are thin.
3. **STOP and VALIDATE**: the byte-identical regression + `adt validate`.
4. Then US2 (behavior-preserving migration) and US3 (thin adapters).

### Incremental Delivery

1. Setup + Foundational → the base writer has the hooks.
2. US1 → one ADT write path.
3. US2 → byte-identical + viewer smoke.
4. US3 → thin adapters + contract.
5. Polish → docs.

### Viewer-safety gates

- The ADT format is unchanged.
- The byte-identical regression + the operator's viewer smoke test are the gates.
