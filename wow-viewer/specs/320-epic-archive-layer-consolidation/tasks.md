# Tasks: Epic 320 — Archive Layer Consolidation

**Input**: Design documents from `specs/320-epic-archive-layer-consolidation/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/archive-catalog.md

**Tests**: The byte-equality regression is required by the spec (FR-008); the other tests are the
existing tool suites.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- C# library: `wow-viewer/src/core/WowViewer.Core.IO/`
- C# tools: `wow-viewer/tools/<tool>/WowViewer.Tool.<Tool>/`
- C# tests: `wow-viewer/tests/WowViewer.Core.Tests/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Confirm the baseline and scaffold the regression test.

- [x] T001 Build the solution and run the focused archive tests; record the baseline commit and the test counts in `specs/320-epic-archive-layer-consolidation/evidence/baseline.md` — build 0 errors, 104 archive tests pass ([evidence](evidence/baseline.md))
- [x] T002 [P] Create the byte-equality regression test scaffold in `wow-viewer/tests/WowViewer.Core.Tests/ArchiveByteEqualityTests.cs` (reads a bounded real client set through the old and new paths; the client root is a runtime input) — scaffold landed; real-client run skipped (no client root on this machine) ([evidence](evidence/consolidation-slice-2026-12-17.md))

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Feature parity of `MpqArchiveCatalog` with `NativeMpqService` before any call site moves.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T003 Compare `MpqArchiveCatalog` and `NativeMpqService` feature-by-feature (hash table, block table, crypt table, zlib/deflate, bzip2, encryption, listfile, locale dirs, priority order, `ReadFileCopiesLowestFirst`, `IArchiveFileSourceResolver`); add any missing feature to `wow-viewer/src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs` (e.g., implode if a real client needs it) — added `ScanNestedWrapperArchives` (`.mdx.mpq`/`.mdl.mpq`/`.m2.mpq`); build 0 errors, 104 archive tests pass ([evidence](evidence/baseline.md))
- [x] T004 [P] Add the `MpqArchiveCatalog` feature-parity test in `wow-viewer/tests/WowViewer.Core.Tests/MpqArchiveCatalogTests.cs` (hash, block, crypt, zlib, bzip2, encryption, listfile, priority order, locale dirs) — 17 parity cases added; 29/29 `MpqArchiveCatalog` tests pass ([evidence](evidence/consolidation-slice-2026-12-17.md))

**Checkpoint**: `MpqArchiveCatalog` is the superset; the call sites can move.

---

## Phase 3: User Story 1 — One MPQ reader (Priority: P1) 🎯 MVP

**Goal**: `MpqArchiveCatalog` is the single MPQ implementation of `IArchiveCatalog`; every tool
routes through `IArchiveCatalog`.

**Independent Test**: grep the codebase for the MPQ hash-table / crypt-table implementation; it
appears once. Every tool compiles against `IArchiveCatalog`.

### Implementation for User Story 1

- [x] T005 [US1] Make `NativeMpqService` a thin alias to `MpqArchiveCatalog` in `wow-viewer/src/core/WowViewer.Core.IO/Files/NativeMpqService.cs` (no duplicate MPQ parsing; `NativeMpqServiceFactory.Create()` returns `MpqArchiveCatalog`) — thin wrapper, build 0 errors, 104 archive tests pass ([evidence](evidence/baseline.md))
- [x] T006 [P] [US1] Route the `inspect` tool call sites (`TerrainStratigraphyScanCommand.cs`, `Program.cs`, `DevelopmentDonorTileTransferSupport.cs`, `DevelopmentChunkStitchSupport.cs`) through `IArchiveCatalog` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/` — no `NativeMpqService` references remain ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T007 [P] [US1] Route the `converter` tool call sites (`ValidateRoundTripCommand.cs`, `TerrainWeakSignalPatchCommand.cs`, `TerrainStratigraphyPatchCommand.cs`, `SplitAdtToLkCommand.cs`, `LkToAlphaCommand.cs`, `ExtractMinimapTilesCommand.cs`, `Program.cs`) through `IArchiveCatalog` in `wow-viewer/tools/converter/WowViewer.Tool.Converter/` — no `NativeMpqService` references remain ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T008 [P] [US1] Route the `harvest`, `wdl-read`, `wmo-minimap`, `enrich`, `capture` call sites through `IArchiveCatalog` in `wow-viewer/tools/{harvest,wdl-read,wmo-minimap,enrich,capture}/` — no `NativeMpqService` references remain ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T009 [P] [US1] Route `NativeValidationWorldSceneAdapter` through `IArchiveCatalog` in `wow-viewer/src/core/WowViewer.Core.Renderer/Validation/NativeValidationWorldSceneAdapter.cs` — factory switched to `MpqArchiveCatalogFactory` ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T010 [US1] Make `AlphaArchiveReader` delegate its MPQ parsing to the single implementation in `wow-viewer/src/core/WowViewer.Core.IO/Files/AlphaArchiveReader.cs` (keep the public API for the viewer: `ReadFromMpq`, `ReadWithMpqFallback`, `BuildInternalNameCandidates`) — `MpqArchiveCatalog.ReadPerAssetFileFromPath` added; `AlphaArchiveReader` reduced to the public API; 6/6 `AlphaArchiveReader` tests pass ([evidence](evidence/consolidation-slice-2026-12-17.md))

**Checkpoint**: One MPQ implementation; every tool routes through `IArchiveCatalog`.

---

## Phase 4: User Story 2 — Behavior-preserving migration (Priority: P2)

**Goal**: The same virtual path resolves to the same bytes before and after; the viewer renders
identically.

**Independent Test**: the byte-equality regression passes on the bounded real client set; the
existing tool test suites pass; the operator's viewer smoke test passes.

### Implementation for User Story 2

- [x] T011 [US2] Run the byte-equality regression on the bounded real client set (ADT, WDT, WDL, BLP, DBC, M2, WMO, PM4) and record the result in `specs/320-epic-archive-layer-consolidation/evidence/byte-equality.md` — operator ran on the 3.0.1.8303 client root: 1/1 passed (4.5 s, real bytes) ([evidence](evidence/byte-equality.md))
- [x] T012 [US2] Run the existing tool test suites (`dotnet test`) and record the result in `specs/320-epic-archive-layer-consolidation/evidence/tests.md` — full solution run: Editor 95/0, Curation 39/0, PM4 454/0, Core 2,432 passed / 25 pre-existing unrelated failures / 1 skipped ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [ ] T013 [US2] Operator-owned viewer smoke: load a map in the viewer and confirm it renders identically; record the verdict in `specs/320-epic-archive-layer-consolidation/evidence/viewer-smoke.md` — **operator-owned**

**Checkpoint**: The consolidation is behavior-preserving; the viewer is unchanged.

---

## Phase 5: User Story 3 — One test suite (Priority: P3)

**Goal**: The archive layer has one test suite and one set of edge-case fixes.

**Independent Test**: the archive-layer tests cover the MPQ edge cases in one place.

### Implementation for User Story 3

- [x] T014 [US3] Consolidate the archive-layer tests into one suite in `wow-viewer/tests/WowViewer.Core.Tests/` (hash, block, crypt, zlib, bzip2, encryption, listfile, priority order, locale dirs, `ReadFileCopiesLowestFirst`, `IArchiveFileSourceResolver`) — `MpqArchiveCatalogTests` (partial) + `ArchiveByteEqualityTests` + `AlphaArchiveReaderTests`; 122 archive tests pass ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T015 [US3] Link the `IArchiveCatalog` contract (`specs/320-epic-archive-layer-consolidation/contracts/archive-catalog.md`) from the code comments in `wow-viewer/src/core/WowViewer.Core.IO/Files/IArchiveReader.cs` — doc comment added ([evidence](evidence/consolidation-slice-2026-12-17.md))

**Checkpoint**: One test suite; one contract.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Cleanup and documentation.

- [x] T016 [P] Remove the dead code (`NativeMpqService` duplicate parsing if removed; `AlphaArchiveReader` duplicate parsing) and update the audit report `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md` with the consolidation result — `AlphaArchiveReader` duplicate parsing removed; `NativeMpqService` is a thin wrapper; audit report updated ([evidence](evidence/consolidation-slice-2026-12-17.md))
- [x] T017 [P] Update `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, and `wow-viewer/specs/STATUS.md` with the epic 320 result — updated 2026-12-17 ([evidence](evidence/consolidation-slice-2026-12-17.md))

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

- T002 (regression scaffold) can run in parallel with T001.
- T004 (feature-parity test) can run in parallel with T003.
- T006, T007, T008, T009 (the tool call sites) can run in parallel (different files).
- T016, T017 (cleanup + docs) can run in parallel.

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Complete Phase 1 (Setup) and Phase 2 (Foundational).
2. Complete Phase 3 (US1): one MPQ reader; every tool routes through `IArchiveCatalog`.
3. **STOP and VALIDATE**: the byte-equality regression + the existing tool tests.
4. Then US2 (behavior-preserving migration) and US3 (one test suite).

### Incremental Delivery

1. Setup + Foundational → `MpqArchiveCatalog` is the superset.
2. US1 → one MPQ reader; every tool routes through `IArchiveCatalog`.
3. US2 → byte-equality + viewer smoke.
4. US3 → one test suite + one contract.
5. Polish → cleanup + docs.

### Viewer-safety gates

- The `IArchiveCatalog` contract is frozen for the viewer.
- `AlphaArchiveReader`'s public API is preserved (the viewer uses it for per-asset MPQ fallback).
- The byte-equality regression + the operator's viewer smoke test are the gates.
