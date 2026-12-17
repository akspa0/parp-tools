# Tasks: Epic 323 — Harvest Path Consolidation

**Input**: Design documents from `specs/323-epic-harvest-path-consolidation/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/zarr-address.md

**Tests**: The `pytest tests/v316` suite and the verify path are required.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- C# exporter: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs`
- Python store: `wow-viewer/data-harvester/src/harvester/v316/`
- Python CLI: `wow-viewer/data-harvester/scripts/v316_dataset.py`
- Legacy harvest tool: `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/Program.cs`
- Python tests: `wow-viewer/data-harvester/tests/v316/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Inventory the 5 harvest paths and the legacy consumers' signal needs.

- [x] T001 Inventory the 5 harvest paths and map the legacy consumers' signal needs to the zarr archive (or a named gap); record the table in `specs/323-epic-harvest-path-consolidation/evidence/harvest-inventory.md`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The single harvest path and the contract document.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T002 Confirm the single harvest path (`inspect donor-archive-export` → D316 → `v316_dataset.py build` → zarr) and document it in `specs/323-epic-harvest-path-consolidation/quickstart.md` (already drafted; verify the commands)
- [x] T003 [P] Write the zarr v3 layout + address grammar contract in `specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md` (already drafted; verify against `harvester/v316/contracts.py` and `DonorArchiveAddress.cs`)

**Checkpoint**: The single harvest path and the contract are documented.

---

## Phase 3: User Story 1 — One harvest path (Priority: P1) 🎯 MVP

**Goal**: The D316 → zarr path is the documented harvest path; the legacy NPZ/stream paths are
marked deprecated with a named replacement.

**Independent Test**: the D316 → zarr path is the documented harvest path; the legacy NPZ/stream
paths carry a deprecation notice naming the replacement.

### Implementation for User Story 1

- [x] T004 [US1] Add the deprecation notice to the legacy `harvest` NPZ/stream paths in `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/Program.cs` (a named replacement: `inspect donor-archive-export` → `v316_dataset.py build`; a removal condition: the zarr covers the same signals)
- [x] T005 [US1] Add the deprecation notice to the legacy `harvest` tool's help text and the audit report `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md`
- [x] T006 [US1] Verify the D316 → zarr path end-to-end on a bounded tile (export → build → finalize → verify) and record the result in `specs/323-epic-harvest-path-consolidation/evidence/single-path.md` — operator ran on 3.0.1.8303 Northrend `40_16`: export 1563 frames → build 1555 written / 0 failed / 8 absent → finalize complete → verify `ok:true` `source_reads 0` ([evidence](evidence/single-path.md))

**Checkpoint**: One harvest path; the legacy paths are deprecated.

---

## Phase 4: User Story 2 — Deprecate the legacy paths (Priority: P2)

**Goal**: The legacy `harvest` NPZ/stream paths are deprecated (not deleted until the zarr covers
the same signals); the v50/v60 consumers are mapped.

**Independent Test**: the legacy paths carry a deprecation notice naming the replacement; the
v50/v60 consumers' signal needs are mapped to the zarr archive (or a named gap).

### Implementation for User Story 2

- [x] T007 [US2] Map the v50/v60 consumers' signal needs to the zarr archive (or a named gap) in `specs/323-epic-harvest-path-consolidation/evidence/consumer-map.md` (the `mddf`/`modf` gap is named)
- [x] T008 [US2] Add the verify test for the zarr archive (an incomplete or corrupt revision is caught) in `wow-viewer/data-harvester/tests/v316/test_verify.py` (or extend the existing verify test)
- [x] T009 [US2] Record the removal condition for the legacy paths in `specs/323-epic-harvest-path-consolidation/evidence/deprecation.md`

**Checkpoint**: The legacy paths are deprecated; the consumers are mapped.

---

## Phase 5: User Story 3 — One contract (Priority: P3)

**Goal**: The zarr v3 layout and the address grammar are documented as the C#/Python contract; the
two implementations reference it.

**Independent Test**: the contract document names the zarr v3 layout, the address grammar, the
signal kinds and the dtype/shape for each kind; the C# and Python implementations reference it.

### Implementation for User Story 3

- [x] T010 [US3] Link the contract (`specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md`) from the C# `DonorZarrArray` / `DonorArchiveAddress` and the Python `plainfile.py` / `contracts.py` code comments
- [x] T011 [US3] Add the contract test (the C# and Python readers agree on the zarr v3 layout and the address grammar) in `wow-viewer/data-harvester/tests/v316/test_contract.py` (or extend the existing contract test)

**Checkpoint**: One contract; the two implementations reference it.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Cleanup and documentation.

- [x] T012 [P] Update the audit report `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md` with the harvest path consolidation result
- [x] T013 [P] Update `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, and `wow-viewer/specs/STATUS.md` with the epic 323 result

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup; blocks all user stories.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on US1.
- **US3 (Phase 5)**: depends on Foundational.
- **Polish (Phase 6)**: depends on US1–US3.

### Parallel Opportunities

- T003 (contract) can run in parallel with T002.
- T004, T005 (deprecation notices) can run in parallel.
- T007, T008, T009 (consumer map, verify test, removal condition) can run in parallel.
- T010, T011 (contract links + test) can run in parallel.
- T012, T013 (docs) can run in parallel.

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Complete Phase 1 (Setup) and Phase 2 (Foundational).
2. Complete Phase 3 (US1): one harvest path; the legacy paths are deprecated.
3. **STOP and VALIDATE**: the D316 → zarr end-to-end + the verify path.
4. Then US2 (deprecate the legacy paths) and US3 (one contract).

### Incremental Delivery

1. Setup + Foundational → the single harvest path and the contract are documented.
2. US1 → one harvest path; the legacy paths are deprecated.
3. US2 → the consumers are mapped; the verify test exists.
4. US3 → one contract; the two implementations reference it.
5. Polish → docs.

### Viewer-safety gates

- No viewer change.
- The harvest path writes only under `wow-viewer/output/`.
- The operator's viewer smoke test is the gate.

---

## Receipt (2026-12-17, T001–T005, T007–T013)

**Files changed**:
- Evidence: `evidence/harvest-inventory.md`, `evidence/consumer-map.md`, `evidence/deprecation.md` (new).
- Docs: `quickstart.md` (corrected `--out-frames`, `finalize --build-id`, `verify --rev-id`), `contracts/zarr-address.md` (layout details: chunk key, dtypes, presence/ragged/blob storage, revision layout, grammar bounds, signal-kind counts).
- Legacy tool: `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/Program.cs` (`WriteDeprecationNotice` on `harvest-tile`/`harvest-map`/`harvest-map-mpq`/`extract-unified`/`harvest-stream`; `DEPRECATED` section in `ShowUsage`).
- Contract links: `wow-viewer/data-harvester/src/harvester/v316/plainfile.py`, `contracts.py`; `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorArchiveAddress.cs`, `DonorArchiveReader.cs`.
- Verify: `wow-viewer/data-harvester/src/harvester/v316/verify.py` (revision completeness check + corrupt-chunk read error), `tests/v316/test_verify.py` (4 archive verify tests).
- Contract test: `wow-viewer/data-harvester/tests/v316/test_contract.py` (new), `wow-viewer/tests/WowViewer.Core.Tests/DonorArchiveContractTests.cs` (new, 5 tests).
- Test hygiene: `tests/v316/test_v316_dataset.py` (`pastes-merge` verb added to `EXPECTED_VERBS`), `src/harvester/v316/coverage.py` (unused `DEFERRED_KINDS` import removed).
- Docs: `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md`, `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, `wow-viewer/specs/STATUS.md`.

**Commands + real output**:
- `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` → exit 0, `0 Error(s)` (246 warnings).
- `cd wow-viewer/data-harvester && uv run pytest tests/v316 -q` → exit 0, `161 passed in 48.83s`.
- `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` → exit 0, `All checks passed!`.
- `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DonorArchiveContract"` → exit 0, `Passed! - Failed: 0, Passed: 5, Skipped: 0, Total: 5`.

**Not run (operator-owned)**: T006 bounded D316 → zarr end-to-end run; viewer smoke. No runtime/visual/FPS/audio/client proof is claimed.
