# Tasks: Epic 321 — Native Client Signal Path

**Input**: Design documents from `specs/321-epic-native-client-signal-path/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/native-paint-dump.md

**Tests**: The matcher tests (`pytest tests/v319`) and the dump determinism check are required.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

- C# dump: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs`
- Python matcher: `wow-viewer/data-harvester/src/harvester/v319/paint_regions.py`
- Python CLIs: `wow-viewer/data-harvester/scripts/v319_paint_region_*.py`
- Python tests: `wow-viewer/data-harvester/tests/v319/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Confirm the baseline and the candidate donor maps.

- [x] T001 Record the baseline: the 20-tile `donor-301-native-wide` dump, the matcher's current donor-field source (zarr `alpha_256`), and the candidate donor maps (3.0.1 Northrend 736, 0.5.3 1,214, 2.0.0 2,292) in `specs/321-epic-native-client-signal-path/evidence/baseline.md` — recorded ([baseline](evidence/baseline.md))

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The dump command shape and the matcher's native donor-field source.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T002 Widen `inspect adt native-paint-dump --client` to a whole map (no `--tiles` required) and a map list in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs`; keep the bounded `--tiles` mode; report written/skipped counts and a named reason per skip — whole-map WDT enumeration + 64×64 probe fallback, comma-separated `--map`, named skip tally ([evidence](evidence/implementation-slice-2026-12-17.md))
- [x] T003 [P] Add the dump determinism test (two runs byte-identical) in `wow-viewer/tests/WowViewer.Core.Tests/AdtNativePaintDumpTests.cs` — 5 tests pass ([evidence](evidence/implementation-slice-2026-12-17.md))

**Checkpoint**: The dump can cover a whole map; the matcher can read the native donor paint.

---

## Phase 3: User Story 1 — Native 64×64 paint for the whole corpus (Priority: P1) 🎯 MVP

**Goal**: The native 64×64 paint is dumped directly from the client MPQ for the candidate donor
maps.

**Independent Test**: run the dump over a bounded map (e.g., 3.0.1 Northrend) and confirm the
PAINT1 files are written, deterministic, and parse with `load_native_paint`.

### Implementation for User Story 1

- [x] T004 [US1] Run the bounded dump for 3.0.1 Northrend (736 tiles) via `inspect adt native-paint-dump --client <client-root-3.0.1> --map Northrend --output-dir wow-viewer/output/tmp/v319/donor-301-native-northrend` (operator-owned MPQ read) and record the written/skipped counts in `specs/321-epic-native-client-signal-path/evidence/dump-301-northrend.md` — operator ran: `written=736 skipped=0 (missing-adt=0 bad-tile-token=0 parse-error=0)` ([evidence](evidence/dump-301-northrend.md))
- [x] T005 [US1] Run the bounded dump for 0.5.3 all maps (1,214 tiles) via `inspect adt native-paint-dump --client <client-root-0.5.3> --map <map> --output-dir wow-viewer/output/tmp/v319/donor-053-native` (operator-owned MPQ read) and record the written/skipped counts in `specs/321-epic-native-client-signal-path/evidence/dump-053.md` — operator ran after the Alpha WDT fix: `written=1872 skipped=0 (missing-adt=0 bad-tile-token=0 parse-error=0)` ([evidence](evidence/dump-053.md))
- [x] T006 [US1] Verify the dumped PAINT1 files parse with `load_native_paint` and the tile count matches the catalog `alpha_256` count; record the result in `specs/321-epic-native-client-signal-path/evidence/dump-verify.md` — 736/736 (3.0.1) and 1872/1872 (0.5.3) parsed, 0 errors, 0 mismatched maps ([evidence](evidence/dump-verify.md))

**Checkpoint**: The native 64×64 paint is on disk for the candidate donor maps.

---

## Phase 4: User Story 2 — Native-vs-native fine verification (Priority: P2)

**Goal**: The matcher verifies candidates against the native 64×64 donor paint, not the
downsampled 16×16 zarr.

**Independent Test**: re-run the matcher with the native donor paint; the donor field in the
contact sheet is 64×64 (not upsampled 16×16) and the masked similarity is computed on native
pixels.

### Implementation for User Story 2

- [x] T007 [US2] Add the native donor-field source to `wow-viewer/data-harvester/src/harvester/v319/paint_regions.py` (`donor_region_field` reads the PAINT1 dump when present; falls back to the zarr `alpha_256` with `donor_source = "alpha_256"`) — `donor_paint_dir` + `donor_source` on `PaintRegionCandidate`/`match_region` ([evidence](evidence/implementation-slice-2026-12-17.md))
- [x] T008 [US2] Add the `donor_source` field to the ledger schema and the summary in `wow-viewer/data-harvester/scripts/v319_paint_region_match.py` — `--donor-paint-dir`, `donor_source` column, summary counts ([evidence](evidence/implementation-slice-2026-12-17.md))
- [x] T009 [US2] Update the contact sheet to use the native donor field when available and label the donor source in `wow-viewer/data-harvester/scripts/v319_paint_region_contact.py` — `--donor-paint-dir` + donor-source label ([evidence](evidence/implementation-slice-2026-12-17.md))
- [x] T010 [P] [US2] Add the native-vs-native matcher test in `wow-viewer/data-harvester/tests/v319/test_paint_regions.py` (a synthetic PAINT1 donor tile; the donor field is native 64×64; `donor_source = "native"`) — `test_donor_region_field_native_vs_native`; 97 pytest pass ([evidence](evidence/implementation-slice-2026-12-17.md))
- [x] T011 [US2] Re-run the matcher with the native donor paint and record the ledger + contact sheet in `specs/321-epic-native-client-signal-path/evidence/native-match.md` — operator ran: coarse index 215,871 rows (native), 466 dev tiles, 153 regions, 6 matched, 9 rows; contact sheet 9 rows ([evidence](evidence/native-match.md))

**Checkpoint**: The matcher's fine verification is native-vs-native.

---

## Phase 5: User Story 3 — Direct client → output path (Priority: P3)

**Goal**: A bounded remix tile is produced from the client MPQ + the native paint without reading
the zarr for the fine data.

**Independent Test**: a bounded remix tile is produced from the client MPQ + the native paint; the
viewer loads the output.

### Implementation for User Story 3

- [x] T012 [US3] Add the direct client → output path (the plan carries the native donor address; the C# writer reads the client MPQ + the native paint) as the new bounded `inspect development-direct-remix` command in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentDirectRemixSupport.cs` (the proven stitch path is untouched); strict plan contract in `contracts/direct-remix-plan.md`; 9 synthetic-MPQ/PAINT1 tests including the no-coarse-index fine-path guard — build 0 errors, focused 14/14, verify-all ALL GATES PASSED ([evidence](evidence/direct-path.md))
- [x] T013 [US3] Run the bounded direct path on one tile and record the output + `adt validate` in `specs/321-epic-native-client-signal-path/evidence/direct-path.md` — real 3.0.1 Northrend `40_16` → `northrend_prealpha` tile: 1,979,460-byte ADT, `coarse_index_reads=0`, `adt validate` 1/1 `FAILED=0`, two-run SHA-256 identical ([evidence](evidence/direct-path-real.md))
- [ ] T014 [US3] Operator-owned viewer smoke: load the output tile in the viewer and confirm it renders; record the verdict in `specs/321-epic-native-client-signal-path/evidence/viewer-smoke.md`

**Checkpoint**: The direct client → output path works on a bounded tile.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Cleanup and documentation.

- [ ] T015 [P] Update the audit report `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md` with the native paint dump result
- [ ] T016 [P] Update `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, and `wow-viewer/specs/STATUS.md` with the epic 321 result

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup; blocks all user stories.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on US1 (the native paint must be on disk).
- **US3 (Phase 5)**: depends on US2.
- **Polish (Phase 6)**: depends on US1–US3.

### Parallel Opportunities

- T003 (determinism test) can run in parallel with T002.
- T004 and T005 (the two dump runs) can run in parallel (different client roots).
- T010 (matcher test) can run in parallel with T007–T009.
- T015, T016 (docs) can run in parallel.

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Complete Phase 1 (Setup) and Phase 2 (Foundational).
2. Complete Phase 3 (US1): the native 64×64 paint is on disk for the candidate donor maps.
3. **STOP and VALIDATE**: the dump determinism + the parse check.
4. Then US2 (native-vs-native matching) and US3 (direct client → output).

### Incremental Delivery

1. Setup + Foundational → the dump can cover a whole map.
2. US1 → the native paint is on disk.
3. US2 → the matcher verifies native-vs-native.
4. US3 → the direct client → output path.
5. Polish → docs.

### Viewer-safety gates

- No viewer change.
- The dump is a read-only C# command; it writes only under `wow-viewer/output/`.
- The operator's viewer smoke test is the gate.
