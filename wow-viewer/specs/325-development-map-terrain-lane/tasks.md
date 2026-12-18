# Tasks: Spec 325 — Development-Map Terrain Lane

**Input**: Design documents from `specs/325-development-map-terrain-lane/`
**Prerequisites**: plan.md, spec.md
**Tests**: Focused tests for the measurement helpers are required.
**Organization**: Tasks are grouped by user story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1–US4)
- Include exact file paths in descriptions

## Path Conventions

- Python: `wow-viewer/data-harvester/src/harvester/v60/` and `wow-viewer/data-harvester/scripts/`
- Tests: `wow-viewer/data-harvester/tests/v60/`
- Receipts: `wow-viewer/specs/325-development-map-terrain-lane/evidence/`
- Development corpus: `wow-viewer/test_data/original_development/World/Maps/development` and
  `.../World/Textures/Minimap`
- Client MPQs: read via `MpqArchiveCatalog` + `Md5TranslateResolver` (no datastore)

---

## Phase 1: Setup

- [ ] T001 Confirm the development corpus counts (352 root ADTs with minimaps, 333 `_tex0.adt`,
  426 `_obj0.adt`, 2,132 minimaps) and record the baseline in
  `specs/325-development-map-terrain-lane/evidence/baseline.md`

---

## Phase 2: Foundational

- [ ] T002 Add a read-only development-tile enumerator (root ADT + minimap + optional `_tex0`
  alpha + `_obj0` building mask) in
  `wow-viewer/data-harvester/src/harvester/v60/development_tile_loader.py`; no datastore, reads
  the loose files directly
- [ ] T003 [P] Add focused tests for the enumerator in
  `wow-viewer/data-harvester/tests/v60/test_development_tile_loader.py` (a synthetic tile with
  and without `_tex0.adt`)

**Checkpoint**: the loader is ready; no user story work can begin until this phase is complete.

---

## Phase 3: User Story 1 — Target-domain paired set (Priority: P1)

**Goal**: load the development map's own paired tiles (height + minimap + alpha + placements)
from the loose files, no datastore.

**Independent Test**: run the enumerator over the 352 root ADTs; report the counts and the
non-flat subset.

- [ ] T004 [US1] Implement the enumerator over the 352 root ADTs; report total, with-minimap,
  with-alpha, non-flat, and the skipped reasons
- [ ] T005 [US1] Write the counts receipt in
  `specs/325-development-map-terrain-lane/evidence/target-domain-counts-2026-12-18.md`

---

## Phase 4: User Story 2 — Read-only target-domain ceiling measurement (Priority: P1)

**Goal**: measure the minimap→height ceiling on the development map's own 352 root ADTs +
minimaps, raw luma vs the alpha-decoupled shadow signal, against the true hillshade and the true
height, with controls.

**Independent Test**: run the measurement; the receipt reports per-tile and aggregate
correlations (raw and high-pass), the shuffled and wrong-tile controls, and the gate decision.

- [ ] T006 [US2] Implement the measurement in
  `wow-viewer/data-harvester/scripts/v325_development_minimap_ceiling.py`: load the tile, skip
  flat, compute the raw luma and the `MinimapShadowStripper` shadow signal, render the true
  hillshade over a light grid, correlate raw and high-pass (box k=9, replicate padding), add
  shuffled and wrong-tile controls
- [ ] T007 [P] [US2] Add focused tests in
  `wow-viewer/data-harvester/tests/v60/test_development_minimap_ceiling.py` (synthetic height +
  minimap; correlation of a perfect hillshade is 1.0; shuffled control is ~0)
- [ ] T008 [US2] Run the measurement over the 352 root ADTs; write
  `specs/325-development-map-terrain-lane/evidence/target-domain-ceiling-2026-12-18.md` with the
  per-tile and aggregate values, the controls, and the gate decision

**Checkpoint**: the ceiling is measured and the gate is decided.

---

## Phase 5: User Story 3 — Gate the training (Priority: P1)

**Goal**: train a target-domain model only if the measured held-out r ≥ 0.7; otherwise record the
fail and stop.

**Independent Test**: apply the gate to the T008 receipt; if pass, train and evaluate on held-out
development tiles; if fail, record the fail and run no training.

- [ ] T009 [US3] Apply the gate to the T008 receipt; record pass/fail in
  `specs/325-development-map-terrain-lane/evidence/gate-decision-2026-12-18.md`
- [ ] T010 [US3] If pass: build the target-domain training set (352 tiles, 5-fold by tile hash)
  and train the model (shadow signal + optional WDL/normals → height) with the decomposed loss;
  evaluate held-out MAE (yards), shape MAE, gradient correlation, high-pass correlation; write
  the receipt
- [ ] T011 [US3] If fail: record that the development map's terrain is the Museum base + the
  1,337-tile rebuild and the 1,144 tiles are not recoverable from the minimap; no training

---

## Phase 6: User Story 4 — Client data from the MPQs (Priority: P2)

**Goal**: any client build's minimaps/terrain are read from the MPQs directly; no datastore.

**Independent Test**: run `extract-minimap-tiles` on a client root; confirm the minimap count
from `md5translate.trs`; confirm no datastore is written.

- [ ] T012 [US4] Confirm the existing `extract-minimap-tiles` path reads `md5translate.trs` /
  `minimap.trs` and the BLP from the MPQ (3.0.1.8303 Northrend 736/736 verified 2026-12-18);
  record the command and count in the receipt
- [ ] T013 [US4] Confirm no zarr/v60 store is created by the lane; record the data-path rule in
  the receipt

---

## Dependencies

- T001 → T002 → T003 → T004 → T005 → T006 → T007 → T008 → T009 → T010/T011
- T012/T013 are independent of the measurement.

## Out of scope

- 0.5.3 / 2.0.0 / 3.0.1 / 3.3.5 / 4.0.1 builds (pre-alpha lane).
- Whole-tile donor copy, chunk/paste donation.
- New datastores.
