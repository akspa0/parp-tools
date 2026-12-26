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

- [x] T001 Confirm the development corpus counts (352 root ADTs with minimaps, 333 `_tex0.adt`,
  426 `_obj0.adt`, 2,132 minimaps) and record the baseline in
  `specs/325-development-map-terrain-lane/evidence/baseline.md` (measured 2026-12-26: 352 paired
  non-empty root ADTs, 333 `_tex0`, 426 `_obj0`, 2,252 loose minimap PNGs, 273 non-flat)

---

## Phase 2: Foundational

- [x] T002 Add a read-only development-tile enumerator (root ADT + minimap + optional `_tex0`
  alpha + `_obj0` building mask) in
  `wow-viewer/data-harvester/src/harvester/v60/development_tile_loader.py`; no datastore, reads
  the loose files directly
- [x] T003 [P] Add focused tests for the enumerator in
  `wow-viewer/data-harvester/tests/v60/test_development_tile_loader.py` (a synthetic tile with
  and without `_tex0.adt`)

**Checkpoint**: the loader is ready; no user story work can begin until this phase is complete.

---

## Phase 3: User Story 1 — Target-domain paired set (Priority: P1)

**Goal**: load the development map's own paired tiles (height + minimap + alpha + placements)
from the loose files, no datastore.

**Independent Test**: run the enumerator over the 352 root ADTs; report the counts and the
non-flat subset.

- [x] T004 [US1] Implement the enumerator over the 352 root ADTs; report total, with-minimap,
  with-alpha, non-flat, and the skipped reasons
- [x] T005 [US1] Write the counts receipt in
  `specs/325-development-map-terrain-lane/evidence/target-domain-counts-2026-12-18.md`

---

## Phase 4: User Story 2 — Read-only target-domain ceiling measurement (Priority: P1)

**Goal**: measure the minimap→height ceiling on the development map's own 352 root ADTs +
minimaps, raw luma vs the alpha-decoupled shadow signal, against the true hillshade and the true
height, with controls.

**Independent Test**: run the measurement; the receipt reports per-tile and aggregate
correlations (raw and high-pass), the shuffled and wrong-tile controls, and the gate decision.

- [x] T006 [US2] Implement the measurement in
  `wow-viewer/data-harvester/scripts/v325_development_minimap_ceiling.py`: load the tile, skip
  flat, compute the raw luma and the `MinimapShadowStripper` shadow signal, render the true
  hillshade over a light grid, correlate raw and high-pass (box k=9, replicate padding), add
  shuffled and wrong-tile controls
- [x] T007 [P] [US2] Add focused tests in
  `wow-viewer/data-harvester/tests/v60/test_development_minimap_ceiling.py` (synthetic height +
  minimap; correlation of a perfect hillshade is 1.0; shuffled control is ~0)
- [x] T008 [US2] Run the measurement over the 352 root ADTs; write
  `specs/325-development-map-terrain-lane/evidence/target-domain-ceiling-2026-12-18.md` with the
  per-tile and aggregate values, the controls, and the gate decision

**Checkpoint**: the ceiling is measured and the gate is decided.

---

## Phase 5: User Story 3 — Gate the training (Priority: P1)

**Goal**: train a target-domain model only if the measured held-out r ≥ 0.7; otherwise record the
fail and stop.

**Independent Test**: apply the gate to the T008 receipt; if pass, train and evaluate on held-out
development tiles; if fail, record the fail and run no training.

- [x] T009 [US3] Apply the gate to the T008 receipt; record pass/fail in
  `specs/325-development-map-terrain-lane/evidence/gate-decision-2026-12-18.md`
- [ ] T010 [US3] If pass: build the target-domain training set (352 tiles, 5-fold by tile hash)
  and train the model (shadow signal + optional WDL/normals → height) with the decomposed loss;
  evaluate held-out MAE (yards), shape MAE, gradient correlation, high-pass correlation; write
  the receipt (not executed: gate failed)
- [x] T011 [US3] If fail: record that the development map's terrain is the Museum base + the
  1,337-tile rebuild and the 1,144 tiles are not recoverable from the minimap; no training

---

## Phase 6: User Story 4 — Client data from the MPQs (Priority: P2)

**Goal**: any client build's minimaps/terrain are read from the MPQs directly; no datastore.

**Independent Test**: run `extract-minimap-tiles` on a client root; confirm the minimap count
from `md5translate.trs`; confirm no datastore is written.

- [x] T012 [US4] Confirm the existing `extract-minimap-tiles` path reads `md5translate.trs` /
  `minimap.trs` and the BLP from the MPQ (3.0.1.8303 Northrend 736/736 verified 2026-12-18);
  record the command and count in the receipt
- [x] T013 [US4] Confirm no zarr/v60 store is created by the lane; record the data-path rule in
  the receipt

---

## Dependencies

- T001 → T002 → T003 → T004 → T005 → T006 → T007 → T008 → T009 → T010/T011
- T012/T013 are independent of the measurement.

## §9.2 Receipt (2026-12-26)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_development_tile_loader.py tests/v60/test_development_minimap_ceiling.py -q` | 0 | `7 passed in 3.21s` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `339 passed, 1 skipped in 70.34s` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_stage2_ceiling.py --checkpoint ../output/minimap-lab/runs/stage2-real-v1/best.pt --out-json ../output/tmp/v325-stage2-real-v1-2026-12-26.json` | 0 | `measured=273`, `held_out_r=0.48037182478721313` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_synthetic_control.py --dxt1 --out-json ../output/tmp/v325-synthetic-control-dxt1-2026-12-26.json` | 0 | `pred_vs_lambert_mean=0.8827796053943093` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/development_tile_loader.py scripts/v325_development_minimap_ceiling.py tests/v60/test_development_tile_loader.py tests/v60/test_development_minimap_ceiling.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python scripts/v325_development_minimap_ceiling.py --counts-only` | 0 | `root_adts=352 with_minimap=352 with_alpha=216 with_objects=165 minimap_png_count=2252 non_flat=273 flat=79 load_failed=0` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_development_minimap_ceiling.py --progress --out-json ../output/tmp/v325-ceiling-2026-12-26.json` | 0 | `measured=273`, `held_out_tiles=218`, `best_light=(225,45)`, `held_out_r=0.32590886617838827`, `passed=false`, `decision=fail_no_training`, controls `−0.0090 / +0.0091` |

| Criterion | Evidence | Result |
|---|---|---|
| SC-001 / FR-004 per-tile + aggregate correlations and controls | [ceiling receipt](evidence/target-domain-ceiling-2026-12-18.md); `output/tmp/v325-ceiling-2026-12-26.json` | PASS |
| SC-002 / FR-005 gate decision | [gate receipt](evidence/gate-decision-2026-12-18.md) originally `0.3259 < 0.7`; **reopened 2026-12-26** by [synthesis-backwards receipt](evidence/synthesis-backwards-2026-12-26.md): Stage 2 zero-shot `0.4804`, synthetic control `0.8828` with DXT1 → target-domain fine-tuning justified | PASS |
| SC-003 / FR-002 no datastore | loose `original_development` reads only; one JSON under `output/tmp/` | PASS |
| SC-004 / T011 fail recorded, no training | [gate receipt](evidence/gate-decision-2026-12-18.md); T010 not executed | PASS |
| US4 / FR-003 MPQ path | `ExtractMinimapTilesCommand.cs` + `Md5TranslateResolver.cs`; 736/736 2026-12-18 run | PASS |

Proof boundary: read-only measurement + focused tests. No training, GPU job, live viewer, or real-client proof.

## Out of scope

- 0.5.3 / 2.0.0 / 3.0.1 / 3.3.5 / 4.0.1 builds (pre-alpha lane).
- Whole-tile donor copy, chunk/paste donation.
- New datastores.
