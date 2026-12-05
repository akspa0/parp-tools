# Tasks: PM4 Field Investigation and Terrain Regeneration

**Input**: Design documents from [`spec.md`](spec.md), [`plan.md`](plan.md), [`research.md`](research.md), [`data-model.md`](data-model.md)
**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md
**Organization**: Tasks are grouped by user story so each story can be implemented and verified independently.

**Governance**: All tasks are unchecked. Each phase requires explicit operator selection before work starts (AGENTS.md §9.1). A checkbox may be set to `[x]` only with a §9.2 receipt containing changed files, exact verification commands with exit status, and a criterion→real-output evidence table. Build or unit-test output alone never satisfies a criterion naming runtime, visual or data behavior.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (US1–US5)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Evidence root, shared models and fixture manifest. No user-story work begins before this phase.

- [x] T001 Create evidence root `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/` with receipt skeletons for phases 0–4
- [x] T002 [P] Add `SourceAsset`, `SourceRole`, `SourceAvailability` per `data-model.md §1.1` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/SourceAsset.cs`
- [x] T003 [P] Add fixture manifest with measured sizes and SHA-256 prefixes from `research.md §1` in `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/fixture-manifest.json`
- [x] T004 Register thin `inspect pm4-investigation` command group in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` and `Pm4InvestigationCommandSupport.cs`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Source resolution, coordinate mapping and receipt writing shared by all stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T005 Implement source resolution and digest verification against `SourceAsset.Sha256` and `SourceAsset.ResolvedPath` (`data-model.md §1.1`) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/SourceResolver.cs`
- [x] T006 Implement file-order ↔ viewer-order tile mapping with the `TileWitness.ViewerTileX`/`ViewerTileY` swap validation (`data-model.md §1.2`) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/TileCoordinateMap.cs`
- [x] T007 [P] Implement `AvailabilityMask` and input-role assignment helpers (`data-model.md §3.1`) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/AvailabilityMask.cs`
- [x] T008 Implement Markdown + JSON-sidecar receipt writer under `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/ReceiptWriter.cs`

**Checkpoint**: Foundation ready — user story implementation can begin in priority order.

---

## Phase 3: User Story 1 — Account for visible terrain resolution (Priority: P1) 🎯 MVP

**Goal**: Identify which surface supplies a visible slope and how many independent height samples support it, distinguishing coarse rendering from source limits.

**Independent Test**: Use `33_38` and its resolved sources, `14_50` (native ADT), `42_49` (WDL fallback) and `13_28` (no-object-geometry). Fixed-camera isolated passes identify the terrain or record a missing-input condition; native and fallback counts match the selected topology.

- [x] T009 [P] [US1] Add `TileWitness` model with `MeshTopology`, `TriangleCount`, `ClassificationCoverage`, `NativeSampleCount`, `FallbackSampleCount`, `MissingHeightMask` and `HoleMaskDigest` (`data-model.md §1.2`) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/TileWitness.cs`
- [x] T010 [US1] Implement isolated-pass capture recording camera/layer state, selected path or archive member and digest for the four control tiles in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/PassCaptureService.cs`
- [x] T011 [US1] Implement topology identification (`NativeAdtMcnk` / `FallbackLattice` / `NoMesh`) and triangle count against the submitted mesh and hole mask in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/TopologyIdentifier.cs`
- [x] T012 [US1] Implement source sample-density and missing-height-mask reporting on resample/export in `wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/SampleDensityReporter.cs`
- [x] T013 [US1] Add `inspect pm4-investigation source-topology` wrapper in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs`
- [x] T014 [US1] Verify SC-001 on real fixtures and write `evidence/phase0-source-topology-receipt.md` with §9.2 criterion→evidence table

**Receipt:** [`evidence/phase0-us1-receipt.md`](evidence/phase0-us1-receipt.md) — files, commands + exit status, and criterion→real-output table.

**Checkpoint**: US1 independently verifiable; MVP increment complete.

---

## Phase 4: User Story 2 — Test packed and nested field hypotheses (Priority: P1)

**Goal**: Trace a candidate signal from file bytes through nested PM4 records to spatial support and test repeatable ground elevation or geometry information.

**Independent Test**: Evaluate the registered hypothesis set using known PM4 fields and geometry, untouched ADT elevations as reference, and matched negative controls on held-out regions.

- [x] T015 [P] [US2] Add `FieldHypothesis` and `FieldObservation` models with `HypothesisDisposition` and `ObservationKind` (`data-model.md §2.1`, `§2.2`) in `wow-viewer/src/core/WowViewer.Core.PM4/Research/FieldHypothesisModels.cs`
- [x] T016 [US2] Implement byte/bit trace service over `MPRR`, `MPRL`, `MSLK` and `MSCN` in `wow-viewer/src/core/WowViewer.Core.PM4/Research/FieldTraceService.cs`
- [x] T017 [US2] Implement held-out sampling and negative/shuffled controls for location, water, object geometry and spatial structure in `wow-viewer/src/core/WowViewer.Core.PM4/Research/FieldControlSampler.cs`
- [x] T018 [US2] Register hypotheses `H-01`..`H-05` from `research.md §4` with positive signals and falsifying controls in `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/hypothesis-register.json`
- [x] T019 [US2] Implement disposition logic requiring held-out units, position and absolute Z before `Decoded` (`data-model.md §2.1`, `§2.2`) in `wow-viewer/src/core/WowViewer.Core.PM4/Research/HypothesisDispositionService.cs`
- [x] T020 [US2] Verify SC-002 on real fixtures and write `evidence/phase1-field-hypotheses-receipt.md` with §9.2 criterion→evidence table

**Receipt:** [`evidence/phase1-field-hypotheses-receipt.md`](evidence/phase1-field-hypotheses-receipt.md) — files, commands + exit status, and criterion→real-output table.

**Checkpoint**: US1 and US2 independently verifiable.

---

## Phase 5: User Story 3 — Test M2 placement bases and recoverable attributes (Priority: P1)

**Goal**: Tell which M2 placements leave measurable PM4 footprints, whether overlapping footprints separate, and which placement attributes the evidence supports recovering.

**Independent Test**: Compare exact class masks, class-3 surfaces and contact geometry to authenticated ADT placements, including isolated, overlapping, changed and absent-M2 examples.

- [x] T021 [P] [US3] Add `PlacementEvidence` model with `PlacementCase`, separate cell/instance metrics and nullable transform/identity errors (`data-model.md §3.2`) in `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/PlacementEvidence.cs`
- [x] T022 [US3] Implement authenticated MDDF/MODF alignment to PM4 in `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/PlacementAlignmentService.cs`, reusing `Pm4FootprintExtruder` and `Pm4GeometricShapeDescriptor` without modification
- [x] T023 [US3] Implement cell-level precision, recall and overlap with WMO/density/asset-size controls in `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/CellOverlapMetrics.cs`
- [x] T024 [US3] Implement instance-level precision, recall and abstention coverage with separate denominators in `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/InstanceAssociationMetrics.cs`
- [x] T025 [US3] Implement staged placement-proposal evaluation with authorized inputs and separate footprint/anchor/asset/transform evidence in `wow-viewer/src/core/WowViewer.Core.PM4/Matching/PlacementProposalEvaluator.cs`
- [x] T026 [US3] Verify SC-003 on real fixtures and write `evidence/phase2-m2-footprint-receipt.md` with §9.2 criterion→evidence table

**Receipt:** [`evidence/phase2-m2-footprint-receipt.md`](evidence/phase2-m2-footprint-receipt.md) — files, commands + exit status, and criterion→real-output table.

**Checkpoint**: US1–US3 independently verifiable; existing placement pipeline owners unchanged.

---

## Phase 6: User Story 4 — Ground a reproducible dataset (Priority: P2)

**Goal**: Trace each sample and label to exact build and source, hold out spatial and lineage groups, and tell which channels exist on a tile with missing terrain.

**Independent Test**: Reproduce a bounded real-fixture dataset, verify coordinate parity and source custody, then run a split and input-role audit before fitting anything.

- [ ] T027 [P] [US4] Add `DatasetTile` model with content-derived `SampleId`, `InputRoles`, `Availability`, `TerrainLabel`, `LabelDisposition`, `GroupId`, `HaloId` and `LineageId` (`data-model.md §3.1`) in `wow-viewer/src/core/WowViewer.Core.PM4/Models/DatasetTile.cs`
- [ ] T028 [US4] Implement content-derived sample IDs from source digest, tile and coordinate in `wow-viewer/data-harvester/src/harvester/sample_ids.py`
- [ ] T029 [US4] Implement availability masks and explicit input-role assignment, including unmatched and changed sources, in `wow-viewer/data-harvester/src/harvester/availability.py`
- [ ] T030 [US4] Implement frozen group/halo/lineage split manifest generation before feature selection in `wow-viewer/data-harvester/src/harvester/split_manifest.py`
- [ ] T031 [US4] Implement leakage audit across model inputs, split groups, retrieval sources and fitted preprocessing in `wow-viewer/data-harvester/src/harvester/leakage_audit.py`
- [ ] T032 [US4] Verify SC-004 by recreating a fixture run and write `evidence/phase3-dataset-receipt.md` with §9.2 criterion→evidence table

**Checkpoint**: US1–US4 independently verifiable; dataset gate passed before any fitting.

---

## Phase 7: User Story 5 — Evaluate bounded regeneration models (Priority: P3)

**Goal**: Measure how much PM4 adds to geometry reconstruction, compare deterministic and learned methods on identical tiles, and inspect a staged result with uncertainty and provenance.

**Independent Test**: On a frozen cohort with companion terrain withheld, compare source WDL, WDL plus admissible PM4 contacts and a PM4-conditioned residual against controls, then read back a staged terrain export.

- [ ] T033 [P] [US5] Add `ExperimentRun` and `RegenerationArtifact` models with `MethodKind`, support coverage, unsupported strata and readback checks (`data-model.md §4.1`, `§4.2`) in `wow-viewer/src/core/WowViewer.Core.PM4/Models/RegenerationModels.cs`
- [ ] T034 [US5] Implement deterministic baselines (`SourceWdl`, `WdlPlusAdmissiblePm4`) on common grouped holdouts in `wow-viewer/data-harvester/src/harvester/baselines.py`
- [ ] T035 [US5] Implement one bounded `Pm4ConditionedResidual` only after the deterministic baseline gate and explicit operator authorization in `wow-viewer/data-harvester/src/harvester/pm4_residual.py`
- [ ] T036 [US5] Implement `MatchedPm4FreeModel` and `ShuffledPm4Control` ablations in `wow-viewer/data-harvester/src/harvester/controls.py`
- [ ] T037 [US5] Implement grouped-holdout scoring at identical valid native sample positions in world yards with seam/steep/hole-edge regression limits in `wow-viewer/data-harvester/src/harvester/scoring.py`
- [ ] T038 [US5] Implement staged ADT export and readback enforcing `McnkCount == 256`, `McvtHeightsPerChunk == 145`, `McnrBytesPerChunk == 448`, shared-edge/normal/hole checks and unchanged input digests (`data-model.md §4.2`) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` via a thin `inspect` wrapper
- [ ] T039 [US5] Verify SC-005 and SC-006 on real fixtures and write `evidence/phase4-regeneration-receipt.md` with §9.2 criterion→evidence table

**Checkpoint**: All user stories independently verifiable; training and GPU runs remain operator-owned.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Documentation sync, continuity updates and final governance audit.

- [ ] T040 [P] Sync validated findings into `wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md` without changing format claims owned by Spec 279
- [ ] T041 Update `wow-viewer/specs/STATUS.md` and `wow-viewer/memory-bank/activeContext.md` / `progress.md` in the same pass as each non-trivial code change
- [ ] T042 Run final §9.2 receipt audit and §9.4 spec-sync check; record final dispositions and operator-owned proof in `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/final-audit.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start on operator selection.
- **Foundational (Phase 2)**: Depends on Setup completion — BLOCKS all user stories.
- **User Stories (Phases 3–7)**: All depend on Foundational completion. US1 → US2 → US3 are P1; US4 (P2) depends on US1–US3 evidence for dataset labels; US5 (P3) depends on US4's frozen split manifest and deterministic baseline gate.
- **Polish (Phase 8)**: Depends on all desired user stories being complete.

### User Story Dependencies

- **US1 (P1)**: Can start after Foundational — no dependencies on other stories. MVP scope.
- **US2 (P1)**: Can start after Foundational — uses US1 source witnesses but independently testable.
- **US3 (P1)**: Can start after Foundational — uses authenticated placements; independently testable from terrain learning.
- **US4 (P2)**: Depends on US1–US3 evidence for authored labels and availability roles.
- **US5 (P3)**: Depends on US4 frozen splits and operator authorization before any fitting.

### Within Each User Story

- Models before services; services before CLI/integration; core implementation before receipt.
- A story is complete only when its §9.2 receipt exists and its independent test passes on real fixtures.

### Parallel Opportunities

- T002, T003, T004 can run in parallel.
- T007 can run in parallel with T005/T006.
- T009, T015, T021, T027, T033 (model tasks) can run in parallel once Foundational is complete.
- T040 and T041 can run in parallel during Polish.

---

## Implementation Strategy

**MVP scope**: Phase 1 + Phase 2 + US1 (Phase 3). This delivers the source/topology receipt that identifies the terrain drawn at `33_38` and the three controls — the first question in the operator's investigation.

**Incremental delivery**: US2 and US3 add field and footprint evidence without touching dataset or model code. US4 freezes the dataset before any fitting. US5 is gated on both the deterministic baseline gate and explicit operator authorization for training. No phase writes code before operator selection, and no phase checks a box without a §9.2 receipt.
