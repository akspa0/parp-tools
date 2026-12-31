---
description: "Task list for Spec 329 — PM4/PD4 Mastering, MPRR Donor Matching & Provenance Object Placement"
---

# Tasks: Spec 329 — PM4/PD4 Mastering, MPRR Donor Matching & Provenance Object Placement

**Input**: Design documents from `specs/329-pm4-mastering-and-mprr-donor-matching/`
**Prerequisites**: `spec.md`, `plan.md`, `data-model.md`

## Phase 1: Spec Kit & Registry Setup

- [x] T001 Create `spec.md`, `checklists/requirements.md`, `plan.md`, `data-model.md`, `tasks.md` under `wow-viewer/specs/329-pm4-mastering-and-mprr-donor-matching/`
- [x] T002 Register Spec 329 in `wow-viewer/specs/STATUS.md` and `wow-viewer/memory-bank/activeContext.md`

## Phase 2: US1 Core PM4/PD4 Mastering & Binary Writer (`WowViewer.Core.PM4`)

- [x] T003 [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4MasteringModels.cs`
- [x] T004 [US1] Extend `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4BinaryWriter.cs` with `WriteMastered(Pm4MasteredTile)` and `WritePd4(Pd4MasteredModel)` (preserving legacy `Write`)
- [x] T005 [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4MprrQuadtreeBuilder.cs` (5×5 lattice, `0.601815f`, liquid truncation, cover ray, collapse, 256 roots + DFS)
- [x] T006 [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4NavmeshMasterBuilder.cs` (`BuildStage1Wmo`, `BuildTile`, `MprrOnly`, 8-level k-d cut, links/portals/MPRL, per-`MSUR` provenance)

## Phase 3: US1 Core.IO Read-Only Helpers, Mastering Service & Export Surfaces

- [x] T007 [US1] Create `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` (read-only WMO `MLIQ`/`MOGP`/`MOBN`/`MOBR`, legacy `MCLQ` via `AdtMclqReader`, 0.5.3 MDX collision helper; zero edits to frozen readers)
- [x] T008 [US1] Create `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4MapMasteringService.cs` (`MasterTile`, `MasterTileFromAdt`, `MasterMapDirectory`, `BuildMprrGridFromAdt`)
- [x] T009 [P] [US1] Create `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4MasterCommand.cs`, wire `master-pm4` in `Program.cs`, and add small delegation hook in `MapBuilderCommand.cs` (`--master-pm4`)
- [x] T010 [P] [US1] Create `wow-viewer/tools/converter/WowViewer.Tool.Converter/Pm4MasterCommand.cs` and wire `master-pm4` in `Program.cs`
- [x] T011 [P] [US1] Create `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4MasterCommandSupport.cs` and wire `pm4 master` in `Program.cs`
- [x] T012 [P] [US1] Add `ExportMasteredPm4Tiles()` to `Pm4WorkbenchService.Exports.cs` and button in `ExportWorkbenchService.cs` (zero new members in `WorldScene`/`ViewerApp`)

## Phase 4: US2 Donor MPRR Generation & Structural Matching

- [x] T013 [US2] Create `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4MprrDonorMatcher.cs` (`Pm4D4Transform`, 4-channel downsampled mosaic, `MatchMacroRegions`, `MatchTilesFine`)
- [x] T014 [US2] Create `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MprrDonorMatchCommand.cs` and wire `match-mprr-donors` in `Program.cs` (Amendment A4 era guard, JSON + PNG output)

## Phase 5: US3 Provenance-Tagged PM4 Object Identification & Placement

- [x] T015 [US3] Create `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4ProvenanceObjectMatcher.cs` (`ExtractTemplates`, `MatchAgainstTargetTile`, rigid D4 rebase, mirrored yaw sweep, 3D Chamfer + `MSUR+0x1C` + `MPRR` IoU, 4-yd dedup)
- [x] T016 [US3] Create `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4ProvenanceMatchCommand.cs` and wire `decode-pm4-objects` in `Program.cs` (`Pm4MatchedPlacementManifest`, optional `--apply-to-map-dir` Tier 1 guard)

## Phase 6: Tests, Verification & Receipt

- [x] T017 [P] [US1] Create `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MasteringRoundTripTests.cs` (12/12 passed)
- [x] T018 [P] [US2] Create `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MprrDonorMatcherTests.cs` (23/23 passed)
- [x] T019 [P] [US3] Create `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ProvenanceObjectMatcherTests.cs` (12/12 passed)
- [x] T020 [P] [US1][US2][US3] Create `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/Pm4MasteringAndMatchingCliTests.cs` (7/7 passed)
- [x] T021 Build `WowViewer.slnx` and run targeted `WowViewer.Core.PM4.Tests` (82/82), `WowViewer.Tool.MinimapLab.Tests` (223/223), and `WowViewer.Core.Tests` (15/15) (excluding pre-existing hanging `Pm4RegionObjectGrouperTests`)
- [x] T022 Write §9.2 receipt [evidence/implementation-receipt-2026-12-31.md](evidence/implementation-receipt-2026-12-31.md), update `tasks.md`, `STATUS.md`, `activeContext.md`, and hand operator PowerShell 7 commands for real-corpus MPQ runs and viewer proof

## Phase 7: Amendment A1 — Exact 7-DOF Kabsch/Umeyama + `Pm4TitiPlacementMath` Inverse Placement Refinement

- [x] T023 [US3] Create [AMENDMENT-2026-12-31-exact-7dof-placement-refinement.md](AMENDMENT-2026-12-31-exact-7dof-placement-refinement.md)
- [x] T024 [US3] Create `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4ExactPlacementSolver.cs` (stored-frame inversion, `ExtractEulerDegrees`, double-precision Jacobi 7-DOF Umeyama, trimmed ICP, WMO `MSUR+0x1C` Z lock, M2 `scale1024` snap with rigid re-fit + Titi forward verification)
- [x] T025 [US3] Wire opt-in 7-DOF refinement into `Pm4ProvenanceObjectMatcher.cs` (`EnableExact7DofRefinement = false` default) and ON-by-default into `Pm4ProvenanceMatchCommand.cs` (`--no-refine-7dof`, `--allow-wmo-scale`)
- [x] T026 [P] [US3] Create `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ExactPlacementSolverTests.cs` (7/7 passed) and extend `Pm4MasteringAndMatchingCliTests.cs` (8/8 passed)
- [x] T027 Build `WowViewer.slnx` (0 errors), run targeted PM4 (89/89), MinimapLab (224/224), and Core (15/15) tests, append Amendment A1 receipt section to [evidence/implementation-receipt-2026-12-31.md](evidence/implementation-receipt-2026-12-31.md), and update `STATUS.md` + `activeContext.md`

> **Proof boundary (`AGENTS.md` §9.2):** All `[x]` marks above reflect agent-verified build, unit, round-trip, and synthetic CLI proof only. Real-client MPQ runs (`master-pm4`, `match-mprr-donors`, `decode-pm4-objects`, `build-map --master-pm4 --pm4-placements`) and live `WoWViewer` visual acceptance remain **operator-owned**.
