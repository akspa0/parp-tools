# Tasks: Core-Set Curation, Leak-Free Splits, and 5.333-yd Waterway Priors

**Input**: Design documents from `wow-viewer/specs/327-coreset-curation-and-waterway-priors/`
**Prerequisites**: [spec.md](spec.md), [plan.md](plan.md)

## Phase 1: Spec Kit & Foundations

- [x] T001 Author Spec 327 `spec.md`, `checklists/requirements.md`, `plan.md`, and `tasks.md` in `wow-viewer/specs/327-coreset-curation-and-waterway-priors/`

## Phase 2: User Story 1 & 2 (C#) — Step-Cliff / Compressed-Rich Curation + `curate-coreset` (Priority: P1) 🎯 MVP

**Goal**: Eliminate step-cliff poison tiles, rescue `±2.778 yd` / `3.33×`-scaled compressed-rich terrain, and build the fast C# 144-brush stratified diversity core-set curator with leak-free spatial-block + paste-group splits.

**Independent Test**: `dotnet test ... --filter CoreSetCuratorTests` passes with synthetic multi-root duplicates, D4 pastes, step-cliffs, compressed-rich tiles, object-rich towns, and diverse biomes.

- [x] T002 [P] [US1] Upgrade `TileCurationEvaluator.cs` (`DistinctHeightLevels`, `"step_cliff"` rejection `< 64` levels, compressed-rich `0.35..1.0 yd` rescue with `>= 128` levels & normalized slope richness) in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileCurationEvaluator.cs`
- [x] T003 [P] [US1] Implement `CoreSetCuratorService.cs` (parallel factor-pack scan, cross-build `(map,x,y)` dedup, D4-invariant terrain brush descriptor & `paste_group_id`, deterministic k-means++ `K=144` medoid selection + explained variance $R^2$ + tight-Paste stats, `144` visible-object-rich & `144` biome/cliff/shoreline farthest-point selection, connected spatial-block + paste-group train/val partition, atomic `coreset-manifest.json` writer) in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/CoreSetCuratorService.cs`
- [x] T004 [US1] Wire `curate-coreset` CLI command and usage help into `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs`
- [x] T005 [US1] Add unit and integration tests covering step-cliff rejection, compressed-rich rescue, cross-build dedup, D4 paste grouping, 3-bucket quotas, explained variance, and zero train/val block/paste leakage in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/CoreSetCuratorTests.cs`

## Phase 3: User Story 2 (Python) — Manifest Consumption & Spatial-Block Default Splits (Priority: P1)

**Goal**: Plug `coreset-manifest.json` straight into Stage 1 and Stage 3C trainers via `--manifest` and eliminate the 99.6% per-tile SHA-256 train/val split leak across all MinimapLab trainers.

**Independent Test**: `ruff check` and `pytest tests/minimap_lab -v` pass with new manifest and spatial-block split tests.

- [x] T006 [P] [US2] Add `load_coreset_manifest(...)` and upgrade `split_tiles(...)` to deterministic `4×4` spatial-block grouping per map (`(map.lower(), tx // 4, ty // 4)`) in `wow-viewer/data-harvester/src/minimap_lab/dataset.py`
- [x] T007 [P] [US2] Wire `--manifest` support into Stage 1 dataset/trainer/CLI in `wow-viewer/data-harvester/src/minimap_lab/stage1/dataset.py`, `wow-viewer/data-harvester/src/minimap_lab/stage1/trainer.py`, and `wow-viewer/data-harvester/scripts/minimap_lab_stage1_train.py`
- [x] T008 [P] [US2] Wire `--manifest` support into Stage 3C dataset/trainer/CLI in `wow-viewer/data-harvester/src/minimap_lab/stage3c/dataset.py`, `wow-viewer/data-harvester/src/minimap_lab/stage3c/trainer.py`, and `wow-viewer/data-harvester/scripts/minimap_lab_stage3c_train.py`
- [x] T009 [US2] Add unit tests verifying spatial-block leak-free splitting and `--manifest` end-to-end loading/training in `wow-viewer/data-harvester/tests/minimap_lab/test_dataset_and_losses.py`, `test_stage1.py`, and `test_stage3c.py`

## Phase 4: User Story 3 (C#) — Canonical 5.333-yd (`±2.667 yd`) `WL*` Waterway Channel Reconstruction (Priority: P2)

**Goal**: Reconstruct smooth, authentic `5.333 yd` (`±2.667 yd` around `surfaceZ`) waterway channels from `WL*` liquid footprints on both WDL-less and WDL-backed tiles without disturbing dry WDL terrain, `RealAdt`s, or verbatim donor tiles.

**Independent Test**: `dotnet test ... --filter GuidedTerrainFusionTests` passes existing WL* tests plus new WDL-backed river carving, distance-graded channel profile, buried-plane hillside protection, and cross-tile seam tests.

- [x] T010 [P] [US3] Implement `GuidedWaterwayPriorService.cs` (Euclidean distance-from-shore transform inside/around `WL*` footprints, empirical shallow-channel SmoothStep profile, WDL-less bank-collar bias, buried-plane ceiling guard `curZ < surfZ + 2.667 yd` on WDL-backed tiles) in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/GuidedWaterwayPriorService.cs`
- [x] T011 [US3] Integrate `GuidedWaterwayPriorService` into `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/GuidedTerrainFusionService.cs` (keeping file < 2,000 lines and preserving `RealAdt`/verbatim-donor priority and border sync)
- [x] T012 [US3] Add xUnit tests verifying WDL-backed river carving, buried-plane dry-hill protection, smooth shore-to-center depth profile, and watertight cross-tile river seams in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/GuidedTerrainFusionTests.cs`

## Phase 5: Integration Verification, Spec Sync & Handoff

- [x] T013 Run unified verification: C# `Debug` + `Release` builds & full `WowViewer.Tool.MinimapLab.Tests` (103/103 passed, 0 errors) + Python `ruff check` (`All checks passed!`) & full `pytest tests/minimap_lab` (43/43 passed) + real `curate-coreset` run on 5,624 local tiles (`13.20s`, `step_cliff=81`, `visual_or_flat=152`, `cross_build=2352`, `eligible=3039`, `selected=432`, `K=144 R^2=0.8383`, `train=379 / val=53`)
- [x] T014 Update `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/activeContext.md`, and mark completed tasks `[x]` with receipts in `tasks.md`; commit all changes cleanly to `development-branch`
- [ ] T015 Operator-owned: train Stage 1 on `coreset-all-v1.json`, run `match-pm4-objects` + `build-map`, and inspect `WL*` waterways + object erasure in `WoWViewer`
