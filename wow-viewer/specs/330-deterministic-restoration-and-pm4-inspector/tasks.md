---
description: "Task list for Spec 330 — Deterministic Development Restoration, Fast Titi-Faithful PM4 Mastering & Calm Hover-Tooltip Inspector"
---

# Tasks: Spec 330 — Deterministic Restoration, Fast PM4 Mastering & Calm Inspector

**Input**: Design documents from `specs/330-deterministic-restoration-and-pm4-inspector/`
**Prerequisites**: `spec.md`, `plan.md`, `checklists/requirements.md`
**Fresh-Chat Entry Point**: Start directly at **Phase 1 (`T001`–`T009`)**.

## Phase 1: US1 — Fast, Titi-Faithful Modular PM4 Mastering + `1.0` (50°) Vanilla WMO Mode (P1)

**Goal**: Fix the 213 s / 121 MB `AhnQiraj_29_48.pm4` link explosion, extract 4 modular classes out of `Pm4NavmeshMasterBuilder.cs` (bringing it well below 2,000 lines), sync Titi's 2026-12-31 PM rules, and expose `--pm4-version 1.0|3.3.5` (50° vs 53° WMO floor cutoff; terrain & M2s stay at 53°).

- [x] T001 [P] [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4FloorTree.cs` (3D AABB k-d tree, `FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096`) — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T002 [P] [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4TileSight.cs` (16-yd 2D blocker grid, model-local ray-triangle occlusion, `LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f`) — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T003 [P] [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4VertexPool.cs` (O(1) 27-cell 3D spatial hash, `VERTEX_MERGE_DISTANCE = 0.01f`) — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T004 [US1] Create `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4FloorLinker.cs` (`CPathPortalCover`, 3-pass `Shared`→`Collinear`→`Gap` with `LINK_MAX_GAP = 1.0f`, room-clipped wall quads, `m_front` gap planes, `int` link cap inside inner candidate loop, `DropOneWayLinks()`) — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T005 [US1] Update `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4MasteringModels.cs` and `Pm4NavmeshMasterBuilder.cs` to delegate to `Pm4FloorTree`/`Pm4TileSight`/`Pm4FloorLinker`/`Pm4VertexPool`, support `Pm4MasteringVersion` (`Vanilla10` = `0.642788f` / 50° vs `Wrath335` = `0.601815f` / 53° for WMO Stage-1 floors only; terrain & M2s remain 53°), and use whole-map `floor(coord * 0.96f)` float32 ground-cell lookup (`OO_COORD_TO_SUBCHUNK`) for `MPRL` edge contacts — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T006 [P] [US1] Update `wow-viewer/src/core/WowViewer.Core.PM4/Mastering/Pm4MprrQuadtreeBuilder.cs` with Titi's `PATHCHUNKLIQUIDS` 9×9 vertex-wetness rule (format-2 ocean layers write no heights) and double-precision normal length (`1 / length`) for WMO cover rays — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T007 [P] [US1] Update `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` to skip WMO groups flagged `MOGP 0x80` (unreachable groups) — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T008 [P] [US1] Expose `--pm4-version 1.0|3.3.5` (default `3.3.5`) on `tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4MasterCommand.cs`, plus thin passthroughs on `tools/converter/WowViewer.Tool.Converter/Pm4MasterCommand.cs` and `tools/inspect/WowViewer.Tool.Inspect/Pm4MasterCommandSupport.cs` — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)
- [x] T009 [US1] Add `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4FloorLinkerAndRulesTests.cs` (dense multi-story floor cap/symmetry test, `CPathPortalCover` rejection, `Pm4TileSight` occlusion, `PATHCHUNKLIQUIDS` 9×9 + format-2 ocean, `1.0` 50° vs `3.3.5` 53° WMO-only cutoff, `MOGP 0x80` skip) and run `Core.PM4.Tests` — [receipt](evidence/phase1-implementation-receipt-2026-12-31.md)

**Independent test**: `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug` passes; `Pm4NavmeshMasterBuilder.cs` is well under 2,000 lines. Operator confirms bounded `AhnQiraj` mastering completes in seconds with `AhnQiraj_29_48.pm4` < 5 MB.

---

## Phase 2: US2 — Texture-Invariant Whole-Tile & Macro-Region Donor Matching (P1)

**Goal**: Match seasonal/retextured clones (e.g. Winter Arathi Basin) deterministically by decoupling geometry matching from RGB albedo texture copying.

- [ ] T010 [US2] Enhance `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4MprrDonorMatcher.cs` to expose clean steep/cover/liquid structural similarity scores alongside macro-region offset consensus
- [ ] T011 [US2] Implement Sobel gradient magnitude/orientation + high-pass luminance NCC descriptor helper (pure C# in `tools/minimap-lab/WowViewer.Tool.MinimapLab/` or `Core.PM4`)
- [ ] T012 [US2] Update `DevelopmentDeterministicRestoreCommand.cs` Tier 2 to replace single RGB Pearson gating (`>= 0.55`) with decoupled **Geometry Gate** (Sobel + high-pass luminance NCC + `MPRR`) and **RGB Albedo Gate** (copy donor `MCLY`/`MCAL`/`MTEX` only when RGB agrees; otherwise bake target minimap into MCCV)
- [ ] T013 [US2] Preserve Amendment A4 guards (Tier 1 protection, `3.3.5` donor rejection by default, no mirrored objects)
- [ ] T014 [US2] Add `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/RetexturedDonorMatchTests.cs` (identical height/hillshade, swapped grass→snow albedo passes Tier 2 geometry + objects while keeping target snow MCCV) and run `MinimapLab.Tests`

**Independent test**: `dotnet test wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Release` passes.

---

## Phase 3: US3 — Calm Titi-Inspired PM4 Pathing Inspector UI & 3D Hover Tooltips (P2)

**Goal**: Replace scattered PM4 controls with a single calm Pathing Inspector panel modeled on Titi's `WowEditPathing.cpp`/`PathingDlg.cpp`, add 3D raycast mouse-over tooltips, and add clear standalone-WDT missing-client feedback.

- [ ] T015 [US3] Create `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4PathingInspectorPanel.cs` using `SharedUiWidgets` (6 grouped checkbox sections with inline color swatches: `M2`, `WMO` by flags, `Links` by kind, `Graph`, `Terrain MPRR`, `Contacts MPRL`; per-group `Fill`/`Outlines`; global `Draw Through` & `Frustum Cull`; `Building State` `0..3 / All`; live tile/view counts)
- [ ] T016 [US3] Create `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4HoverTooltipService.cs` (raycast against visible PM4 polygons, link portals, `MPRR` cells, and `MPRL` contacts; format decoded Titi semantics + matched WMO/M2 path when provenance is loaded)
- [ ] T017 [US3] Wire `Pm4PathingInspectorPanel` and `Pm4HoverTooltipService` into existing PM4 overlay/workbench host with **zero new members** in `WorldScene` or `ViewerApp`
- [ ] T018 [US3] Add clear actionable status/prompt when opening a loose `.wdt` without a configured game client root
- [ ] T019 [US3] Update `wow-viewer/docs/architecture/viewer-ui-surface-inventory.md` and run `Verify-UiReference.ps1` (errors = 0)
- [ ] T020 [US3] Add focused unit tests for decoded tooltip formatting (`MSUR`/`MSLK`/`MPRR`/`MPRL`) and loose-WDT missing-client message
- [ ] T021 [US3] Build `WoWViewer.csproj` (`-c Release`, 0 errors)

**Independent test**: `WoWViewer` builds cleanly, `Verify-UiReference.ps1` reports 0 errors, and tooltip/WDT-prompt tests pass. Live hover inspection and visual check are operator-owned.

---

## Phase 4: US4 — Clean Smooth Terrain with Sharp Ridgelines (Zero Chunk-Donor Noise) (P2)

**Goal**: Make Tier 3/4 tiles clean, smooth, honestly anchored terrain with sharp ridgelines only where `MPRR` steepness and minimap Sobel creases agree — zero chunk-donor patchwork.

- [ ] T022 [US4] Create cohesive helper `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/DevelopmentSmoothTerrainBuilder.cs` assembling smooth WDL 17×17 + `WL*` bed/bank + `MPRL` anchored heightfields
- [ ] T023 [US4] Add deterministic ridgeline preservation gated on agreement between `MPRR` steepness boundaries and minimap Sobel ridge creases (no synthetic mid-frequency bumps or chunk-donor patches)
- [ ] T024 [US4] Wire Tier 3/4 path in `DevelopmentDeterministicRestoreCommand.cs` (baking minimap into MCCV when untextured, keeping Tier 1 untouched)
- [ ] T025 [US4] Add `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/SmoothRidgelineTerrainTests.cs` verifying anchor adherence, smoothness on flat tiles, selective ridge sharpness, and zero Tier 1 modification

**Independent test**: `MinimapLab.Tests` passes with zero regressions.

---

## Phase 5: Verification, Docs Sync & Operator Proof Handoff

- [ ] T026 Verify zero new members in `WorldScene`/`ViewerApp`, all touched files ≤ ~2,000 lines, zero hardcoded client paths, and full targeted test suites pass
- [ ] T027 Write §9.2 receipt under `specs/330-deterministic-restoration-and-pm4-inspector/evidence/` and update `STATUS.md` + `activeContext.md`
- [ ] T028 Hand operator exact PowerShell 7 commands for bounded `AhnQiraj` mastering smoke, `restore-development` run (incl. Winter BG check), and live `WoWViewer` visual acceptance (grouped inspector, hover tooltips, standalone WDT prompt)

---

## Dependencies

- **Phase 1 (`T001`–`T009`)** runs first (`T001`, `T002`, `T003`, `T006`, `T007`, `T008` are parallelizable; `T004` uses `T001`–`T003`; `T005` wires all four; `T009` verifies).
- **Phase 2 (`T010`–`T014`)** and **Phase 3 (`T015`–`T021`)** are independent once Phase 1 lands.
- **Phase 4 (`T022`–`T025`)** builds cleanly after Phase 2.
- **Phase 5 (`T026`–`T028`)** closes out the spec.
