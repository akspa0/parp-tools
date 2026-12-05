---
description: "Task breakdown for Spec 304: PM4, WL*, and LIT Forensic Decode, Rendering & WoWEdit Weld/Unweld"
---

# Tasks: PM4, WL\*, and LIT Forensic Decode, Rendering & WoWEdit Weld/Unweld

**Input**: Design documents from `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/` (`spec.md`, `research.md`, `data-model.md`, `plan.md`)

**Governance Rules (`AGENTS.md §4, §9, §10, §11`)**:
- Do NOT begin Phase 1+ code edits until the operator approves Spec 304 and Phase 0 forensic probes confirm contracts.
- Every checked `[x]` task MUST carry a compliant `§9.2` receipt in `evidence/` with changed file paths, exact verification commands/exit codes, and criterion-to-real-output evidence.
- Zero new members in `WorldScene` or `ViewerApp`; zero edits to frozen archive/terrain/WMO/M2 readers or `AlphaWdtWriter.cs`.
- All UI controls MUST use `SharedUiWidgets` and pass `wow-viewer/eng/ui/Verify-UiReference.ps1`.

---

## Phase 0: Read-Only Forensic Probes & Evidence Baseline

**Purpose**: Resolve all remaining open format anomalies (`Exp M1/M2`, `Exp L1/L2`, `Exp C1/C2`, `Exp S1/S2/P1/H1`, `Exp W1`) on real `test_data` corpora with positive + shuffled negative controls before editing any writers or UI workbenches.

- [x] T001 [P] Implement read-only `MPRR` 16-byte block probes `Exp M1` (`76,463` liquid leaves with quarter-yard height) and `Exp M2` (leaf MPRL range partition) in `Pm4Phase0ForensicProbe.cs` + `inspect phase0-forensic`. Receipt: [`phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) §3.
- [x] T002 [P] Implement read-only `MSLK` directionality (`Exp L1`: flag-1 edge ordinal, signed dZ) and `Exp L2` reciprocity probes in `Pm4Phase0ForensicProbe.cs`. Receipt: [`phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) §3.
- [x] T003 [P] Implement read-only `MSCN` count-identity / portal (`Exp C1`) and centroid / duplicate-loop (`Exp C2`) probes in `Pm4Phase0ForensicProbe.cs`. Receipt: [`phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) §3.
- [x] T004 [P] Implement read-only field probes `Exp S1` (`MSUR._0x1C` placement Z), `Exp S2` (classes 20/21), `Exp P1` (`MPRL._0x14/_0x16` edge ordinal), and `Exp H1` (`MSHD`) in `Pm4Phase0ForensicProbe.cs`. Receipt: [`phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) §3.
- [x] T005 [P] Implement read-only `WL*` `Data[0..63]` weld-slot probe (`Exp W1`) in `WlWeldSlotProbe.cs` across all `3,949` real blocks. Receipt: [`phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) §3.
- [x] T006 Execute Phase 0 probes on real `wow-viewer/test_data/` corpora and record positive vs. negative control results in `evidence/phase0-forensic-receipt.md` (+ machine-readable `evidence/phase0-probe-data.json`). **Gate MET 2026-12-04:** M2 containment resolved (`98.37%` at 3-cell, `100%` at 8-cell) and W1 resolved (`100%` shared-boundary-vertex vs `5.77%` shuffled; slots `12..15` axial edges, `0..11` corner links). Phase 1 unblocked subject to operator `�9.1` approval.

**Checkpoint**: `Exp W1` and PM4 open anomalies settled and recorded in `evidence/phase0-forensic-receipt.md`.

---

## Phase 1: Foundational Core Models & Reader/Writer Parity

**Purpose**: Establish single canonical core models and fix reader/interpolation bugs shared across CLI, tests, and viewer before UI/rendering work begins.

### PM4 Core Foundation
- [x] T007 Replace `0xFFFF` run slicing with `MprrBlock16` 16-byte block parser (`Leaf`, `InternalQuadtree`, `FlaggedVariant`) in `wow-viewer/src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs` and `wow-viewer/src/core/WowViewer.Core.PM4/Research/Pm4MprrAnalyzer.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T008 Add unit tests verifying `100%` ordered `512×512` leaves and `< N_blk` internal quadtree pointers on real `development` PM4 chunks in `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4PointReferenceProbeTests.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.

### WL\* Core Consolidation & Writer
- [x] T009 Consolidate duplicate `WlFile` models (`wow-viewer/src/core/WowViewer.Core/Maps/WlFile.cs` and `wow-viewer/src/core/WowViewer.Core.IO/Liquids/WlFile.cs`) into canonical `WlFileDocument`, `WlBlockRecord`, and `WlWeldLink[16]`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T010 Upgrade `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlFileReader.cs` to preserve `RawLiquidType`, `CoordX`/`CoordY`, decoded `WlWeldLink[16]` (`Data[0..63]`), `Data[64..79]`, and `4`/`5`-byte trailing footers (`Block2Count`, `Block2Entries`, `TrailingFlagByte`) across `Version == 0, 1, 2`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T011 Implement byte-accurate binary writer `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlFileWriter.cs` and update `wow-viewer/src/core/WowViewer.Core.IO/Liquids/WlToLiquidConverter.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T012 Add `WL*` round-trip tests across real `original_development` `.wlw`/`.wlm`/`.wll` files (`70 / 70` byte-exact round-trip + `Version 0/1/2` trailers) in `wow-viewer/tests/WowViewer.Core.Tests/LiquidConvergenceAnalyzerTests.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.

### LIT Core Reader & Math Fixes
- [x] T013 [P] Fix `LitLightHeaderProfile.IsDefault` (`ChunkRadius ∈ {0, -1}`), `FalloffEnd` (`Dropoff` outer radius instead of additive `Radius + Dropoff`), and `ReadVersion02PreAlphaHeader` (preserve `0x44..0x83` second local light + DataSet 1 tracks) in `wow-viewer/src/core/WowViewer.Core.IO/Lit/LitProfileModels.cs`, `LitProfileReader.cs`, and `wow-viewer/src/core/WowViewer.Core/Lit/LitListEntrySummary.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T014 [P] Preserve negative `FogStartScalar` (`-2.0..0.0`) by removing `[0, 1]` lower clamp in `wow-viewer/src/core/WowViewer.Core/Terrain/TerrainLightingMath.cs`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T015 Update `wow-viewer/tests/WowViewer.Core.Tests/LitProfileReaderTests.cs` and `TerrainLightingMathTests.cs` against real `areatest.lit` and `lights.lit` fixtures (`0x44..0x83` local light, DataSet 1 RGB tracks, `56/56` `Dropoff > Radius`, negative `FogStartScalar`). Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md) §3.
- [x] T016 Capture Phase 1 core validation receipt (`dotnet test` outputs + `70/70` WL\* round-trip + LIT/PM4 metrics) in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase1-core-receipt.md`. Receipt: [`phase1-core-receipt.md`](evidence/phase1-core-receipt.md).

**Checkpoint**: Core readers, writers, and math tests green; user story implementation phases unlocked.

---

## Phase 2: User Story 1 — PM4/PD4 Viewer Decoding & Rendering Fixes (Priority: P1)

**Goal**: Fix all `7` verified viewer decoding/rendering bugs so `.pd4` loose loads, cross-tile `MSLK` stitching, target-tile filtering, `MPRL._0x04` joins, separate wall geometry, world-space centroids/heights, and `ComputeTileFingerprint` work accurately without adding `WorldScene` or `ViewerApp` members.

**Independent Test**: Run `WowViewer.Core.PM4.Tests` and `WowViewer.Core.Tests` covering PD4 routing, cross-tile `LinkId` filtering, `MPRL._0x04` join, wall buffer decoupling, world centroid/Z calculation, and complete fingerprint invalidation.

### Tests for User Story 1
- [x] T017 [P] [US1] Add unit tests covering loose `.pd4` routing (`Pd4ResearchReader`), `LinkId` target-tile filtering vs. cross-tile collisions, `MPRL._0x04` join, decoupled wall buffers, world-space centroid/Z bounds, and all missing `ComputeTileFingerprint` hash terms in `wow-viewer/tests/WowViewer.Core.PM4.Tests/`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.

### Implementation for User Story 1
- [x] T018 [P] [US1] Route `.pd4` files in `LoadLoosePm4File` through `Pd4ResearchReader` preserving `(y,x,z)` coordinates without subtracting `MapOrigin` in `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.
- [x] T019 [P] [US1] Populate `MslkCrossTileTargets` and `OwnedSurfaceIndices` and remove invalid `tileMscn[(int)h.DominantMscnRefIndex]` indexing in `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4CompoundObjectService.cs`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.
- [x] T020 [US1] Enforce target-tile `(LinkId & 0xFF, (LinkId >> 8) & 0xFF) == (fileTileX, fileTileY)` checks on local surface matching and fix `CollectLinkedPositionRefs` to join `MSLK._0x04 == MPRL._0x04` in `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayGeometry.cs`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.
- [x] T021 [P] [US1] Retire legacy `MSUR._0x18 -> MSCN` connector indexing (`Pm4PlacementMath.BuildConnectorKeys`, `SplitSurfaceGroupByMscnRef`) and legacy `MPRL._0x04` packed-angle math (`Pm4OverlayMprlHelpers.cs`, `Pm4PlacementMath.cs`), and fix stale `MSUR.0x08` XML comment to `MSUR.+0x00` in `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4ColorCodingEngine.cs`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3 (viewer helpers removed; `Pm4PlacementMath` scoring path retained as a recorded follow-up).
- [x] T022 [US1] Isolate `MSLK` wall triangles/lines out of `Pm4OverlayObject` floor buffers in `Pm4OverlayGeometry.cs`, `Pm4OverlayObject.cs`, and `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs` so walls use `ColorWall` and toggle cleanly via `Pm4ShowPathWalls`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.
- [x] T023 [US1] Fix centroid pin localization (`PlacementAnchor + Center`), world-Z `_pm4MinObjectZ`/`_pm4MaxObjectZ` (`ElevationRamp` & `ColorMode.Height`), and add all missing filter/transform/highlight/Z-range/group-key hashes to `ComputeTileFingerprint` in `Pm4OverlayMeshRenderer.cs`, `Pm4OverlayScene.cs`, and `Pm4OverlayScene.Selection.cs` / `Pm4OverlayScene.Reports.cs`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md) §3.
- [x] T024 [US1] Capture Phase 2 PM4/PD4 receipt (file paths, `0` new `WorldScene`/`ViewerApp` members check, `dotnet test` PM4 output) in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase2-pm4-viewer-receipt.md`. Receipt: [`phase2-pm4-viewer-receipt.md`](evidence/phase2-pm4-viewer-receipt.md).

**Checkpoint**: User Story 1 complete and independently verified via unit/integration tests.

---

## Phase 3: User Story 2 — WL\* Alignment, Terrain Clipping & WoWEdit Weld/Unweld (Priority: P1)

**Goal**: Place `WL*` surfaces at true WoW world coordinates matching `MH2O`/`MCLQ` elevations, fix `WlLiquidRasterizer` tile AABB overlap, expose terrain-skirt display modes and `.wll`/`.wlm`/`.wlw` materials, and build owned `WlEditService` + `WlOverlayWorkbench` for interactive Weld/Unweld editing and `.wl*` saving.

**Independent Test**: Verify `>= 51/60` `original_development` `WL*` files overlap true ADT basins (`ΔZ < 0.01` yd against `MH2O`), verify `WlLiquidRasterizer.BelongsToTile` captures straddling blocks, verify `WlEditService` Weld/Unweld updates `Data[0..63]` links & snaps/frees vertices with undo/redo + binary round-trip, and run `Verify-UiReference.ps1`.

### Tests for User Story 2
- [x] T025 [P] [US2] Add coordinate-alignment, full-AABB `BelongsToTile`, `SkirtDimmed`/`ClippedAboveTerrain`, and Weld/Unweld + undo/redo tests in `wow-viewer/tests/WowViewer.Core.Editor.Tests/` and `wow-viewer/tests/WowViewer.Core.Tests/LiquidConvergenceAnalyzerTests.cs`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.

### Implementation for User Story 2
- [x] T026 [US2] Fix `WlLiquidLoader` coordinate mapping (`WowWorldAligned` default `(MapOrigin - v.Y, MapOrigin - v.X, v.Z)`, true `(tx, ty)` binning, retaining opt-in `LegacyUnswapped` diagnostic toggle), add `RawProjectPlanes` / `SkirtDimmed` / `ClippedAboveTerrain` display modes, and apply `.wll`/`.wlm`/`.wlw` liquid type styling in `wow-viewer/src/viewer/WoWViewer/Terrain/WlLiquidLoader.cs`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.
- [x] T027 [P] [US2] Fix `BelongsToTile` to test the full 16-vertex XY AABB against tile bounds in `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlLiquidRasterizer.cs`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.
- [x] T028 [US2] Implement owned `WlEditService` (`WeldBlocks`, `UnweldBlocks`, `SetBlockHeight`, shared vertex snap, reciprocal `Data[0..63]` slot update per `Exp W1`, undo/redo deltas, and `WlFileWriter` export) in `wow-viewer/src/core/WowViewer.Core.Editor/Liquids/WlEditService.cs`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.
- [x] T029 [US2] Implement `WlOverlayWorkbench` panel using `SharedUiWidgets` (file load/save, display mode toggle, ADT `MH2O`/`MCLQ` height delta inspector, weld-seam visualization, Weld/Unweld actions, Z editor, Undo/Redo) in `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Liquid/WlOverlayWorkbench.cs` with zero new `WorldScene` or `ViewerApp` members. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.
- [x] T030 [US2] Register all new `WlOverlayWorkbench` UI controls in `wow-viewer/eng/ui/ui-controls.json` and validate with `wow-viewer/eng/ui/Verify-UiReference.ps1`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md) §3.
- [x] T031 [US2] Capture Phase 3 WL\* & Weld/Unweld receipt in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase3-wl-edit-receipt.md`. Receipt: [`phase3-wl-edit-receipt.md`](evidence/phase3-wl-edit-receipt.md).

**Checkpoint**: User Story 2 complete and independently verified (alignment + Weld/Unweld + UI registry pass).

---

## Phase 4: User Story 3 — LIT Local Zones, Multi-Band Sky, Water/Shadow/Weather/Underwater & Solar Option (Priority: P2)

**Goal**: Bring viewer LIT evaluation and rendering in line with authentic `lights.lit` / `0.5.3` client semantics (`FalloffEnd` normalized local zone blending, `Track 7/9` float keying, negative `FogStartScalar`, `5`-band sky + Sun/Halo/Cloud, `WaterLight`/`WaterDark`, `GroundShadow`, Group `1`/`2` storm/underwater switching, and optional 2-cycle `Native0533368WorldLightDirection`) via owned `LitAtmosphereBridge`.

**Independent Test**: Run `LitLoader` & renderer unit tests on `lights.lit` confirming Track `7`/`9` float curves ignore trailing stale slots, negative `FogStartScalar` computes dense near fog, normalized local zone blend weights are order-independent, and `Verify-UiReference.ps1` passes with new LIT/Solar toggles registered.

### Tests for User Story 3
- [ ] T032 [P] [US3] Add tests for `Track 7`/`Track 9` timestamped `FloatBands` (stale trailing values ignored, midnight wrap), normalized order-independent local zone falloff blending, Group `1`/`2` selection fallback, and `Native0533368WorldLightDirection` switch in `wow-viewer/tests/WowViewer.Core.Tests/`

### Implementation for User Story 3
- [ ] T033 [US3] Fix `LitLoader.cs` (`FalloffEnd` outer radius, normalized radial local-zone blending, `Track 7`/`Track 9` float curve interpolation, Group `1` Storm & Group `2` ClearWater evaluation, and full 18-track output snapshot) in `wow-viewer/src/viewer/WoWViewer/Terrain/LitLoader.cs`
- [ ] T034 [US3] Create owned service `LitAtmosphereBridge` in `wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/LitAtmosphereBridge.cs` wired through `SceneAtmosphere.cs` (zero new `WorldScene` / `ViewerApp` members) to feed local-zone toggle, weather storm weight, camera-underwater detection, 5-band sky + Sun/Halo/Cloud tracks, `WaterLight`/`WaterDark`, `GroundShadow`, and solar curve toggle
- [ ] T035 [P] [US3] Upgrade `wow-viewer/src/viewer/WoWViewer/Rendering/SkyDomeRenderer.cs` (and shader uniforms) to evaluate all `5` sky gradient bands (`Tracks 2..6`), `Sun`/`SunHalo` (`9, 10`), `Cloud` (`12`), `FloatBands[2..5]`, and `HighlightSky` with backwards-compatible fallback when LIT is inactive
- [ ] T036 [P] [US3] Wire LIT `WaterLight`/`WaterDark` (`Tracks 16, 17`) into `wow-viewer/src/viewer/WoWViewer/Terrain/LiquidRenderer.cs`, `wow-viewer/src/core/WowViewer.Core.Renderer/Liquid/LiquidRenderer.cs`, and `wow-viewer/src/viewer/WoWViewer/Rendering/WmoLiquidRenderer.cs`, and wire LIT `GroundShadow` (`Tracks 8, 15`) into `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainRenderer.cs`
- [ ] T037 [US3] Add opt-in `Native0533368WorldLightDirection` toggle alongside `TerrainSolarDirection` in `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainLighting.cs`, expose LIT local-zone/weather/solar toggles via `SharedUiWidgets`, register in `wow-viewer/eng/ui/ui-controls.json`, and run `Verify-UiReference.ps1`
- [ ] T038 [US3] Capture Phase 4 LIT rendering receipt in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4-lit-rendering-receipt.md`

**Checkpoint**: User Story 3 complete and independently verified.

---

## Phase 4B: User Story 4 — `0.5.3.3368 WoWClient.exe` REA/Ghidra Audit & Dead-Code Archaeology (Priority: P2)

> **DEFERRED by operator 2026-12-04.** All `T044`–`T053` are on hold; effort is directed to PM4/WL\*
> work (Phase 0 complete, Phase 1 gated on operator review). No REA session, evidence bundle, or
> binary audit is to be started until the operator lifts this deferral and supplies the
> `0.5.3.3368` `WoWClient.exe` path.

**Goal**: Verify 100% Alpha reader fidelity (`Exp A1..A6`), cross-verify US2/US3 liquid and LIT math against client code (`Exp A2`, `Exp A3`), catalog historically significant dead/unreferenced engine code (`Exp A7`), and produce technical documentation backed by REA Evidence IDs — without modifying frozen working readers (`AGENTS.md §4`).

**Note on Sequencing**: `T044`–`T046` (`Exp A2` LIT & `Exp A3` WL\*/liquid) may run concurrently during Phase 0B as soon as `<client-root>/WoWClient.exe` (`0.5.3.3368`) is supplied, locking US2/US3 formulas against the client binary before Phase 3/4 lock.

**Independent Test**: Open `<client-root>/WoWClient.exe` via `rea:open_binary` (`provider_id: "ghidra"`), execute `Exp A1..A7`, export `evidence/rea-053-evidence-bundle.json`, close the binary (`rea:close_binary`), and audit `evidence/alpha-053-rea-ledger.md`.

- [ ] T044 [US4] Open operator-supplied `<client-root>/WoWClient.exe` (`0.5.3.3368`) via `rea:open_binary` (`provider_id: "ghidra"`), pin binary SHA-256 + segments (`list_segments`, `read_binary_inventory_summary`), and verify existing anchors (`0x699000` `CMapChunk::Create`, `0x69a0c0` `CreateRefs`)
- [ ] T045 [P] [US4] Run `Exp A2` (`LIT`, Sky, Fog, Weather, Underwater & Solar) in REA (`search_strings`, `xrefs`, `analyze_function`, `procedure_pseudo_code`) cross-verifying `areatest.lit` v2 headers, `Dropoff = FalloffEnd`, `Track 7`/`Track 9` `FloatBands`, negative `FogStartScalar`, `Tracks 0..17`, `Groups 0..3`, and 2-cycle `phiTable` against US3
- [ ] T046 [P] [US4] Run `Exp A3` (`WL*` / Map-Water & Liquid Renderer) in REA (`search_strings`, `search_bytes`, `analyze_function`) verifying liquid vertex/depth/alpha/UV math and searching for surviving WorldEdit / `*QIL` / `WLW` remnants
- [ ] T047 [P] [US4] Run `Exp A1` (Alpha WDT / `MCNK` / `MCVT` / `MCNR` / `MCLY` / `MCAL` / `MCSH` / `MCLQ` / `MDDF` / `MODF`) in REA and diff every read offset/bitflag against `wow-viewer/src/core/WowViewer.Core.IO/Maps/` & `AlphaTerrainAdapter`
- [ ] T048 [P] [US4] Run `Exp A4` (`WMO v14`: `CMapObj`, `CMapObjGroup`, `MOMO`, `MOHD`, `MOMT`, `MOGP`, `MOPY`, `MOCV`, `MOLT`, `MODD`, `MFOG`, `MLIQ`, BSP/portals) in REA and diff against `WmoV14ToV17Converter.cs` & `WmoFullLoader.cs`
- [ ] T049 [P] [US4] Run `Exp A5` (Alpha `MDX` `MDLX` chunk readers) & `Exp A6` (`BLP0`/`BLP1` & Alpha `DBC` structs) in REA and diff against `wow-viewer/src/core/WowViewer.Core.IO/M2/`, `Blp/`, and `Dbc/`
- [ ] T050 [US4] Run `Exp A7` (Dead Code, Unreferenced Functions, Debug/Console Commands & Unused FourCCs) in REA (`list_procedures`, caller-count-0 filtering on World/Map/Light/Model/Liquid subsystems, string/FourCC xrefs) cataloging historically significant unused code with `Observed`/`Inferred`/`Unknown` tags
- [ ] T051 [US4] Export portable REA evidence bundle to `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/rea-053-evidence-bundle.json`, call `rea:close_binary`, and record full parity/discrepancy & dead-code ledger in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/alpha-053-rea-ledger.md`
- [ ] T052 [US4] Author technical reference `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md` and sync validated findings into `wow-viewer/docs/wowdev-wiki/alpha-draft.md`, `lit-draft.md`, and `wl-draft.md` citing REA Evidence IDs and virtual addresses
- [ ] T053 [US4] **[Operator Gate — Frozen Reader Review]** Review `VerifiedBug` / `UnparsedHiddenField` entries in `evidence/alpha-053-rea-ledger.md` with operator approval before opening any bounded fix to frozen Alpha readers (`AGENTS.md §4`, `§9.1`)

**Checkpoint**: User Story 4 REA binary audit complete, evidence bundle archived locally, binary closed, and technical reference authored.

---

## Phase 4C: User Story 5 — Weak-Signal Terrain (`±2.778` / `33.333×`) & Hidden Map-Construction Residue Forensics (Priority: P2)

**Goal**: Fix weak-signal detection for raw-delta `MCVT` precision and arbitrary/eraser scale factors (`33.333×` / `Z = ±2.778` in `0.5.3` and designer-configured factors later), scan `ADT`, `Alpha WDT`, and `PM4` chunks for uncleaned WoWEdit construction residue, and expose results in a sibling `MapResidueWorkbenchService` without touching frozen readers or growing `TerrainWeakSignalRestoreService.cs` past `2,000` lines.

**Independent Test**: Run `Exp R1..R6` probes (`evidence/phase4c-map-residue-receipt.md`), pass `MapResidueScannerTests.cs` (`|Z| > 500` ULP raw-delta, band-free compression, `MCNR` ratio, multi-chunk residue, flat/noise null controls), and verify `Verify-UiReference.ps1` + `< 2,000`-line file budget.

- [ ] T054 [P] [US5] Run read-only probe `Exp R1` (raw-delta `MCVT` level counting, `Z = ±2.778` / `33.333×` cluster spike, arbitrary designer-scale estimation, `MCNR`-vs-`MCVT` gradient mismatch, cross-tile continuity vs. flat/noise null controls) across `wow-viewer/test_data/` and optional configured client maps
- [ ] T055 [P] [US5] Run read-only probes `Exp R2` (holed-cell & sub-liquid geometry/paint/shadow residue) and `Exp R3` (orphan `MTEX`/`MMDX`/`MWMO`, unreferenced/buried `MDDF`/`MODF` respecting split `_obj0`/`_tex0`, trailing `MCAL`, disabled-`MCLQ` `0x0F` heights, phantom `MCSH`, and `MCNK`/`Alpha WDT` header slack bytes)
- [ ] T056 [US5] Run read-only probes `Exp R4` (`PM4 ↔ ADT` ghost-structure correlation) and `Exp R5` (check `33.33333` / `2.77778` / `100/36` / `1/36` constants in `0.5.3.3368` REA session) and capture calibrated `Exp R1..R6` metrics + negative controls in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4c-map-residue-receipt.md`
- [ ] T057 [P] [US5] Add unit tests for raw-delta `MCVT` ULP resilience (`|Z| > 500`), band-free `IsCompressedRange`, `InAlphaEraserBand` (`±2.778`), `MCNR`-vs-`MCVT` mismatch, orphan/trailing/disabled-`MCLQ`/header-slack detection, and flat/noise null controls in `wow-viewer/tests/WowViewer.Core.Tests/MapResidueScannerTests.cs`
- [ ] T058 [US5] Implement `WeakSignalResidueModels.cs` (`wow-viewer/src/core/WowViewer.Core/Maps/`) and `MapResidueScanner.cs` (`wow-viewer/src/core/WowViewer.Core.IO/Maps/`) using existing read-only parsing contracts (zero edits to frozen format readers)
- [ ] T059 [US5] Implement sibling `MapResidueWorkbenchService.cs` (`SharedUiWidgets`) in `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/MapResidueWorkbenchService.cs` wiring `WeakSignalDetector.EstimateFactorFromRanges` and typed residue reports while keeping `TerrainWeakSignalRestoreService.cs` `< 2,000` lines and adding `0` `WorldScene`/`ViewerApp` members
- [ ] T060 [US5] Register all new `MapResidueWorkbenchService` controls in `wow-viewer/eng/ui/ui-controls.json` and pass `wow-viewer/eng/ui/Verify-UiReference.ps1`
- [ ] T061 [US5] Author technical reference `wow-viewer/docs/research/wow-map-hidden-residue-and-weak-signals.md` and sync confirmed hidden-data/eraser findings into `wow-viewer/docs/wowdev-wiki/alpha-draft.md`, `adt-v18-followups.md`, and `pm4-pd4-draft.md`
- [ ] T062 [US5] **[Operator Visual Proof — US5]** Inspect raw-delta weak-signal amplified terrain (`±2.778` / arbitrary factor) and chunk-residue overlays (holed geometry, orphan placements, phantom `MCSH`, `PM4` ghosts) in live `WoWViewer` Archaeology workbench; record signoff in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md`

**Checkpoint**: User Story 5 weak-signal & map-residue forensics complete and verified.

---

## Phase 4D (Amendment A1): MPRR Terrain Mesh Reconstruction & Complete ADT Export

**Purpose**: Operator-approved 2026-12-05 scope: reconstruct terrain meshes from MPRR leaf data and build new ADTs with complete terrain meshes. Z source is hybrid: donor ADT MCVT where available, WDL + MPRL ground contacts otherwise; MPRR supplies cell classification and liquid height throughout.

- [x] T064 [US6] Implement `MprrTerrainGrid` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/`: convert `MprrBlock16` leaves into a 512×512 cell classification grid with per-cell type flags and liquid height in yards; add unit tests on real `development` PM4 leaves. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md) §3.
- [x] T065 [US6] Implement `HybridTerrainHeightResolver` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/`: prefer donor ADT MCVT/MCNR via `LkAdtReader`, fall back to WDL outer/inner heights refined by MPRL ground contacts, and record per-MCNK provenance. Add tests for both paths. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md) §3.
- [x] T066 [US6] Implement `Pm4AdtTerrainExporter` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/`: build `LkAdtData` with 256 MCNKs, 145 MCVT heights and 448 MCNR normal bytes each, apply MPRR classification to MCNK liquid flags, write via `LkAdtWriter`, and emit a provenance manifest. Zero new `WorldScene`/`ViewerApp` members. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md) §3.
- [x] T067 [US6] Add CLI command `inspect pm4 export-adt-terrain` (thin wrapper only) with explicit input PM4, optional donor ADT, optional WDL, output directory and map name; no hardcoded client paths. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md) §3.
- [x] T068 [US6] Add real-corpus tests: at least 90% of PM4 tiles with a companion ADT export with MCVT/MCNR in all 256 MCNKs, donor heights bit-identical, fallback chunks finite and non-constant, and two consecutive exports byte-identical. Measured `280/280` (`100%`). Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md) §3.
- [x] T069 [US6] Capture `evidence/phase4d-mprr-adt-terrain-receipt.md` with §9.2 files/commands/criterion→real-output evidence. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](evidence/phase4d-mprr-adt-terrain-receipt.md).

**Checkpoint**: US6 complete; new ADTs carry complete terrain meshes with recorded Z provenance.

---

## Phase 4E (Amendment A2): Viewer PM4 Terrain / PM4 Objects Layers

**Purpose**: Operator-originated 2026-12-05 request: expose the reconstructed MPRR terrain in the viewer as a PM4 Terrain layer alongside PM4 Objects, with the existing master PM4 toggle gating both.

- [x] T070 [US7] Route PM4 Terrain and PM4 Objects through their own draw passes under the master `ShowPm4Overlay` toggle. [Source and headless receipt](evidence/phase4e-independent-terrain-receipt.md).
- [x] T071 [US7] Load the PM4 Terrain camera window independently and submit an ADT-aligned reconstructed mesh coloured by the MPRR classification grid. [Real-data mesh receipt](evidence/phase4e-independent-terrain-receipt.md).
- [x] T072 [US7] Add `PM4 Layers` section with `PM4 Terrain` / `PM4 Objects` checkboxes in the PM4 panel, register all three controls in `ui-controls.json`, regenerate `UI-REFERENCE.md`, and pass `Verify-UiReference.ps1` with `0` errors/`0` warnings. Receipt: [`phase4e-pm4-layer-toggles-receipt.md`](evidence/phase4e-pm4-layer-toggles-receipt.md) §3.
- [ ] T073 **[Operator Visual and Frame Timing Proof — US7]** Launch the rebuilt viewer on staged development data. Confirm terrain at viewer tile `(50,14)` with PM4 Objects and debug bounds off. Check X-Ray, relief, camera travel away and back, both layer toggles, and the master PM4 toggle. Repeat the hitch route with PM4 Objects enabled and with terrain alone. Record the visual result and frame timing in `evidence/final-receipt.md`.
- [x] T074 [US7] Move PM4 object preparation out of Scene Maintenance, preserve hull ownership across window merges, and add a breakdown for slow maintenance frames. [Scene Maintenance receipt](evidence/phase4e-scene-maintenance-receipt.md).

**Operator correction (2026-12-05).** The shared PM4 draw was inside the debug bounds condition, and the terrain vertices were outside the matching ADT tile. The independent terrain path replaces the affected implementation. [Earlier fixes](evidence/phase4e-fixes-receipt.md) and [current receipt](evidence/phase4e-independent-terrain-receipt.md).

**Checkpoint.** Real terrain-only data, ADT vertex parity, camera-window merges, and detached PM4 publication pass headless checks. T073 remains open for operator visual confirmation and frame timing.

---

## Phase 5: Docs Sync & Operator Real-Client Visual Proof Gates

**Purpose**: Reconcile `wowdev-wiki` drafts and reference documentation against proven code/probe results, then complete operator-owned live runtime visual verification.

- [ ] T039 Sync validated Spec 304 findings (`MPRR` 16B blocks, `Exp W1` `Data[0..63]` weld layout, `areatest.lit`/`lights.lit` header & Track 7/9 float behavior, renderer capabilities, US4 `0.5.3.3368` REA summary, and US5 `±2.778` / map-residue mechanisms) into `wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md`, `wl-draft.md`, `lit-draft.md`, `alpha-draft.md`, `adt-v18-followups.md`, `wow-viewer/docs/research/pm4-format-reference.md`, and `wow-viewer/docs/WoWViewer/USERGUIDE.md`
- [ ] T063 Audit active `wow-viewer/docs/` against `FR-037` (zero fabricated `"the community"` / wiki / folklore attributions; every wiki delta verified verbatim against cited wiki text)
- [ ] T040 Run full verification sweep: `dotnet build wow-viewer/WowViewer.slnx -c Debug`, `dotnet test wow-viewer/WowViewer.slnx -c Debug`, `Verify-UiReference.ps1`, file-size `< 2,000` lines check, `WorldScene`/`ViewerApp` zero-new-members check, and `AlphaWdtWriter.cs`/reader untouched check
- [ ] T041 **[Operator Visual Proof — US1]** Launch live `WoWViewer` on staged PM4/PD4 data and confirm loose `.pd4` rendering, cross-tile `MSLK` compound selection, decoupled wall colors (`ColorWall` & toggle), and world-space centroid pins / elevation colors
- [ ] T042 **[Operator Visual Proof — US2]** Launch live `WoWViewer` on `development` ADTs + `WL*` overlays (and optional reference WoWEdit screenshot if supplied), confirm basins align with `MH2O`/`MCLQ` heights, inspect `SkirtDimmed` vs `ClippedAboveTerrain`, and perform interactive Weld/Unweld + `.wlw` save/reload
- [ ] T043 **[Operator Visual Proof — US3]** Launch live `WoWViewer` on `development` with `lights.lit`, confirm local zone radial transitions, `5`-band sky + Sun/Halo/Cloud, `WaterLight`/`WaterDark`, underwater `ClearWater` + negative `FogStartScalar`, storm blend, and 2-cycle `0.5.3` solar toggle; record final signoff in `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md`

---

## Dependencies & Execution Order

- **Phase 0 -> Phase 1**: Phase 0 forensic probes (`T001–T006`) settle `Exp W1` (`Data[0..63]` slot convention) and PM4 sub-anomalies before `WlEditService` (`T028`) or PM4 match/classifier rules lock down.
- **Phase 0B / Phase 4B (US4 REA `0.5.3.3368`)**: `T044–T046` (`Exp A2` LIT & `Exp A3` WL\*/liquid) may start concurrently in Phase 0 as soon as `<client-root>/WoWClient.exe` is supplied so client formulas inform US2/US3; `T047–T053` audit WDT/WMO/MDX/BLP/DBC & dead code strictly read-only until `T053` operator approval. `Exp R5` (`T056`) also cross-checks terrain/eraser constants (`33.333`, `2.778`) inside the `0.5.3.3368` binary session.
- **Phase 1 -> US1 / US2 / US3 / US5**: Core `MprrBlock16` (`T007`), `WlFileDocument` + `WlFileWriter` (`T009–T011`), and `LitProfileReader` (`T013–T014`) unlock Phases 2, 3, and 4; Phase 4C (`US5`, `T054–T062`) runs in parallel cleanly on its own `MapResidueScanner` / `MapResidueWorkbenchService` vertical slice.
- **Docs & Operator Visual Proof (`Phase 5`)**: Runs after Phases 2–4, 4B & 4C gates pass.
