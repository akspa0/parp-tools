# Implementation Plan: PM4, WL\*, and LIT Forensic Decode, Rendering & WoWEdit Weld/Unweld

**Branch**: `304-pm4-wl-lit-forensic-decode-and-rendering` | **Date**: 2026-12-04 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from [`spec.md`](spec.md) and forensic baseline from [`research.md`](research.md)

---

## Summary

Execute a multi-phase forensic decode, core library consolidation, and viewer rendering/editing fix across five coupled development-map & `0.5.3` client subsystems without adding any members to `WorldScene` or `ViewerApp` or altering working game-archive/terrain readers:

1. **Phase 0 (Read-Only Forensic Probes):** Resolve the remaining open sub-anomalies in `MPRR` (`76,463` `0x08`-flag blocks & leaf/parent `MPRL[e0]` shift), `MSLK` (`0x02` vs `0x04` vs `0x08` directionality & `723` non-reciprocal edges), `MSCN` emission order, `MSUR._0x1C` (`6.42%` misses), `MSUR._0x00 ∈ {20, 21}`, `MPRL._0x14/_0x16`, `MSHD` extent padding, and exact `WL*` `Data[0..63]` weld slot mapping (`Exp W1`) with positive and shuffled negative controls.
2. **Phase 1 (Foundational Core Consolidation & Reader Fixes):** Land `MprrBlock16` parsing in `WowViewer.Core.PM4`, consolidate duplicate `WlFile` types into canonical `WlFileDocument` + `WlFileReader` + `WlFileWriter` with decoded `Data[0..63]` weld links, and fix `LitProfileReader` (`areatest.lit` second header & `ChunkRadius == 0`, `Dropoff = FalloffEnd`, Track `7`/`9` float keying).
3. **Phase 2 (US1 — PM4/PD4 Viewer Decode & Rendering Fixes):** Fix loose `.pd4` routing (`Pd4ResearchReader`), `Pm4CompoundObjectService` cross-tile `MSLK` target export, `Pm4OverlayGeometry` `LinkId` target-tile filtering & `MPRL._0x04` join, retirement of `MSUR._0x18 -> MSCN` and `MPRL._0x04` angle decoding, wall/floor buffer separation, world-space centroid/Z bounds, and complete VBO fingerprint hashing.
4. **Phase 3 (US2 — WL\* Alignment, Terrain Clipping & WoWEdit Weld/Unweld):** Align `WlLiquidLoader` to WoW world `(MO - v.Y, MO - v.X, v.Z)` coordinates, fix `WlLiquidRasterizer.BelongsToTile` full-AABB check, add `RawProjectPlanes` / `SkirtDimmed` / `ClippedAboveTerrain` display modes + `.wll` liquid styling, and build `WlEditService` + `WlOverlayWorkbench` for interactive Weld/Unweld + `.wlw`/`.wlm`/`.wll` write-back.
5. **Phase 4 (US3 — LIT Local Zones, 5-Band Sky, Water/Shadow/Weather/Underwater & Solar Option):** Build owned `LitAtmosphereBridge` enabling normalized local zone falloff, full 5-band sky + sun/halo/cloud rendering, LIT `WaterLight`/`WaterDark` tinting, LIT `GroundShadow`, Group `1`/`2` storm/underwater switching, negative `FogStartScalar`, and optional 2-cycle `Native0533368WorldLightDirection`.
6. **Phase 0B / Phase 4B (US4 — `0.5.3.3368 WoWClient.exe` REA/Ghidra Binary Audit & Dead-Code Archaeology):** Use REA MCP (Ghidra `12.1.2` native decompiler) on operator-supplied `0.5.3.3368` `WoWClient.exe` (`Exp A2` LIT & `Exp A3` WL\*/liquid in Phase 0B to lock US2/US3 math against client code; `Exp A1, A4, A5, A6, A7` to verify 100% Alpha WDT/`MCNK`/`WMO`/`MDX`/`BLP`/`DBC` reader parity, spot hidden fields, and catalog dead engine code for reference docs).
7. **Phase 4C (US5 — Weak-Signal Terrain `±2.778` / `33.333×` & Hidden Map-Construction Residue Forensics):** Fix raw-delta `MCVT` precision & band-free scale estimation, scan `ADT`/`Alpha WDT`/`PM4` chunks (`Exp R1..R6`), and surface residue diagnostics in a new sibling `MapResidueWorkbenchService` (protecting `TerrainWeakSignalRestoreService.cs`'s `< 2,000`-line budget).
8. **Phase 5 (Docs Sync & Operator Real-Client Visual Proof Gates):** Update `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md`, `wow-map-hidden-residue-and-weak-signals.md`, `docs/wowdev-wiki/`, & `pm4-format-reference.md` with validated findings and complete operator live-viewer visual signoff (plus operator gate on any frozen-reader changes).

---

## Technical Context

**Language/Version**: C# / `.NET 10` (`net10.0` / `net10.0-windows`, solution `wow-viewer/WowViewer.slnx`)

**Primary Dependencies**: `Silk.NET.OpenGL`, `ImGui.NET`, `WowViewer.Core`, `WowViewer.Core.IO`, `WowViewer.Core.PM4`, `WowViewer.Core.Runtime`, `WowViewer.Core.Renderer`, `WowViewer.Core.Editor`, `SharedUiWidgets`, and `REA` MCP (`Ghidra 12.1.2` headless native decompiler for US4 binary verification)

**Storage**: Loose client/development files (`.pm4`, `.pd4`, `.wlw`, `.wlm`, `.wll`, `.lit`, `.adt`) as inputs and loose `.wl*` writes; no MPQ/CASC writes (`Constitution Principle VII`). Spec receipts and portable REA Evidence bundles stored under `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/`.

**Testing**: `xUnit` across `WowViewer.Core.Tests`, `WowViewer.Core.PM4.Tests`, `WowViewer.Core.Editor.Tests`; UI registry verification via `wow-viewer/eng/ui/Verify-UiReference.ps1`; corpus CLI probes via `WowViewer.Tool.Inspect`.

**Target Platform**: Windows (`net10.0-windows`) & cross-platform `.NET 10` viewer/CLI builds (`AGENTS.md §5` PowerShell 7 syntax).

**Project Type**: Modular multi-library .NET desktop 3D world viewer + CLI inspector suite.

**Performance Goals**: Zero render-thread regressions; PM4 VBO rebuilds remain strictly hash-invalidated (`ComputeTileFingerprint`); WL\* edit weld/unweld operations respond interactively (`< 10 ms` per tile/body update).

**Constraints**: Zero new members in `WorldScene` or `ViewerApp` (`AGENTS.md §10`); max `~2,000` lines per source file; working MPQ/ADT/WMO/M2/MDX readers & `AlphaWdtWriter.cs` unmodified (`§4`); `gillijimproject_refactor/` read-only; no hardcoded machine-local client paths (`§5`, `Constitution Principle VI`).

---

## Constitution Check

*GATE: Must pass before Phase 0 and re-checked after Phase 1.*

| Rule / Principle | Compliance Strategy in Spec 304 | Status |
|---|---|---|
| **I. Repo Independence** | All code stays strictly inside `wow-viewer/src/`, `tools/`, `tests/`. `gillijimproject_refactor/` is never modified or referenced at compile time. | PASS |
| **II. Library-First** | `MprrBlock16`, `WlFileDocument`/`WlFileReader`/`WlFileWriter`, `WlEditService`, and `LitProfileReader`/`LitLoader` math live in `WowViewer.Core*`; `WoWViewer` holds only rendering/UI adapters. Duplicate `WlFile` definitions are unified. | PASS |
| **III. Real-Data Validation** | Every change is verified against real `wow-viewer/test_data/` corpora (`616` PM4s, `2` PD4s, `70` WL\* + `466` ADTs, `2` LITs) and operator-configured `0.5.3.3368 WoWClient.exe` static binary RE (`Exp A1..A7`) with explicit controls/Evidence IDs; runtime/visual gates are explicitly marked operator-owned (`§9.2`). | PASS |
| **IV. Model Architecture & Signal Discipline** | Per-probe/per-hypothesis and per-residue-detector reporting (no aggregate hiding); each experiment (`Exp M1..W1`, `R1..R6`) reports exact hit rate vs. flat/noise/shuffled baseline. | PASS |
| **VI. No Hardcoded Client Paths** | Tests/probes take CLI/env or repo-relative `test_data` paths (or skip gracefully if absent); zero machine-local drive/root path literals in source or docs. | PASS |
| **VII. Blizzard Containers Read-Only** | Writes only loose edited `.wlw`/`.wlm`/`.wll` files; never packs MPQ/CASC archives. | PASS |
| **`AGENTS.md §4` Frozen Readers** | Zero edits to `MpqArchiveCatalog.cs`, `NativeMpqService.cs`, ADT/WMO/M2/MDX readers, or `AlphaWdtWriter.cs`. | PASS |
| **`AGENTS.md §9` Governance** | `§9.1` operator approval before code changes; `§9.2` receipt per completed phase; `§9.3` repo-contained artifacts only. | PASS |
| **`AGENTS.md §10` God-Class Freeze** | **0 new members in `WorldScene` or `ViewerApp`**, and no file exceeds `~2,000` lines — all new behavior lives in owned services (`LitAtmosphereBridge`, `WlEditService`, `WlOverlayWorkbench`, `Pm4CompoundObjectService`, and sibling `MapResidueWorkbenchService` instead of growing `1,897`-line `TerrainWeakSignalRestoreService.cs`). | PASS |
| **`AGENTS.md §11` UI Standardization** | All WL\* / LIT UI controls use `SharedUiWidgets` and register in `wow-viewer/eng/ui/ui-controls.json` verified by `Verify-UiReference.ps1`. | PASS |

---

## Project Structure

### Documentation (Spec 304)

```text
wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/
├── spec.md                      # User stories (US1–US3), requirements, success criteria
├── research.md                  # Corpus measurements + Phase 0 falsifiable experiment plan
├── data-model.md                # Core & owned-service contracts (MprrBlock16, WlFileDocument, LitAtmosphereBridge)
├── plan.md                      # This architecture & phased roadmap
├── tasks.md                     # Dependency-ordered T-tasks with §9.2 receipts & operator visual gates
├── checklists/
│   └── requirements.md          # SpecKit quality & governance gate checklist
└── evidence/                    # Created during execution (Phase 0..5 §9.2 receipts, alpha-053-rea-ledger.md, rea-053-evidence-bundle.json)

wow-viewer/docs/research/
├── wow-0.5.3-client-binary-audit.md          # [US4] Technical reference for 0.5.3.3368 binary parity & dead code
└── wow-map-hidden-residue-and-weak-signals.md # [US5] Technical reference for ±2.778/33.333x eraser & map residue
```

### Source Code File Map (Target Owned Services & Modules)

```text
wow-viewer/src/core/
├── WowViewer.Core/
│   ├── Lit/                     # LitCoordinateTransform, LitListEntrySummary (FalloffEnd outer radius)
│   ├── Maps/WlFile.cs           # Canonical WlFileDocument / WlBlockRecord / WlWeldLink (consolidated owner)
│   ├── Maps/WeakSignalResidueModels.cs       # [NEW] WeakSignalTileMetrics & residue enums (US5)
│   └── Terrain/TerrainLightingMath.cs  # Preserve negative FogStartScalar in ComputeFogRange
├── WowViewer.Core.IO/
│   ├── Liquids/                 # WlToLiquidConverter; WlFile.cs forwarded/consolidated to Core model
│   ├── Maps/                    # WlFileReader.cs (4/5B trailer, Data[0..63] links), WlFileWriter.cs [NEW], WlLiquidRasterizer.cs (AABB BelongsToTile), MapResidueScanner.cs [NEW] (US5)
│   └── Lit/                     # LitProfileModels.cs, LitProfileReader.cs (v2 header 1, IsDefault, FalloffEnd)
├── WowViewer.Core.PM4/
│   ├── Models/                  # MprrBlock16, MslkTypeFlags, Pm4CrossTileCompoundDescriptor
│   ├── Research/                # Pm4MprrAnalyzer.cs (16B block parse), Phase 0 probe analyzers
│   └── Services/                # Pm4ColorCodingEngine.cs (doc fix), Pm4PlacementMath.cs, Pm4SpatialClustering.cs
├── WowViewer.Core.Editor/
│   └── Liquids/WlEditService.cs # [NEW] Weld / Unweld / height edit / undo deltas
└── WowViewer.Core.Renderer/
    └── Liquid/LiquidRenderer.cs # Optional LIT WaterLight/WaterDark tint consumption

wow-viewer/src/viewer/WoWViewer/
├── Rendering/SkyDomeRenderer.cs # 5-band gradient, Sun/Halo/Cloud tracks, HighlightSky
├── Rendering/WmoLiquidRenderer.cs
├── Terrain/
│   ├── WlLiquidLoader.cs        # WoW-aligned XY default, SkirtDimmed/ClippedAboveTerrain, .wll liquid styles
│   ├── LitLoader.cs             # Track 7/9 FloatBands, FalloffEnd, normalized zone weights, Group 1/2
│   ├── LiquidRenderer.cs        # Consume LIT WaterLight/WaterDark when active
│   ├── TerrainLighting.cs       # Opt-in Native0533368WorldLightDirection toggle
│   ├── TerrainRenderer.cs       # Consume LIT GroundShadow (Tracks 8, 15) when active
│   ├── Scene/Atmosphere/LitAtmosphereBridge.cs  # [NEW] Owned bridge (no WorldScene members)
│   └── Pm4/                     # Pm4OverlayScene.cs (PD4 route + world Z bounds), Pm4OverlayGeometry.cs (LinkId check, MPRL._0x04 join, wall split),
│                                # Pm4OverlayMprlHelpers.cs (retire packed yaw), Pm4CompoundObjectService.cs, Pm4OverlayMeshRenderer.cs (pins, walls, fingerprint)
└── Workbench/Services/
    ├── Archaeology/MapResidueWorkbenchService.cs  # [NEW] Sibling weak-signal & chunk residue UI (< 2,000-line safe)
    └── Liquid/WlOverlayWorkbench.cs               # [NEW] SharedUiWidgets Weld/Unweld & inspection panel (+ ui-controls.json)

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/   # Phase 0 forensic probe commands (read-only)
wow-viewer/tests/                                  # WowViewer.Core.Tests, WowViewer.Core.PM4.Tests, WowViewer.Core.Editor.Tests
```

---

## Phased Execution Roadmap & Verification Gates

- **Phase 0 — Read-Only Forensic Probes (`FR-001`, `FR-002`):** Implement and run all `11` probes (`Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1, W1`) against `wow-viewer/test_data/`. **Gate:** Written `evidence/phase0-forensic-receipt.md` proving `Exp W1` `Data[0..63]` edge mapping (`>= 99%` match vs. permuted baseline) and settling PM4 sub-anomalies before any writer/editor implementation starts.
- **Phase 1 — Foundational Core Models & Reader/Writer Parity (`FR-003`, `FR-011`, `FR-016`..`FR-019`):** Implement `MprrBlock16` parsing, consolidate `WlFile` types, upgrade `WlFileReader` + new `WlFileWriter` (round-trip tested on all `70/70` `.wl*` files), and fix `LitProfileReader` / `LitLoader` (`areatest.lit` header 1 + DataSet 1, `Dropoff = FalloffEnd`, Track `7`/`9` float curves, negative `FogStartScalar`). **Gate:** `WowViewer.Core.Tests` + `WowViewer.Core.PM4.Tests` `100%` pass on real test files + `evidence/phase1-core-receipt.md`.
- **Phase 2 — US1: PM4/PD4 Viewer Decoding & Rendering Fixes (`FR-004`..`FR-010`, `FR-021`):** Land all `7` viewer/service fixes in `Pm4OverlayScene`, `Pm4CompoundObjectService`, `Pm4OverlayGeometry`, `Pm4PlacementMath`, `Pm4OverlayMprlHelpers`, `Pm4OverlayMeshRenderer`, and `Pm4ColorCodingEngine`. **Gate:** Unit tests for PD4 routing, `LinkId` target-tile filtering, `MPRL._0x04` join, separate wall buffer, world centroid/Z bounds, and complete `ComputeTileFingerprint` + `0` new `WorldScene`/`ViewerApp` members + `evidence/phase2-pm4-viewer-receipt.md`.
- **Phase 3 — US2: WL\* Alignment, Display Modes & WoWEdit Weld/Unweld (`FR-012`..`FR-015`, `FR-021`, `FR-023`):** Fix `WlLiquidLoader` coordinate transform & tile binning (`>= 51/60` ADT overlap), fix `WlLiquidRasterizer.BelongsToTile` AABB test, add terrain-skirt display modes + `.wll` liquid styling, implement `WlEditService` + `WlOverlayWorkbench` (`SharedUiWidgets` + `ui-controls.json`). **Gate:** Weld/Unweld & binary round-trip unit tests pass + `Verify-UiReference.ps1` `0` errors/warnings + `evidence/phase3-wl-edit-receipt.md`.
- **Phase 4 — US3: LIT Local Zones, 5-Band Sky, Water/Shadow/Weather/Underwater & Solar Toggle (`FR-020`..`FR-023`):** Wire owned `LitAtmosphereBridge` into `SceneAtmosphere` / `SkyDomeRenderer` / `LiquidRenderer` / `TerrainRenderer` / `TerrainLighting` + UI toggles in `ui-controls.json`. **Gate:** Core/renderer unit tests + `Verify-UiReference.ps1` + `0` new `WorldScene`/`ViewerApp` members + `evidence/phase4-lit-rendering-receipt.md`.
- **Phase 0B / Phase 4B — US4: `0.5.3.3368 WoWClient.exe` REA/Ghidra Audit & Dead-Code Archaeology (`FR-025`..`FR-030`):** Open operator-supplied `0.5.3.3368 WoWClient.exe` via `rea:open_binary` (`provider_id: "ghidra"`). Execute `Exp A2` (`LIT`) and `Exp A3` (`WL*`/liquid) alongside Phase 0 to lock US2/US3 formulas against authentic client machine code; complete `Exp A1` (Alpha WDT/`MCNK`), `Exp A4` (`WMO v14`), `Exp A5` (`MDX`), `Exp A6` (`BLP0`/`BLP1`/`DBC`), and `Exp A7` (dead code / debug commands / unused FourCCs), export `evidence/rea-053-evidence-bundle.json`, call `rea:close_binary`, and record field parity + operator-gated findings in `evidence/alpha-053-rea-ledger.md`.
- **Phase 4C — US5: Weak-Signal Terrain (`±2.778` / `33.333×`) & Hidden Map-Construction Residue Forensics (`FR-031`..`FR-036`):** Execute `Exp R1..R6` probes (`evidence/phase4c-map-residue-receipt.md`), build raw-delta `MCVT` & multi-chunk `MapResidueScanner` (`WowViewer.Core` / `WowViewer.Core.IO`), wire `WeakSignalDetector.EstimateFactorFromRanges` into sibling `MapResidueWorkbenchService` (`SharedUiWidgets` + `ui-controls.json`, preserving `TerrainWeakSignalRestoreService.cs` `< 2,000` lines), and pass `MapResidueScannerTests` (`|Z| > 500` ULP + null controls).
- **Phase 4D — US6 (Amendment A1): MPRR Terrain Mesh Reconstruction & Complete ADT Export (`FR-A1.1`..`FR-A1.4`):** Owned `MprrTerrainGrid` (512×512 classification + liquid height), `HybridTerrainHeightResolver` (donor MCVT → WDL+MPRL fallback with per-MCNK provenance), and `Pm4AdtTerrainExporter` (256 MCNKs × 145 MCVT + 448 MCNR bytes via `LkAdtWriter`), plus a thin `inspect pm4 export-adt-terrain` CLI wrapper. **Gate:** real-corpus export tests (`>= 90%` tiles with complete meshes, donor bit-identity, finite fallback, deterministic bytes) + `evidence/phase4d-mprr-adt-terrain-receipt.md`.
- **Phase 4E — US7 (Amendment A2): Independent PM4 terrain overlay.** Load MPRR for the active map and camera window on a worker. Use the viewer's PM4 filename mapping, native MCNK topology and companion ADT heights, with WDL and MPRL as fallbacks. Submit the classified terrain in an owned draw pass with the PM4 depth policy. Verify camera-window movement and actual mesh coordinates from real PM4 and ADT files. T073 covers live visibility.
- **Phase 4E performance follow-up.** Prepare PM4 Objects geometry, indexes and cross-tile compounds on the existing camera-window worker. Stitch from tile-local compounds and compare candidates within neighboring tile buckets. Publish the prepared state at frame start and record a breakdown when Scene Maintenance stalls. Verify repeated window merges and retain T073 for operator frame timing.
- **Phase 5 — Docs Sync & Operator Real-Client Visual Proof (`FR-024`, `FR-029`, `FR-030`, `FR-036`):** Author `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md` and `wow-map-hidden-residue-and-weak-signals.md`; sync validated `Exp W1`/`M1`/`L1`/`S1`/`A1..A7`/`R1..R6` findings into `wow-viewer/docs/wowdev-wiki/` and `pm4-format-reference.md`; obtain explicit operator signoff on any frozen-reader discrepancy proposals and complete live-viewer visual verification across PM4/PD4, WL\* vs ADTs (+ Weld/Unweld), LIT local zones/sky/water, and US5 weak-signal/residue overlays.
