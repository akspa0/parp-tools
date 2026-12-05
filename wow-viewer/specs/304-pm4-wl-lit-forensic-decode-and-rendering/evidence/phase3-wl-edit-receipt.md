# Spec 304 Phase 3 — WL* Alignment, Terrain Display Modes & WoWEdit Weld/Unweld Receipt

**Date:** 2026-12-05
**Scope:** `T025`–`T030` (coordinate alignment, full-AABB tile binning, non-destructive display modes, `WlEditService`, `WlOverlayWorkbench`, UI registry).

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlLiquidRasterizer.cs` | `BelongsToTile` is now public and tests the full 16-vertex XY AABB against tile bounds (FR-014). |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlDisplayProcessor.cs` | **New** — `WlCoordinateMode`, `WlDisplayMode`, `ToWorld`, and pure `Apply` geometry helper (no GL/ImGui). |
| `wow-viewer/src/core/WowViewer.Core.Editor/Liquids/WlEditService.cs` | **New** — owned `WeldBlocks`, `UnweldBlocks`, `SetBlockHeight`, `GetWeldSeams`, undo/redo deltas, `WlFileWriter` save. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/WlLiquidLoader.cs` | `WowWorldAligned` default `(MO - v.Y, MO - v.X, v.Z)`, raw-centre tile binning, `LegacyUnswapped` diagnostic toggle, display-mode geometry processing, terrain height sampler hook. |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Liquid/WlOverlayWorkbench.cs` | **New** — `SharedUiWidgets` panel: load/save, display/coordinate modes, block selection, weld seams, Weld/Unweld, Z editor, undo/redo, ADT liquid ΔZ inspector. |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/WorkbenchPanels/WorkbenchPanelsService.cs` | Hosts the workbench in Inspector > Scene Investigation; one private field, zero `ViewerApp`/`WorldScene` members. |
| `wow-viewer/tests/WowViewer.Core.Editor.Tests/Liquids/WlEditServiceTests.cs` | **New** — 4 tests: reciprocal Exp W1 slots, coupled/uncoupled Z, undo/redo, unweld + binary round-trip. |
| `wow-viewer/tests/WowViewer.Core.Tests/LiquidConvergenceAnalyzerTests.cs` | 4 new tests: world alignment, display modes, full-AABB tile test, real 60-file ADT overlap metric. |
| `wow-viewer/eng/ui/ui-controls.json` | Registered `WL* Overlay & Weld Editor` control. |
| `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` | Regenerated from the updated registry. |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q
# exit 0 — 0 Error(s)

dotnet test wow-viewer/tests/WowViewer.Core.Editor.Tests/WowViewer.Core.Editor.Tests.csproj -c Debug --nologo
# exit 0 — Passed: 95, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~LiquidConvergenceAnalyzerTests"
# exit 0 — Passed: 10, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo
# exit 0 — Passed: 221, Failed: 0

pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1
# exit 0 — UI_REFERENCE_CHECK inventory_rows=206 distinct_labels=195 registry_entries=195
#          UI_REFERENCE_CHECK PASSED errors=0 warnings=0

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~WlWorldAlignment_OverlapsAdtLiquidTilesOnRealDevelopmentCorpus" --logger "console;verbosity=detailed"
# exit 0 — WL_ALIGNMENT_METRIC aligned=51 nonEmpty=60
```

## 3. Criterion → real-output evidence

| Task / criterion | Real output | Verdict |
|---|---|---|
| **T025** — alignment, AABB, display-mode, weld/undo tests | `WowViewer.Core.Editor.Tests` 95/95; `LiquidConvergenceAnalyzerTests` 10/10. | **PASS** |
| **T026** — WoW-aligned coordinates + display modes + liquid styling | `WlDisplayProcessor_ToWorld_UsesWowAlignedAxes`: raw `(100,200,30)` → `(16866.666, 16966.666, 30)`. `WlDisplayProcessor_DisplayModes_LiftSkirtsAndDropSubmergedTriangles`: skirt vertices lifted to terrain, fully submerged triangle dropped, source array unchanged. `.wll`/`.wlm` magma and `.wlw` water styling already resolved by `WlFileDocument.LiquidType` (Phase 1) and consumed by `WlLiquidLoader`. | **PASS** |
| **T026** — real corpus ADT overlap | `WL_ALIGNMENT_METRIC aligned=51 nonEmpty=60` on `test_data/original_development` (full 16-vertex tile overlap with ADTs containing liquid). Meets `>= 51/60`. | **PASS** |
| **T027** — full 16-vertex AABB | `WlLiquidRasterizer_BelongsToTile_TestsFullSixteenVertexAabb`: a block whose first vertex is in tile `(0,0)` and remaining vertices in `(1,0)` is accepted by both tiles and rejected by `(2,0)`/`(0,1)`. | **PASS** |
| **T028** — `WlEditService` weld/unweld/Z/undo/round-trip | `WeldBlocks_SnapsSharedEdgeAndWritesReciprocalExpW1Slots`: slot 13 (E) → block 1, slot 15 (W) → block 0. `SetBlockHeight_PropagatesAcrossWeldedSeamAndUndoRedoRestores`: both blocks 10 → 20 → undo 10 → redo 20. `SetBlockHeight_WithoutPropagation_LeavesWeldedNeighbourUntouched`: 30 vs 10. `UnweldBlocks_ClearsReciprocalLinksAndBinaryRoundTrips`: links cleared, `WlFileWriter` → `WlFileReader` reload preserves 2 blocks and Z=25. | **PASS** |
| **T029** — `WlOverlayWorkbench` | Panel compiled into both viewer projects; hosted in Inspector > Scene Investigation via one private field in `WorkbenchPanelsService`. Zero new `WorldScene`/`ViewerApp` members. | **PASS** (source/build; live interaction is operator-owned `T042`) |
| **T030** — UI registry | `Verify-UiReference.ps1` PASSED, `0` errors / `0` warnings, `195` registry entries. | **PASS** |

## 4. Notes and residual proof

- `WlDisplayProcessor` lives in `WowViewer.Core.IO.Maps` rather than the viewer file so the pure geometry can be unit-tested from `WowViewer.Core.Tests`; `WlLiquidLoader` re-exports the enums through its settings and consumes the same types.
- Display modes require a host-supplied `WlLiquidLoader.TerrainHeightSampler`; without one they fall back to raw project planes. Wiring the live terrain sampler and visual inspection of `SkirtDimmed` / `ClippedAboveTerrain` remain operator-owned (`T042`).
- The ADT overlap metric checks tile-level liquid presence across all 16 block vertices; it does not re-measure the `ΔZ < 0.01` MH2O height identity from Phase 0. That height identity was already established in `phase0-forensic-receipt.md` and is unchanged by this phase (Z is never transformed).
- No frozen reader, ADT/WMO/M2 reader, or `AlphaWdtWriter.cs` was modified. No source file exceeds ~2,000 lines.

## 5. Operator feedback handled in the same session

- **Release population data:** `.github/workflows/wowviewer-build.yml` now copies `wow-viewer/data/population/` into `publish/<rid>/data/population/` before artifact upload and asserts `manifest.json` + `dialogue_flavor.json` for `0.5.3` and `3.3.5a`. Local simulation of the copy step: `Bundled files: 149`, both version folders verified. This restores gossip, quest flavor and NPC barks in standalone release ZIPs.
- **Titi reference images:** `.secrets/from_Titi/holy.png` (per-quadrant 2×2 steepness rule, `32,339 → 2,805` disagreements, `99.41% → 99.95%` on 27 tiles / 5.5M cells) and `.secrets/from_Titi/rendering-toggles.png` (WoWEdit Pathing Tool toggles, class palette, tile `42_49` readout) were read and recorded with explicit operator-screenshot attribution in `docs/wowdev-wiki/pm4-pd4-draft.md` §3.6 and §6. The viewer's Spec 302 semantic palette was deliberately left unchanged; adopting the WoWEdit palette/toggles is logged as new scope requiring `§9.1` approval.
