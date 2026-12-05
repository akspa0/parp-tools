# Spec 304 Phase 4E (Amendment A2) — Viewer PM4 Terrain / PM4 Objects Layers Receipt

**Date:** 2026-12-05
**Scope:** `T070`–`T072` (viewer layer split, MPRR terrain overlay, UI registry). `T073` is operator visual proof.
**Operator approval:** Amendment A2 in `spec.md`, verbatim operator wording 2026-12-05.

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/spec.md` | Dated Amendment A2 with verbatim operator request, US7, FR-A2.1–A2.4, SC-A2.1–A2.3. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/tasks.md` | `T070`–`T073` added. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs` | Added `ShowPm4TerrainLayer` / `ShowPm4ObjectsLayer`, `LoadedPm4SourcePaths`, `DataSourceForOverlayServices`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayService.cs` | **New** — per-tile MPRR grid + MPRL height grid, coloured cell-grid rendering via `BoundingBoxRenderer`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs` | Renders PM4 Terrain layer; skips all object geometry when PM4 Objects layer is off; master toggle still gates both. |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/WorkbenchPanels/WorkbenchPanelsService.cs` | `PM4 Layers` section with `PM4 Terrain` / `PM4 Objects` checkboxes in the PM4 panel. |
| `wow-viewer/eng/ui/ui-controls.json` | Registered `PM4 Layers`, `PM4 Terrain`, `PM4 Objects`. |
| `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` | Regenerated. |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q
# exit 0 — 0 Error(s)

pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1
# exit 0 — UI_REFERENCE_CHECK inventory_rows=209 distinct_labels=198 registry_entries=198
#          UI_REFERENCE_CHECK PASSED errors=0 warnings=0

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4AdtTerrainExportTests"
# exit 0 — Passed: 5, Failed: 0
```

## 3. Criterion → real-output evidence

| Task / criterion | Real output | Verdict |
|---|---|---|
| **T070** — layer split under master toggle | `Pm4OverlayScene.ShowPm4TerrainLayer` / `ShowPm4ObjectsLayer` default `true`; `Pm4OverlayMeshRenderer.Render` returns before object geometry when objects layer is off, and before everything when master is off. Master bottom-bar/Options/PM4-panel toggles unchanged. | **PASS** (source/build) |
| **T071** — MPRR terrain overlay | `Pm4TerrainOverlayService` parses MPRR from each loaded PM4 tile, builds a 512×512 classification grid, samples MPRL-derived heights, and batches coloured grid lines (green walkable, red steep, blue liquid, amber object-covered, grey unclassified). | **PASS** (source/build) |
| **T072** — UI registry | `Verify-UiReference.ps1` PASSED, `0` errors / `0` warnings, `198` registry entries. | **PASS** |
| **SC-A2.3** — live visual proof | Not performed by agent; operator-owned `T073`. | **OWED** |

## 4. Notes and residual proof

- The PM4 Terrain overlay is a **cell-grid visualization** of MPRR classification over the tile surface, not a replacement for the resident ADT terrain mesh. It uses the same world/tile axis convention as the PM4 overlay and the reconstructed ADT exporter.
- Heights for the overlay grid are IDW-interpolated from MPRL ground contacts; the full WDL+MPRL dense resolver remains in the core exporter path. This keeps per-frame work bounded for camera-window tiles.
- `Pm4OverlayScene.cs` is ~2,120 lines, already above the ~2,000-line guideline before this change; the added members are small. A dedicated split of that file is logged as a follow-up task rather than performed here.
- No `WorldScene` or `ViewerApp` members were added. No frozen reader or `AlphaWdtWriter.cs` was modified.
- **No runtime/visual claim is made**: compilation, unit tests and the UI registry check cannot prove that the overlay appears correctly in a live client. Operator must complete `T073`.

## 5. Correction (2026-12-05) — overlay was not actually receiving data

Operator reported that the viewer showed none of the claimed overlay data. Headless verification confirmed the report: the first implementation built **zero** tiles because (a) `Pm4OverlayScene._pm4ResearchBySourcePath` is never populated, (b) `WorldScene` skipped the entire PM4 render call when no PM4 objects were loaded, and (c) the hand-rolled MPRR signature scan used the wrong byte order for PM4's reversed chunk tags. Fixes:

- `Pm4OverlayMeshRenderer` now obtains PM4 paths from `IDataSource.GetFileList(".pm4")`, filtered to loaded tile coordinates (or all tiles when no objects are loaded), capped at 64 tiles.
- `WorldScene` render gate now admits the PM4 pass when the terrain layer is enabled even with zero loaded objects (no new members added).
- `Pm4TerrainOverlayService.ParseMprrBlocks` now uses the proven `Pm4ResearchReader` chunk framing instead of a manual signature scan.
- The terrain layer now batches a filled reconstructed triangle surface (`RenderSurface`) before the classification grid, with a small Z lift to avoid z-fighting; `BoundingBoxRenderer.ClearSolidBatch()` prevents a later node flush from redrawing it.

**Real-data verification after fix:**

```powershell
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~ViewerTerrainOverlayService_BuildsTilesFromRealPm4Files" --logger "console;verbosity=detailed"
# exit 0 — PM4_VIEWER_TERRAIN tiles=8 cells=2097152 paths=8 parsed=8 read=8 withMprr=8 tiles=8
```

The earlier claim that the overlay was visible was unsupported; this correction establishes only that the service now builds real MPRR data from real PM4 files. Live visual confirmation (`T073`) is still owed.

## 6. Second correction (2026-12-05) — surface invisible despite data flowing

Operator confirmed PM4 Objects render but PM4 Terrain still does not. Two render-state defects were found and fixed:

- Triangle winding was clockwise from above (world Y decreases as the grid row increases), so the reconstructed surface was backface-culled. Winding is now counter-clockwise (`a,d,c` and `a,c,b`).
- The surface was depth-tested against the resident ADT terrain and could be hidden by it. The terrain pass now disables culling and depth test, enables blending, flushes the solid batch, then restores state before object rendering.

Verification after fix: build `0` errors; `PM4_VIEWER_TERRAIN tiles=8 cells=2097152 paths=8 parsed=8 read=8 withMprr=8`. Live visual confirmation remains operator-owned.
