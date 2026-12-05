# Spec 304 Phase 4E independent terrain overlay

2026-12-05. The operator still saw no PM4 Terrain. The draw was inside the debug bounds gate. The mesh also interpreted PM4 filename coordinates as viewer coordinates and used an incorrect world X. Earlier tests counted cells before submission and missed both defects.

## Changed files

| Path | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs` | Calls the PM4 terrain pass outside the debug bounds condition and after terrain when global objects are hidden. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs` | Owns terrain service, sends layer visibility and X-Ray state, and accepts loose terrain-only PM4 files. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Selection.cs` | Gates viewport PM4 object picking with PM4 Objects visibility. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs` | Submits PM4 object geometry and markers from its own batch. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayService.cs` | Indexes active-map PM4 once per load, resolves companion ADTs by map and filename, and stages a 3×3 camera window on a worker. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainTileMesh.cs` | Uses the viewer tile transform and native MCNK positions and indices. Builds WDL/MPRL fallback geometry and encodes every MPRR classification cell. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayRenderer.cs` | Uploads and releases per-tile buffers and classification textures. Uses depth bias for the coplanar surface and applies PM4 X-Ray to the whole pass. |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/WorkbenchPanels/WorkbenchPanelsService.cs` | Updates the PM4 Terrain tooltip to describe the classified surface. |
| `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainExportTests.cs` | Exercises production tile loading and verifies real mesh data against the ordinary terrain adapter. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/{spec,plan,tasks}.md`, `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/{activeContext,progress}.md` | Records the operator correction, verified results and open visual gate. |

## Verification

Run from the repository root in PowerShell.

| Command | Exit | Output |
|---|---:|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q --no-restore` | 0 | 0 errors, 246 warnings on the final incremental build. |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --filter 'FullyQualifiedName~Pm4AdtTerrainExportTests' --logger 'console;verbosity=detailed'` | 0 | 7 passed. The ADT export control reported 280 of 280 complete companion tiles. |
| `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo` | 0 | 221 passed, 0 failed or skipped. |
| `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1` | 0 | 198 controls, 0 errors, 0 warnings. |
| `git -c core.excludesfile= diff --check` | 0 | No whitespace errors. |

The first standalone test build hit MSB4184 during Windows SDK discovery. The direct solution build and subsequent tests against its binaries passed.

## Criteria and evidence

| Criterion | Evidence |
|---|---|
| FR-A2.1 / SC-A2.1, layer admission | The terrain frame call runs independently of the PM4 object draw and debug bounds. The headless layer test asserts no file reads with the master or terrain toggle off and mesh publication with both on. Live toggle behaviour is T073. |
| FR-A2.2 / SC-A2.2, real terrain geometry and classifications | `development_14_50.pm4` resolves to viewer tile `(50,14)` and `development_14_50.adt`. The mesh has 37,120 vertices, 65,536 triangles and 262,144 classification samples. All Z values equal the standard adapter's ADT heights, spanning −66.47 to 4.50 yards. The test checks chunk origins and native inner-vertex XY offsets against the resident terrain convention. |
| FR-A2.2, terrain-only and camera travel | `development_13_28.pm4` contains zero MSVT vertices and zero MSUR surfaces. With its companion ADT withheld, the worker published 1,024 triangles and 262,144 classification samples at viewer tile `(28,13)`. The tile was read twice across an away-and-back trip with one map catalog scan. The loose file also built a mesh without a world data source. |
| FR-A2.2, fallback relief | The `development_42_49.pm4` fixture built fallback geometry at viewer tile `(49,42)` with heights from 0 to 401 yards. A tile with no ADT, WDL, or MPRL heights uses a flat diagnostic surface at Z=0. |
| FR-A2.3, UI registry | Existing layer labels stayed registered and the checker passed all 198 entries. |
| FR-A2.4, ownership | Loading, mesh construction and submission are in owned PM4 services. The frame integration uses existing `WorldScene.Render` and `Dispose`. |
| SC-A2.3, real viewport | **T073 open.** The checks above exercise CPU mesh preparation and file routing. |

## Operator viewport check

Set `$clientRoot` to the staged MPQ client directory. The loose development fixture has both the PM4 and the matching root ADT for the relief tile.

```powershell
$clientRoot = '<staged MPQ client root>'
$developmentRoot = (Resolve-Path -LiteralPath 'wow-viewer/test_data/development').Path
$developmentWdt = Join-Path $developmentRoot 'World/Maps/development/development.wdt'
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug --no-build -- `
    --game-path $clientRoot --loose-map-overlay $developmentRoot --world $developmentWdt
```

1. Go to viewer tile `(50,14)`. Enable the master PM4 toggle and PM4 Terrain. Turn off PM4 Objects and the debug bounds. Look for the classified surface following the ADT relief.
2. Toggle PM4 X-Ray. Check that it changes the surface's depth behaviour. Move several tiles away and back to confirm the overlay returns.
3. Re-enable PM4 Objects and toggle each layer in isolation, then toggle master PM4 off. Record the result in `final-receipt.md`.
