# Spec 304 Phase 4E Scene Maintenance hitch

2026-12-05. The operator reported stalls up to 30 seconds under Scene Maintenance. That stage finalized each completed PM4 object load by copying geometry, rebuilding selection indexes and stitching every retained tile on the render thread. Candidate discovery visited all retained compound pairs. Subsequent loads could also read the same previously stitched compound under multiple tile keys and overwrite the source tile recorded for a hull.

## Changed files

| Path | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs` | Prepares PM4 object state on the load worker for fresh and cached windows. Frame maintenance publishes the completed state after checking the request and restores the current selection. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4ObjectOverlaySet.cs` | Owns detached window state, cached geometry restoration, tile-local compounds, totals, and selection indexes. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4CompoundObjectService.cs` | Restricts cross-tile candidates to neighboring buckets while preserving comparison order. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Selection.cs` | Shares the prepared state's object group key function. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs` | Times PM4 publication, instance rebuilding and near-field WMO prioritization individually. The log reports the breakdown for maintenance at or above 100 ms. |
| `wow-viewer/tests/WowViewer.Core.Tests/Pm4ObjectOverlaySetTests.cs` | Covers real neighboring windows, controlled seam reentry, cancellation, stale results, and actual scene publication of a prepared state. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/{spec,plan,tasks}.md`, `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/{activeContext,progress}.md` | Records the operator report, implementation and remaining live check. |

## Verification

| Command | Exit | Output |
|---|---:|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q --no-restore` | 0 | 0 errors, 460 warnings. |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --filter 'FullyQualifiedName~Pm4ObjectOverlaySetTests\|FullyQualifiedName~Pm4AdtTerrainExportTests' --logger 'console;verbosity=detailed'` | 0 | 9 passed, including both object-window tests and all 7 terrain/export checks. The first run exposed a dictionary enumeration error in the test harness, which was corrected before this run. |
| `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --filter 'FullyQualifiedName~Pm4SpatialClustering'` | 0 | 14 passed. |
| `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1` | 0 | 198 controls, 0 errors, 0 warnings. |
| `git -c core.excludesfile= diff --check` | 0 | No whitespace errors. |

## Criteria and evidence

| Criterion | Evidence |
|---|---|
| Remove PM4 preparation from Scene Maintenance | The worker produces the object set before the result completes. The real-file test calls `TryFinalizePm4OverlayLoad`, verifies it discards a stale request, and verifies it publishes the prepared state by reference. Measured publication was 2.21 ms in that headless test. |
| Preserve geometry and selection ownership over camera-window merges | `development_14_50.pm4`, `development_14_51.pm4`, and `development_15_50.pm4` produced 2,028 hulls and 963 compounds across overlapping windows. All 2,028 hulls retained exactly one compound under their original tile keys after revisiting the first window. The measured worker preparation for the expanded window was 29.51 ms. |
| Keep seam compounds stable | A controlled seam using hull geometry from `development_14_50.pm4` retained one two-hull seam compound when a distant tile was added and added again. Cancellation left the published set intact. |
| Preserve the PM4 terrain path | Real terrain-only camera travel, loose terrain load, and the 37,120-vertex ADT height match still pass. |
| Operator live frame timing | **T073 open.** The 30-second event was operator-reported. The timings above are headless preparation and publication measurements. |

## Operator live check

Use the rebuilt viewer and the same development route that produced the stall. Repeat it once with PM4 Objects enabled and once with PM4 Terrain alone. Check **Frame history → Recent hitches** and the **Log Viewer** entry beginning `[Scene Maintenance]` for any hitch that remains. Each entry gives the PM4 publish, instance rebuild and WMO priority times for that frame. The development map launch command is in the [independent terrain receipt](phase4e-independent-terrain-receipt.md).
