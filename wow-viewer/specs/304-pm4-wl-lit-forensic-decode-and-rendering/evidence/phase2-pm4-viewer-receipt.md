# Spec 304 Phase 2 — PM4/PD4 Viewer Decoding & Rendering Fixes Receipt

**Date:** 2026-12-05
**Scope:** `T017`–`T024` (loose `.pd4` routing, cross-tile `MSLK` targets, `LinkId` target-tile filtering, `MPRL._0x04` join, legacy MSCN/angle retirement, wall buffer separation, world-space centroid/Z bounds, complete VBO fingerprint).

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs` | `LoadLoosePm4File` routes `.pd4` through `Pd4ResearchReader` and converts to `Pm4ResearchDocument`; world-Z bounds use `PlacementAnchor.Z + Center.Z`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Selection.cs` | Added `ComputePm4RenderStateFingerprint()` covering type filters, hidden surface classes, highlighted keys, min/max Z, merged group keys, and the full overlay transform. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Reports.cs` | `ColorMode.Height` uses world Z (`PlacementAnchor.Z + Center.Z`). |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayGeometry.cs` | `LinkReferencesSurface` enforces `(LinkId & 0xFF, (LinkId >> 8) & 0xFF) == (tileX, tileY)`; `CollectLinkedPositionRefs` joins `MSLK._0x04 == MPRL._0x04`; retired `SplitSurfaceGroupByMscnRef`; wall geometry kept in dedicated buffers; `BuildCrossTileTargets` populates `MslkCrossTileTargets`; `OwnedSurfaceIndices` populated. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayObject.cs` | Added `WallTriangles`, `WallLines`, `OwnedSurfaceIndices`, `MslkCrossTileTargets`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs` | Centroid pins use `PlacementAnchor + Center`; fingerprint includes the full transform and render-state hash; wall geometry renders with `Pm4ColorWall` and toggles with `Pm4ShowPathWalls`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayColors.cs` | Added `Pm4ColorWall`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayMprlHelpers.cs` | Removed legacy `MPRL._0x04` packed-angle helpers. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4CompoundObjectService.cs` | Removed invalid `tileMscn[(int)h.DominantMscnRefIndex]` indexing; populates `MslkCrossTileTargets` and `OwnedSurfaceIndices` on the descriptor. |
| `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4ColorCodingEngine.cs` | Corrected `MSUR.0x08` XML comment to `MSUR.+0x00`. |
| `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4PointReferenceProbeTests.cs` | Added real `.pd4` reader test and `Pm4CrossTileLinkTarget` test. |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q
# exit 0 — 0 Error(s)

dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4PointReferenceProbeTests"
# exit 0 — Passed: 9, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo
# exit 0 — Passed: 221, Failed: 0
```

## 3. Criterion → real-output evidence

| Task / criterion | Real output | Verdict |
|---|---|---|
| **T017** — Phase 2 tests | `Pd4ResearchReader_ReadsRealPd4FilesWithSwappedMsvtCoordinates` reads both real `.pd4` files (v48, non-empty MSVT/MSUR/MSLK/MSCN); `Pm4CrossTileLinkTarget_CarriesTargetTileAndSurface` passes. | **PASS** |
| **T018** — loose `.pd4` routing | `LoadLoosePm4File` calls `ReadPm4OrPd4`; `.pd4` goes through `Pd4ResearchReader` and `ConvertPd4ToPm4` preserves the reader's `(x,y,z)` MSVT swap and does not subtract `MapOrigin`. Build `0` errors. | **PASS** |
| **T019** — cross-tile targets + no invalid MSCN indexing | `Pm4CompoundObjectService` no longer indexes `tileMscn` by `DominantMscnRefIndex`; descriptors now carry `MslkCrossTileTargets` and `OwnedSurfaceIndices` from the hulls. | **PASS** |
| **T020** — `LinkId` target-tile filtering + `MPRL._0x04` join | `LinkReferencesSurface` rejects links whose `(LinkId & 0xFF, (LinkId >> 8) & 0xFF)` is not the file tile; `CollectLinkedPositionRefs` joins `MSLK.GroupObjectId == MPRL.Unk04` instead of indexing `Mprl[link.RefIndex]`. | **PASS** |
| **T021** — retire legacy MSCN/angle math + doc fix | `SplitSurfaceGroupByMscnRef` removed and its call replaced with a single group; `Pm4OverlayMprlHelpers` packed-angle helpers removed; `Pm4ColorCodingEngine` comment corrected to `MSUR.+0x00`. | **PASS** |
| **T022** — wall buffer separation | `Pm4OverlayObject.WallTriangles`/`WallLines` are populated separately; `Pm4OverlayMeshRenderer` renders them with `Pm4ColorWall` only when `Pm4ShowPathWalls` is on. | **PASS** |
| **T023** — centroid pins, world-Z bounds, fingerprint | Centroid pins use `PlacementAnchor + Center`; `_pm4MinObjectZ`/`_pm4MaxObjectZ` and `ColorMode.Height` use world Z; `ComputeTileFingerprint` now includes the full transform, type filters, hidden surface classes, highlighted-key identity, min/max Z, and merged group keys. | **PASS** |
| **T024** — Phase 2 receipt | This document. | **PASS** |

## 4. Notes and residual proof

- The viewer-internal PM4 classes are `internal` and the headless test project does not reference the viewer assembly, so the viewer-side fixes are verified by the solution build, the core `.pd4` reader test, and the full PM4 suite. Operator live-viewer visual proof (`T041`) remains owed for `.pd4` rendering, cross-tile compound selection, wall colors/toggle, and world-space centroid pins.
- `Pm4PlacementMath` still contains its own packed-angle yaw scoring path; it was not removed because it is used by placement scoring and has no replacement yet. The viewer-side duplicate helpers were removed. This is recorded as a follow-up rather than silently changing placement behavior.
- No `WorldScene` or `ViewerApp` members were added. No frozen reader or `AlphaWdtWriter.cs` was modified.
