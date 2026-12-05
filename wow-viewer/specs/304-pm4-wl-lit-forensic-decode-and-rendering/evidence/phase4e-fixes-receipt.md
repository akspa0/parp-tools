# Receipt — Phase 4E operator feedback fixes (2026-12-05)

**Scope:** Operator-reported defects on the just-landed PM4 Terrain layer:
1. "it does not obey the x-ray option for pm4 data"
2. "the z data is still missing" / "the mprr data encodes the z data in the xy data that it has, somehow"
3. "seems to have a memory leak too, ever since the new ui, it gets sluggish then hangs up indefinitely after moving around a few tiles"

These are bug fixes to already-approved Phase 4E scope (Amendment A2), not new features. No spec
amendment was authored because no scope was added; the fixes make T070–T072 behave as specified.

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/HybridTerrainHeightResolver.cs` | Added `FromDonorBytes(byte[], int, int)`; populates the dense 257×257 field with absolute world Z (`LkMcnkData.BaseHeight + MCVT`) so viewer callers can sample real terrain elevation at MPRR cell XY. `FromDonor` now delegates to it. Frozen readers untouched. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayService.cs` | Added `UpdateTilesWithAdtHeights(...)` which indexes companion root ADTs by tile coordinate and builds the 17×17 overlay heightfield from the donor MCVT dense field; MPRL mean remains the fallback. `LastDiagnostic` now reports `donorZ=N`. Kept the original 2-arg `UpdateTiles` for the existing reflection test. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs` | Terrain surface now honours `Pm4OverlayIgnoreDepth` (X-Ray): depth test disabled only when X-Ray is on, `Lequal` otherwise; state restored for the object pass. Cached `.pm4`/`.adt` file lists and loaded-tile set so `GetFileList` is not called every frame. Added `BuildAdtPathMap` (root ADTs only, skips `_obj0/_obj1/_tex0/_tex1/_lod`). |
| `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainExportTests.cs` | Added `ViewerTerrainOverlayService_UsesDonorAdtHeights` regression test against the real corpus. |

## 2. Verification commands and exit status

All commands run from `i:/parp/parp-tools` on 2026-12-05.

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)`, 577 pre-existing warnings |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4AdtTerrainExportTests"` | 0 | `Failed: 0, Passed: 7, Skipped: 0, Total: 7` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --filter "FullyQualifiedName~ViewerTerrainOverlayService" --logger "console;verbosity=detailed"` | 0 | `PM4_VIEWER_TERRAIN_DONOR paths=8 parsed=8 read=8 withMprr=8 donorZ=6 tiles=8`; `PM4_VIEWER_TERRAIN tiles=8 cells=2097152 paths=8 parsed=8 read=8 withMprr=8 donorZ=0 tiles=8`; 2/2 passed |
| `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo -v q` | 0 | `Failed: 0, Passed: 221, Skipped: 0, Total: 221` |
| `powershell -NoProfile -ExecutionPolicy Bypass -Command "& 'I:/parp/parp-tools/wow-viewer/eng/ui/Verify-UiReference.ps1'"` | 0 | `UI_REFERENCE_CHECK inventory_rows=209 distinct_labels=198 registry_entries=198`; `PASSED errors=0 warnings=0` |

## 3. Criterion → evidence

| Criterion | Evidence | Verdict |
|---|---|---|
| X-Ray toggle governs PM4 terrain surface | `Pm4OverlayMeshRenderer.Render`: `if (overlay._pm4OverlayIgnoreDepth) gl.Disable(DepthTest); else { gl.Enable(DepthTest); gl.DepthFunc(Lequal); }`; previously depth test was unconditionally disabled. Source + build 0 errors. | **PASS (source)** — live visual confirmation operator-owned |
| Terrain surface carries real Z | `HybridTerrainHeightResolver.FromDonorBytes` fills dense field with `BaseHeight + MCVT`; `Pm4TerrainOverlayService.BuildHeightGridFromResolver` samples it at 17×17 nodes. Real corpus: `donorZ=6` of 8 sampled PM4 tiles resolved companion ADT heights; `cells=2097152` MPRR cells still built. | **PASS (real data)** — live visual confirmation operator-owned |
| MPRR XY drives Z lookup | MPRR 512×512 cell grid supplies classification; each overlay grid node maps to the corresponding dense ADT height sample. MPRR itself still supplies classification + quarter-yard liquid height only (spec premise correction retained). | **PASS** |
| No per-frame file-list scan | `GetFileList(".pm4"/".adt")` now runs only when the `IDataSource` reference or loaded-tile set changes; cached paths reused otherwise. | **PASS (source)** — runtime hang cure operator-owned |
| No new god-class members / frozen-reader edits | Changes confined to owned services + one core resolver overload; `WorldScene`/`ViewerApp` untouched; `LkAdtReader` untouched. | **PASS** |
| UI registry clean | `Verify-UiReference.ps1` `0` errors / `0` warnings. | **PASS** |

## 3b. Follow-up fixes (same session, after live smoke)

Second live smoke showed 350–440 ms "Overlay" hitches (FPS 2) and terrain coverage stopping while
object PM4 data kept rendering. Two concrete causes were found and fixed:

| Defect | Root cause | Fix |
|---|---|---|
| Terrain stops drawing while objects continue | `Pm4OverlayMeshRenderer` filtered terrain paths by `overlay.LoadedPm4Tiles`, which is derived from `_pm4TileObjects` and omits PM4 tiles that carry terrain but no renderable objects. | Use `overlay.LoadedPm4SourcePaths` (`_pm4ResearchBySourcePath.Keys`, documented as the terrain-layer source) and cache by path set. |
| 350–440 ms per-frame hitches | `Pm4TerrainOverlayService` only cached tiles with `Grid.LeafCount > 0`; PM4 files with no MPRR leaves were re-read and re-parsed every frame. | Added `_attemptedTiles` set; every attempted tile is cached (including empty ones) and evicted only when no longer loaded. |

Re-validation after follow-up: solution build `0` errors; focused `7/7`; UI reference `0` errors /
`0` warnings. Live runtime proof (hitches gone, terrain coverage stable) remains operator-owned.

## 3c. Memory-leak audit and fixes (same session)

Audit of the PM4 overlay pipeline found four unbounded/leaking stores:

| Store | Leak | Fix |
|---|---|---|
| `Pm4OverlayMeshRenderer._tileBuffers` | GPU VAO/VBO per tile was never released when a tile left the loaded set; only `InvalidateAll()` on full reload cleared them. | Added `PruneStaleTileBuffers(overlay)` called each render pass; enqueues stale VAO/VBO for deletion via the existing `ProcessPendingDeletions` path. |
| `Pm4OverlayScene` transform/highlight dictionaries | `_pm4ObjectTranslations`, `_pm4ObjectRotationsDegrees`, `_pm4ObjectScales`, `_pm4TileCk24*`, `_highlightedPm4ObjectKeys`, `_pm4TileCk24Bounds` were not cleared in `ClearPm4OverlayRuntimeState()`. | Added all to the clear list. |
| `Pm4OverlayScene._pm4ResearchBySourcePath` | Each `Pm4ResearchContext` retains a full parsed `Pm4File` plus lazy reports; no cap. | Capped at 64 contexts; on overflow the research/unavailable caches are cleared (a miss simply re-reads the file). |
| `Pm4TerrainOverlayService._tiles` | Each tile retained a full 512×512 `MprrTerrainGrid` (~3 MB) while the renderer samples only 17×17 cells. | Store only the 17×17 sampled cells plus the original `CoveredCellCount`; full grid is built, sampled, and discarded. Reduces per-tile managed memory from ~3 MB to ~4 KB. |

Re-validation: solution build `0` errors; focused `7/7`; UI reference `0` errors / `0` warnings.
Runtime memory-growth proof remains operator-owned (live camera movement across many tiles).

## 3d. Hotfix — terrain-path regression from research-cache cap

The 64-entry cap added in §3c cleared `_pm4ResearchBySourcePath`, which also backed
`LoadedPm4SourcePaths`. Every cap clear invalidated the terrain layer's cached path set, causing
per-frame `GetFileList` rescans, tile eviction/re-read loops, and terrain that never rendered.

Fix: reverted the cap and decoupled the two concerns. `LoadedPm4SourcePaths` now reads a dedicated
`ConcurrentDictionary<string, byte> _pm4LoadedSourcePaths`, cleared at the start of
`BeginPm4OverlayLoad` and populated from `loadCandidates` inside `LoadPm4OverlayAsync`. The research
cache remains inspection-driven and no longer affects terrain visibility.

Re-validation: solution build `0` errors; focused `7/7`. Live re-smoke operator-owned.

## 4. Residual / operator-owned

- Live viewer smoke: confirm X-Ray on/off changes PM4 terrain occlusion, surface follows terrain relief, and tile-to-tile movement no longer hangs. Source/build/unit evidence cannot prove runtime behaviour (AGENTS.md §6, §9.2).
- The 2 of 8 sampled tiles without a companion root ADT still use the MPRL-mean fallback; this is the documented Amendment A1 fallback, not a regression.
- The reported "memory leak since the new UI" may have additional causes outside this layer; the per-frame listfile scan was the concrete defect found and fixed here.
