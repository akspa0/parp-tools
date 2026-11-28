# Receipt — Spec 275 Phases 1, 3, 4, 5 & CASC-2 Continent Streaming Hardening

**Date:** 2026-11-28  
**Spec:** [Spec 275 — High-Performance Asset Streaming for MPQ and CASC](../spec.md)  
**Plan:** [Technical Design Plan](../plan.md)

---

## 1. Files Created and Modified

### CASC Data Source & Continent Map Open
- `wow-viewer/src/viewer/WoWViewer/DataSources/CascDataSource.cs` — Implemented two-lane prefetch channels (`_priorityPrefetchQueue` for model/WMO roots, `SFID` skins, and `GFID` groups drained ahead of `_bulkPrefetchQueue` for `TXID`/`MOMT` textures and `MODI` doodads), `Lazy<byte[]?>` in-flight read coalescing shared between `ReadFile(uint)` and prefetch workers, synchronous `ReadFile` cache population + `EnqueueDependencies`, `1 GB` cache ceiling, and `_prefetchSeen` reset on cache eviction so continent backtracking re-prefetches evicted assets.
- `wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs` — Moved `RegisterMaidTileAliases` ahead of `ResolveExistingTiles`, recorded `_maidTileIndices`, and resolved FileDataID-era continent tile sets directly from `MAID` without calling `_dataSource.GetFileList(".adt")` across 1.4M listfile entries.

### In-Memory WMO Parse, Off-Thread Decode Worker & Dynamic Priority Queue
- `wow-viewer/src/core/WowViewer.Core.IO/Converters/WmoV14ToV17Converter.cs` — Added `public WmoV14Data ParseWmoV14(byte[] wmoData)` in-memory parser (`T001`), eliminating temporary `Path.GetTempPath()` file writes.
- `wow-viewer/src/viewer/WoWViewer/Terrain/Streaming/WorldAssetPriorityQueue.cs` *(new)* — Thread-safe distance + frustum min-heap (`Score = DistanceSq * (InFrustum ? 0.25f : 1.0f)`), O(log N) closer-observation promotion, duplicate suppression, and stale distant candidate pruning (`T011`, `T013`).
- `wow-viewer/src/viewer/WoWViewer/Terrain/Streaming/PreparedModelPackage.cs` *(new)* — CPU-decoded M2/MDX and WMO package contract (`T007`).
- `wow-viewer/src/viewer/WoWViewer/Terrain/Streaming/WorldAssetDecodeWorker.cs` *(new)* — Bounded background worker pool decoding M2s and WMOs off the render thread (`T008`).
- `wow-viewer/src/viewer/WoWViewer/Terrain/WorldAssetPathResolver.cs` — Made path caches and counters thread-safe (`ConcurrentDictionary` + `Interlocked`) and skipped `.mdx`/`.mdl` probes on `CascDataSource`.
- `wow-viewer/src/viewer/WoWViewer/Terrain/WorldAssetManager.cs` — Wired `WorldAssetDecodeWorker` and `WorldAssetPriorityQueue`, moved M2/WMO byte reads + parsing off-thread so `ProcessPendingLoads` only allocates OpenGL VAO/VBO/EBO buffers (`T002`, `T009`, `T010`), eliminated duplicate raw byte caching on `CascDataSource`, removed `.skin` listfile scans from `.wmo` and CASC prefetches, and checked `SFID` + numbered `.skin` candidates before lazy `.skin` listfile scans.
- `wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs` — Passed per-instance `distanceSq` and frustum flags into `PrioritizeMdxLoad` / `PrioritizeWmoLoad` (`T012`), scored near-field retained WMOs by AABB distance instead of zero, and raised the ready-package GPU upload drain cap (`zero` new fields or methods on `WorldScene`).

### Off-Thread WMO Material Texture Streaming & WMO Doodad `SFID` Skins
- `wow-viewer/src/viewer/WoWViewer/Rendering/WmoMaterialTextureStreamer.cs` *(new)* — Off-thread WMO material BLP reader and zero-CPU-decode `BlpCompressedTexture` DXT mip builder (`T014`).
- `wow-viewer/src/viewer/WoWViewer/Rendering/WmoMaterialManager.cs` — Switched deferred WMO materials to `WmoMaterialTextureStreamer`, direct `glCompressedTexImage2D` upload without `glGenerateMipmap` (`T015`), and cross-WMO reference-counted GPU texture sharing via `M2TextureCache` (`T016`).
- `wow-viewer/src/viewer/WoWViewer/Rendering/WmoRenderer.cs` — Removed unbudgeted per-draw `ProcessDeferredMaterialTextureLoads()` calls from `RenderWithTransform` and `BeginGpuInstanceBatch`.
- `wow-viewer/src/viewer/WoWViewer/Rendering/WmoDoodadController.cs` — Added `SFID` (`TryGetSkinPathFromFileDataIds`) skin resolution for CASC `MD21` WMO doodads and deferred `.skin` listfile scans until direct candidates miss.
- `wow-viewer/src/viewer/WoWViewer/ViewerApp.cs` & `Workbench/Services/Chrome/ViewerChromeService.Sidebars.cs` — Drained `WmoMaterialTextureStreamer.ProcessCompleted(budgetMs: 3.0)` once per frame (`zero` new members on `ViewerApp`) and surfaced WMO texture streamer + CASC coalesced read counters in Diagnostics (`T017`).

### Unit Tests
- `wow-viewer/tests/WowViewer.Core.Tests/Streaming/WorldAssetStreamingTests.cs` *(new)* & `WowViewer.Core.Tests.csproj` — Unit tests verifying `WorldAssetPriorityQueue` distance/frustum ordering, re-observation promotion, stale pruning, and `WmoV14ToV17Converter.ParseWmoV14(byte[])` parity (`T003`, `T013`).

---

## 2. Exact Verification Commands & Exit Statuses

| Command | Exit | Result |
|---|---:|---|
| `pwsh -NoProfile -File I:/parp/parp-tools/wow-viewer/eng/ui/Verify-UiReference.ps1 -RepositoryRoot I:/parp/parp-tools` | `0` | `UI_REFERENCE_CHECK inventory_rows=205 distinct_labels=194 registry_entries=194 — PASSED errors=0 warnings=0` |
| `dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.CrossPlatform.csproj -c Debug --no-restore -m:1 -p:UseSharedCompilation=false` | `0` | `0 Error(s)` |
| `dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug --no-restore -m:1 -p:UseSharedCompilation=false -p:OutDir=obj/verify_casc_build/` | `0` | `0 Error(s)` (isolated `OutDir` while operator's `ParpToolsWoWViewer.exe` was open) |
| `dotnet build I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-restore -m:1 -p:UseSharedCompilation=false` | `0` | `0 Error(s)` |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~WorldAssetStreamingTests\|FullyQualifiedName~LocalCascArchiveReaderTests\|FullyQualifiedName~DialogueSpawnPolicyTests\|FullyQualifiedName~UiControlDocumentationTests"` | `0` | `Passed! Failed: 0, Passed: 27, Skipped: 0, Total: 27 (516 ms)` |

---

## 3. Criterion → Evidence Mapping

| Criterion | Evidence | Status |
|---|---|---|
| `AC-001` Off-thread M2 & WMO decode | `WorldAssetDecodeWorker`, `PreparedModelPackage`, `WorldAssetManager.ProcessPendingLoads` (render thread performs GL buffer upload only) | Code + build verified; live frame-time capture operator-owned (`T020`) |
| `AC-002` In-memory WMO v14 parse & write containment | `WmoV14ToV17Converter.ParseWmoV14(byte[])`, `Path.GetTempPath()` removed from `WorldAssetManager`, `WmoV14InMemoryParse_MatchesFileBasedParseParity` passes | **PASS** |
| `AC-003` Frustum-aware distance priority queue | `WorldAssetPriorityQueue` wired to `WorldScene` visible/near-field distances; `WorldAssetPriorityQueue_*` (`3/3` tests pass) | **PASS** |
| `AC-004` & `AC-005` Off-thread DXT WMO material streaming & cross-WMO deduplication | `WmoMaterialTextureStreamer`, `WmoMaterialManager` (`glCompressedTexImage2D` + `M2TextureCache` ref-counted sharing), per-draw `WmoRenderer` stalls removed | Code + build verified; live Stormwind/continent visual check operator-owned (`Gate E` / `T020`) |
| `FR-CASC-4` Two-lane priority prefetch, coalescing & eviction reset | `CascDataSource` (`_priorityPrefetchQueue` ahead of `_bulkPrefetchQueue`, `_inFlightReads` coalescing, `ReadFile` cache/dependency write-through, `_prefetchSeen` eviction reset) | Code + `LocalCascArchiveReaderTests` (`9/9`) verified; live CASC continent flight operator-owned (`T020`/`T027`) |
| `FR-CASC-5` O(1) `MAID` continent open & `SFID`-first skins | `StandardTerrainAdapter` (`RegisterMaidTileAliases` before `ResolveExistingTiles`), `WorldAssetPathResolver`, `WorldAssetManager`, `WmoDoodadController` | Code + build verified; live CASC continent open operator-owned (`T020`) |
