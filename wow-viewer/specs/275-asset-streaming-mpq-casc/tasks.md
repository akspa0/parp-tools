# Tasks: Spec 275 High-Performance Asset Streaming for MPQ and CASC

**Spec**: [Spec 275: High-Performance Asset Streaming for MPQ and CASC](spec.md)  
**Plan**: [Technical Design Plan](plan.md)  
**Status**: Phase 0 (CASC-1), Phases 1, 3, 4, 5, and Phase 7 (CASC-2 Continent Hardening) implemented 2026-11-28; Phase 2 (MPQ lookahead) & operator live flight captures (`T020`, `T027`) open  
**Receipt**: [`evidence/receipt-spec275-casc2-continent-streaming.md`](evidence/receipt-spec275-casc2-continent-streaming.md)  

---

## Phase 0 (CASC-1): CASC local read path — operator amendment 2026-10-22

Receipt: [casc1-local-read-path-2026-10-22.md](evidence/casc1-local-read-path-2026-10-22.md).

- [x] **T022**: Measure the per-read cost of TACTSharp's local read against a cached handle (synthetic probe, `evidence/read-cost-probe/`).
- [x] **T023**: `LocalCascArchiveReader` in `WowViewer.Core.IO/Casc/` reusing TACTSharp's public `CASCIndexInstance`; `LocalCascArchiveReaderTests` (9 tests: parity with `CDN.TryGetLocalFile`, parallel, newest index version, truncated/missing archive, writer-sharing, dispose).
- [x] **T024**: `CascStorage` fast path with stock fallback, shadow verification of the first 64 reads (self-disable on mismatch), `PARP_CASC_FAST_READS=0` switch, `ReadStats`.
- [x] **T025**: `CascDataSource.ReadStats` (loader misses, prefetch read time) and Perf panel lines.
- [x] **T026**: `inspect casc bench` read A/B (`--read-ab-only`) and the real-install run on `wow_classic_beta` Azeroth: 9,401 files byte-identical; sequential 2.9x, parallel x8 6.1x.
- [ ] **T027**: Operator capture in the viewer on a streaming scene: Perf panel "CASC reads" / "loader misses" lines and frame history with and without `PARP_CASC_FAST_READS=0`. Decides whether CASC-2 (prefetch priority, coalescing, eviction) is worth starting.

---

## Phase 1: In-Memory WMO Parsing & Write Containment

- [x] **T001**: Add in-memory parsing overload `public WmoV14Data ParseWmoV14(byte[] wmoData)` to `WmoV14ToV17Converter.cs` in `WowViewer.Core.IO.Converters`, parsing directly from a `MemoryStream` / `BinaryReader`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T002**: Refactor `WorldAssetManager.LoadWmoDataModel` to eliminate `Path.Combine(Path.GetTempPath(), $"wmo_{Guid.NewGuid():N}.tmp")` and `File.WriteAllBytes`, calling the in-memory `ParseWmoV14(data)` overload directly. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T003**: Author unit tests in `WowViewer.Core.Tests` verifying byte-level parity between file-based and in-memory WMO v14 parsing (`WorldAssetStreamingTests.WmoV14InMemoryParse_MatchesFileBasedParseParity`). *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **Gate A**: Run `dotnet test` on `WowViewer.Core.Tests.csproj` (`WorldAssetStreamingTests`) and verify 100% pass with 0 errors. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*

---

## Phase 2: MPQ Lookahead Dependency Prefetching

- [ ] **T004**: Implement `MpqAssetDependencyExtractor.cs` in `WoWViewer.Terrain` to inspect raw M2 and WMO root bytes:
  - For M2s: extract referenced `.skin` paths and `.blp` texture filenames.
  - For WMOs: read `GroupCount` from `MOHD` header and generate `[base]_[000..GroupCount-1].wmo` group paths, plus texture names from `MOTX`.
- [ ] **T005**: Wire dependency extraction into `WorldAssetManager.PrefetchModelBytes` and `MpqDataSource.PrefetchFile` so that dependent group files, skins, and textures are queued into background archive prefetchers ahead of time.
- [ ] **T006**: Author unit tests verifying dependency extraction on sample M2 and WMO byte chunks.
- [ ] **Gate B**: Build solution with 0 errors and verify prefetch cache hit rate improvements in MPQ mode.

---

## Phase 3: Off-Thread Model & Mesh Decoding Worker

- [x] **T007**: Define `PreparedModelPackage.cs` data contract in `WoWViewer.Terrain.Streaming` to hold CPU-decoded models (`M2StaticRenderModel` / `WmoV14Data`), summaries, and resolved paths. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T008**: Implement `WorldAssetDecodeWorker.cs` in `WoWViewer.Terrain.Streaming` with a bounded worker pool pulling from `WorldAssetPriorityQueue` and enqueuing completed packages into a `ConcurrentQueue<PreparedModelPackage>`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T009**: Update `WorldAssetManager.cs` to submit deferred M2 and WMO loads to `WorldAssetDecodeWorker`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T010**: In `WorldAssetManager.ProcessPendingLoads`, consume completed packages from the worker queue and perform fast-path OpenGL buffer allocation (`UploadMdxPackage` / `UploadWmoPackage`) within the frame budget. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **Gate C**: Build viewer targets (`0` errors) and run `WowViewer.Core.Tests` streaming suite (`27/27` passed). *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*

---

## Phase 4: Dynamic Frustum & Camera-Distance Priority Queue

- [x] **T011**: Implement `WorldAssetPriorityQueue.cs` in `WoWViewer.Terrain.Streaming` supporting scored item insertion:
  $$\text{Score} = \text{DistanceSq} \times (\text{InFrustum} ? 0.25f : 1.0f)$$ *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T012**: Connect camera distance and frustum updates from `WorldScene.FlushPendingVisibleMdxLoads` / `FlushPendingVisibleWmoLoads` / `QueueNearFieldWmoAssetLoads` into `WorldAssetPriorityQueue`, pruning stale candidates beyond maximum streaming score. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T013**: Author unit tests for `WorldAssetPriorityQueue` verifying distance ordering, frustum boosting, closer re-observation promotion, and stale pruning (`WorldAssetStreamingTests`). *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **Gate D**: Verify priority queue tests pass with 0 errors. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*

---

## Phase 5: WMO Material Texture Off-Thread Streaming & Deduplication

- [x] **T014**: Implement `WmoMaterialTextureStreamer.cs` and refactor `WmoMaterialManager.cs` to decode BLP material textures off-thread into `BlpCompressedTexture` packets (DXT1, DXT3, DXT5), removing per-draw `ProcessDeferredMaterialTextureLoads` calls from `WmoRenderer.cs`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T015**: On the render thread, upload compressed textures directly via `glCompressedTexImage2D` with pre-authored mipmaps, removing render-thread `ImageSharp` RGBA expansion and `glGenerateMipmap`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T016**: Add cross-WMO texture deduplication via `M2TextureCache` so identical materials across multiple buildings share the same reference-counted GPU texture handle. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [ ] **Gate E**: Operator live verification on complex WMO scenes (e.g. Stormwind / Ironforge / CASC continent towns) confirming textures render without material fallback regressions.

---

## Phase 6 & Phase 7: Telemetry, CASC-2 Continent Hardening & Operator Verification

- [x] **T017**: Surface WMO texture streamer stats and CASC coalesced read counters in Diagnostics (`ViewerChromeService.Sidebars.cs`). *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T028**: Upgrade `CascDataSource` with two-lane priority prefetch (geometry ahead of textures/doodads), `Lazy<byte[]?>` in-flight read coalescing, synchronous `ReadFile` write-through caching + dependency fan-out, and `_prefetchSeen` reset on eviction. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [x] **T029**: Register `MAID` aliases first in `StandardTerrainAdapter` to resolve CASC continent tile sets in O(1) without materializing `GetFileList(".adt")`, skip `.mdx`/`.mdl` probes on `CascDataSource`, and check `SFID` + direct `.skin` candidates before `.skin` listfile scans in `WorldAssetManager` and `WmoDoodadController`. *(Receipt: `evidence/receipt-spec275-casc2-continent-streaming.md`)*
- [ ] **T018**: Full solution build once running viewer `.exe` file lock is closed: `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug`.
- [ ] **T020**: Operator live flight verification across CASC continent maps (e.g. Azeroth / Kalimdor) and MPQ maps.
- [x] **T021**: Author verification receipt in `evidence/receipt-spec275-casc2-continent-streaming.md`.
