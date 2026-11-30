# Progress — wow-viewer

## 2026-11-30 — v0.7.1 Hotfix Release (Standalone Startup StackOverflow Fix)

- Diagnosed the `v0.7.0` standalone Windows crash (`0xc00000fd` / `STATUS_STACK_OVERFLOW`) reported immediately on launch outside the repository checkout: `ViewerApp.OnLoad()` called `SqlSpawnStreamingService.TryAutoPopulateAlphaCoreRoot()`, which mutated mutually recursively with `EnsureDatasetRootConfigured()` whenever `data/population/{version}` was absent from ancestor directories and `_sqlAlphaCoreRoot` was empty.
- Fixed `SqlSpawnStreamingService` so `TryAutoPopulateAlphaCoreRoot()` delegates one-way to `EnsureDatasetRootConfigured()`, which falls back via a non-recursive `TryAutoPopulateAlphaCoreSqlFallback()` helper to `DialogueSpawnPolicy.ResolveAlphaCoreSqlRoot()` (removing the leftover hardcoded local path and guarding `IsPopulationDatasetDirectory` against `IOException`/`UnauthorizedAccessException`).
- Added missing-root and `libs/alpha-core` ancestor regression tests in `DialogueSpawnPolicyTests` (`11/11` passing), verified `ParpToolsWoWViewer.exe` Release `win-x64` launches cleanly from an isolated directory outside the repository tree, bumped `eng/Version.props` + metadata/docs to `v0.7.1`, and published the `v0.7.1` release tag.

## 2026-11-28 — Spec 275 CASC Continent Streaming, Off-Thread Decode Worker & Shared DXT WMO Materials

- Upgraded `CascDataSource` (`CASC-2`): two-lane prefetch (`_priorityPrefetchQueue` for model/WMO roots, `SFID` skins, and `GFID` groups ahead of `_bulkPrefetchQueue` for `TXID`/`MOMT` textures and `MODI` doodads), `Lazy<byte[]?>` in-flight read coalescing, write-through `ReadFile` caching + dependency fan-out, `1 GB` cache cap, and `_prefetchSeen` eviction reset so continent backtracking can re-prefetch evicted files.
- Eliminated synchronous 1.4M-entry CASC listfile scans on continent map open (`StandardTerrainAdapter` registers `MAID` aliases first and resolves tile sets directly from `MAID`) and during M2/WMO doodad loading (`WorldAssetPathResolver`, `WorldAssetManager`, and `WmoDoodadController` skip `.mdx`/`.mdl` probes on CASC and try `SFID` + numbered `.skin` candidates before `.skin` listfile scans).
- Implemented Spec 275 Phases 1, 3, 4, and 5 (`WmoV14ToV17Converter.ParseWmoV14(byte[])`, `WorldAssetPriorityQueue`, `PreparedModelPackage`, `WorldAssetDecodeWorker`, `WmoMaterialTextureStreamer`, `WmoMaterialManager`): moved M2/WMO CPU decoding and WMO material BLP decoding off the render thread, removed per-draw `WmoRenderer` material texture stalls, and shared compressed DXT WMO textures across buildings via `M2TextureCache`. Receipt: `wow-viewer/specs/275-asset-streaming-mpq-casc/evidence/receipt-spec275-casc2-continent-streaming.md`.

## 2026-11-27 — v0.7.0 Release Prep, UI Refactor Completion & Spec 286 U3/U4

- Audited all UI refactor specs (`280`, `283`, `286`, `290`, `291`, `292`) and CI/release workflows ahead of `v0.7.0`.
- Restored full UI reachability in `ViewerActionBarsService`, `ViewerUiManager`, and `MainMenuBarService.View`: added `Editor` and `Archaeology` icons to the right action rail, `Options` icon to the left action rail, and `View > Workspaces` menu entries; fixed `ToggleRightDock` cross-destination bug so clicking a Viewer panel icon while in Editor/Archaeology switches cleanly instead of closing the dock.
- Fixed keyboard input and diagnostics in `ViewerApp`, `ViewerKeyBindings`, and `MainMenuBarService.ViewerKeyBindings`: `Esc` now closes open modal popups (`About`, `Shortcuts`, `Settings`, `UI Reference`), `I` and `P` toggle the `Inspector` and `PM4` right-dock panels without hiding the action rail, and `UiOscilloscope` is opt-in (`PARP_UI_OSCILLOSCOPE=1`).
- Implemented Spec 286 U3 & U4 (`SelectionCategoryPolicy`, `SelectionPresentation`, `SelectionContextLayout`, `SelectionContextPresenter`, `SelectionBoundsOverlayAdapter`): top-middle viewport contextual selection bar with honest asset fallback (no fake HP) and shared deterministic category colors (`Tree`, `WMO`, `WMO Doodad`, `NPC`, `GameObject`, `PM4 Surface`, `Liquid`, `Navigation`, explicit `Unknown` fallback) across selection headers, hover cards, and enabled bounding boxes, adding zero god-class members.
- Restored NPC gossip, quest flavor, and chat integration in the refactored UI (`DialogueSpawnPolicy`, `WorldDialogueService`, `SqlSpawnStreamingService`, `InspectorPayloadsService`, `ViewerUiManager`): decoupled selection dialogue activation from legacy Inspector draw methods into frame-level `UpdateSqlSpawnStreaming`, fixed canonical `.mdx`/`.m2`/`.mdl` filename mismatch and Creature/GameObject `SpawnId` collisions when matching `WorldObjectInstance` to `WorldSpawnRecord`, wired `Dialogue & Gossip` and `Quests Offered` sections + `Open Gossip Panel` / `Speak Greeting in Chat` actions into the unified Inspector, auto-expanded the collapsed chat dock when NPC dialogue is spoken, formatted WoW `$B`/`$N`/`$G` tokens, and made `dialogue_flavor.json` discovery portable from build outputs (`9/9` `DialogueSpawnPolicyTests` pass).
- Fixed POSIX path separators in `eng/ui/*.ps1` and `Directory.Build.props` for Linux/macOS CI, registered `WowViewer.Tool.PopulationExtractor` in `WowViewer.slnx`, updated `.github/workflows/wowviewer-build.yml` (`tool_count -eq 10`, `v0.7.0-dev` branch + `wow-viewer/eng/**` triggers), bumped `eng/Version.props` to `0.7.0`, updated `ui-controls.json` + `UI-REFERENCE.md` (`194/194` controls, `0` errors/`0` warnings), rewrote `USERGUIDE.md` + `README`s, and authored `docs/releases/v0.7.0.md` + `CHANGELOG.md`. Receipt: `wow-viewer/specs/286-view-controls-userguide/evidence/u3-u4-u5-v070-receipt.md`.

## 2026-11-09 — Spec 303 Complete (PM4 Connective Nodes MSPV/MSCN & Cross-Tile Topology)

- Differentiated `MSCN` (boundary contour chains) vs `MSPV` (`MSLK` wall/step portal vertices) and extended cross-tile compound assembly in `Pm4SpatialClustering` with `MSPV` coincidence and explicit `MSLK` cross-tile topological links alongside `MSCN`.
- Verification: 5/5 cross-tile clustering tests pass in `WowViewer.Core.PM4.Tests`; build 0 errors. Receipt: `wow-viewer/specs/303-pm4-connective-nodes-and-cross-tile-topology/evidence/receipt-spec303.md`.

## 2026-11-08 — Spec 302 Complete (PM4 Semantic Color-Coding, Single-Object Disambiguation & Null-Safety Fix)

- Fixed `WorldAssetPathResolver.NormalizeKey` null-safety crash during propagation, mapped `MSUR.0x08` dominant surface classes in `Pm4ColorCodingEngine`, preserved semantic colors on selection in `Pm4OverlayMeshRenderer`, and decoupled doodads (`0x03`) from WMO floors (`0x10..0x16`) in `Pm4SpatialClustering`.
- Verification: 16/16 spatial clustering and color coding tests pass; build 0 errors. Receipt: `wow-viewer/specs/302-pm4-semantic-coloring-and-single-object-disambiguation/evidence/receipt-spec302.md`.

## 2026-11-07 — Specs 298–301 Complete (PM4 Telemetry, GLB Export, Map-Wide Propagation, Whole-Object & MSCN Stitching)

- **Spec 301:** Stitched multi-tile PM4 structures across 533.33-yd borders via coincident `MSCN` connectors ($\le 0.5\,\text{yd}$), bumped `PM4F` cache to v10, and highlighted all spanning tiles on single click. Receipt: `specs/301-pm4-cross-tile-mscn-stitching/evidence/receipt-spec301.md`.
- **Spec 300:** Assembled elevation-sliced hulls into unified 3D `Pm4CompoundObject` structures via Union-Find AABB + `MSLK` linkage. Receipt: `specs/300-pm4-whole-object-assembly-and-compound-selection/evidence/receipt-spec300.md`.
- **Spec 299:** Added `Pm4MapWidePropagationService` for non-blocking async propagation across all `.pm4` tiles with donor harvest and LK v18 ADT output. Receipt: `specs/299-all-tile-pm4-propagation-and-lk-adt-export/evidence/receipt-spec299.md`.
- **Spec 298:** Added authentic placement/hull telemetry to `TaughtPairing`, purged `CK24` from Markdown reports, and added multi-node `Pm4GlbExporter`. Receipt: `specs/298-pm4-pairing-telemetry-and-glb-export/evidence/receipt-spec298.md`.

## 2026-11-05 to 2026-11-06 — Specs 292–297 & Monthly Audit

- **Specs 295–297:** Visual PM4 shape library with calibrated `-X` centroid offset (15/15 within 1.0 yd), human-in-the-loop review/audit persistence, composite `(TileX, TileY, ComponentId)` object identity, and one-click known-good pairing harvester.
- **Specs 292–294:** Corrected bottom toolbar (Water/Ocean/Magma/Slime, Doodads/WMOs/Terrain/PM4, Tile/Chunk/Cell, single Mute muted-by-default, Layers button, M2/WMO opacity), minimap-backed donor tile picker with 16×16 chunk masks, and arbitrary-angle donor-group transforms + manual curation JSON persistence.
- **Monthly cleanup (2026-11-05):** Audited 46 active epic/spec entries; receipt in `specs/251-epic-viewer-ux-and-code-health/evidence/cleanup-2026-11-05.md`.
