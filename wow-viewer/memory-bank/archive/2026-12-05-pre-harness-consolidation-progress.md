# Progress â€” wow-viewer

## 2026-12-05 â€” Spec 305 Amendment A3: Titi-derived decoder refinements

- Operator asked to use Titi's research to enhance the PM4 ADT writer. Amendment A3 authored with verbatim wording and the explicit correction that MPRL footprints are ground contact points, not holes. Bounded MPRL step residual to Â±1.6 yd in `HybridTerrainHeightResolver.FromFallback` per Titi's contact semantics. Recorded convex polygon / floor-cut regeneration as open research pending Titi's result, and MPRLâ†’M2 bounding-box selection as a hypothesis. 6/6 focused tests pass; re-exported `a2-output/`. Receipt: `specs/305-pm4-investigation-regeneration/evidence/amendment-a3-receipt.md`.

## 2026-12-05 â€” Spec 305 A2 chunk position fix

- Operator reported `42_49` and `33_38` still had gaps between chunks. Root cause: `Pm4AdtTerrainExporter` inherited `PosX`/`PosY` from `BlankAdtFactory`, which uses swapped axes and no MapOrigin mirror versus `AlphaToLkConverter`. Real `14_50` chunk (0,0) is `(-9600, 9600)`; export was `(7466.7, -9633.3)`. Added `ChunkPosition` using the verified converter formula; all 256 exported positions now match the donor within 0.01 yd. Re-exported `a2-output/`. 6/6 focused tests pass. Receipt: `specs/305-pm4-investigation-regeneration/evidence/amendment-a2-chunk-position-fix.md`.

## 2026-12-05 â€” Spec 305 A2 chunk seam fix

- Operator reported regenerated chunks rendered as isolated islands. Root cause: `Pm4AdtTerrainExporter` wrote `BaseHeight = heights[0]` while MCVT stores offsets relative to BaseHeight, giving each chunk its own Z datum. Fixed donor chunks to keep the donor BaseHeight and fallback chunks to rebase the dense field onto one datum. Added 2 seam regression tests (donor `14_50`, inferred `33_38`), covering 2,160 horizontal seams each; both pass. Receipt: `specs/305-pm4-investigation-regeneration/evidence/amendment-a2-seam-fix.md`.

## 2026-12-05 â€” Spec 305 Amendment A2: PM4 â†’ ADT/WDT/WDL folder

- Operator reported PM4 tiles exist where the WDT has no tile; requested regeneration of WDT from PM4 terrain. Amendment A2 authored with verbatim wording. `Pm4TerrainFolderExporter` samples PM4 terrain into LK ADTs, patches gaps from donor ADTs, and writes WDT + WDL + provenance manifest.
- Real run: 4 tiles exported (2 patched, 2 inferred), including `33_38`/`42_49` absent from the source WDT. Focused test 1/1; Core.IO build 0 errors. Receipt: `specs/305-pm4-investigation-regeneration/evidence/amendment-a2-receipt.md`. The A1.3 steepâ†”shadow probe remains blocked on tiles the source WDT lacks.

## 2026-12-05 â€” Spec 305 Amendment A1: overlay + MPRR refiner baseline

- Operator requested always-on-top translucent PM4 overlay, MPRR-driven mesh interpolation, and a steepâ†”shadow refiner. Amendment A1 authored with verbatim wording. `Pm4TerrainOverlayRenderer` now disables depth test and lowers alpha to 0.28â€“0.45; deterministic `MprrHeightRefiner` upsamples the 257Ã—257 donor field to 512Ã—512 with a steep-cell relief prior (2/2 tests).
- Recorded operator visual evidence: yellow splotches under M2 objects are `IsObjectCovered` MPRR cells anchored by MPRL contacts (`research.md Â§8b`). No trained refiner or correlation claim made. Receipt: `specs/305-pm4-investigation-regeneration/evidence/amendment-a1-receipt.md`. Full viewer build blocked by running process; compile-only target passed.

## 2026-12-05 â€” Spec 305 US3 M2 footprints complete

- Implemented T021â€“T026: `PlacementEvidence` model, MPRR object-covered mask alignment, cell precision/recall/IoU, instance metrics with separate denominators, stratified controls and an abstaining staged proposal evaluator. Existing footprint services and placement pipeline owners untouched.
- Real fixtures: `development_14_50.pm4` mask + `development_14_50_obj0.adt` authenticated placements. Focused tests 4/4; Core.PM4 build 0 errors. Receipt: `specs/305-pm4-investigation-regeneration/evidence/phase2-m2-footprint-receipt.md`.

## 2026-12-05 â€” Spec 305 US2 field hypotheses complete

- Implemented T015â€“T020: owned `WowViewer.Core.PM4/Research/` models and services for byte/bit tracing, deterministic held-out + shuffled controls, and a disposition gate requiring held-out units/position/Z before `Decoded`. Added `inspect pm4-investigation field-trace` and registered H-01..H-05.
- Real `14_50` trace produced 767 observations (H-01 256, H-02 463, H-03/04/05 16 each). Focused tests 3/3; Core.PM4 build 0 errors. No decode claimed without held-out ADT-Z evidence. Receipt: `specs/305-pm4-investigation-regeneration/evidence/phase1-field-hypotheses-receipt.md`.

## 2026-12-05 â€” WL* world-alignment regression fixed

- Operator reported all WL* bodies coalescing/rendering off-map after the Phase 3 "buried water" fix. Root cause: `WlDisplayProcessor.ToWorld` subtracted `MapOrigin` from raw WL* X/Y, which are already renderer-range `[-17066, +17066]`; bodies were pushed outside the map. Fixed to a pure axis swap `(raw.Y, raw.X, raw.Z)`.
- Corrected the two Phase 3 tests that encoded the bug, added `WlWorldAlignmentRegressionTests` on real fixtures. Focused WL tests 10/10; full Core suite 2040 passed / 21 pre-existing failures. Receipt: `specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/wl-world-alignment-regression-fix.md`. Live visual confirmation operator-owned.

## 2026-12-05 â€” Spec 305 US1/MVP complete

- Implemented T001â€“T014: owned `PM4Investigation` services in `WowViewer.Core.IO`, thin `inspect pm4-investigation source-topology` CLI, and 11 focused tests. Real fixtures identify `33_38`/`42_49` as fallback lattice (1,024 triangles) and `14_50`/`13_28` as native ADT (65,536 triangles), all with 262,144 MPRR cells; missing companions recorded, not substituted.
- Verification: Core.IO build 0 errors, inspect build 0 errors, focused tests 11/11. Receipt: `specs/305-pm4-investigation-regeneration/evidence/phase0-us1-receipt.md`. US2â€“US5 await operator selection; live visual proof remains Spec 304 T073.

## 2026-12-05 â€” Spec 305 plan authored and registered

- Filled the Spec 305 `plan.md` from the completed spec: technical context, constitution check, real source file map, and a six-phase roadmap with Â§9.2 receipts. First slice is the `33_38` screenshot tile plus `14_50`/`42_49`/`13_28` controls, distinguishing the 512Ã—512 MPRR class grid from the 1,024-triangle fallback lattice.
- Authored `research.md` with measured fixture inventory (sizes + SHA-256 prefixes for the four PM4s, companions and `development.wdl`), coordinate-frame decisions, five registered field hypotheses with controls, and dataset/regeneration design. Authored `data-model.md` with contracts for the eight spec entities, availability masks, validation rules and receipt layout.
- Authored `tasks.md`: 42 tasks across 8 phases (Setup, Foundational, US1â€“US5, Polish), dependency graph, parallel opportunities and MVP scope (US1 source/topology receipt). All tasks unchecked; each phase gated on operator selection and Â§9.2 receipts.
- Registered the complete Spec Kit package in `specs/STATUS.md` and added a handoff entry to `activeContext.md`. No code or receipts yet; implementation awaits operator selection per Â§9.1.

## 2026-12-05 â€” Spec 304 Scene Maintenance hitch

- Moved PM4 object restoration, selection indexes and seam stitching to the load worker. Candidate discovery visits neighboring tiles, and later windows stitch from the original tile-local compounds.
- Three real PM4 tiles retained 2,028 hulls through overlapping windows. The frame-side publish reused the prepared state in 2.21 ms in the headless test. Build and 9 focused tests passed. T073 live timing remains open. [Receipt](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-scene-maintenance-receipt.md).

## 2026-12-05 â€” Spec 304 independent PM4 Terrain draw pass

- Moved PM4 Terrain out of the object and debug-bounds draw path. Its own worker loads the current map's camera window and reuses overlapping tiles. The GPU pass draws the full 512Ã—512 MPRR classification over companion ADT geometry, with WDL/MPRL fallback.
- Verified a real PM4 with zero object vertices, camera travel and return, a loose terrain-only file, and all 37,120 ADT vertex heights for `development_14_50`. Build passed, terrain/export tests `7/7`, PM4 suite `221/221`, UI check `0/0`. T073 live visual proof remains open. [Receipt](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-independent-terrain-receipt.md).

## 2026-12-05 â€” PM4 terrain-path regression hotfix

- The 64-entry research-cache cap from the memory-leak commit cleared `_pm4ResearchBySourcePath`,
  which also backed `LoadedPm4SourcePaths`. That invalidated the terrain layer's cached path set
  every time the cap fired, causing per-frame rescans, tile eviction/re-read loops, and terrain
  that never rendered (objects loaded slowly).
- Reverted the cap. Decoupled `LoadedPm4SourcePaths` into a dedicated
  `ConcurrentDictionary<string, byte> _pm4LoadedSourcePaths`, cleared at `BeginPm4OverlayLoad` and
  populated from `loadCandidates` in `LoadPm4OverlayAsync`. Research cache is inspection-only again.
- Build `0` errors; focused `7/7`. Receipt Â§3d updated. Live re-smoke operator-owned.

## 2026-12-05 â€” PM4 memory-leak audit and fixes

- Audited PM4 overlay for unbounded stores. Fixed four concrete leaks:
  - `Pm4OverlayMeshRenderer._tileBuffers`: stale tile VAO/VBOs now pruned each render pass and
    enqueued for deletion (previously only cleared on full reload).
  - `Pm4OverlayScene.ClearPm4OverlayRuntimeState`: now also clears transform/highlight dictionaries
    (`_pm4ObjectTranslations`, `_pm4ObjectRotationsDegrees`, `_pm4ObjectScales`, `_pm4TileCk24*`,
    `_highlightedPm4ObjectKeys`, `_pm4TileCk24Bounds`) that accumulated across loads.
  - `_pm4ResearchBySourcePath`: capped at 64 contexts (each holds a full parsed `Pm4File`); overflow
    clears the research caches.
  - `Pm4TerrainOverlayService`: stores only the 17Ã—17 sampled MPRR cells instead of the full
    512Ã—512 grid â€” per-tile managed memory drops from ~3 MB to ~4 KB.
- Build `0` errors; focused `7/7`; UI check `0/0`. Receipt updated in `phase4e-fixes-receipt.md` Â§3c.
  Live memory-growth proof remains operator-owned.

## 2026-12-05 â€” MSUR class-bit semantics refined (operator research)

- Operator supplied precise `MSUR._0x00` class-bit findings (inline screenshot, no repo path):
  `0x10` WMO surface (classes 16â€“21 key to a `MODF` row; class 3 = key 0 / M2 doodads), `0x02`
  outdoor (99â€“100% exterior `MOGP 0x8` for 18/19, interior `0x2000` 90â€“100% for 16/17), `0x04`
  floor under WMO liquid, `0xa1` tracks WMO group flag `0x8000` (96%/83% vs 21%/0%; meaning unknown).
- `0x04` triangle rule: an up-facing WMO-group triangle under that group's own liquid becomes a
  liquid floor when its deepest vertex is >~1.5 yd below the surface (limit 1.45â€“1.61 yd), kept
  even when steep; otherwise ordinary floor + walkable. Only the liquid's own group qualifies;
  WMOs with liquid <~1 yd deep get none. Links into water are ordinary (`0x01`/`0x02`/`0x0A`).
- Recorded in [`pm4-pd4-draft.md`](../docs/wowdev-wiki/pm4-pd4-draft.md) Â§3.1. No runtime behaviour changed.

## 2026-12-05 â€” Spec 304 Phase 4E follow-up fixes (terrain coverage + hitches)

- Second live smoke: 350â€“440 ms "Overlay" hitches (FPS 2) and terrain coverage stopping while
  object PM4 data kept rendering.
- Root causes: terrain paths were filtered by `LoadedPm4Tiles` (derived from `_pm4TileObjects`,
  objects-only) instead of `LoadedPm4SourcePaths`; and PM4 files with no MPRR leaves were never
  cached, so they were re-read/re-parsed every frame.
- Fixed by switching to `LoadedPm4SourcePaths` and adding an `_attemptedTiles` cache in
  `Pm4TerrainOverlayService`. Build `0` errors; focused `7/7`; UI check `0/0`. Receipt updated.

## 2026-12-05 â€” Spec 304 Phase 4E operator-feedback fixes (PM4 Terrain layer)

- Live smoke found three defects: PM4 terrain surface ignored the X-Ray toggle, had no terrain Z
  (flat MPRL-mean plane), and moving between tiles caused sluggishness/hangs.
- `Pm4OverlayMeshRenderer` now honours `Pm4OverlayIgnoreDepth` for the surface (depth test disabled
  only in X-Ray mode, `Lequal` otherwise) and caches `.pm4`/`.adt` file lists by data source +
  loaded-tile set instead of scanning every frame.
- New `HybridTerrainHeightResolver.FromDonorBytes` fills a dense 257Ã—257 field with absolute world Z
  (`BaseHeight + MCVT`); `Pm4TerrainOverlayService.UpdateTilesWithAdtHeights` samples it at the 17Ã—17
  MPRR overlay grid. Real corpus: `donorZ=6/8` tiles resolved companion ADT heights; MPRL mean kept
  as fallback. MPRR still supplies classification + quarter-yard liquid height only.
- Verification: solution build `0` errors; focused `7/7`; PM4 suite `221/221`; UI reference `0`
  errors/`0` warnings. Receipt: [`phase4e-fixes-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-fixes-receipt.md).
  Live visual proof (X-Ray on/off, relief, tile-move stability) remains operator-owned under T073.

## 2026-12-05 â€” MSUR semantics correction (operator/Titi research)

- `MSUR._0x00` bit `0x04` is the **WMO liquid floor** (bottom of a WMO's water/slime), not "too steep". Classes `0x14`/`0x15` (20/21) are unplaced WMO / WMO liquid floors; steepness is an MPRR cell classification (53Â°, normal Z `< 0.6018`).
- On `0x04` floors, `MSUR._0x1C` is the **liquid surface height** (placement height + WMO liquid height), verified against MLIQ: Stormwind canals `101.957 âˆ’ 6.483 = 95.474`; Moonwell `101.957 âˆ’ 7.636 = 94.321`; Undead Ziggurat slime `+4.709`.
- Corrected `pm4-pd4-draft.md` Â§3.1, `Pm4TerminologyCatalog` entries, and the stale Phase 0 probe comment. No runtime behaviour changed.

## 2026-12-05 (Spec 304 Phase 4E, Amendment A2) â€” Viewer PM4 Terrain / PM4 Objects Layers

- Operator asked whether the viewer shows the reconstructed MPRR data and specified PM4 Terrain / PM4 Objects layers under the existing master PM4 toggle. Amendment A2 with verbatim wording added before coding.
- `Pm4OverlayScene` gained independent terrain/objects layer flags; `Pm4OverlayMeshRenderer` draws the MPRR cell grid via new owned `Pm4TerrainOverlayService` and skips object geometry when the objects layer is off. Master toggle still gates both.
- PM4 panel gained `PM4 Layers` / `PM4 Terrain` / `PM4 Objects` controls; registry regenerated. Build `0` errors; UI check `0` errors/`0` warnings; focused Core tests `5/5`. Receipt: [`phase4e-pm4-layer-toggles-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-pm4-layer-toggles-receipt.md). Live visual confirmation remains operator-owned (`T073`).

## 2026-12-05 (Spec 304 Phase 4D, Amendment A1) â€” MPRR Terrain Mesh Reconstruction & Complete ADT Export

- Operator requested MPRR-based terrain reconstruction and new ADTs with complete terrain meshes; selected the hybrid Z source (donor ADT MCVT, else WDL + MPRL). Amendment A1 with verbatim operator wording added to `spec.md` before coding.
- New owned services in `WowViewer.Core.IO/PM4Terrain/`: `MprrTerrainGrid` (512Ã—512 classification + liquid height, 53Â° / normal.z 0.6018 steepness constant), `HybridTerrainHeightResolver` (donor bit-identity or WDL+MPRL dense heightfield), `Pm4AdtTerrainExporter` (256 MCNKs Ã— 145 MCVT + 448 MCNR via `LkAdtWriter`, provenance manifest). Thin `inspect pm4 export-adt-terrain` CLI wrapper added.
- Real corpus: `280/280` PM4 tiles with usable companion ADTs resolve complete meshes (`100%`); donor heights bit-identical; repeat exports byte-identical. Focused tests `5/5`; solution build `0` errors. Receipt: [`phase4d-mprr-adt-terrain-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md).
- `pm4-pd4-draft.md` records Titi's research on the 53Â° per-quadrant steepness rule and MSLK portals alongside terrain-cell output from Titi's own renderer.

## 2026-12-05 (Spec 304 Phase 3) â€” WL* Alignment, Display Modes & Weld/Unweld Editing

- `WlLiquidLoader` now places WL* at WoW world coordinates `(MO - v.Y, MO - v.X, v.Z)` by default, bins tile fragments from the raw block centre, and keeps `LegacyUnswapped` as a diagnostic toggle. New `WlDisplayProcessor` (Core.IO) provides `RawProjectPlanes` / `SkirtDimmed` / `ClippedAboveTerrain` on a render copy only.
- `WlLiquidRasterizer.BelongsToTile` now tests the full 16-vertex XY AABB so straddling blocks appear on every overlapped tile.
- New owned `WlEditService` implements Exp W1 reciprocal weld slots (12=S, 13=E, 14=N, 15=W), vertex snapping, unweld, coupled/uncoupled Z edits, undo/redo deltas and byte-exact `WlFileWriter` save. New `WlOverlayWorkbench` (`SharedUiWidgets`, registered UI control) hosts load/save, display modes, block selection, weld seams, Weld/Unweld, Z editor, undo/redo and ADT liquid Î”Z inspection in Inspector > Scene Investigation.
- Real corpus: `51/60` non-empty WL* files overlap ADT liquid tiles. Verification: solution build `0` errors; Core.Editor `95/95`; focused Core `10/10`; PM4 `221/221`; `Verify-UiReference.ps1` `0` errors/`0` warnings. Receipt: [`phase3-wl-edit-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase3-wl-edit-receipt.md).
- The release workflow now bundles `data/population/{0.5.3,3.3.5a}` into viewer ZIPs so gossip/flavor text survives standalone installs. The PM4 reference records Titi's per-quadrant steepness rule and the palette and toggles shown in Titi's own renderer.

## 2026-12-05 (Spec 304 Phase 2) â€” PM4/PD4 Viewer Decode & Rendering Fixes

- Routed loose `.pd4` through `Pd4ResearchReader` and converted to `Pm4ResearchDocument` without subtracting `MapOrigin`; the reader's `(x,y,z)` MSVT swap is preserved.
- Enforced `(LinkId & 0xFF, (LinkId >> 8) & 0xFF) == (tileX, tileY)` on local surface matching and joined `MSLK._0x04 == MPRL._0x04` for position refs. Removed invalid `tileMscn[(int)h.DominantMscnRefIndex]` indexing and populated `MslkCrossTileTargets`/`OwnedSurfaceIndices`.
- Retired viewer-side `MSUR._0x18 -> MSCN` splitting and `MPRL._0x04` packed-angle helpers; corrected the `MSUR.+0x00` color doc.
- Isolated `MSLK` wall geometry into `WallTriangles`/`WallLines`, rendered with `Pm4ColorWall` and toggled by `Pm4ShowPathWalls`.
- Centroid pins and elevation/height bounds now use world Z (`PlacementAnchor + Center`); `ComputeTileFingerprint` hashes the full transform, type filters, hidden surface classes, highlighted-key identity, min/max Z, and merged group keys.
- Verification: solution build `0` errors; PM4 focused `9/9`; full PM4 suite `221/221`. Receipt: [`phase2-pm4-viewer-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase2-pm4-viewer-receipt.md). Operator live-viewer visual proof (`T041`) remains owed.
- Operator feedback captured for next scope: export working ADTs and fully baked GLB tile sets from PM4 terrain data through the export workbench (new scope; needs a dated spec amendment before coding).

## 2026-12-05 (Spec 304 Phase 1) â€” Core Models, WL* Reader/Writer & LIT Parity

- Replaced `MPRR` `0xFFFF` run slicing with `MprrBlock16` fixed 16-byte quadtree parsing (`Leaf`, `InternalQuadtree`, `FlaggedVariant`). Real `development` corpus: `4,287,660` blocks (`3,247,873` leaves, `1,039,787` internal, `76,463` flagged, `0` unclassified); `3,247,873/3,247,873` ordered 512Ã—512 leaves; `4,159,148/4,159,148` valid internal child pointers; `178,588/178,588` MPRL records covered exactly once.
- Consolidated duplicate `WlFile` models into canonical `WlFileDocument` / `WlBlockRecord` / `WlWeldLink`; deleted `WowViewer.Core.IO/Liquids/WlFile.cs`. `WlFileReader` now decodes `Data[0..63]` weld links, `Data[64..79]` padding, and 4/5-byte trailers; new `WlFileWriter` round-trips all `70/70` real `.wlw`/`.wlm`/`.wll` files byte-exactly (versions `0/1/2`).
- Fixed LIT pre-alpha v2 parsing: 60-byte header 0 + 64-byte header 1 (`0x44..0x83`) are two real lights; DataSet 1 tracks/FB0..1 preserved. `IsDefault` accepts `ChunkRadius == 0`; `Dropoff` is the outer `FalloffEnd` radius (`56/56` local lights); `ComputeFogRange` preserves negative `FogStartScalar`.
- Verification: solution build `0` errors; focused Core tests `37/37`; full PM4 suite `219/219`; full Core suite `2,014` passed with `21` pre-existing unrelated failures (external client/scratch paths, untouched subsystems). Receipt: [`phase1-core-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase1-core-receipt.md).
- Operator feedback captured for next scope: ADT weak-signal detector/amplifier is not surfaced in the new UI (Phase 4C `MapResidueWorkbenchService`), and the decoded `MPRR` quadtree should be rendered in the viewer (new scope; needs a dated spec amendment before coding).

## 2026-12-04 (Spec 304 Phase 0 follow-up) â€” Both Open Criteria Resolved

- Added `phase0-forensic --diagnose-file` per-file MPRR frame dump; tested candidate mappings on tile `14_50` and found the tile-origin axes were swapped. Correct frame: `cellX = (MPRL.X - firstIndex*533.333)/1.041667`, `cellY = (MPRL.Z - secondIndex*533.333)/1.041667`. Corpus re-run: M2 containment `3.95%` at 0-cell, `53.73%` at 1-cell, **`98.37%` at 3-cell, `100.00%` at 8-cell**.
- Extended Exp W1 with 32-config slot mapping, shared-vertex and centre-offset diagnostics. All `29,598` links connect blocks sharing a boundary vertex (**100%** vs **5.77%** shuffled). Slots `12..15` are axial `S/E/N/W` edge links (`99.89â€“100%`); slots `0..11` are corner links including diagonal neighbours. The earlier `57.66%` was an axial-only model misapplied to corner links.
- **Phase 0 gate now MET**; receipt, wiki (`pm4-pd4-draft.md` Â§10), task ledger, STATUS and memory bank updated. Phase 1 unblocked subject to operator `Â§9.1` approval.

## 2026-12-04 (Spec 304 Phase 0) â€” Read-Only PM4/WL* Forensic Probes Executed

- Implemented `Pm4Phase0ForensicProbe.cs` (Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1), `WlWeldSlotProbe.cs` (Exp W1), and `inspect phase0-forensic` CLI; all read-only, zero frozen-reader edits, zero `WorldScene`/`ViewerApp` members.
- Full corpus run (`616` PM4s, `70` WL\* files, `3,949` blocks): `3,247,873` MPRR leaves / `1,039,787` inner nodes; `76,463` liquid-height leaves; `178,588/178,588` MPRL records covered exactly once (permuted control `63.62%`); `672,246/672,246` MSLK flag-1 edge matches; `309/309` MSCN count identity; `91.23%` MPRL edge-ordinal match vs `17.07%` shuffled; WL\* slots `12..15` at `99.89â€“100%` vs `0.57%` shuffled control.
- Gate **partially met**: W1 overall `57.64%` (below `>=99%` spec threshold; slots `0..11` need corner/edge model) and M2 containment frame offset unresolved. Phase 1 code remains blocked pending operator review. Receipt: [`phase0-forensic-receipt.md`](../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md); JSON: `phase0-probe-data.json`.
- Operator-supplied Titi PM4 research (`.secrets/from_Titi/PM4.md`, `PM4_ADT_pathing_creation.txt`, `PM4-odd-cases.md`) cited as external evidence under `FR-037`; it corrected the MPRR leaf framing used by the probes.

## 2026-12-04 (Spec 304 Planning) â€” PM4/PD4, WL\*, and LIT Forensic Corpus Audits & SpecKit Authoring

- Ran read-only forensic probes across local `616` `development` PM4s (+ `2` PD4s), `70` unique `.wlw`/`.wlm`/`.wll` files vs. `466` companion ADTs, and `areatest.lit`/`lights.lit`:
  - **PM4/PD4:** Re-framed `MPRR` as 16-byte blocks (`512Ã—512` leaves + 4-child quadtree indices `< N_blk`, resolving `38%` OOB `MPRL` misses and false `768` grid), mapped `MSLK._0x00` bits `0..4`, confirmed `MSCN` is unindexed `MSUR`-ordered contour output, and identified 7 concrete viewer PM4/PD4 decode/rendering bugs.
  - **WL\*:** Proved raw `WL*` Z matches `MH2O` Z (`< 0.01` yd) and localized buried water to `WlLiquidLoader`'s `SwapXYBeforeRotation = false` X/Y transposition (`5/60` vs. `51/60` ADT overlap) + missing skirt clipping; decoded `Data[0..63]` as `16 Ã— { int32 neighborBlock, uint32 subIndex (0..3) }` (`0` OOB in `29,598` links) + `Data[64..79] == 0` + `4/5` trailing bytes in `70/70` files.
  - **LIT:** Identified `areatest.lit` `0x44..0x83` second local header and RGB DataSet 1 tracks, `ChunkRadius == 0` default failure, `lights.lit` `Dropoff` as `FalloffEnd` (`56/56 > Radius`), `Track 7`/`9` `FloatBands` timing vs. stale overflow floats, negative `FogStartScalar` clamping, and 5 viewer lighting/sky/water/shadow gaps.
- Authored Spec 304 (`spec.md`, `research.md`, `data-model.md`, `plan.md`, `tasks.md`, `checklists/requirements.md`), adding **US4 (`Exp A1..A7`, `T044â€“T053`)** for `0.5.3.3368 WoWClient.exe` REA (`Ghidra 12.1.2`) binary parity & dead-code technical reference (`rea:binary_session` verified live) and **US5 (`Exp R1..R6`, `T054â€“T062`)** for WoWEdit terrain-eraser weak-signal residue (`33.333Ã—` / `Z = Â±2.778` raw-delta `MCVT` precision + arbitrary designer scale) and multi-chunk `ADT`/`Alpha WDT`/`PM4` non-cleanup forensics (`FR-037` / `T063` attribution hygiene enforced; archived superseded `004-pm4-format-research` and removed false `MSUR._0x18` wiki attribution from `pm4-pd4-draft.md`). Registered in `specs/STATUS.md` and `.specify/feature.json`. No C# edits started pending operator approval (`AGENTS.md Â§9.1`).

## 2026-12-04 â€” Documentation Sync, `wowdev.wiki` Deltas & Format Rendering Guides

- Created [`docs/wowdev-wiki/wl-draft.md`](../docs/wowdev-wiki/wl-draft.md) and [`docs/wowdev-wiki/dat-draft.md`](../docs/wowdev-wiki/dat-draft.md), and generalized [`lit-draft.md`](../docs/wowdev-wiki/lit-draft.md), [`pm4-pd4-draft.md`](../docs/wowdev-wiki/pm4-pd4-draft.md), [`alpha-draft.md`](../docs/wowdev-wiki/alpha-draft.md), [`adt-v18-followups.md`](../docs/wowdev-wiki/adt-v18-followups.md), [`dat-v26.wiki`](../docs/wowdev-wiki/dat-v26.wiki), [`pm4-format-reference.md`](../docs/research/pm4-format-reference.md), [`pm4-chunk-semantics.md`](../docs/architecture/pm4-chunk-semantics.md), and [`pm4-color-palette.md`](../docs/architecture/pm4-color-palette.md) with explicit `wowdev.wiki` citations, wiki-assumption-vs-modification tables, standalone rendering pipelines for **WL\***, **LIT**, **PM4/PD4**, and **DAT (`v22`/`v23`/`v26`)**, and separated `wow-viewer` reference implementation notes.
- Fixed 6 discrepancies in `lit-draft.md` (`rawLightCount == -1`, interleaved AoS color tracks, `highlightSky` disk order, v2 `0x14CC` total bytes, per-group stride formulas, all 18 color track slots) and reconciled PM4/PD4 docs against Specs 270, 279, and 288â€“303.
- Synced `README.md`, `wow-viewer/README.md`, `docs/README.md`, `docs/wowdev-wiki/README.md`, `docs/CLI-TOOLS.md`, `docs/WoWViewer/USERGUIDE.md`, `docs/WoWViewer/README.md`, `docs/WoWViewer/development-map-restoration.md`, and `specs/STATUS.md` against `v0.7.1`, 8 core libraries, and 10 CLI projects.

## 2026-11-30 â€” v0.7.1 Hotfix Release (Standalone Startup StackOverflow Fix)

- Diagnosed the `v0.7.0` standalone Windows crash (`0xc00000fd` / `STATUS_STACK_OVERFLOW`) reported immediately on launch outside the repository checkout: `ViewerApp.OnLoad()` called `SqlSpawnStreamingService.TryAutoPopulateAlphaCoreRoot()`, which mutated mutually recursively with `EnsureDatasetRootConfigured()` whenever `data/population/{version}` was absent from ancestor directories and `_sqlAlphaCoreRoot` was empty.
- Fixed `SqlSpawnStreamingService` so `TryAutoPopulateAlphaCoreRoot()` delegates one-way to `EnsureDatasetRootConfigured()`, which falls back via a non-recursive `TryAutoPopulateAlphaCoreSqlFallback()` helper to `DialogueSpawnPolicy.ResolveAlphaCoreSqlRoot()` (removing the leftover hardcoded local path and guarding `IsPopulationDatasetDirectory` against `IOException`/`UnauthorizedAccessException`).
- Added missing-root and `libs/alpha-core` ancestor regression tests in `DialogueSpawnPolicyTests` (`11/11` passing), verified `ParpToolsWoWViewer.exe` Release `win-x64` launches cleanly from an isolated directory outside the repository tree, bumped `eng/Version.props` + metadata/docs to `v0.7.1`, and published the `v0.7.1` release tag.

## 2026-11-28 â€” Spec 275 CASC Continent Streaming, Off-Thread Decode Worker & Shared DXT WMO Materials

- Upgraded `CascDataSource` (`CASC-2`): two-lane prefetch (`_priorityPrefetchQueue` for model/WMO roots, `SFID` skins, and `GFID` groups ahead of `_bulkPrefetchQueue` for `TXID`/`MOMT` textures and `MODI` doodads), `Lazy<byte[]?>` in-flight read coalescing, write-through `ReadFile` caching + dependency fan-out, `1 GB` cache cap, and `_prefetchSeen` eviction reset so continent backtracking can re-prefetch evicted files.
- Eliminated synchronous 1.4M-entry CASC listfile scans on continent map open (`StandardTerrainAdapter` registers `MAID` aliases first and resolves tile sets directly from `MAID`) and during M2/WMO doodad loading (`WorldAssetPathResolver`, `WorldAssetManager`, and `WmoDoodadController` skip `.mdx`/`.mdl` probes on CASC and try `SFID` + numbered `.skin` candidates before `.skin` listfile scans).
- Implemented Spec 275 Phases 1, 3, 4, and 5 (`WmoV14ToV17Converter.ParseWmoV14(byte[])`, `WorldAssetPriorityQueue`, `PreparedModelPackage`, `WorldAssetDecodeWorker`, `WmoMaterialTextureStreamer`, `WmoMaterialManager`): moved M2/WMO CPU decoding and WMO material BLP decoding off the render thread, removed per-draw `WmoRenderer` material texture stalls, and shared compressed DXT WMO textures across buildings via `M2TextureCache`. Receipt: `wow-viewer/specs/275-asset-streaming-mpq-casc/evidence/receipt-spec275-casc2-continent-streaming.md`.

## 2026-11-27 â€” v0.7.0 Release Prep, UI Refactor Completion & Spec 286 U3/U4

- Audited all UI refactor specs (`280`, `283`, `286`, `290`, `291`, `292`) and CI/release workflows ahead of `v0.7.0`.
- Restored full UI reachability in `ViewerActionBarsService`, `ViewerUiManager`, and `MainMenuBarService.View`: added `Editor` and `Archaeology` icons to the right action rail, `Options` icon to the left action rail, and `View > Workspaces` menu entries; fixed `ToggleRightDock` cross-destination bug so clicking a Viewer panel icon while in Editor/Archaeology switches cleanly instead of closing the dock.
- Fixed keyboard input and diagnostics in `ViewerApp`, `ViewerKeyBindings`, and `MainMenuBarService.ViewerKeyBindings`: `Esc` now closes open modal popups (`About`, `Shortcuts`, `Settings`, `UI Reference`), `I` and `P` toggle the `Inspector` and `PM4` right-dock panels without hiding the action rail, and `UiOscilloscope` is opt-in (`PARP_UI_OSCILLOSCOPE=1`).
- Implemented Spec 286 U3 & U4 (`SelectionCategoryPolicy`, `SelectionPresentation`, `SelectionContextLayout`, `SelectionContextPresenter`, `SelectionBoundsOverlayAdapter`): top-middle viewport contextual selection bar with honest asset fallback (no fake HP) and shared deterministic category colors (`Tree`, `WMO`, `WMO Doodad`, `NPC`, `GameObject`, `PM4 Surface`, `Liquid`, `Navigation`, explicit `Unknown` fallback) across selection headers, hover cards, and enabled bounding boxes, adding zero god-class members.
- Restored NPC gossip, quest flavor, and chat integration in the refactored UI (`DialogueSpawnPolicy`, `WorldDialogueService`, `SqlSpawnStreamingService`, `InspectorPayloadsService`, `ViewerUiManager`): decoupled selection dialogue activation from legacy Inspector draw methods into frame-level `UpdateSqlSpawnStreaming`, fixed canonical `.mdx`/`.m2`/`.mdl` filename mismatch and Creature/GameObject `SpawnId` collisions when matching `WorldObjectInstance` to `WorldSpawnRecord`, wired `Dialogue & Gossip` and `Quests Offered` sections + `Open Gossip Panel` / `Speak Greeting in Chat` actions into the unified Inspector, auto-expanded the collapsed chat dock when NPC dialogue is spoken, formatted WoW `$B`/`$N`/`$G` tokens, and made `dialogue_flavor.json` discovery portable from build outputs (`9/9` `DialogueSpawnPolicyTests` pass).
- Fixed POSIX path separators in `eng/ui/*.ps1` and `Directory.Build.props` for Linux/macOS CI, registered `WowViewer.Tool.PopulationExtractor` in `WowViewer.slnx`, updated `.github/workflows/wowviewer-build.yml` (`tool_count -eq 10`, `v0.7.0-dev` branch + `wow-viewer/eng/**` triggers), bumped `eng/Version.props` to `0.7.0`, updated `ui-controls.json` + `UI-REFERENCE.md` (`194/194` controls, `0` errors/`0` warnings), rewrote `USERGUIDE.md` + `README`s, and authored `docs/releases/v0.7.0.md` + `CHANGELOG.md`. Receipt: `wow-viewer/specs/286-view-controls-userguide/evidence/u3-u4-u5-v070-receipt.md`.

## 2026-11-09 â€” Spec 303 Complete (PM4 Connective Nodes MSPV/MSCN & Cross-Tile Topology)

- Differentiated `MSCN` (boundary contour chains) vs `MSPV` (`MSLK` wall/step portal vertices) and extended cross-tile compound assembly in `Pm4SpatialClustering` with `MSPV` coincidence and explicit `MSLK` cross-tile topological links alongside `MSCN`.
- Verification: 5/5 cross-tile clustering tests pass in `WowViewer.Core.PM4.Tests`; build 0 errors. Receipt: `wow-viewer/specs/archived/303-pm4-connective-nodes-and-cross-tile-topology/evidence/receipt-spec303.md`.

## 2026-11-08 â€” Spec 302 Complete (PM4 Semantic Color-Coding, Single-Object Disambiguation & Null-Safety Fix)

- Fixed `WorldAssetPathResolver.NormalizeKey` null-safety crash during propagation, mapped `MSUR.0x08` dominant surface classes in `Pm4ColorCodingEngine`, preserved semantic colors on selection in `Pm4OverlayMeshRenderer`, and decoupled doodads (`0x03`) from WMO floors (`0x10..0x16`) in `Pm4SpatialClustering`.
- Verification: 16/16 spatial clustering and color coding tests pass; build 0 errors. Receipt: `wow-viewer/specs/archived/302-pm4-semantic-coloring-and-single-object-disambiguation/evidence/receipt-spec302.md`.

## 2026-11-07 â€” Specs 298â€“301 Complete (PM4 Telemetry, GLB Export, Map-Wide Propagation, Whole-Object & MSCN Stitching)

- **Spec 301:** Stitched multi-tile PM4 structures across 533.33-yd borders via coincident `MSCN` connectors ($\le 0.5\,\text{yd}$), bumped `PM4F` cache to v10, and highlighted all spanning tiles on single click. Receipt: `specs/archived/301-pm4-cross-tile-mscn-stitching/evidence/receipt-spec301.md`.
- **Spec 300:** Assembled elevation-sliced hulls into unified 3D `Pm4CompoundObject` structures via Union-Find AABB + `MSLK` linkage. Receipt: `specs/archived/300-pm4-whole-object-assembly-and-compound-selection/evidence/receipt-spec300.md`.
- **Spec 299:** Added `Pm4MapWidePropagationService` for non-blocking async propagation across all `.pm4` tiles with donor harvest and LK v18 ADT output. Receipt: `specs/archived/299-all-tile-pm4-propagation-and-lk-adt-export/evidence/receipt-spec299.md`.
- **Spec 298:** Added authentic placement/hull telemetry to `TaughtPairing`, purged `CK24` from Markdown reports, and added multi-node `Pm4GlbExporter`. Receipt: `specs/archived/298-pm4-pairing-telemetry-and-glb-export/evidence/receipt-spec298.md`.

## 2026-11-05 to 2026-11-06 â€” Specs 292â€“297 & Monthly Audit

- **Specs 295â€“297:** Visual PM4 shape library with calibrated `-X` centroid offset (15/15 within 1.0 yd), human-in-the-loop review/audit persistence, composite `(TileX, TileY, ComponentId)` object identity, and one-click known-good pairing harvester.
- **Specs 292â€“294:** Corrected bottom toolbar (Water/Ocean/Magma/Slime, Doodads/WMOs/Terrain/PM4, Tile/Chunk/Cell, single Mute muted-by-default, Layers button, M2/WMO opacity), minimap-backed donor tile picker with 16Ã—16 chunk masks, and arbitrary-angle donor-group transforms + manual curation JSON persistence.
- **Monthly cleanup (2026-11-05):** Audited 46 active epic/spec entries; receipt in `specs/251-epic-viewer-ux-and-code-health/evidence/cleanup-2026-11-05.md`.
