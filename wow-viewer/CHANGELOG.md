# Changelog — parp-tools WoWViewer

Release notes for each tagged version live in [`docs/releases/`](docs/releases/) and are what the
GitHub Release publishes. This file is the index and the short version.

## v0.7.3 — 2026-12-17

PM4 format-comprehension sync with Titi's 2026-12-17 upstream delta, PM4 tooling/doc updates, and the Spec 324 slack/window/MPRR-Z audit spec. Includes the 2026-12-17 Titi delta (chunk order 502/502, MSVI/MSLK windows, MSUR `0x1C` = WMO MODF height, MSLK flag medians, MPRL position rule, MPRR steep/cover rules, MSHD `a`/`b`/`c` lead, *Ruled out* register), the PM4 model aliases (`PlacementZ`, `ConnectionId`, `B`), and the MPRR↔MCAL/MCLY/minimap/normals comparison hypothesis in Spec 324.

Full notes: [`docs/releases/v0.7.3.md`](docs/releases/v0.7.3.md)

## v0.7.2 — 2026-12-07

Feature release: **evidence-based PM4 format comprehension with a 12-probe automated research harness, renderer performance fixes (ground-effects GPU instancing, cold-start Lighting instrumentation), and a rebuilt weak-signal workflow with explicit tile selection and simplified-layer export.** Includes constant-derived amplifier presets, a direct Weak Signal action-bar entry, and a headless `profile-coldstart` diagnostic. Four platform viewer ZIPs + four 10-tool CLI ZIPs.

Full notes: [`docs/releases/v0.7.2.md`](docs/releases/v0.7.2.md)

## v0.7.1 — 2026-11-30

Hotfix release: **resolves the immediate standalone startup stack-overflow crash (`0xc00000fd`) in `v0.7.0` release binaries** caused by mutual recursion between `SqlSpawnStreamingService.TryAutoPopulateAlphaCoreRoot()` and `EnsureDatasetRootConfigured()` when launched outside a repository tree. Replaces the hardcoded `alpha-core` fallback path with portable ancestor probing in `DialogueSpawnPolicy.ResolveAlphaCoreSqlRoot` and adds missing-root regression tests. Four platform viewer ZIPs + four 10-tool CLI ZIPs.

Full notes: [`docs/releases/v0.7.1.md`](docs/releases/v0.7.1.md)

## v0.7.0 — 2026-11-27

Major feature & UI overhaul release: **scene-first `ViewerUiManager` dual-dock shell (`LeftDock`/`RightDock`), anchored pictogram action rails, adaptive per-liquid-family bottom toolbar, top-middle contextual selection header with shared category colors, compound 3D PM4 whole-object assembly & cross-tile MSCN/MSPV stitching, visual PM4 shape library & async map-wide rule propagation, multi-version NPC/GameObject population streaming (`PopulationExtractor`), UniqueId stratigraphy, fast local CASC reads, and build-enforced 194-control UI reference.** Four platform viewer ZIPs + four 10-tool CLI ZIPs.

Full notes: [`docs/releases/v0.7.0.md`](docs/releases/v0.7.0.md)

## v0.6.0.1 — 2026-10-14

Corrective release: all nine compiled CLI tools now ship in separate platform tool archives with common
libraries, DBDs and listfiles emitted once. Ground-effect MCCV/MCSH tint propagation was deferred after
the first tint change caused the viewer to fail to load content; the previous rendering path is restored.
Also includes the 1.60.1 taxi mount FileDataID and legacy-path resolution fixes.

Full notes: [`docs/releases/v0.6.0.1.md`](docs/releases/v0.6.0.1.md)

## v0.6.0 — 2026-10-11

Stable release: **WoW: Forever 1.60 support, development-map restoration (PM4 objects, minimap-only terrain),
Archaeology phase maps and map layering.** Clients 0.5.3–0.11 complete, 0.12–5.x partial. Bring your own data.
Restored ADTs keep their original alpha maps. Integrated help and an image guide follow in v0.6.1.

Full notes: [`docs/releases/v0.6.0.md`](docs/releases/v0.6.0.md)

## v0.6.0-alpha4 — 2026-10-01

Release (not a pre-release): **modern ADT 64-bit high-resolution terrain holes, major performance gains, M2 opacity, wireframe styling, and 3D cursor picking**.
This build performs significantly better than the last released build across modern CASC clients. Caves, basements, and dungeon entrances
now carve proper openings in modern ADT terrain meshes and raycasts/clicks pass cleanly through cave thresholds to select interior WMOs.
Special thanks to **Kruithne** for `wow.export`.

Full notes: [`docs/releases/v0.6.0-alpha4.md`](docs/releases/v0.6.0-alpha4.md)

### Added
- **Modern ADT 64-bit high-res holes**: full parsing and rendering of 64-bit `high_res_holes` (flag `0x10000`, 8-byte mask at offset `0x14`).
- **Hole-aware raycasting and picking**: height sampling and raycasting allow rays and clicks to pass through cave thresholds into interior WMOs and doodads.
- **M2 opacity slider**: interactive opacity control for M2 models.
- **Synchronized wireframe overlay**: wireframe overlay for WMO/M2/MDX follows the opacity slider; customizable wireframe colors and styling in settings.
- **Scene cursor picking**: 3D cursor rendering in scene for accurate object identification and selection.
- **Community acknowledgment**: special thanks to Kruithne for `wow.export` added to viewer About box, README, and release documentation.

### Changed & Fixed
- **Toolbar & Sidebar cleanup**: Removed redundant and fragile WMO doodad-set combo from the bottom toolbar in favor of the Inspector panel; eliminated duplicate and nested "MCNK Flag Overlay" menus in the right sidebar.

### Performance
- Further optimized modern CASC data streaming, texture pre-filtering, and frame submission for higher framerates and lower stutter.

## v0.6.0-alpha3 — 2026-09-27

Release (not a pre-release): **rendering performance for modern CASC clients (WoW: Forever)**. On the
same Azeroth spot the median frame went from 266 ms (≈ 4 FPS) to 77 ms with more of the map loaded; the
per-frame streaming hitch dropped from ≈ 70 ms to 7.6 ms; every visible native M2 is now GPU-instanced.

Full notes: [`docs/releases/v0.6.0-alpha3.md`](docs/releases/v0.6.0-alpha3.md)

### Performance
- **Textures**: native M2 textures shared across models, read/decoded off the render thread, and DXT BLPs uploaded compressed with their own mips.
- **Missing textures** bind the error texture (`ShaneCube.blp`) instead of searching the data source for look-alikes.
- **Model loading**: indexed `.skin` lookup; skipped the discarded adapter parse; WMO doodads get the same fixes plus one shared copy per model.
- **GPU instancing** for native M2s (0 → 10,895 instanced in the capture).
- **Animation**: key frames decoded once per track, allocation-free bone matrices, GPU skinning (≤ 128 bones). *Not yet measured.*
- **CASC minimap** tiles upload by time budget and now load fully.

### Diagnostics
- Runtime Stats: per-phase model load timings, GC pauses, CASC and texture-streaming counters.

### Known issues
- Alpha 0.5.3 MDX models render overbright; cause not yet identified.

## v0.6.0-alpha2 — 2026-09-21

Alpha pre-release: M2 texture wrap fixed across every era, LK ADT output that carries the chunks the
format requires, first load of **DAT v22** terrain, and DAT maps exportable as LK ADT or Alpha WDT.

Full notes: [`docs/releases/v0.6.0-alpha2.md`](docs/releases/v0.6.0-alpha2.md)

## v0.6.0-alpha — 2026-09-18

Alpha pre-release on the v0.6 line: **modern data access + experimental terrain formats**. A CASC
game-version picker, the full 8-layer terrain shader, modern WMO materials and LOD groups, the first
decoded DAT v26 objects/normals/colours plus an experimental DAT v26 writer, and CASC reads in
harvest and the `inspect` CLI.

Full notes: [`docs/releases/v0.6.0-alpha.md`](docs/releases/v0.6.0-alpha.md)

### Added
- **CASC game-version picker**: choose which product in `.build.info` to read; newest remains the default.
- **8-layer terrain shader**: chunks render up to 8 texture layers (raised from 4), blended at full resolution.
- **Modern WMO**: per-LOD `GFID` groups, modern per-shader base textures, and 16-bit `MOBA` material ids.
- **DAT v26 objects, normals & colours**: `ACDO` placements, `ANRM` normals and `ACVT` vertex colours decode and render.
- **DAT v26 experimental writer**: File → Export Nearby Tiles as DAT v26 writes the ADT tiles around the camera; the writer round-trips the 700-file corpus byte-identically.
- **CASC in harvest**: every `--client-root` command opens a CASC install when `.build.info` is present.

### Fixed
- **Synthesized minimap export** now works for edited tiles and CASC-backed worlds.

### Docs
- Format-conformance pass against the wowdev.wiki audit (Spec 240); DAT v26 interchange explicitly deferred (Spec 241).

## v0.5.4-alpha — 2026-09-16

Alpha pre-release: modern CASC install support for **WoW: Forever** (`wow_classic_beta` 1.60.1.69876,
12.0-based client), FileDataID-era maps, M2 and WMO, DB2 tables for that build, and a first reader and
renderer for the new DAT v26 terrain project format.

Full notes: [`docs/releases/v0.5.4-alpha.md`](docs/releases/v0.5.4-alpha.md)

### Added
- **CASC installs**: File → Open CASC Install (local / local + CDN fill) with a game version picker, built on TACTSharp. Parallel reads, background prefetch, and a download cache.
- **FileDataID assets**: WDT `MAID`, tex0 `MDID`, FileDataID placement flags, `MD21` M2 (`SFID`/`TXID`), WMO `GFID`/`MODI`/`MOMT` texture IDs, DB2 tables via WoWDBDefs.
- **DAT v26 terrain**: File → Open DAT v26 Terrain Folder, `ALOC` tile placement, height scale option (default ÷36).
- **CLI**: `inspect casc …` and `inspect adt-ahdr check`.

### Fixed
- Newer WMO root/group chunk layouts no longer crash the world (unknown chunks skipped; unparseable WMOs skipped with a log line).
- Listfile resolution prefers the newest listfile instead of a stale bundled copy.

## v0.5.3.1 — 2026-09-15

Hotfix release: Mjollna community credit, authentic asset mappings in New Map Creator, GLB exports for active terrain & M2 models, cartography phase tile alignment, console window suppression, and startup resilience.

Full notes: [`docs/releases/v0.5.3.1.md`](docs/releases/v0.5.3.1.md)

### Added
- **About Box Credits**: Added Mjollna to the list of community research, exploration, and development acknowledgments.

### Fixed
- **Authentic New Map Creator Assets**: Mapped all biome themes strictly to verified community listfile textures and models, eliminating fictitious fallback paths.
- **Editor Data I/O GLB Exports**: Added GLB scene and collision mesh export support for loaded terrain tiles; enabled M2 doodad model conversion to MDX mesh for GLB inclusion.
- **Phase Map Alignment**: Fixed donor tile world coordinate leaking and co-location tearing in `PhaseChunkMerger` and terrain adapters; corrected donor placement translation offsets.
- **Windows Console Suppression**: Switched executable output to `WinExe` to prevent spawning an empty command prompt behind the GUI window.
- **Startup Crash Logging & Resilience**: Global exception handlers logging to `crash.log` and bounded non-blocking listfile fetching.

## v0.5.3 — 2026-09-15

Feature release: Legacy MDX/M2 model rendering & bone animation, Cartography composition with rigid cell shifting, in-viewer New Map Creator, Editor IA overhaul, marketing capture automation, and 5.0.1 era groundwork.

Full notes: [`docs/releases/v0.5.3.md`](docs/releases/v0.5.3.md)

### Added
- **1.x M2 Bone Animation Playback**: Full-body skeletal movement evaluation for 1.x M2 models with zero start timestamps and proper duration/speed decoding.
- **In-Viewer New Map Creator (`NewMapCreatorService`)**: Interactive map creation dialog in Editor > Data I/O for generating LK ADT/WDT terrain maps with selectable themes, grid dimensions, and elevation.
- **Cartography Composition & Rigid Cell Shift**: Intact donor map cell alignment, project file persistence (JSON transforms/visibility/locks), and WDL edge-snapping.
- **Editor IA Overhaul (Spec 231)**: 4-page workspace (Terrain, Placement, Cartography, Data I/O), persistent top toolbar with world doodad animation toggle and WMO doodad-set selector.
- **Marketing Capture Automation (Spec 233)**: Automated sequence camera recording and video encoding support.
- **Cross-Platform Release Builds**: CI/CD matrix build for Windows x64, Linux x64, macOS arm64, and macOS x64.

### Fixed
- **Tree Foliage Alpha Cutout**: Adjusted cutout threshold to 0.15f to preserve antialiased pine needles and leaf geometry across distance.
- **MDX Texture Wrapping**: Restored standard bitwise decoding for `WrapWidth` (0x1) and `WrapHeight` (0x2).
- **Two-Sided Surface Illumination**: Surface normal flipped on back-faces in `M2Renderer` fragment shader to properly illuminate leaves and foliage.
- **Character Naked Geosets**: Pruned default 3D armor attachment geosets and added Goblin race ID mapping.
- **Wireframe Rendering**: Untextured flat-color line passes across terrain and models.

## v0.5.2.2 — 2026-08-27

Maintenance, Calibration, and Spec Kit release.

### Added
- **Rosetta Calibration Corpus Generator (`rosetta-generate`)**:
  - High-resolution $1024 \times 1024$ MCAL/MCLY terrain text rasterization (`RosettaAlphaPainter`) with antialiased quincunx sampling and 4-bit nibble slicing into 2-layer chunk blocks.
  - Museum pedestal heightfield generation (`MCVT`): 4m elevated plinth with 12.5m linear bevel ramp under each model cell to eliminate base clipping.
  - Full-continent Alpha WDT support: removed artificial 512-tile limit, unlocking full $64 \times 64$ (4096) tile single-map generation.
  - Added CLI options `--ink-texture`, `--pedestal-height`, `--pedestal-bevel`, and automated era auto-detection.
- **Documentation Overhaul**:
  - Complete rewrite of root `README.md`, `wow-viewer/README.md`, `USERGUIDE.md`, and `CLI-TOOLS.md`.

### Fixed
- **`SampleCoverage` in `RosettaTextPainter`**: Normalized overlap area by arbitrary sample bounding box area `(su1 - su0) * (sv1 - sv0)` for sub-meter texel accuracy.
- **`AdtPlacementEditor` Chronology**: Maintained high-water marks on ID allocations across delete-and-substitute operations.

## v0.5.2.1 — 2026-08-15

Out-of-band patch. **v0.5.2 shipped with known, unresolved rendering jank**; this fixes the causes
that were found, and names the one that was not.

### Fixed

- **Periodic ~283 ms render-thread stall, four times a second.** The audio *emitter diagnostics*
  panel was rebuilding a record for every resident sound emitter (5,565 in a dense zone) on a 250 ms
  timer, **whether or not anything was displaying it**, plus a second synchronous rebuild on every
  streaming tile eviction — i.e. while moving. Now gated on being observed, and the eviction path
  only invalidates. `PrepareObjectPhase` max **283.4 → 2.5 ms**, and it no longer appears in the
  hitch list.
- **Opaque MDX drew one call per instance.** The route planner's predicate body was a hardcoded
  `return true`, so 100% of instances took the per-instance fallback while the batching path sat
  unused. It now consumes the renderer's own `RequiresUnbatchedWorldRender` declaration — the same
  contract the WMO doodad path already used. **0 batched / 312 unbatched → 526 batched / 3
  unbatched**; `MdxOpaqueSubmission` p99 **30.75 → 14.12 ms**, median **2.03 → 0.01 ms**.
- **Batched and unbatched MDX output could diverge.** `RenderInstance` ignored the per-renderer
  wireframe flag that `RenderWithTransform` honours, so a wireframe-flagged model would have drawn
  filled once batched. Now declared as requiring the unbatched path.
- **Deferred asset loads checked their budget only *between* loads**, so a started load ran to
  completion — 58 ms against a 3.5 ms budget. Loads are now admitted against a learned per-asset-kind
  cost estimate before starting.
- **Audio range ignored which tile the camera was on**, testing distance against every streamed tile.
  Now scoped to the camera tile and its ring, using the terrain manager's own camera tile rather than
  re-deriving it.

### Added

- **`PrepareObjectPhase` has a stage timer.** It was the only one of eleven frame passes without one,
  which is why a 283 ms stall stayed invisible for an entire investigation. A test now fails the
  build if a pass is added without a timer, a stage is recorded by nothing, or a stage is
  double-counted. Unaccounted frame time: **259–314 ms pass gap → median 0.02 / p99 0.11 ms**.
- **`McseFrameEvidence`** — measures what coordinate frame decoded MCSE sound-emitter positions are
  actually in, reported in Utilities > Audio. Added instead of guessing at a fix (see Known issues).
- **Live on/off switch for opaque MDX batching** in Utilities > Perf, so a before/after comparison is
  one flight rather than two builds.
- Submission counters, scanned/in-range emitter counts, and deferred-load budget counters, so each of
  the above is verifiable rather than asserted.

### Known issues

- **Dense WMO interiors are slow; Stormwind is the worst case.** The city submits all districts at
  once — 7,512 visible groups, 80,484 draw calls — instead of the district the camera occupies. This
  is a group *admission* problem, not batching (80,200 of those calls are correctly batched). **Not
  fixed here**; it is the next work item.
- **Deferred loading can still spike ~443 ms on one load** in a dense zone. The new policy bounds the
  additive overshoot, but a single synchronous decode costs what it costs. Moving decode off the
  render thread is the real fix and is not done.
- **`MCSE` sound emitters read as permanently out of range**; only water-triggered emitters behave.
  The position transform assumes a chunk-local frame on the strength of an unevidenced code comment.
  This release ships the measurement, not a guessed fix.

### Notes

The leading theory going in — per-frame allocation churn in the scene graph — was **refuted by
measurement** (median world-render CPU 0.33–8.58 ms; traversal max 0.22 ms) and the planned scene
flattening work was suspended rather than continued on momentum. Restoring MDX batching did **not**
remove the hitching and is not credited with having done so.

## v0.5.2 — 2026-08-15

Portal-aware WMO visibility, per-ADT scene graph, bounded camera-centered streaming, audio runtime,
Alpha 0.5.3 time-of-day clock, LIT lighting decode, PM4 coordinate solve, and the five-destination
workbench UI. 238 commits since `v0.5.1-build1`.

Full notes: [`docs/releases/v0.5.2.md`](docs/releases/v0.5.2.md)

## v0.5.0

Full notes: [`docs/releases/v0.5.0.md`](docs/releases/v0.5.0.md)
