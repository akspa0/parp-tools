# Feature Specification: Deterministic Development Restoration, Fast Titi-Faithful PM4 Mastering & Calm Hover-Tooltip Inspector

**Feature Branch**: `330-deterministic-restoration-and-pm4-inspector`

**Created**: 2026-12-31

**Status**: Ready for Implementation (Phase 1 next)

**Architecture & Plan Context**:
- [`../../docs/architecture/development-restoration-architecture.md`](../../docs/architecture/development-restoration-architecture.md)
- [`../../docs/architecture/pm4-mastering-and-inspector-plan.md`](../../docs/architecture/pm4-mastering-and-inspector-plan.md)
- [`../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md`](../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md)

**Input**: Operator regrouping direction (2026-12-31): fix the 213 s / 121 MB PM4 mastering hang using Titi's `MakePathing` architecture, incorporate Titi's 2026-12-31 PM updates plus the `1.0` (50°) vs `3.3.5` (53°) WMO walkable slope switch for vanilla/0.5.3 WMOs, decouple geometry matching from RGB albedo so retextured clones (e.g. Winter Arathi Basin) match cleanly, replace the cluttered PM4 UI with a calm Titi-inspired grouped-layer inspector + 3D mouse-over tooltips, and keep Tier 3/4 terrain smooth with sharp ridgelines (no chunk-donor patchwork, ML training paused).

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Fast, Titi-Faithful Modular PM4 Mastering + `1.0` (50°) Vanilla WMO Mode (Priority: P1)

As a map restoration engineer, I want full-tile PM4 mastering to match Titi's `MakePathing` modular structure (`PathFloorTree`, `PathSight`, `PathFloorLinks`, `PathVertexPool`), enforce Titi's 2026-12-31 PM rules (`PATHCHUNKLIQUIDS`, double-precision cover-ray normal length, whole-map `MPRL` cell lookup, `MOGP 0x80` skip), and support `--pm4-version 1.0|3.3.5` (50° vs 53° WMO floor cutoff) so that dense raid tiles complete in under a second at ~1–2 MB instead of hanging for 213 seconds and exploding to 121 MB (`AhnQiraj_29_48.pm4`), while staying well under the 2,000-line file cap.

**Why this priority**: Full-client donor mastering across `0.5.3`, `3.0.1`, and `4.0.x` is blocked by the `BuildAdjacencyAndPools` link explosion (`2,859,507` bogus `MSLK` links / `11,418,132` `MSPI` indices on `AhnQiraj_29_48.pm4`). Nothing else scales cleanly until Phase 1 lands.

**Independent Test**: Run `WowViewer.Core.PM4.Tests` covering a dense multi-story tiled raid floor (no `byte` counter wraparound, bounded symmetric links), `CPathPortalCover` rejection of covered openings, `Pm4TileSight` occlusion of blocked rays, `PATHCHUNKLIQUIDS` 9×9 vertex wetness (including format-2 ocean layers), and `1.0` (50°) vs `3.3.5` (53°) WMO slope filtering (terrain and M2s unchanged at 53°). Operator then runs a bounded single-map `AhnQiraj` mastering smoke (< 5 s total, max tile < 5 MB).

**Acceptance Scenarios**:

1. **Given** a dense tiled multi-story floor mesh, **When** `Pm4FloorLinker` links floors using `Pm4FloorTree` (`FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096`), `CPathPortalCover`, wall-quad room clipping, `Pm4TileSight`, an `int` link cap inside the inner candidate loop, and `DropOneWayLinks()`, **Then** no counter wraparound occurs, redundant covered openings and blocked rays are excluded, and all retained intra-tile links are symmetric.
2. **Given** an ADT chunk with MH2O/MCLQ water layers including a format-2 ocean layer (no heights), **When** `Pm4MprrQuadtreeBuilder` runs `PATHCHUNKLIQUIDS` 9×9 vertex-wetness tracking, **Then** an ADT cell is wet when any of its 4 vertices is wet (extending 1 cell up/left from cell bits), cell height is the mean of wet vertices, and format-2 ocean layers write no heights (preserving `0` or an underlying liquid's height).
3. **Given** a WMO cover ray tested in `Pm4MprrQuadtreeBuilder`, **When** normalizing the face plane normal, **Then** `1 / length` is computed in double precision per Titi's verified 2026-12-31 C++ finding.
4. **Given** an `MPRL` edge contact past a tile border, **When** resolving the ground cell, **Then** `floor(coord * 0.96f)` in float32 minus the tile's first cell (`OO_COORD_TO_SUBCHUNK`) is used.
5. **Given** a WMO group flagged `MOGP 0x80` (unreachable group), **When** `Pm4AssetGeometryReaders` reads the WMO, **Then** the group is skipped as both a floor and a sight blocker.
6. **Given** `--pm4-version 1.0` vs `--pm4-version 3.3.5` (default), **When** mastering Stage-1 WMO floors, **Then** `1.0` filters WMO walkable faces at `cos 50° = 0.642788f` and `3.3.5` filters at `cos 53° = 0.601815f`; terrain (`MPRR`) and M2s always remain at `cos 53° = 0.601815f`.

---

### User Story 2 - Texture-Invariant Whole-Tile & Macro-Region Donor Matching (Priority: P1)

As a map restoration engineer, I want Tier 2 donor matching to separate **albedo-invariant geometry matching** (Sobel gradient magnitude/orientation, high-pass luminance NCC, `MPRR` steep/cover/liquid fingerprint, macro offset consensus) from **RGB texture copying** (separate albedo Pearson gate) so that seasonal or retextured map clones (such as Winter Arathi Basin vs standard Arathi Basin) match donor height and objects accurately without pasting mismatched summer textures onto snow tiles.

**Why this priority**: RGB-only donor gating (`ComputeRgbPearson >= 0.55`) falsely rejects real geometry clones whenever tileset textures differ. Decoupling geometry and texture fixes real missed matches in `original_development` deterministically.

**Independent Test**: Construct a synthetic target/donor tile pair with identical height/hillshade geometry but swapped tileset albedo (grass → snow); verify Tier 2 accepts the donor for height + objects while rejecting donor `MCLY`/`MCAL`/`MTEX` transfer and baking the target's own minimap into MCCV.

**Acceptance Scenarios**:

1. **Given** a target tile and donor tile with strong Sobel + high-pass luminance + `MPRR` match but low RGB Pearson, **When** `DevelopmentDeterministicRestoreCommand` evaluates Tier 2, **Then** it accepts the donor's height (`MCVT`/`MCNR`), objects (`MDDF`/`MODF`), and Z-alignment (`DevelopmentDonorZAligner`), and paints the target's own minimap into MCCV instead of copying donor textures.
2. **Given** a target tile and donor tile with both strong geometry match **and** passing RGB albedo Pearson, **When** Tier 2 applies the donor, **Then** it copies height, objects, and donor `MCLY`/`MCAL`/`MTEX` atomically.
3. **Given** a target tile with poor geometry match, **When** Tier 2 evaluates it, **Then** it falls through cleanly to Tier 3 (no hallucinated donor paste).

---

### User Story 3 - Calm Titi-Inspired PM4 Pathing Inspector UI & 3D Mouse-Over Hover Tooltips (Priority: P2)

As a viewer user inspecting PM4/PD4 restoration output, I want a single, calm **Pathing Inspector** panel modeled on Titi's `WowEditPathing.cpp` and `PathingDlg.cpp` — with grouped layer checkboxes, inline color swatches, Fill/Outlines toggles, Draw Through / Frustum Cull toggles, a Building State selector, and **3D mouse-over hover tooltips** showing decoded `MSUR`/`MSLK`/`MPRR`/`MPRL`/provenance semantics — plus a clear prompt when opening a loose `.wdt` without a configured game client root.

**Why this priority**: The current PM4 sidebar controls are scattered and noisy, making live visual inspection draining. Hover tooltips and grouped swatches turn inspection into effortless pointing and reading.

**Independent Test**: Run `WowViewer` build and `Verify-UiReference.ps1` (errors = 0), verify zero new members in `WorldScene`/`ViewerApp` and every source file ≤ ~2,000 lines, and verify unit tests for tooltip formatting and loose-WDT missing-client diagnostic message. Operator confirms live hover inspection and grouped toggles in `WoWViewer`.

**Acceptance Scenarios**:

1. **Given** the Pathing Inspector panel, **When** opened, **Then** it displays 6 grouped checkbox sections with inline color swatches and tri-state group toggles: **M2**, **WMO (by flags)**, **Links (by kind)**, **Graph**, **Terrain (`MPRR`)**, and **Contacts (`MPRL`)**, plus per-group `Fill` / `Outlines`, global `Draw Through` & `Frustum Cull`, `Building State` (`0: Intact`, `1..3: Alternatives`, `All overlapping`), and compact tile/view counts.
2. **Given** the user hovers the mouse over a rendered PM4 floor polygon, link portal, terrain cell, or ground contact, **When** the raycast hits a visible element, **Then** a concise ImGui tooltip displays decoded Titi semantics (`MSUR` index/flags/`SurfaceClass`/`PlacementZ`/normal/`MSLK` window; `MSLK` link kind/target/portal verts; `MPRR` cell type/liquid height yd; `MPRL` contact Z/edge/surface; matched WMO/M2 path when provenance is loaded).
3. **Given** the user opens a loose `.wdt` with no game client root configured, **When** the world fails to resolve client assets, **Then** the viewer displays a clear, actionable status message/prompt instead of silently rendering an empty void.

---

### User Story 4 - Clean Smooth Terrain with Sharp Ridgelines (Zero Chunk-Donor Noise) (Priority: P2)

As a map restoration engineer, I want Tier 3/4 tiles (no authentic ADT and no Tier 2 donor match) to produce smooth, honest terrain anchored to WDL 17×17, `WL*` liquids, and `MPRL` contacts, with gentle deterministic ridgeline preservation only where `MPRR` steepness boundaries and minimap Sobel creases agree — with **zero chunk-donor patchwork** and **no new ML training** until visually approved.

**Why this priority**: Noisy chunk-donor pastes and WDL-refinement hacks mix bad tiles with good tiles and hurt trust in the restoration. Smooth honest terrain with sharp ridgelines is repeatable and verifiable.

**Independent Test**: Run `MinimapLab.Tests` on synthetic Tier 3/4 tiles verifying exact WDL/`WL*`/`MPRL` anchor adherence, ridgeline sharpening only where `MPRR` steepness and Sobel creases coincide, absence of chunk-donor noise, and unchanged Tier 1 authentic tiles.

**Acceptance Scenarios**:

1. **Given** a Tier 3/4 tile with WDL and/or `WL*` and/or `MPRL` anchors, **When** terrain is generated, **Then** anchor elevations are respected, flat/smooth regions remain smooth without chunk-donor seams or high-frequency noise, and genuine ridge creases are preserved where `MPRR` steepness and minimap Sobel agree.
2. **Given** a Tier 3/4 tile without texture layers, **When** saved, **Then** the target's own minimap is baked into MCCV cleanly.

---

### Edge Cases & Historical Clarifications

- **`.pd4` historical timeline (important clarification):** Known `.pd4` files are from **WoW 6.0 (2014)**. Whether Blizzard already called their 2004–2010 Stage-1 WMO floor cache `.pd4` is **unproven** (per Titi's `MakePathing.md`). Our tooling uses `.pd4` strictly as a modern on-disk cache container for Stage-1 WMO floors — not a historical claim that `.pd4` existed in vanilla–2010.
- **`1.0` (50°) applies to WMO Stage-1 floors only:** Terrain (`MPRR`) and M2 doodads always use `53°` (`0.601815f`), matching Titi's `MakePathing -v 1.0`. Older-version cut rounding modes (`'53'`, `'sse'`, `'expression'`) shift cut WMO vertices by sub-millimeter float32 ULPs and are documented as reference only (not required in Phase 1).
- **Minimap hillshade gap vs PM4 slope/rounding:** The `0.5.3` minimap hillshade difference is caused by the client's minimap lighting/baking pipeline and texture albedo swaps — **not** by PM4's 50°/53° cutoff or WMO rounding.
- **File-size ceiling:** `Pm4NavmeshMasterBuilder.cs` is currently `1,984` lines (right at the ~2,000-line cap). Extracting `Pm4FloorTree.cs`, `Pm4TileSight.cs`, `Pm4FloorLinker.cs`, and `Pm4VertexPool.cs` is required so the file drops well below 2,000 lines.
- **Amendment A4 protections:** Never overwrite authentic Tier 1 tiles; reject `3.3.5` donor roots by default unless `--allow-any-era` is explicitly passed; canonical corpus is `wow-viewer/test_data/original_development/World/Maps/development` (PM4 zero-padded, ADT unpadded).
- **No hardcoded local paths:** Never hardcode machine-local client paths (e.g. drive-specific client roots) in source, tests, or docs.
- **God-class freeze:** Zero new members in `WorldScene` or `ViewerApp`; every new UI control uses `SharedUiWidgets` and registers in `viewer-ui-surface-inventory.md` / `UI-REFERENCE.md`.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Extract `Pm4FloorTree.cs` (3D AABB k-d tree, `FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096`), `Pm4TileSight.cs` (16-yd 2D blocker grid, real model-local ray-triangle occlusion, `LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f`), `Pm4FloorLinker.cs` (`CPathPortalCover`, 3-pass `Shared`→`Collinear`→`Gap`, room-clipped wall quads, `m_front` gap planes, `int` link cap inside inner loop, `DropOneWayLinks()`), and `Pm4VertexPool.cs` (O(1) 27-cell 3D spatial hash at `0.01f`) under `WowViewer.Core.PM4/Mastering/`, reducing `Pm4NavmeshMasterBuilder.cs` well below 2,000 lines.
- **FR-002**: Implement Titi's `PATHCHUNKLIQUIDS` 9×9 vertex-wetness rule (including format-2 ocean layers writing no heights) and double-precision WMO cover-ray normal length (`1 / length`) in `Pm4MprrQuadtreeBuilder.cs`.
- **FR-003**: Implement whole-map `floor(coord * 0.96f)` float32 ground-cell lookup (`OO_COORD_TO_SUBCHUNK`) for `MPRL` edge contacts past tile borders.
- **FR-004**: Skip WMO groups flagged `MOGP 0x80` (unreachable groups) as both floors and sight blockers in `Pm4AssetGeometryReaders.cs`.
- **FR-005**: Add `Pm4MasteringVersion` (`Vanilla10` = `50° / 0.642788f` WMO floors, `Wrath335` = `53° / 0.601815f` WMO floors; default `Wrath335`) and expose `--pm4-version 1.0|3.3.5` on `MinimapLab master-pm4` (and thin passthroughs on `Converter`/`Inspect`), keeping terrain and M2s at `53°`.
- **FR-006**: Decouple Tier 2 donor matching in `DevelopmentDeterministicRestoreCommand.cs` and `Pm4MprrDonorMatcher.cs` into an **albedo-invariant Geometry Gate** (Sobel gradient magnitude/direction + high-pass luminance NCC + `MPRR` fingerprint + macro offset consensus) and a separate **RGB Albedo Gate** for `MCLY`/`MCAL`/`MTEX` transfer (baking target minimap into MCCV when geometry matches but albedo diverges).
- **FR-007**: Preserve Amendment A4 guards (Tier 1 protection, `3.3.5` donor rejection by default, no mirrored placed objects).
- **FR-008**: Add a cohesive, Titi-inspired **Pathing Inspector** UI panel (`SharedUiWidgets`) with 6 grouped checkbox sections + inline color swatches (`M2`, `WMO` by flags, `Links` by kind, `Graph`, `Terrain MPRR`, `Contacts MPRL`), per-group `Fill`/`Outlines`, `Draw Through` & `Frustum Cull`, `Building State` (`0..3 / All`), and live tile/view counts.
- **FR-009**: Add 3D mouse-over raycast hover tooltips for rendered PM4 elements (`MSUR`, `MSLK`, `MPRR`, `MPRL`, and loaded provenance model path).
- **FR-010**: Add clear, actionable feedback/prompt in `WoWViewer` when opening a loose `.wdt` without a configured game client root.
- **FR-011**: Register all new viewer controls in `viewer-ui-surface-inventory.md` / regenerate `UI-REFERENCE.md` and pass `Verify-UiReference.ps1` with zero errors.
- **FR-012**: For Tier 3/4 tiles (no authentic ADT and no Tier 2 donor), produce smooth deterministic terrain anchored to WDL 17×17, `WL*`, and `MPRL`, preserving ridgelines only where `MPRR` steepness and minimap Sobel creases agree, with zero chunk-donor patchwork.
- **FR-013**: Zero new members in `WorldScene` or `ViewerApp`; zero Python scripts for data operations; zero edits to frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs`.
- **FR-014**: Keep ML training paused until the operator visually inspects and approves the clean deterministic baseline.

## Proof Boundary (`AGENTS.md` §9.2)

- **Agent-owned:** Code edits, `dotnet build`, unit/CLI tests, `Verify-UiReference.ps1`, link checks, and §9.2 receipt updates.
- **Operator-owned:** Real-client MPQ mastering runs (including the bounded `AhnQiraj` timing/size smoke), `restore-development` real-corpus runs, and live `WoWViewer` visual acceptance (grouped panel, hover tooltips, standalone WDT prompt, Winter BG match, smooth ridgeline terrain).
