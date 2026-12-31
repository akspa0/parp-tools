# Feature Specification: PM4/PD4 Mastering in Export, MPRR Donor Matching, and Provenance-Tagged PM4 Object Identification & Placement

**Feature Branch**: `329-pm4-mastering-and-mprr-donor-matching`

**Created**: 2026-12-31

**Status**: Approved — In Implementation

**Input**: User description: "ensure our tooling has PM4 mastering also available in our export functionality. We can also probably build better mprr data matching via pm4 generation of existing maps and then match the data between donors, just as we do ADT/Minimap guidance today. That'll probably do it for us. Identify each matched object to pm4 data and then we have the tooling to decode the right object and place them on the pm4 tiles. That's that, done."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Titi-Faithful PM4 & PD4 Mastering in All Export Surfaces (Priority: P1)

As a map restoration engineer or viewer user, I want Titi-faithful PM4 (and per-WMO PD4) binary mastering available across `MinimapLab`, `Converter`, `Inspect`, and the `WoWViewer` Export Workbench so that exported maps and tiles carry valid, round-trippable Blizzard-format navigation chunks (`MVER`, `MPRL`, `MPRR`, `MDBH`/`MDBI`/`MDBF`, `MSHD`, `MSPV`, `MSPI`, `MSCN`, `MSLK`, `MSVT`, `MSVI`, `MSUR`, `MDOS`, `MDSF`) alongside rebuilt ADTs.

**Why this priority**: Both donor MPRR matching (US2) and provenance-tagged PM4 object placement (US3) depend on a faithful mastering engine that emits the exact chunk order, 16-byte `MPRR` quadtree, bit-exact placement math, and per-`MSUR` provenance records.

**Independent Test**: Build a synthetic tile with terrain (including a steep slope, deep liquid, and hole/impassable chunk), a WMO with `MLIQ` liquid floor, and an M2 doodad; master it to `.pm4` and `.pd4`, then read both back with `Pm4ResearchReader` / `Pd4ResearchReader` and verify exact chunk order, 16-byte `MPRR` quadtree invariants, liquid `-0.25 yd` truncation-toward-zero encoding, `MSUR` class bytes (`0x10`/`0x14`/`0x03`), `MSHD` drawn box, and `PD4` `MSVT` swap.

**Acceptance Scenarios**:

1. **Given** a tile with ADT terrain + optional WMO/M2 collision inputs, **When** mastered via `Pm4BinaryWriter.WriteMastered`, **Then** the output emits chunks in exact Blizzard order `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` with 16-byte `MPRR` blocks (256 chunk roots followed by DFS quadrant order) and sibling `MDBI`/`MDBF` chunks per destructible building.
2. **Given** a WMO collision mesh with `MLIQ` liquid, **When** mastered to `.pd4` via `Pm4BinaryWriter.WritePd4`, **Then** `Pd4ResearchReader.Read` parses it with zero diagnostics, `MVER = 0x30`, `MCRC` present, `MSVT` swapped `(v.Y, v.X, v.Z)`, and 24-byte `MSLK` entries.
3. **Given** the CLI tools (`MinimapLab master-pm4`, `MinimapLab build-map --master-pm4`, `Converter master-pm4`, `Inspect pm4 master`) and the `WoWViewer` Export Workbench (`ExportMasteredPm4Tiles`), **When** invoked against a map directory or active loaded tile, **Then** loose `.pm4` (and optional `.pd4`) files are written to the chosen output directory without modifying frozen readers or adding members to `WorldScene` / `ViewerApp`.
4. **Given** legacy callers of `Pm4BinaryWriter.Write(Pm4GenerationData)`, **When** compiled and executed, **Then** existing behavior remains unchanged.

---

### User Story 2 - Donor MPRR Generation & Multi-Channel Structural Matching (Priority: P1)

As a map restoration engineer, I want to generate `MPRR` grids rapidly from existing donor maps (directly from client MPQs via `IArchiveCatalog`) and match target `MPRR` tiles against donor `MPRR` tiles using multi-channel structural D4 matching, mirroring our ADT/minimap guidance pipeline, so that blank or missing-object regions can locate the exact donor maps and offsets that produced them.

**Why this priority**: Real `development` PM4 tiles carry 512×512 `MPRR` footprints encoding steep slopes, deep liquid, and object cover (WMO/M2) even where ADTs are missing or blank; matching donor-generated `MPRR` directly against target `MPRR` yields a geometric alignment signal independent of minimap albedo/lighting.

**Independent Test**: Construct a synthetic 3×3 donor `MPRR` mosaic with distinctive steep/liquid/cover shapes, apply a known D4 transform and tile offset to form a target tile/region, generate `MPRR` via the fast `MprrOnly` path, and verify `Pm4MprrDonorMatcher` recovers the exact donor tile coordinates, offset, and D4 orientation with high IoU/score. Also verify CLI rejects `3.3.5` donor roots by default unless `--allow-any-era` is supplied.

**Acceptance Scenarios**:

1. **Given** donor client MPQ roots (defaulting to `3.0.1` / `0.5.3` eras per Amendment A4), **When** `MinimapLab master-pm4 --mprr-only` runs, **Then** it generates loose `.pm4` / `MPRR` data using `IArchiveCatalog` without running the full stage-2 WMO portal/link solver.
2. **Given** a target `MPRR` map directory and one or more donor `MPRR` directories, **When** `MinimapLab match-mprr-donors` runs, **Then** it builds 4-channel downsampled mosaics (`Steep`, `Liquid`, `ObjectCover`, `Walkable`), performs macro-region and fine tile D4 matching, and writes `mprr-donor-matches.json` plus a diagnostic `mprr-match-pairs.png`.
3. **Given** a donor root path matching `3.3.5`, **When** `match-mprr-donors` runs without `--allow-any-era`, **Then** it fails cleanly with an explicit Amendment A4 era-guard error.

---

### User Story 3 - Provenance-Tagged PM4 Object Identification & Placement (Priority: P1)

As a map restoration engineer, I want each surface emitted by donor PM4 mastering to retain its exact source asset provenance (WMO or M2 path, placement position/rotation/scale, bounds, and `MSUR` metadata) so that matched donor objects can be identified against target PM4 geometry, decoded to their exact asset placements, and placed cleanly onto target PM4 tiles in a manifest consumable by `MinimapLab build-map --pm4-placements`.

**Why this priority**: Completing the loop from donor `MPRR` match → provenance-tagged PM4 template → target PM4 object identification → `Pm4MatchedPlacementManifest` gives a deterministic, C#-native object restoration workflow for both WMOs and M2 doodads.

**Independent Test**: Master a synthetic donor tile containing one WMO and one M2 doodad (recording provenance), transform/copy the target PM4 geometry under a rigid D4 transform (and a mirrored-region control requiring rigid yaw sweep, never negative scale/mirroring), run `Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile`, and verify exact model path recovery, rigid placement accuracy, 4-yard deduplication, and `Pm4MatchedPlacementManifest` serialization compatible with `MapObjectTransferService`.

**Acceptance Scenarios**:

1. **Given** a mastered donor tile with `Pm4SurfaceProvenance` tags for both WMO and M2 surfaces, **When** `ExtractTemplates` runs, **Then** each distinct placed WMO and M2 instance yields a template with its normalized model path, asset kind (`WMO` or `M2`), local/placed surfaces, bounds, `MSUR+0x1C` value, and `MPRR` cover mask.
2. **Given** extracted donor templates and a target PM4 tile aligned by a rigid D4 transform, **When** `MatchAgainstTargetTile` runs, **Then** templates are rebased rigidly (never mirrored), scored by 3D Chamfer distance + `MSUR+0x1C` match bonus + `MPRR` IoU, and deduplicated within 4 yards.
3. **Given** a mirrored macro-region match (reflection in D4), **When** `MatchAgainstTargetTile` runs, **Then** it never emits a mirrored/negative-scale object; instead it runs a rigid yaw sweep to find the best valid rotation.
4. **Given** `MinimapLab decode-pm4-objects` with `--apply-to-map-dir`, **When** writing outputs, **Then** it emits `Pm4MatchedPlacementManifest` JSON for both WMO and M2 entries and refuses to overwrite authentic Tier 1 tiles (Amendment A4).

### Edge Cases

- Empty tiles with no ADT ground: `Pm4MprrQuadtreeBuilder` emits 256 `0x11` root leaves (`MSHD = (534, 1, 534)`).
- Liquid height between `-0.25 yd` and `0 yd`: `EncodeMprrLiquidHeightQuarterYards` truncates toward zero (e.g., `-0.25f → -1 / 0xFFFF` with liquid bit `0x08` set; must not be treated as dry sentinel).
- WMO liquid floor faces with `0.25 <= normal.Z < 0.601815` submerged `> 1.5 yd` under own-group `MLIQ`: kept as `0x14`/`0x15` with clearance ending `0.5 yd` above liquid surface (`WATER_ROOM`).
- M2 doodads whose unscaled header box width on X or Y is `< 1.0 yd` (`M2_MIN_WIDTH`): skipped from floor/cover generation per Titi's rule.
- Pre-WotLK ADTs lacking `MH2O`: liquid fallback reads legacy `MCLQ` via `AdtMclqReader` without modifying frozen `LkAdtReader`.
- WMO groups missing attached `MOGP`/`MLIQ`/`MOBN`/`MOBR` in `WmoGroupMeshDetail`: read via dedicated read-only helper without modifying frozen WMO readers.
- Unpadded ADT filenames vs zero-padded PM4 filenames: always resolve through `AdtTileFamilyResolver` / `Pm4CoordinateService` helpers (canonical corpus is `wow-viewer/test_data/original_development/World/Maps/development`).
- `3.3.5` donor roots passed to `match-mprr-donors` or `decode-pm4-objects`: rejected by default unless `--allow-any-era` is explicitly passed.
- Authentic Tier 1 tiles present when `--apply-to-map-dir` is used: skipped and reported, never overwritten.
- `Pm4BinaryWriter.WritePd4` vs `Pd4ResearchReader.Read`: `MSVT` components swapped `(v.Y, v.X, v.Z)` on write so read-back matches object-local `(x, y, z)`.
- `MapBuilderCommand.cs` size limit: keep delegation hook ≤ ~15 lines (or extract helper) so file stays under ~2,000 lines.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST provide `Pm4MasteringModels` defining `Pm4MasteringVersion`, `Pm4MasteringOptions`, terrain/WMO/M2 input DTOs, `Pm4DestructibleBuilding`, `Pm4SurfaceProvenance`, `Pm4MasteredTile`, and `Pd4MasteredModel` inside `WowViewer.Core.PM4`.
- **FR-002**: `Pm4BinaryWriter` MUST preserve legacy `Write(Pm4GenerationData)` unchanged and add `WriteMastered(Pm4MasteredTile)` emitting chunks in Blizzard order `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` with 16-byte `MPRR` blocks and sibling `MDBI`/`MDBF` chunks.
- **FR-003**: `Pm4BinaryWriter` MUST add `WritePd4(Pd4MasteredModel)` emitting `MVER = 0x30`, `MCRC`, `MSPV`, `MSPI`, `MSCN`, 24-byte `MSLK`, `MSVI`, swapped `(v.Y, v.X, v.Z)` `MSVT`, and `MSUR`, round-tripping cleanly through `Pd4ResearchReader.Read`.
- **FR-004**: `Pm4MprrQuadtreeBuilder` MUST implement Titi's 5×5 `cell_ground` lattice (3 `b`-substitutions), float32 `0.601815f` slope test, `> 1.5 yd` deep liquid with truncation toward zero, hole/`0x02` impassable chunk → `0x11` (or `0x29` under deep liquid), box-touch + clip `near` + 1,000 yd `inside` ray, steep/deep split (`>= 4` cells), empty-ground 256 `0x11` roots, minimal bottom-up collapse, 256 roots then DFS quadrant emission order, and `MPRL` range attachment.
- **FR-005**: `Pm4NavmeshMasterBuilder` MUST implement `BuildStage1Wmo` (including `0x04` liquid floor cut + `0.5 yd` `WATER_ROOM`, directed merge, `2 yd` own cut, `CollapseShortEdgesSequential`, `10 mm` corner pool) and `BuildTile` (`MSHD` drawn box, `MprrOnly` fast path, unified 8-level k-d list cut capped at `4096`, `MSUR` frame, `MSLK`/`MSPV`/`MSPI`/`MSCN`, `MPRL` contacts, and per-`MSUR` `Pm4SurfaceProvenance`).
- **FR-006**: `WowViewer.Core.IO` MUST provide read-only helper(s) to extract full WMO `MLIQ` vertex heights/tile flags/origin, `MOGP` flags/bounds alongside `MOVT`/`MOVI`/`MOPY`, optional `MOBN`/`MOBR`, and legacy `MCLQ` fallback via `AdtMclqReader`, without modifying frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs`.
- **FR-007**: `Pm4MapMasteringService` in `WowViewer.Core.IO` MUST expose `MasterTile`, `MasterTileFromAdt`, `MasterMapDirectory`, and `BuildMprrGridFromAdt` using `IArchiveCatalog` for MPQ asset reads.
- **FR-008**: Mastering MUST be exposed via `MinimapLab master-pm4`, `MinimapLab build-map --master-pm4`, `Converter master-pm4`, `Inspect pm4 master`, and `WoWViewer` Export Workbench (`ExportMasteredPm4Tiles` on `Pm4WorkbenchService.Exports.cs` / `ExportWorkbenchService.cs`) with zero new members in `WorldScene` or `ViewerApp`.
- **FR-009**: `Pm4MprrDonorMatcher` MUST build 4-channel downsampled mosaics (`Steep`, `Liquid`, `ObjectCover`, `Walkable`) and support `MatchMacroRegions` and `MatchTilesFine` across the 8 D4 transforms, exposed via `MinimapLab match-mprr-donors` writing `mprr-donor-matches.json` and `mprr-match-pairs.png`.
- **FR-010**: `MinimapLab match-mprr-donors` and `decode-pm4-objects` MUST enforce the Amendment A4 donor-era guard (rejecting `3.3.5` donor roots by default unless `--allow-any-era` is explicitly passed).
- **FR-011**: `Pm4ProvenanceObjectMatcher` MUST extract donor WMO and M2 templates with provenance, match against target PM4 tiles using rigid D4 rebase (running rigid yaw sweep for mirrored region matches, never mirroring objects), score with 3D Chamfer distance + `MSUR+0x1C` bonus + `MPRR` IoU, and deduplicate within 4 yards.
- **FR-012**: `MinimapLab decode-pm4-objects` MUST emit a `Pm4MatchedPlacementManifest` JSON (both WMO and M2 entries) compatible with `build-map --pm4-placements` and, when `--apply-to-map-dir` is specified, MUST skip authentic Tier 1 tiles without overwriting them.

### Key Entities

- **`Pm4MasteredTile`**: Complete mastered tile payload (`MVER`, `MPRL`, `MPRR` 16-byte nodes, destructible buildings, `MSHD`, `MSPV`, `MSPI`, `MSCN`, `MSLK`, `MSVT`, `MSVI`, `MSUR`, `MDOS`, `MDSF`, plus parallel per-`MSUR` `Pm4SurfaceProvenance` list).
- **`Pd4MasteredModel`**: Complete per-WMO mastered PD4 payload (`MVER = 0x30`, `MCRC`, `MSPV`, `MSPI`, `MSCN`, 24-byte `MSLK`, `MSVI`, local `MSVT`, `MSUR`).
- **`Pm4SurfaceProvenance`**: Tracks the originating `AssetKind` (`WMO` / `M2`), normalized `ModelPath`, ADT placement position/rotation/scale, `BoundsMin`/`BoundsMax`, `PlacementZ`, and source tile/ID for an emitted `MSUR` surface.
- **`Pm4MprrMosaic` / `Pm4MprrMatchResult`**: 4-channel downsampled structural `MPRR` representation (`Steep`, `Liquid`, `ObjectCover`, `Walkable`) and ranked donor match record (`DonorMap`, `DonorTileX/Y`, `TargetTileX/Y`, `D4Transform`, channel IoUs, composite score).
- **`Pm4ProvenanceTemplate` / `Pm4ProvenancePlacementMatch`**: Extracted donor WMO/M2 geometric signature + provenance and rigid matched placement ready for `Pm4MatchedPlacementManifest`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `Pm4BinaryWriter.WriteMastered` output parses through `Pm4ResearchReader.Read` with zero diagnostics, exact Blizzard chunk order, 16-byte `MPRR` block alignment, and 100% preserved legacy `Pm4BinaryWriter.Write` behavior.
- **SC-002**: `Pm4BinaryWriter.WritePd4` output parses through `Pd4ResearchReader.Read` with zero diagnostics, `MVER = 0x30`, exact `MSVT` swap round-trip, and 24-byte `MSLK` records.
- **SC-003**: Synthetic `MPRR` quadtree tests verify all Titi leaf classifications (`0x03`, `0x05`, `0x09`, `0x11`, `0x19`, `0x29`), `-0.25 yd` truncation toward zero, empty-ground 256 `0x11` roots, and minimal bottom-up collapse.
- **SC-004**: Synthetic D4 mosaic tests verify `Pm4MprrDonorMatcher` recovers the true donor tile, offset, and D4 orientation with rank-1 accuracy.
- **SC-005**: Synthetic provenance matching tests verify `Pm4ProvenanceObjectMatcher` recovers both WMO and M2 model paths rigidly (including mirrored-region yaw sweep with zero negative scales), deduplicates within 4 yd, and serializes valid `Pm4MatchedPlacementManifest` JSON.
- **SC-006**: Solution compiles with 0 errors and all targeted PM4, Core, and MinimapLab unit/CLI test suites pass. Real-corpus MPQ runs and live viewer visual proof remain explicitly marked operator-owned per `AGENTS.md` §9.2.

## Assumptions

- Titi's synced `PM4.md` and `MakePathing.md` (2026-12-31, `.secrets/from_Titi/`) remain the authoritative naming and semantics reference.
- Amendment A4 (2026-12-27) donor era policy applies: default to `3.0.1` + `0.5.3` donor roots; reject `3.3.5` unless `--allow-any-era` is explicitly passed; never overwrite authentic Tier 1 tiles; canonical corpus is `wow-viewer/test_data/original_development/World/Maps/development`.
- Loose file outputs only (`.pm4`, `.pd4`, `.adt`, `.json`, `.png`); no MPQ/CASC writing.
- Data tooling stays strictly in C# (`WowViewer.Core.PM4`, `WowViewer.Core.IO`, `tools/`). No Python scripts for data operations.
- No hardcoded machine-local client paths in source, tests, or documentation.
- Real-client MPQ runs (`master-pm4`, `match-mprr-donors`, `decode-pm4-objects`, `build-map --master-pm4 --pm4-placements`) and live `WoWViewer` visual verification are operator-owned.
