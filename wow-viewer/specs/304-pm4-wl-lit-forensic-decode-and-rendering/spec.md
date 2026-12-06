# Feature Specification: PM4, WL\*, and LIT Forensic Decode, Rendering & WoWEdit Weld/Unweld

**Feature Branch**: `304-pm4-wl-lit-forensic-decode-and-rendering`

**Created**: 2026-12-04

**Status**: Phases 0–3, 4D and 4E source work landed with receipts; remaining gates are T073 visual proof, Phase 4 LIT and Phase 4C UI ([STATUS.md:47](../STATUS.md), [progress.md:27–29](../../memory-bank/progress.md)).

**Related Epics & Specs**: [Epic 248](../248-epic-formats-and-conversion/spec.md) | [Epic 249](../249-epic-renderer-performance-and-correctness/spec.md) | [Epic 250](../250-epic-reconstruction-and-editor-platform/spec.md) | [Epic 251](../251-epic-viewer-ux-and-code-health/spec.md) | [Epic 253](../253-epic-pm4-navmesh-research/spec.md) | [Spec 270](../270-pm4-object-association-ledger-and-placement/spec.md) | [Spec 279](../279-decode-pm4-format/spec.md) | [Spec 303](../archived/303-pm4-connective-nodes-and-cross-tile-topology/spec.md)

**Evidence Ledger**: [`research.md`](research.md)

---

## Overview

Real-corpus forensic inspection across local `.pm4`/`.pd4` (`616` `development` PM4s + `2` PD4s), `.wlw`/`.wlm`/`.wll` (`70` unique files / `3,949` blocks + `466` companion ADTs), and `.lit` (`areatest.lit` + `lights.lit`) files revealed that several persistent decoding "misses", buried surfaces, and visual discrepancies were caused by misframed wiki/spec assumptions and viewer bugs rather than missing data:

1. **PM4/PD4:** `MPRR` is 16-byte block-structured (four `uint16` pairs per block, `512 Ã— 512` tile grid), not `0xFFFF`-delimited variable runs (`38%` "OOB `MPRL` misses" were internal quadtree child-list block indices). Seven concrete viewer bugs also suppress PD4 loading, cross-tile `MSLK` stitching, target-tile filtering, `MPRL._0x04` joining, wall color separation, world-space centroid/Z placement, and VBO fingerprint invalidation. Remaining sub-anomalies (`76,463` `MPRR` `0x08`-flag blocks, `MPRL[e0]` parent-vs-leaf shift, `MSLK` `0x02`/`0x04`/`0x08` directionality, `6.4%` `MSUR._0x1C` misses, `MSUR._0x00 âˆˆ {20, 21}`, `MPRL._0x14/_0x16`, `MSHD` padding, and `MSCN` order) require falsifiable Phase 0 probes before format rules or matchers lock them in.
2. **WL\* (`WLW`/`WLM`/`WLL`):** Raw `WL*` vertex Z already equals companion `MH2O` vertex Z (`< 0.01` yd). `WL*` surfaces appeared "buried/lower" in the 3D viewer because `WlLiquidLoader` defaults `SwapXYBeforeRotation = false` and partitions tiles by `(MapOrigin - X, MapOrigin - Y)` â€” placing off-diagonal water onto transposed tiles `(ty, tx)` (`5 / 60` ADT overlap vs. `51 / 60` under true WoW mapping) â€” and lacks terrain-skirt culling. Additionally, `WlBlock.Data[0..63]` is `16 Ã— { int32 neighborBlockIndex, uint32 subIndex (0..3) }` (`0` OOB values across `29,598` links) with `Data[64..79] == 0`, encoding the WoWEdit weld/adjacency graph needed to implement interactive Weld/Unweld editing and binary write-back.
3. **LIT:** `areatest.lit` v2 `0x44..0x83` is a real second local light header (not zero padding), `IsDefault` fails on `ChunkRadius == 0`, `lights.lit` `Dropoff` is an outer `FalloffEnd` radius (`56 / 56 > Radius`) rather than additive `Radius + Dropoff`, `FloatBands[0..1]`/`[2..5]` share `Track 7`/`Track 9` timestamps (preventing stale trailing-float contamination), negative `FogStartScalar` (`-0.1..-2.0`) is destroyed by `[0, 1]` clamping, and the viewer ignores all `56` local zones, `3 / 5` sky bands, `Sun`/`Halo`/`Cloud`, `WaterLight`/`WaterDark`, `GroundShadow`, weather/underwater groups, and optional 2-cycle solar elevation.
4. **Alpha `0.5.3.3368 WoWClient.exe` REA/Ghidra Audit & Dead-Code Archaeology:** Perform a systematic binary verification pass using the connected REA (`reverse-engineer-anything`) MCP server (backed by live Ghidra `12.1.2` native decompilation) across WDT/`MCNK`/`MCAL`/`MCSH`/`MCLQ`, `LIT`, `WL*`/liquid, `WMO v14`, `MDX` (`MDLX`), `BLP0`/`BLP1`, and Alpha `DBC` loaders to uncover any hidden/quirky encodings and catalog dead/unreferenced engine code for technical reference docs.
5. **Weak-Signal Terrain (`Â±2.778` / `33.333Ã—`) & Hidden Map-Construction Residue Forensics (`ADT`, `Alpha WDT`, `PM4`):** Fix ULP-destroying post-Alpha height inspection by counting `surviving_height_levels` on raw `MCVT` deltas, resolve band-free/arbitrary-scale eraser residue (`Z = Â±2.778` / `33.333Ã—` in `0.5.3` and arbitrary scale in later builds) plus `MCNR`-vs-`MCVT` mismatches, and scan all non-height chunks (`MTEX`/`MMDX`/`MWMO`, `MDDF`/`MODF`, `MCAL`, `MCSH`, `MCLQ`/`MH2O`, `holeMask`, header slack, and `PM4 â†” ADT` ghost structures) for uncleaned WoWEdit construction artifacts.

---

## User Scenarios & Testing *(mandatory)*

### User Story 1 - PM4/PD4 Forensic Index Attribution, Partitioning & Viewer Decode Alignment (Priority: P1)

As a reverse-engineer and map researcher inspecting `.pm4` and `.pd4` files in `WoWViewer` and `WowViewer.Tool.Inspect`, I want remaining chunk-index anomalies resolved by falsifiable corpus probes and all seven verified viewer PM4/PD4 decoding/rendering bugs fixed so every `MPRR`, `MSLK`, `MSCN`, `MSUR`, `MPRL`, and PD4 structure renders cleanly with accurate cross-tile topology, separate wall styling, world-space centroids/heights, and responsive VBO updates.

**Why this priority**: PM4/PD4 reconstruction and object matching depend directly on correct index attribution (`MPRR`, `MSLK`, `MPRL`, `MSCN`, `MSUR._0x1C`) and faithful viewer inspection; leaving live viewer bugs and legacy wrong-index fallbacks active corrupts visual verification and downstream matching.

**Independent Test**: Run Phase 0 PM4 probes against the real `616`-file `development` PM4 corpus (`Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1`), run focused `WowViewer.Core.PM4.Tests` + `WowViewer.Core.Tests` covering 16-byte `MPRR` decoding, PD4 loading, `LinkId` target-tile filtering, `MPRL._0x04` joins, wall buffer separation, world centroid/Z calculation, and `ComputeTileFingerprint` hashes, and inspect real `.pm4`/`.pd4` loads in the viewer.

**Acceptance Scenarios**:

1. **Given** the `502` structured PM4 files in `wow-viewer/test_data/`, **When** the `MPRR` analyzer parses 16-byte blocks (`4 Ã— (ushort, ushort)`), **Then** `100%` of leaf blocks (`e2 == 0xFFFF`) obey `min <= max` in `[0, 511]`, internal quadtree blocks resolve exclusively to valid `MPRR` block indices `< N_blk`, and Phase 0 probes record statistical resolutions (with positive and shuffled negative controls) for `Exp M1`, `Exp M2`, `Exp L1/L2`, `Exp C1/C2`, `Exp S1/S2`, `Exp P1`, and `Exp H1` in `evidence/phase0-forensic-receipt.md`.
2. **Given** a loose `.pd4` v48 file (e.g., `6or_garrison_workshop_v3_snow.pd4`), **When** loaded through `Pm4OverlayScene.LoadLoosePm4File`, **Then** it routes through `Pd4ResearchReader` with 24-byte `MSLK` parsing, `(y, x, z)` `MSVT` swap, `MCRC` preservation, and object-local coordinates without subtracting tile `MapOrigin`.
3. **Given** adjacent loaded PM4 tiles sharing cross-tile `MSLK` portal links (`TargetTileX/Y` != current tile), **When** `Pm4CompoundObjectService` and `Pm4OverlayGeometry` build overlay geometry and compound clusters, **Then** cross-tile `MSLK` records do not falsely bind to local surfaces by raw `RefIndex` without checking `TargetTile`, `MslkCrossTileTargets` and `OwnedSurfaceIndices` are populated for Spec 303 Step 1 stitching, and `CollectLinkedPositionRefs` joins by `MSLK._0x04 == MPRL._0x04` instead of indexing `Mprl[link.RefIndex]`.
4. **Given** loaded PM4 objects rendered with `ColorMode.Semantic`, `ElevationRamp`, `Height`, centroid pins, extruded `MSLK` walls, or visibility/transform filters, **When** rendered in `Pm4OverlayMeshRenderer`, **Then** walls render from decoupled wall geometry using wall palette colors and toggle cleanly via `Pm4ShowPathWalls`, centroid pins appear on objects in world space (`PlacementAnchor + Center`), `ElevationRamp`/`Height` use world Z, and changing any type filter, hidden class, per-object/CK24 transform, highlight set, or global transform invalidates the tile VBO fingerprint immediately.

---

### User Story 2 - WL\* Coordinate/Height Alignment, Authentic Weld-Graph Decode, Rendering & WoWEdit Weld/Unweld (Priority: P1)

As a developer restoring pre-alpha/development water (`WLW`/`WLM`/`WLL`), I want `WL*` surfaces placed at their exact WoW world coordinates matching companion `MH2O`/`MCLQ` heights, terrain-skirt clipping controls for viewing beneath hillsides, authentic `Data[80]` weld-graph decoding, and interactive WoWEdit-style **Weld / Unweld** editing with `.wlw`/`.wlm`/`.wll` binary write-back so I can inspect, adjust, weld/unweld, and export `WL*` bodies accurately against ADT chunks and reference screenshots.

**Why this priority**: Correct `WL*` coordinate alignment fixes the long-standing bug where water surfaces appeared buried under wrong tiles, and decoding `Data[0..63]` unlocks the real WoWEdit Weld/Unweld structural workflow and round-trip preservation requested by the operator.

**Independent Test**: Load overlapping `original_development` `.wlw`/`.wlm`/`.wll` + `.adt` tiles in `WlFileReader`, `WlLiquidLoader`, `WlLiquidRasterizer`, `WlEditService`, and `WlFileWriter`; verify `51 / 60` non-empty `WL*` files align with their ADT basins (`Î”Z < 0.01` yd against `MH2O`), verify `Exp W1` decodes all `29,598` non-`-1` `Data[0..63]` links against shared block edges, test Weld/Unweld height snapping + binary round-trip with `WlFileWriter`, and visually inspect in `WoWViewer` against ADT liquid and any reference screenshot.

**Acceptance Scenarios**:

1. **Given** any real `.wlw`, `.wlm`, or `.wll` file and overlapping ADT tile, **When** read through the unified core `WlFileDocument` / `WlFileReader` and placed by `WlLiquidLoader`, **Then** coordinates map with WoW world alignment `(MapOrigin - v.Y, MapOrigin - v.X, v.Z)` by default (retaining an opt-in legacy swapped-XY diagnostic toggle), `BlockCount`, `RawLiquidType` (`9`/`15` on `.wll` v2), `CoordX`/`CoordY`, decoded `WlWeldLink[16]` (`Data[0..63]`), `Data[64..79]`, and `4`/`5`-byte trailing footer (`block2Count`, optional `block2`, `TrailingFlagByte`) are preserved losslessly.
2. **Given** `WL*` project planes whose outer vertices extend beneath rising `MCVT` terrain slopes, **When** the operator switches `WL*` display mode between `RawProjectPlanes`, `SkirtDimmed`, and `ClippedAboveTerrain`, **Then** above-terrain water surface matches `MH2O`/`MCLQ` height cleanly without altering underlying block geometry, and `WlLiquidRasterizer.BelongsToTile` tests the full 16-vertex block AABB so straddling blocks appear on every overlapped tile.
3. **Given** two or more adjacent `WL*` blocks in `WlEditService`, **When** the operator selects blocks/edges and runs **Weld**, **Then** coincident edge vertices (`<= snapTolerance`) snap to shared coordinates/heights, reciprocal `WlWeldLink` entries (`Data[0..63]`) update in both neighbor blocks (matching the `Exp W1` slot convention), and subsequent height edits propagate across welded links (or stop at unwelded seams).
4. **Given** welded `WL*` blocks, **When** the operator runs **Unweld** on selected blocks or edges and saves via `WlFileWriter`, **Then** reciprocal `Data[0..63]` entries clear to `(-1, 0)`, independent Z/vertex edits leave previously welded neighbors unaffected, weld/unweld seams highlight clearly in `WlOverlayWorkbench`, undo/redo reverses edits cleanly, and binary save/reload round-trips unchanged non-edited bytes.

---

### User Story 3 - LIT Binary Fidelity, Local Zone Falloff & Full Multi-Band/Multi-Group Rendering (Priority: P2)

As a user inspecting development lighting in `areatest.lit` and `lights.lit`, I want `.lit` parsing to accurately read pre-alpha second headers, `ChunkRadius == 0` default lights, `Dropoff` outer falloff radii, Track 7 / Track 9 timestamped `FloatBands`, and negative `FogStartScalar` values, and I want `WoWViewer` to support local zone blending, all `5` sky gradient bands, sun/halo/cloud/water/ground-shadow tracks, storm/underwater group selection, and optional 2-cycle `0.5.3` solar direction.

**Why this priority**: Real `.lit` files contain 56 local zones, storm/underwater groups, negative fog scalars, and rich sky/water tracks that are currently silently discarded or clamped; fixing reader truth first and exposing owned rendering bridges brings LIT rendering in line with authentic `lights.lit` / `0.5.3` client behavior without bloating `WorldScene`.

**Independent Test**: Run `LitProfileReaderTests` and `LitLoader` unit tests against `areatest.lit` and `lights.lit` verifying `0x44..0x83` local light decoding, DataSet 1 tracks, `FalloffEnd` radius weighting, Track 7/9 float curve interpolation (ignoring stale floats past track length), and preserved negative `FogStartScalar`; inspect `Lights` / `Atmosphere` controls in `WoWViewer` on `lights.lit`.

**Acceptance Scenarios**:

1. **Given** `areatest.lit` (`0x00000002`) and `lights.lit` (`0x80000004`), **When** parsed by `LitProfileReader`, **Then** `areatest.lit` header 0 (`chunk=(-1,-1,0)`) reports `IsDefault == true`, bytes `0x44..0x83` yield local header `"a"` (`rad=220w, dropoff=333.3w`), DataSet 1 yields all `9` RGB test tracks (`t=1440`), and `lights.lit` evaluates `Dropoff` as `FalloffEnd` outer radius (`Radius <= Dropoff` on all `56` local lights).
2. **Given** `FloatBands[0..1]` and `[2..5]` in `lights.lit` containing stale non-zero values beyond `lengths[7]` / `lengths[9]`, **When** `LitLoader` evaluates at any `GameTime` (`0..2880`), **Then** curves interpolate strictly over `[0..lengths[7])` using `Track 7` timestamps (`[0..lengths[9])` + `Track 9` for `FB2..5`) with midnight wrap, and negative `FogStartScalar` (`-0.1..-2.0`) flows through `TerrainLightingMath.ComputeFogRange` without `[0, 1]` clamping.
3. **Given** overlapping local LIT zones and clear/storm/underwater states in `WoWViewer`, **When** local LIT evaluation is enabled via `LitAtmosphereBridge`, **Then** normalized order-independent radial falloff weights blend active local zones with Global Light `0`, Group `1` (`Storm`) blends with Group `0` (`Clear`) under weather intensity, Group `2` (`ClearWater`) activates when camera is submerged, `SkyDomeRenderer` consumes Tracks `2..6` + `9, 10, 12`, `LiquidRenderer` consumes `WaterLight`/`WaterDark` (`16, 17`), `TerrainRenderer` supports LIT `GroundShadow` (`8, 15`), and an opt-in toggle switches solar direction between `TerrainSolarDirection` and `Native0533368WorldLightDirection`.

---

### User Story 4 - `0.5.3.3368 WoWClient.exe` REA/Ghidra Binary Audit, Hidden Alpha Encodings & Dead-Code Archaeology (Priority: P2)

As a reverse-engineer and maintainer of WoW format documentation, I want to systematically analyze the `0.5.3.3368` `WoWClient.exe` binary through REA (Ghidra `12.1.2`) across Alpha terrain, liquids, lighting, WMOs, MDX models, BLP textures, DBCs, and unreferenced engine dead code so every reader discrepancy or subtle encoding quirk is proven against real machine code and documented with REA Evidence IDs.

**Why this priority**: While US1â€“US3 address immediate corpus/viewer bugs already isolated in `test_data` and source, `wow-viewer` serves as a technical reference for pre-release WoW internals; verifying 100% Alpha reader fidelity (`Exp A1..A6`) and harvesting dead-code clues (`Exp A7`) ensures no silent format quirks remain overlooked while feeding `Exp A2`/`A3` directly into US2/US3.

**Independent Test**: Open `<client-root>/WoWClient.exe` (`0.5.3.3368`) in REA (`provider_id: "ghidra"`), execute `Exp A1..A7`, export the portable REA evidence bundle into `evidence/rea-053-evidence-bundle.json`, close the binary cleanly (`close_binary`), and audit the generated parity/discrepancy ledger (`evidence/alpha-053-rea-ledger.md`) against `WowViewer.Core.IO` readers.

**Acceptance Scenarios**:

1. **Given** an operator-supplied `0.5.3.3368` `WoWClient.exe` opened in REA with Ghidra `12.1.2`, **When** `Exp A2` (`LIT`/sky/fog/solar) and `Exp A3` (`WL*`/liquid rendering) execute against `LoadLightsAndFog`, `CalcLightColors`, and `0.5.3` liquid render paths, **Then** exact virtual addresses, pseudocode, and REA Evidence IDs confirm or falsify `Dropoff` (`FalloffEnd`), `Track 7/9` float counts, negative `FogStartScalar`, tracks `0..17`, groups `0..3`, 2-cycle solar angles, and water alpha/UV behavior before US2/US3 lock final docs.
2. **Given** `Exp A1`, `Exp A4`, `Exp A5`, and `Exp A6` targeting Alpha WDT/`MCNK`/`MCAL`/`MCSH`/`MCLQ`, `WMO v14`, `MDX` (`MDLX`), `BLP0`/`BLP1`, and Alpha `DBC` loaders, **When** every read offset, bitmask, and fallback branch in decompiled client code is diffed against `WowViewer.Core.IO` readers, **Then** each field receives an explicit parity verdict (`ConfirmedParity`, `UnparsedHiddenField`, `VerifiedBug`, or `UnknownIndirect`) with Evidence IDs.
3. **Given** `Exp A7` auditing unreferenced functions, leftover debug/console strings, unused chunk FourCCs, and disabled lighting/shadow/weather/object prototypes in `0.5.3.3368`, **When** cataloged in `evidence/alpha-053-rea-ledger.md` and `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md`, **Then** every historical finding cites exact addresses, reachability observations (`Observed` vs. `Inferred` vs. `Unknown`), and Evidence IDs without altering working readers.
4. **Given** any `VerifiedBug` or `UnparsedHiddenField` discovered in a frozen Alpha reader (`AlphaWdtReader`, `AdtMcalDecoder`, `AdtMclqReader`, `WmoV14ToV17Converter`, `AlphaWdtWriter.cs`, etc.), **When** recorded in the ledger, **Then** working readers remain untouched unless explicitly approved by the operator in a bounded follow-up fix (`AGENTS.md Â§4`, `Â§9.1`).

---

### User Story 5 - Weak-Signal Terrain (`Â±2.778` / `33.333Ã—`) & Hidden Map-Construction Residue Forensics (Priority: P2)

As a WoW archaeology researcher and tool maintainer, I want weak-signal terrain detection fixed for raw-delta `MCVT` precision and band-free arbitrary eraser scales (`33.333Ã—` / `Z = Â±2.778` in `0.5.3` and arbitrary designer scale factors later), alongside a systematic multi-chunk residue scanner across `ADT`, `Alpha WDT`, and `PM4` data, so hidden generations of erased terrain, holed geometry, orphan tables, disabled-liquid heights, phantom shadows, non-zero header slack, and `PM4` ghost structures are uncovered and documented.

**Why this priority**: WoWEdit's terrain eraser leaves multi-generation landscapes compressed inside weak-signal height bands and leaves similar residue across other map chunks (`MCNR`, `MCAL`, `MCSH`, `MCLQ`, `MDDF`/`MODF`, `MTEX`/`MMDX`/`MWMO`, `MCNK`/WDT headers, and `PM4`); fixing existing detector blind spots (raw-delta ULP loss, `nearZeroBand = 50.0`, unwired `EstimateFactorFromRanges`) and scanning all chunk channels completes our map-construction archaeology without touching frozen readers.

**Independent Test**: Run `Exp R1..R6` probes on local `test_data` ADTs/Alpha WDTs/PM4s (and unit tests in `MapResidueScannerTests.cs` including synthetic `|Z| > 500` ULP-at-altitude fixtures and flat/noise null controls), verify `MapResidueScanner` + sibling `MapResidueWorkbenchService` (`Verify-UiReference.ps1`, file size `< 2,000` lines), and audit `evidence/phase4c-map-residue-receipt.md`.

**Acceptance Scenarios**:

1. **Given** Alpha or post-Alpha (`float32(rawDelta + baseHeight)`) ADT tiles containing erased/compressed relief (either in the `0.5.3` `33.333Ã—` / `Z = Â±2.778` band or at arbitrary high `|Z|` altitude / designer scale), **When** `MapResidueScanner` measures raw-delta `surviving_height_levels`, band-free `IsCompressedRange`, `EstimatedScaleFactor`, and `MCNR`-vs-`MCVT` gradient mismatch, **Then** sub-millimetre terrain preserves its true level count without float32 ULP collapse or `nearZeroBand` rejection and separates genuine compressed relief (cross-tile continuous) from bit-exact flat or quantization noise controls.
2. **Given** real `ADT` and `Alpha WDT` tiles, **When** `MapResidueScanner` inspects non-height channels (`MTEX`, `MMDX`, `MWMO`, `MDDF`/`MODF`, `MCAL`, `MCSH`, `MCLQ`/`MH2O`, `holeMask`, `MCNK` header bytes, `Alpha WDT` ignored offsets), **Then** it emits typed per-signal findings for unreferenced assets, orphan/zero-scale/buried placements, trailing `MCAL` bytes, disabled-`MCLQ` (`0x0F`) non-zero heights, holed-cell geometry/paint, phantom `MCSH` bits, and non-zero header slack without mutating source files or misflagging valid split `_obj0.adt`/`_tex0.adt` references.
3. **Given** paired `PM4` and `ADT` tiles (`Exp R4`), **When** cross-layer correlation runs against unmatched `PM4` hulls, `MSUR._0x1C` elevations, `MCSH` shadows, and weak-signal height imprints, **Then** candidate deleted/moved ghost structures are flagged with quantitative overlap and control baselines.
4. **Given** `WoWViewer`'s Archaeology destination, **When** `WeakSignalDetector.EstimateFactorFromRanges` and `MapResidueWorkbenchService` run (via `SharedUiWidgets` in a new sibling file, keeping `TerrainWeakSignalRestoreService.cs` `< 2,000` lines and adding zero `WorldScene`/`ViewerApp` members), **Then** the operator can inspect/amplify erased terrain layers, browse typed chunk residue reports, and export forensic findings while confirmed mechanisms sync into reference docs.

---

### Edge Cases

- **Zero-byte and empty geometry PM4s:** `114 / 616` `development` `.pm4` files are zero-byte and `193` structured files have no renderable geometry (`MSHD._0x04 == 1` in `140`); readers/probes/loaders must handle empty `MPRR`/`MSLK`/`MSUR` cleanly without divide-by-zero or empty-range indexing errors.
- **Cross-tile `MSLK` targeting missing tiles:** `1,114` `MSLK` links reference tile coordinates with no PM4 file on disk; loader/stitcher must ignore absent neighbor targets without crashing or binding to local surfaces via `RefIndex`.
- **PD4 v48 loose files:** PD4 has 24-byte `MSLK` (`Pd4MslkEntry`), `MCRC`, `(y, x, z)` `MSVT` coordinates, and model-local origin; loading must never apply ADT `MapOrigin` subtraction.
- **Empty, single-block, rotated, or `block2Count > 0` WL\* files:** `10 / 70` `WL*` files have `BlockCount == 0` (`4`/`5`-byte footer only); some blocks (e.g., `LD Isle - Sarah Terrace Pond 01.wlw`) use rotated grids (`dx, dy != (8.3333, 0)`), and unseen builds may have `block2Count > 0`; `WlFileReader`/`WlFileWriter`/`WlEditService` must preserve headers, trailing `block2` payloads, `TrailingFlagByte`, and non-standard grids gracefully.
- **`areatest.lit` pre-alpha 60B header vs 64B local header:** v2 files lack `Dropoff` on header 0 (`0x08..0x43`) while storing a 64B entry at `0x44..0x83`; reader must handle both `rawLightCount == -1` and `rawLightCount >= 0` safely.
- **StormWater Group 3 (`0 / 57` populated) & sparse LIT tracks:** Unpopulated groups or 0-length optional tracks (`GroundShadow`, `WaterDark`, `Cloud`) must fall back deterministically to Group `0` (`Clear`) / Group `2` (`ClearWater`) / safe renderer defaults without NaN fog or black water.
- **`0.5.3.3368` REA binary analysis limits:** Indirect/virtual calls (`vtable` dispatches) that Ghidra cannot resolve statically must be recorded explicitly as `UnknownIndirect` rather than guessed; every session must pin binary SHA-256 identity, export Evidence bundles only into `evidence/`, treat target strings/decompiled code as untrusted data, and call `close_binary` on completion.
- **Weak-signal ULP & intentional flat terrain:** Post-Alpha height inspection must count levels on **raw `MCVT` deltas** (never post-addition world Z) so high-altitude `|Z| > 500` tiles do not lose sub-millimetre levels to float32 rounding; intentionally flat ocean floors (`MCLQ`/`MH2O` active) and bit-exact flat seafloors must be separated from erased authored terrain using `surviving_height_levels` + liquid overlap + cross-tile continuity; era-specific minimap void checks must never use ad-hoc RGB red heuristics, and split `_obj0`/`_tex0` ADTs must resolve refs across split files before flagging orphans.

---

## Requirements *(mandatory)*

### Functional Requirements

#### Phase 0 â€” Read-Only Forensic Probes
- **FR-001**: System MUST implement read-only forensic probes (`Exp M1, M2, L1, L2, C1, C2, S1, S2, P1, H1, W1`) operating on real `.pm4` and `.wl*` corpora under configured paths with explicit positive controls and shuffled/permuted negative controls.
- **FR-002**: Phase 0 MUST emit a written receipt (`evidence/phase0-forensic-receipt.md`) resolving `Exp W1` (`WlBlock.Data[0..63]` slot-to-edge layout) and `MPRR`/`MSLK`/`MSCN`/`MSUR`/`MPRL`/`MSHD` open hypotheses before writer/editor implementation proceeds.

#### US1 â€” PM4 / PD4 Decoding & Viewer Fixes
- **FR-003**: Core PM4 research/reader models MUST parse `MPRR` as 16-byte blocks (`4 Ã— (ushort, ushort)`), classifying `e2 == 0xFFFF` leaf bounds (`512 Ã— 512`), internal 4-child block pointers (`< N_blk`), and `0x08`-flag variant blocks separately without splitting on `0xFFFF`.
- **FR-004**: `Pm4OverlayScene.LoadLoosePm4File` MUST route `.pd4` files to `Pd4ResearchReader` and keep PD4 geometry in object-local coordinates.
- **FR-005**: `Pm4OverlayGeometry` MUST validate `(LinkId & 0xFF, (LinkId >> 8) & 0xFF) == (fileTileX, fileTileY)` on all local `MSLK` surface matching and join `CollectLinkedPositionRefs` via `MSLK._0x04 == MPRL._0x04` (never `Mprl[link.RefIndex]`).
- **FR-006**: `Pm4CompoundObjectService.StitchCrossTileCompoundObjects` MUST populate `MslkCrossTileTargets` and `OwnedSurfaceIndices` for Spec 303 topological clustering and MUST NOT index `MSCN` via `MSUR._0x18` (`DominantMscnRefIndex`).
- **FR-007**: Viewer and matching pipelines MUST retire legacy `MSUR._0x18 -> MSCN` indexing (`Pm4PlacementMath.BuildConnectorKeys`, `SplitSurfaceGroupByMscnRef`) and legacy `MPRL._0x04` packed-angle heading decoding (`Pm4OverlayMprlHelpers`, `Pm4PlacementMath`) in favor of proven `MSLK`/`MSUR`/`MPRL` relationships.
- **FR-008**: `Pm4OverlayMeshRenderer` and `Pm4OverlayGeometry` MUST isolate `MSLK` wall triangles/lines into separate wall buffers rendered with `Pm4ColorCodingEngine.ColorWall` and independently toggleable via `Pm4ShowPathWalls`.
- **FR-009**: `Pm4OverlayMeshRenderer` and `Pm4OverlayScene` MUST render centroid pins in world space (`PlacementAnchor + Center`), compute `_pm4MinObjectZ`/`_pm4MaxObjectZ` and `ColorMode.Height` / `ElevationRamp` in world Z, and include all type filters, hidden classes, per-object/CK24 transforms, full global transform matrix, highlighted key set, Z-range, and merged group keys in `ComputeTileFingerprint`.
- **FR-010**: `Pm4ColorCodingEngine.cs` documentation and labels MUST accurately reference `MSUR.+0x00` (`GroupKey`), not `MSUR.0x08`.

#### US2 â€” WL\* Consolidation, Alignment, Rendering & WoWEdit Weld/Unweld
- **FR-011**: Duplicate `WlFile` models (`WowViewer.Core.Maps` and `WowViewer.Core.IO.Liquids`) MUST be consolidated into one canonical core `WlFileDocument` + `WlFileReader` + `WlFileWriter` in `WowViewer.Core.Maps` / `WowViewer.Core.IO` supporting `.wlw`, `.wlm`, and `.wll` (`Version` `0`, `1`, `2`), preserving headers, `16` vertices/block, `CoordX`/`CoordY`, decoded `WlWeldLink[16]` (`Data[0..63]`), `Data[64..79]`, and `4`/`5`-byte trailing footers (`block2Count`, optional `block2` payload, `TrailingFlagByte`).
- **FR-012**: `WlLiquidLoader` MUST place and partition `WL*` surfaces in WoW-aligned coordinates `(MapOrigin - v.Y, MapOrigin - v.X, v.Z)` by default so `WL*` aligns with ADT `MCVT`/`MH2O`/`MCLQ` tiles, while keeping an explicit diagnostic option for raw unswapped coordinates.
- **FR-013**: `WlLiquidLoader` MUST support visual display modes (`RawProjectPlanes`, `SkirtDimmed`, `ClippedAboveTerrain`) against loaded terrain heights and apply `.wll` `LiquidType.dbc` / `.wlm` magma / `.wlw` water material styling.
- **FR-014**: `WlLiquidRasterizer.BelongsToTile` MUST test the full 16-vertex XY AABB of each block against tile bounds so large/straddling blocks are not dropped from overlapped tiles.
- **FR-015**: An owned `WlEditService` (core/editor-layer logic) and `WlOverlayWorkbench` (viewer `SharedUiWidgets` panel registered in `eng/ui/ui-controls.json`) MUST implement WoWEdit-style **Weld** (snap coincident edge vertices and update reciprocal `WlWeldLink` slots per `Exp W1`), **Unweld** (clear selected weld links to `(-1, 0)` cleanly), coupled vs. independent block Z editing, weld/unweld seam overlay visualization, undo/redo, and `.wlw`/`.wlm`/`.wll` write-back via `WlFileWriter`.

#### US3 â€” LIT Parsing Fidelity & Owned Atmosphere Rendering
- **FR-016**: `LitProfileReader` MUST parse `areatest.lit` (`0x00000002`) header 0 as default (`ChunkX == -1 && ChunkY == -1`, accepting `ChunkRadius âˆˆ {0, -1}`), decode the second local light header at `0x44..0x83`, and preserve populated DataSet 1 tracks (`LegacyPartialAlternate`).
- **FR-017**: `LitLightHeaderProfile` and `LitLoader` MUST interpret `Dropoff` as `FalloffEnd` (outer radius in world units; clamped `>= Radius` if malformed) and compute normalized, order-independent radial zone blend weights.
- **FR-018**: `LitLoader` MUST interpolate `FloatBands[0..1]` using `Track 7` keyframe count/timestamps and `FloatBands[2..5]` using `Track 9` keyframe count/timestamps (wrapping midnight smoothly and ignoring stale floats past track length).
- **FR-019**: `TerrainLightingMath.ComputeFogRange` and callers MUST preserve negative `FogStartScalar` values (`-2.0..0.0`) so dense near-camera and underwater fog ranges compute authentically without `[0, 1]` clamping.
- **FR-020**: Owned service `LitAtmosphereBridge` + `SkyDomeRenderer` + `LiquidRenderer` + `TerrainRenderer` + `TerrainLighting` MUST support: (a) local LIT zone toggle & active-zone blend inspector, (b) all `5` sky gradient bands (`Tracks 2..6`) plus `Sun` (`9`), `SunHalo` (`10`), `Cloud` (`12`), `FloatBands[2..5]`, and `HighlightSky`, (c) `WaterLight`/`WaterDark` (`Tracks 16..17`) tinting when LIT is active, (d) LIT `GroundShadow` (`Tracks 8, 15`), (e) weather Group `1` (`Storm`) & camera-submerged Group `2` (`ClearWater`) selection, and (f) opt-in 2-cycle `Native0533368WorldLightDirection` solar curve toggle.

#### Architecture, Governance & Continuity
- **FR-021**: Zero new members (`fields`, `properties`, `methods`) may be added to `WorldScene` or `ViewerApp` (`AGENTS.md Â§10`), and no edited or created source file may exceed `~2,000` lines.
- **FR-022**: Existing MPQ/CASC readers, ADT/WMO/M2/MDX readers, and `AlphaWdtWriter.cs` MUST remain unmodified (`AGENTS.md Â§4`), and `gillijimproject_refactor/` MUST remain untouched.
- **FR-023**: All new viewer UI controls MUST use `SharedUiWidgets`, register in `wow-viewer/eng/ui/ui-controls.json`, and pass `wow-viewer/eng/ui/Verify-UiReference.ps1`.
- **FR-024**: All generated Spec 304 findings must be synced back to `wow-viewer/docs/wowdev-wiki/` (`wl-draft.md`, `lit-draft.md`, `pm4-pd4-draft.md`) and `pm4-format-reference.md` after Phase 1â€“4 validation, and every completed task box MUST have an `AGENTS.md Â§9.2` receipt.

#### US4 â€” `0.5.3.3368 WoWClient.exe` REA Binary Audit & Dead-Code Archaeology
- **FR-025**: The `0.5.3.3368` REA audit MUST open the operator-supplied `<client-root>/WoWClient.exe` via `rea:open_binary` (`provider_id: "ghidra"`), record binary SHA-256 + segment layout, export a portable evidence bundle to `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/rea-053-evidence-bundle.json`, and call `rea:close_binary` when complete.
- **FR-026**: `Exp A2` (`LIT`/sky/fog/weather/solar) and `Exp A3` (`WL*`/map-water) MUST cross-verify client binary formulas against US2/US3 math with exact addresses and REA Evidence IDs.
- **FR-027**: `Exp A1`, `Exp A4`, `Exp A5`, and `Exp A6` MUST audit Alpha WDT/`MCNK`/`MCAL`/`MCSH`/`MCLQ`, `WMO v14`, `MDX` (`MDLX`), `BLP0`/`BLP1`, and Alpha `DBC` parsing in `0.5.3.3368` against `WowViewer.Core.IO` readers and emit a complete field-level parity/discrepancy ledger in `evidence/alpha-053-rea-ledger.md`.
- **FR-028**: `Exp A7` MUST catalog caller-count-0 functions, debug/console commands, unused FourCCs, and disabled prototype subsystems in `0.5.3.3368` with strict `Observed` / `Inferred` / `Unknown` attribution.
- **FR-029**: Audited findings and dead-code archaeology MUST be published into `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md` and synced into `wow-viewer/docs/wowdev-wiki/` (`alpha-draft.md`, `lit-draft.md`, `wl-draft.md`) as a technical reference free of machine-local paths.
- **FR-030**: Any verified bug or hidden field discovered in frozen working Alpha readers (`AlphaWdtReader`, `AdtMcalDecoder`, `AdtMclqReader`, `WmoV14ToV17Converter`, `AlphaWdtWriter.cs`, etc.) MUST remain unedited until presented in `evidence/alpha-053-rea-ledger.md` and explicitly approved by the operator (`AGENTS.md Â§4`, `Â§9.1`).

#### US5 â€” Weak-Signal Terrain (`Â±2.778` / `33.333Ã—`) & Hidden Map-Construction Residue Forensics
- **FR-031**: Core weak-signal inspection (`WeakSignalResidueModels` / `MapResidueScanner`) MUST count `surviving_height_levels` on **raw `MCVT` deltas** before adding `MCNK.Position.Z`, use band-free compressed-range classification (`|Z| <= 2.778` tagged explicitly without excluding higher altitudes), compute `MCNR`-vs-`MCVT` gradient ratios, and calibrate precision against flat/noise null controls.
- **FR-032**: `MapResidueScanner` MUST scan `ADT` and `Alpha WDT` chunks for unreferenced `MTEX`/`MMDX`/`MWMO` entries, orphan/zero-scale/buried `MDDF`/`MODF` placements (respecting split `_obj0`/`_tex0` layouts), trailing `MCAL` data, holed-cell (`holeMask != 0`) geometry/paint, disabled-`MCLQ` (`0x0F`) non-zero water heights, phantom `MCSH` shadows, and non-zero `MCNK`/WDT header slack bytes without modifying any frozen reader.
- **FR-033**: Cross-layer correlation MUST match unmatched `PM4` hulls and `MSUR._0x1C` elevations against `MCSH` shadows and weak-signal `MCVT` imprints (`Exp R4`) with paired control metrics.
- **FR-034**: Viewer weak-signal scaling MUST wire `WeakSignalDetector.EstimateFactorFromRanges` alongside raw-delta band inspection inside a new sibling service `MapResidueWorkbenchService` (`WoWViewer/Workbench/Services/Archaeology/`), keeping `TerrainWeakSignalRestoreService.cs` below `2,000` lines and adding `0` members to `WorldScene`/`ViewerApp`.
- **FR-035**: All `MapResidueWorkbenchService` controls MUST use `SharedUiWidgets`, register in `wow-viewer/eng/ui/ui-controls.json`, and pass `Verify-UiReference.ps1`.
- **FR-036**: Confirmed hidden-data/eraser mechanisms (`Exp R1..R6`) MUST be documented in `wow-viewer/docs/research/wow-map-hidden-residue-and-weak-signals.md` and synced into `wow-viewer/docs/wowdev-wiki/` (`alpha-draft.md`, `adt-v18-followups.md`, `pm4-pd4-draft.md`) with measured hit rates and negative controls.
- **FR-037 (Documentation Attribution Hygiene)**: Active documentation under `wow-viewer/docs/` MUST NOT attribute claims, field meanings, folklore, or backstory to `"the community"`, unnamed groups, or `wowdev.wiki` unless verified verbatim against the cited wiki article snapshot, binary REA Evidence ID, or corpus receipt. Prior parser/format mistakes MUST be attributed strictly to earlier `wow-viewer` code.

### Key Entities

- **`MprrBlock16`**: 16-byte structured `MPRR` entry classified as `Leaf` (`e2 == 0xFFFF`, `512 Ã— 512` bounds + `MPRL` slice), `InternalQuadtree` (four `MPRR` block indices), or `FlaggedVariant` (`(e1 >> 8) & 0x08 != 0`).
- **`MslkEdgeClassification`**: Decoded `MSLK._0x00` bitfield (`bit 0 = no-wall`, `bit 1 = symmetric/wall`, `bit 2 = directed`, `bit 3 = height-step`, `bit 4 = local-WMO`) paired with target tile `(LinkId & 0xFF, (LinkId >> 8) & 0xFF)` and `MSUR` index.
- **`WlFileDocument` & `WlWeldLink`**: Unified `WL*` model storing version, liquid type, 16-vertex blocks (`3 Ã— 3` WL quads / `6 Ã— 6` liquid cells), `CoordX`/`CoordY`, decoded `WlWeldLink[16]` (`NeighborBlockIndex`, `SubIndex`), trailing zero padding `Data[64..79]`, and `block2` / `TrailingFlagByte`.
- **`LitAtmosphereEvaluation`**: Full evaluated LIT frame carrying active group (`Clear`/`Storm`/`ClearWater`), normalized global + local zone weights, all `18` color tracks, `FloatBands[0..5]` (from `Track 7` / `Track 9` timestamps), and `HighlightSky`.
- **`AlphaReaderDiscrepancy` & `EngineDeadCodeArtifact`**: Structured REA binary audit entries linking exact `0.5.3.3368` virtual addresses, decompiled pseudocode/Evidence IDs, and `WowViewer.Core.IO` reader parity verdicts or dead-code historical findings.
- **`WeakSignalBandFinding`, `MapChunkResidueReport` & `GhostStructureImprint`**: Core per-tile/per-chunk residue records capturing raw-delta level counts, `MCNR`-vs-`MCVT` ratios, `Z = Â±2.778` / arbitrary-scale detection, orphan/trailing/disabled chunk residue, and `PM4 â†” ADT` ghost-structure matches.

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Phase 0 Probe Coverage)**: All `11` Phase 0 forensic probes (`Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1, W1`) run to completion on real `test_data` corpora with recorded positive/negative control metrics in `evidence/phase0-forensic-receipt.md`.
- **SC-002 (PM4 Viewer Correctness)**: `100%` of Spec 304 PM4/PD4 unit tests pass across PD4 loose load routing, cross-tile `MSLK` target-tile validation, `MPRL._0x04` lookup, separate wall geometry buffers, world-space centroid/Z bounds, and full `ComputeTileFingerprint` invalidation.
- **SC-003 (WL\* Alignment & Height Parity)**: `>= 51 / 60` non-empty `original_development` `WL*` files overlap their true ADT tiles under default `WlLiquidLoader` mapping (up from `5 / 60`), with `< 0.01` yd height delta against matching `MH2O` layers on open water blocks.
- **SC-004 (WL\* Weld/Unweld & Binary Round-Trip)**: Editing and saving unmodified `70 / 70` `test_data` `WL*` files through `WlFileReader -> WlFileWriter` achieves `100%` byte-for-byte fidelity, and Weld/Unweld round-trip tests verify reciprocal `Data[0..63]` updates + vertex snap + `(-1, 0)` clearing.
- **SC-005 (LIT Binary & Interpolation Accuracy)**: `LitProfileReaderTests` and `LitLoader` tests pass `100%` on `areatest.lit` (2 headers + DataSet 1 RGB tracks) and `lights.lit` (`56 / 56` `FalloffEnd >= Radius`, `Track 7/9` float timestamps free of stale overflow values, negative `FogStartScalar` preserved).
- **SC-006 (Governance, UI & Build Health)**: `dotnet build` (`0` errors), `dotnet test` (focused suites `0` failures), `Verify-UiReference.ps1` (`0` errors/warnings), and AST/git-diff checks verify `0` new members in `WorldScene`/`ViewerApp`, `0` edits to frozen readers/`AlphaWdtWriter.cs`, and `0` hardcoded local paths.
- **SC-007 (Operator Runtime & Visual Proof â€” Separate Gate)**: Operator confirms in live `WoWViewer` against staged client/development maps: (a) loose PD4 + cross-tile PM4 walls/centroids render correctly, (b) `WL*` ponds/streams align into ADT basins with `SkirtDimmed`/`ClippedAboveTerrain` and interactive Weld/Unweld visibly edits seams, and (c) local LIT zones, 5-band sky, underwater `ClearWater`, storm blend, and negative fog render without visual artifacts.
- **SC-008 (`0.5.3` REA Binary Audit & Technical Reference â€” US4)**: All `7` REA audit tracks (`Exp A1..A7`) complete on `0.5.3.3368 WoWClient.exe` with pinned SHA-256, portable evidence bundle exported under `evidence/rea-053-evidence-bundle.json`, structured parity ledger written to `evidence/alpha-053-rea-ledger.md`, zero unapproved modifications to frozen readers, and verified technical documentation synced to `wow-viewer/docs/research/wow-0.5.3-client-binary-audit.md` and `wow-viewer/docs/wowdev-wiki/`.
- **SC-009 (Weak-Signal & Map-Construction Residue Forensics â€” US5)**: `Exp R1..R6` complete with per-signal positive + null/noise controls recorded in `evidence/phase4c-map-residue-receipt.md`; `MapResidueScannerTests` verify raw-delta `MCVT` counting at `|Z| > 500`, band-free scale estimation, `MCNR` mismatch, and multi-chunk residue detection; all edited/new source files remain `< 2,000` lines; and confirmed findings sync into `wow-viewer/docs/research/wow-map-hidden-residue-and-weak-signals.md` and `wow-viewer/docs/wowdev-wiki/`.

---

## Assumptions

- Read-only corpus files under `wow-viewer/test_data/` remain available locally during automated probe and test execution, with portable tests skipping gracefully if external/staged client roots are absent unless run against a configured local corpus.
- If the operator provides a reference WoWEdit `WL*` screenshot path, it can be archived under `specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/` for visual comparison; Spec 304 implementation does not block on receiving it because `466` companion ADTs and `70` `WL*` files already verify geometry/heights mathematically.
- Client path configuration remains strictly runtime/CLI/environment-supplied (`<client-root>`).
- For US4, the operator supplies the runtime path to their local `0.5.3.3368` `WoWClient.exe` (`<client-root>/WoWClient.exe`) for REA/Ghidra analysis without hardcoding any machine-local path in source or documentation.

---

## Amendment A1 (2026-12-05) â€” MPRR Terrain Mesh Reconstruction & Complete ADT Export

**Origin â€” operator-originated wording (verbatim, 2026-12-05):**
> "let's get the mprr stuff working so we can reconstruct the terrain mesh from that data and build new ADT's with complete terrain meshes, at the very least."

**Operator decision (2026-12-05, in response to the Z-source clarification):**
> "Hybrid (recommended): use existing/donor ADT MCVT where available, fall back to WDL + MPRL ground contacts where no donor exists; MPRR supplies cell classification and liquid height throughout"

**Additional operator evidence (2026-12-05):** an operator-supplied inline screenshot (no repository path provided) shows Titi's own renderer with MPRR leaves drawn as coloured terrain cells over the reconstructed mesh (tile `42_49`, `13,516` terrain cells: `7,197` walkable, `2,168` steep, `0` liquid, `4,151` under objects). The operator confirmed this is "Titi's screenshot of his own renderer and the pm4 data that he was able to decode, including MPRR leaves being terrain data." This corroborates the 512Ã—512 cell-grid interpretation used below.

This amendment is operator-approved scope under `AGENTS.md Â§9.1`. It adds US6 below; all earlier phases and criteria are unchanged.

### US6 â€” Reconstruct terrain meshes from MPRR and export complete ADTs

**Premise correction recorded for the operator:** `MPRR` leaves carry cell type flags, a quarter-yard liquid height, and an `MPRL` index range â€” they do **not** carry terrain Z. A complete ADT terrain mesh (145 MCVT vertices per MCNK, 256 MCNKs per tile) therefore requires a separate Z source. The operator-selected hybrid supplies it as follows.

1. **Given** a PM4 tile with decoded `MPRR` leaves and an existing or donor ADT for the same tile, **when** reconstruction runs, **then** the exported ADT uses that ADT's real MCVT heights as the Z base, and `MPRR` leaf classification (walkable / steep / liquid / object-covered) plus liquid height are applied to the corresponding 512Ã—512 cell grid without altering the donor's source files.
2. **Given** a PM4 tile with no usable donor ADT, **when** reconstruction runs, **then** Z is derived from the map's WDL macro lattice refined by `MPRL` ground-contact heights, and every MCNK still receives all 145 MCVT samples plus MCNR normals; no chunk is left empty or fabricated from a constant plane.
3. **Given** any reconstructed tile, **when** it is exported, **then** the result is a structurally complete LK v18 (3.3.5a) root ADT with 256 MCNKs, MCVT + MCNR in every chunk, and a provenance manifest naming the Z source used per chunk (donor MCVT / WDL+MPRL) and the MPRR leaf coverage.
4. **Given** the same PM4 input twice, **when** exported twice, **then** the terrain mesh output is deterministic byte-for-byte and the export never writes into `test_data/` or a client root.

**New functional requirements:**
- **FR-A1.1**: An owned reconstruction service MUST convert `MPRR` leaf rectangles into a 512Ã—512 per-cell classification grid and expose liquid height in yards for liquid leaves.
- **FR-A1.2**: The Z resolver MUST prefer donor ADT MCVT, then WDL+MPRL, and MUST record which source supplied each MCNK.
- **FR-A1.3**: The exporter MUST emit complete LK v18 ADT terrain meshes through the existing `LkAdtWriter` path and MUST NOT modify frozen readers or `AlphaWdtWriter.cs`.
- **FR-A1.4**: All new behavior MUST live in owned service classes with zero new `WorldScene`/`ViewerApp` members and source files under ~2,000 lines.

**New success criteria:**
- **SC-A1.1**: On the real `development` corpus, at least 90% of PM4 tiles with a companion ADT export with MCVT/MCNR present in all 256 MCNKs and zero empty chunks.
- **SC-A1.2**: For tiles using donor MCVT, exported heights are bit-identical to the donor's MCVT samples; for WDL+MPRL tiles, every MCNK has finite heights and normals and no constant-plane-only chunks.
- **SC-A1.3**: Two consecutive exports of the same tile produce byte-identical ADT output, and a Â§9.2 receipt records files, commands/exit codes, and criterionâ†’real-output evidence.

## Amendment A2 (2026-12-05) â€” Viewer PM4 Terrain / PM4 Objects Layers

**Origin â€” operator-originated wording (verbatim, 2026-12-05):**
> "ok, does the viewer work and show this data now? it needs to exist as PM4 Terrain/PM4 Objects, like we have terrain layers setup today, the PM4 toggle will turn them all on or off, as it does today."

This amendment is operator-approved scope under `AGENTS.md Â§9.1`. It adds US7 below; earlier phases and Amendment A1 are unchanged.

### US7 â€” PM4 Terrain and PM4 Objects as independently toggleable viewer layers

1. **Given** a loaded world with PM4 data, **when** the master PM4 toggle is enabled, **then** both PM4 Terrain and PM4 Objects layers are visible, and disabling the master toggle hides both â€” preserving today's single-toggle behaviour.
2. **Given** the master PM4 toggle is on, **when** the operator disables only PM4 Terrain or only PM4 Objects, **then** that layer's geometry disappears while the other remains, exactly like resident terrain layer visibility.
3. **Given** PM4 Terrain is enabled, **when** a PM4 tile is loaded, **then** a reconstructed terrain surface mesh is drawn for that tile from the hybrid heightfield, coloured by MPRR cell classification (walkable, steep, liquid, object-covered), with the cell grid drawn on top.
4. **Given** either layer is toggled, **when** the UI registry is validated, **then** `Verify-UiReference.ps1` reports `0` errors and `0` warnings.

**Functional requirements:**
- **FR-A2.1**: PM4 overlay visibility MUST be split into `PM4 Terrain` and `PM4 Objects` layer flags under the existing master PM4 toggle.
- **FR-A2.2**: The PM4 Terrain layer MUST render a reconstructed triangle surface mesh for loaded PM4 tiles, coloured by MPRR-derived classification, without mutating source PM4/ADT data.
- **FR-A2.3**: All new controls MUST use `SharedUiWidgets` and be registered in `ui-controls.json`.
- **FR-A2.4**: No new `WorldScene` or `ViewerApp` members; new behaviour lives in owned PM4 services.

**Success criteria:**
- **SC-A2.1**: Master toggle on shows both layers; each sub-toggle independently hides only its own layer.
- **SC-A2.2**: PM4 Terrain draws a coloured reconstructed surface mesh plus MPRR cell grid on loaded tiles; build/tests/UI registry pass with `0` errors.
- **SC-A2.3**: Operator live-viewer visual confirmation remains a separate gate.

**Operator correction (2026-12-05):**
> We still have no pm4 terrain rendered, so something is very wrong in how that works. We need it to be an overlay layer that is separate from the objects

US7 remains open for visual acceptance. The terrain layer needs its own tile residency and draw submission so hiding objects or debug bounds cannot suppress the MPRR surface.

**Operator performance report (2026-12-05):**
> it also gets stuck in up to 30 second SceneMaintainance hitches now.

PM4 camera-window loading needs to preserve interactive frame delivery. The render thread should publish prepared PM4 object data and keep each merged hull associated with its source tile as additional windows load.
