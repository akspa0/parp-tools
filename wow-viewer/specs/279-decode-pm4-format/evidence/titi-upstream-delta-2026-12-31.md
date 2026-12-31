# Titi PM4.md & MakePathing.md Upstream Delta — 2026-12-31

Binding check per root `AGENTS.md`: fetched current upstream Titi documentation before updating
PM4 math, decoders, viewer labels, tests, and docs.

| Artifact | Upstream URL | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `PM4.md` | https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md | 239,619 | `22641B477496763B6550F4F1F83B04BD49E1EF50971B73FF5A4C5551963F33DA` |
| `MakePathing.md` | https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/MakePathing.md | 10,400 | `0378A1D1EFFE09DF14CF07A86A05F9DFE96ED252C24E3CBD70EA59D0480678BB` |

## Comparison vs prior 2026-12-28 snapshot

- Prior `PM4-upstream-2026-12-28.md`: 165,397 bytes, SHA-256 `620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`.
- Diff (`PM4-delta-2026-12-31.diff`): **+338 / −138 lines** (476 changed lines).
- Saved snapshots:
  - `.secrets/from_Titi/PM4.md` (synced byte-for-byte)
  - `.secrets/from_Titi/MakePathing.md` (synced byte-for-byte)
  - `wow-viewer/specs/279-decode-pm4-format/evidence/PM4-upstream-2026-12-31.md`
  - `wow-viewer/specs/279-decode-pm4-format/evidence/MakePathing-upstream-2026-12-31.md`
  - `wow-viewer/specs/279-decode-pm4-format/evidence/PM4-delta-2026-12-31.diff`

## Notable new/updated authoritative facts (2026-12-29 / 2026-12-30 / 2026-12-31)

1. **Placement product sum order & trig precision (`#product-order`, `#solid-m2s`, `MakePathing.md`).**
   - WMO vertices: `(y + z) + x` for X, Y, and Z.
   - M2 floor triangle corner 0: `(x + y) + z` for X and Y, **`(y + z) + x` ONLY for Z (height)** (until 2026-12-30, all three coordinates of corner 0 used `(y + z) + x`).
   - M2 floor triangle corners 1 and 2: `(x + y) + z` for X, Y, and Z.
   - M2 solid/cover triangles (`solid_triangles`): `(x + y) + z` for X and Y, `(y + z) + x` for Z on every corner.
   - `cos` and `sin` of a placement are evaluated in double precision on float32 angles (`(float)Math.Sin(ax)` / `(float)Math.Cos(ax)`), matching the 32-bit client's `cosf`.
2. **M2 scale recovery (`#source-scales`, `#usual-scales`).**
   - Older-client match settles 21,754 placements (1,083/1,083 verified against PM4 corners).
   - Without a source, hand-placed M2s (whole or half-degree turns) take the more frequent candidate when > 2× frequency (`usual_scales`), reducing 60 wrong → 1 on 2,687 placements.
3. **WMO liquid floors (`MSUR+0x00` bit `0x04`, `#liquid-floors`, `#liquid-clearance`, `MakePathing.md`).**
   - Normal Z lower bound refined from `>= 0.300` to between `0.14472` (dropped on `49_28`) and `0.29955` (kept on `34_24`); generator constant `WATER_WALKABLE = 0.25f`.
   - Liquid floors **are cut like other floors**, with clearance ending **`0.5 yd` (`WATER_ROOM`)** level above the liquid surface (179/179 on `15_37`, vs 147 when uncut).
4. **MPRR liquid height (`MPRR+0x04`, `#liquid-height`).**
   - Cell liquid height = mean of its 4 vertices excluding vertices whose own cell is dry.
   - Leaf liquid height = mean of its ADT cells.
   - Stored `i16` = `trunc(4 * mean)` **toward zero** (NOT `floor`, which got 13,307/13,322 negative leaves wrong).
   - Consequence: `i16 == -1` (`0xFFFF`) is a valid `-0.25 yd` liquid height whenever the liquid bit `0x08` is set; `0xFFFF` is the non-liquid sentinel only when bit `0x08` is clear.
5. **MPRR leaf types & terrain rules (`#impassable`, `#slope-float32`, `#object-cover`, `#cover-steep`, `#object-box`, `#upright-faces`, `#group-box`).**
   - `0x11` covers objects, ADT holes, **and impassable chunks (`MCNK` flag `0x2`, working — verified on `53_61`)**.
   - Steep slope threshold `0.601815` (`cos 53°`), computed in float32 from corners as stored (`tileEdge_f32 + offset_f32`); sharp in `[0.6018145, 0.601816]`.
   - Cover ray starts 1,000 yd straight up from the middle of the bottom of the square's box (lowest ground), not the lattice at its centre.
   - Steep/deep ground keeps squares ≥ 4 cells splitting even when nothing is near them.
   - An object only covers squares whose box its own box touches (no tolerance).
   - WMO upright faces (`normal.z == 0` in model) do not face up (`z > 0` strict); WMO ray checks MOGP group box; M2 ray ignores distance-0 faces and starts at float32 cell centre with `1e-6` edge slack.
6. **Tile border planes & MSHD (`#high-border`, `#tree-box`, `MakePathing.md`).**
   - `low = f32(index * f32(1600/3))`, `high = f32(low + f32(1600/3))` (tile 20 high = `11199.999`, tile 21 low = `11200.0`).
   - `MSHD` holds the placed MODF+MDDF drawn bounding box `(s1, height, s0)` clipped horizontally to those float32 border planes (`534, 1, 534` when empty); root of the 8-level tile k-d tree.
   - `MakePathing.md`: 166/412 development tiles byte-for-byte identical, 107 more differ only in ground (MPRL, MPRR, MSHD).
7. **Shared tool parts, links, sight, search, PD4, MDBH (`#shared-parts`, `#find-limit`, `#finish-loop`, `#merge-class`, `#box-partners`, `#link-rule`, `#m2-sight`, `#wmo-order`, `#short-edges`, `#contact-raw`).**
   - Unified `_Search` capped at `FIND_MAX = 4096` polygons across cut, merge, link, and corner pool.
   - `finish_polygon` collapses edges `< 0.1 yd` in one sequential loop round the ring (not shortest-first); short closing edge removes corner 0.
   - Tile merge ignores WMO vs M2 class (M2 counts as exterior) and requires touching boxes (no tolerance).
   - Shared-edge (`0x01`) counterpart may be of any link kind.
   - Collinear (`0x02`): both ends AND clipped portal corners within `0.1 yd`; square edges (`dot <= 0`) count too.
   - No fixed max link distance; `_Search` decides.
   - M2 sight in model space (`1e-6` slack, skips model-space edges `< 0.1 yd`, drawn-box XY filter); WMO sight uses the same routine (scale 1, MOGP group box).
   - MPRL contacts use pre-pool polygon corners and check neighbor-tile ground past the border.
   - PD4 (`MVER 0x30`, `MCRC 0`): two known 6.0 files hold stage-1 WMO surfaces, links, portals, and graph points in model space, no ground.
   - `MDBI`/`MDBF` are sibling chunks after `MDBH` (not nested inside `MDBH`).

## Implementation receipt (§9.2)

### Files changed

- **Snapshots & evidence:** `.secrets/from_Titi/PM4.md`, `.secrets/from_Titi/MakePathing.md`, `PM4-upstream-2026-12-31.md`, `MakePathing-upstream-2026-12-31.md`, `PM4-delta-2026-12-31.diff`, `titi-upstream-delta-2026-12-31.md`
- **Core PM4 / Core IO / Inspect:** `src/core/WowViewer.Core.PM4/Services/Pm4TitiPlacementMath.cs`, `src/core/WowViewer.Core.PM4/Services/Pm4ColorCodingEngine.cs`, `src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs`, `src/core/WowViewer.Core.PM4/Research/FieldTraceService.cs`, `src/core/WowViewer.Core.PM4/Research/Pm4MprrAnalyzer.cs`, `src/core/WowViewer.Core.PM4/Research/Pm4Phase0ForensicProbe.cs`, `src/core/WowViewer.Core.IO/PM4Terrain/MprrTerrainGrid.cs`, `tools/inspect/WowViewer.Tool.Inspect/Pm4TitiPlacementAdapter.cs`, `tools/inspect/WowViewer.Tool.Inspect/Pm4AuditProbeCommon.cs`, `tools/inspect/WowViewer.Tool.Inspect/Pm4MprrZSupport.cs`, `tools/inspect/WowViewer.Tool.Inspect/Pm4MprrTerrainSignalSupport.cs`
- **Viewer PM4 UI/labels/colors/reports:** `src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4WorkbenchSidebarService.cs`, `src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4HierarchyTreeService.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Pm4SemanticLabels.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4ColorCodingService.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainWeakSignalAmplifier.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayModels.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayColors.cs`, `src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.Reports.cs`
- **Tests:** `tests/WowViewer.Core.PM4.Tests/Pm4TitiPlacementMathTests.cs`, `tests/WowViewer.Core.PM4.Tests/MprrTerrainGridTitiStructureTests.cs`, `tests/WowViewer.Core.PM4.Tests/Pm4ColorCodingServiceTests.cs`, `tests/WowViewer.Core.Tests/Pm4TerrainWeakSignalAmplifierTests.cs`
- **Docs & continuity:** `docs/wowdev-wiki/pm4-pd4-draft.md`, `docs/wowdev-wiki/pm4-data-relationships.md`, `docs/architecture/pm4-chunk-semantics.md`, `docs/architecture/pm4-color-palette.md`, `docs/research/pm4-format-reference.md`, `memory-bank/activeContext.md`, `specs/STATUS.md`

### Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo --verbosity minimal` | 0 | 605 Warning(s), **0 Error(s)** (51.04 s) |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --verbosity normal --blame-hang-timeout 20s --filter "FullyQualifiedName~Pm4TitiPlacementMathTests\|FullyQualifiedName~MprrTerrainGridTitiStructureTests\|FullyQualifiedName~Pm4ColorCodingServiceTests"` | 0 | **40/40 passed** (1.35 s) |
| `dotnet test .../WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --blame-hang-timeout 30s` | 0 | **216/216 passed** (19 s) |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --blame-hang-timeout 30s --filter "FullyQualifiedName~Pm4IdentityAndLeafTreeTests\|FullyQualifiedName~Pm4AdtTerrainExportTests\|FullyQualifiedName~Pm4TerrainWeakSignalAmplifierTests"` | 0 | **15/15 passed** (7 s) |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --blame-hang-timeout 30s` | 1 (aborted) | **502 passed, 0 failed** in 25 s; aborted on unrelated whole-corpus `Pm4RegionObjectGrouperTests.AnalyzeDirectory_DevelopmentCorpus_NonEmptyRegionsHaveObjects` (>30 s inactivity; standalone run also cancelled after >180 s; `Pm4RegionObjectGrouper.cs` has 0 references to any modified API) |

### Criterion → evidence

| Criterion | Evidence |
|---|---|
| Upstream PM4.md & MakePathing.md synced & hashed | `PM4-upstream-2026-12-31.md` (`22641B47…33DA`, 239,619 B), `MakePathing-upstream-2026-12-31.md` (`0378A1D1…78BB`, 10,400 B), `PM4-delta-2026-12-31.diff` (+338/−138 lines) |
| Bit-exact placement order (M2 corner 0 XY/Z split) + double trig | `Pm4TitiPlacementMathTests.TiltedPlacements_AreBitExactAgainstIndependentTitiLaw` (12,348/12,348 corners bit-exact), `M2CornerOrders_AreDistinctFloat32SumOrder`, `PlaceM2TriangleCorners_UsesCorner0AndCorner12Orders` |
| Dual-sum polygon frame + `MIN_CROSS` sliver exclusion | `Pm4TitiPlacementMathTests.MergedPolygonFrame_UsesDualSumOrdersAndExcludesSliverFromNormalOnly` |
| Float32 tile border planes (tile 20 high vs tile 21 low) | `Pm4TitiPlacementMathTests.ComputeTileBorderPlanes_UsesFloat32LowPlusWidth` (`11199.999f` vs `11200.0f`) |
| MPRR liquid height truncation toward zero + `-0.25 yd` `0xFFFF` leaves | `MprrLiquidHeightEncoding_TruncatesTowardZeroAndExcludesDryCorners` (56_61 witness `−12`), `NegativeQuarterYardLiquidLeaf_ClassifiedAsLiquidWithMinusQuarterYard`, `Pm4TerrainWeakSignalAmplifierTests` (`LiquidMinZ == -0.25f`) |
| Sequential edge-collapse loop (`finish_polygon`) | `Pm4TitiPlacementMathTests.CollapseShortEdgesSequential_RemovesNextVertexAndClosingCorner0` |
| `0x15` semantic class coloring & updated viewer labels | `Pm4ColorCodingServiceTests` (all passed), `Pm4IdentityAndLeafTreeTests` (5/5 passed) |
| No frozen readers modified; no `WorldScene`/`ViewerApp` members added | Verified in `git status --short` |

No live viewer visual smoke or real-client corpus proof is claimed from compilation and unit tests (§9.2); those remain operator-owned.
