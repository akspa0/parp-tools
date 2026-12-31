# Spec 330 Phase 1 Implementation Receipt (2026-12-31)

**Feature**: Deterministic Development Restoration, Fast Titi-Faithful PM4 Mastering & Calm Hover-Tooltip Inspector
**Phase**: 1 (US1) — `T001`–`T009`
**Spec**: [spec.md](../spec.md) · **Plan**: [plan.md](../plan.md) · **Tasks**: [tasks.md](../tasks.md)

> [!IMPORTANT]
> Per `AGENTS.md` §9.2, this receipt covers **agent-owned build, unit, and synthetic CLI verification only**.
> Real-client MPQ mastering (`AhnQiraj` timing/size smoke), real-corpus `restore-development`, and live
> `WoWViewer` visual acceptance remain **operator-owned** and are listed at the end as PowerShell 7 commands.

## Titi authority check (start of PM4 work)

Fetched upstream `T1ti/wowdecomp` `t1ti_main` at the start of this task and diffed against the local snapshots:

| File | Upstream | Local snapshot | Result |
|---|---:|---:|---|
| `docs/PM4.md` | 243,112 B · `2BBBBE36DE821429187DDD93AC157691FEEEF9DC43C97290C11B3466CA54C237` | 243,112 B · same SHA-256 | **IDENTICAL — no delta** |
| `docs/MakePathing.md` | 16,213 B · `071630BC5C7C333F57980CD3FA46912ED90687D7EDFF1A17D9D1E38EE453701F` | 16,213 B · same SHA-256 | **IDENTICAL — no delta** |

Titi's C++ sources were fetched for reference into `wow-viewer/output/tmp/titi-makepathing-src/`
(`PathFloorTree.cpp`, `PathSight.cpp`, `PathFloorLinks.cpp`, `PathVertexPool.cpp`, `PathTerrain.cpp`,
`PathMapObj.cpp`, `PathingRules.h`, `PathConfig.h`, `PathInputs.cpp`). No delta receipt was required
because the snapshots match upstream byte-for-byte.

## Files created

### Core PM4 (`wow-viewer/src/core/WowViewer.Core.PM4/Mastering/`)
- `Pm4FloorTree.cs` (362 lines) — 3D integer-cell AABB k-d tree, `FLOOR_SEARCH_MARGIN = 1.0f`,
  `FIND_MAX = 4096`, lazy longest-axis splitting (ties Y → Z → X), stamp-deduped candidate search.
  Also defines `Pm4Plane`, `Pm4FloorNode`, `Pm4FloorLinkRecord`.
- `Pm4TileSight.cs` (583 lines) — 16-yd 2D blocker grid, model-local Möller–Trumbore ray-triangle
  occlusion, `LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f`,
  `SIGHT_NO_TOLERANCE = 1e-9f`, `SetFloors` WMO-building gating; also hosts the placement sight/cover
  object factories.
- `Pm4VertexPool.cs` (58 lines) — O(1) 27-cell 3D spatial hash at `VERTEX_MERGE_DISTANCE = 0.01f`.
- `Pm4FloorLinker.cs` (610 lines) — `CPathPortalCover` (`LINK_COVER_DISTANCE = 0.05f`,
  `LINK_COVER_TOLERANCE = 0.01f`), 3-pass `Shared` → `Collinear` → `Gap` (`LINK_MAX_GAP = 1.0f`),
  room-clipped wall quads, `m_front` gap planes, `int` cap `MaxLinksPerFloor = 250` inside every inner
  candidate loop, two-phase `DropOneWayLinks()`.

### Tests
- `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4FloorLinkerAndRulesTests.cs` (649 lines, 11 `[Fact]`s).

## Files edited

- `Mastering/Pm4MasteringModels.cs` — added `Pm4MasteringVersion.Release { Vanilla10, Wrath335 }`
  (nested to keep the existing `Pm4Version`/`Pd4Version` constants source-compatible), trailing optional
  `Version = Wrath335` on `Pm4MasteringOptions`, `Vanilla10WmoWalkableNormalZ = 0.642788f`,
  `Wrath335WmoWalkableNormalZ = 0.601815f`, and `WmoWalkableNormalZ`.
- `Mastering/Pm4NavmeshMasterBuilder.cs` — **1,985 → 1,461 lines**; delegates floor search, sight,
  linking and vertex pooling to the four new classes; uses `options.WmoWalkableNormalZ` for WMO Stage-1
  floors only (terrain `MPRR` and M2 floors stay `0.601815f`); `MPRL` ground cells resolve with whole-map
  float32 `floor(coord * 0.96f)` minus the tile's first cell (`OO_COORD_TO_SUBCHUNK = 0.24f`).
- `Mastering/Pm4MprrQuadtreeBuilder.cs` — `PATHCHUNKLIQUIDS` 9×9 vertex wetness (vertex `(vy, vx)` wet
  iff `LiquidWet[min(vy,127), min(vx,127)]`; ADT cell wet iff any of its 4 vertices is wet; height = mean
  of wet vertices) and double-precision WMO cover-ray normal length
  (`(float)(1.0 / Math.Sqrt((double)x*x + (double)y*y + (double)z*z))`, Titi `GetPlaneCrossing`).
- `WowViewer.Core.IO/PM4Terrain/Pm4MapMasteringService.cs` — `ApplyMh2oChunk` marks wet cells for all
  layers but skips height writes for `AdtLiquidVertexFormat.DepthOnly` (format-2 ocean writes no heights;
  last-write-wins preserved for other layers).
- `WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` — `ReadWmoGroupGeometry` returns `null` when
  `(mogpFlags & 0x80) != 0` (unreachable WMO group), so it is skipped as both floor and sight blocker.
- `tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4MasterCommand.cs` (both option constructions),
  `tools/converter/WowViewer.Tool.Converter/Pm4MasterCommand.cs`,
  `tools/inspect/WowViewer.Tool.Inspect/Pm4MasterCommandSupport.cs` — `--pm4-version 1.0|3.3.5`
  (default `3.3.5`, case-insensitive; invalid values print
  `invalid --pm4-version '<value>'; expected '1.0' or '3.3.5'.` and exit `2`). `--release-1x` remains a
  legacy alias for `1.0` only when `--pm4-version` is absent. `WalkableNormalZ` stays `0.601815f`.
- `tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs` and
  `tools/converter/WowViewer.Tool.Converter/Program.cs` — usage/help strings.

## Defects found by the independent checker and fixed by the lead

The T009 checker (never the maker) reported three defects. Two were in the new Phase 1 code and were
fixed; the third is a pre-existing frozen-reader defect and was **not** touched.

| # | File | Defect | Fix |
|---|---|---|---|
| 1 | `Pm4FloorLinker.cs` `ClipPortal` | `if (!behind) return !front;` rejected every portal wholly in front of the plane, so collinear/gap links never formed (only shared-edge links survived). | Restored Titi's `if (!behind \|\| !front) return !behind;`. |
| 2 | `Pm4FloorTree.cs` `InsertBelow` / `FindNode` | `InsertBelow` used the child's own (unsplit) axis/middle instead of the parent's split, and `FindNode` descended into children without checking the query against the child's cell bounds. A 5,000-floor tree returned 2,494 candidates for a 3-floor query. | `InsertBelow` now takes the parent axis/middle; `FindNode` rejects non-overlapping subtrees via `Cells.Overlaps`. Query now returns a bounded candidate set (10 for the same query). |
| 3 | `Pm4FloorTree.cs` `MakeEdgePlane` | Edge normals pointed outward; Titi's room clip keeps the front side and the gap-front rectangle is built by moving `-normal`, so both require **inward** normals. Collinear/gap portals were clipped away. | Cross-product order flipped to produce inward normals; XML doc records the convention. |
| 4 | `WowViewer.Core.IO/Maps/LkAdtReader.cs:250` | **Pre-existing, not fixed (frozen reader).** `AttachLiquidData` looks up MH2O by loop index into `chunksList` instead of `chunk.IndexY * 16 + chunk.IndexX`; sparse ADTs can lose liquid attachment. | Reported only. The T009 fixture emits all 256 MCNK chunks to work around it. |

## Verification commands and real output

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo
dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Release --nologo
```

| Command | Exit | Real output |
|---|---:|---|
| `dotnet build WowViewer.slnx -c Debug` | 0 | `Build succeeded. 529 Warning(s) 0 Error(s)` (all warnings pre-existing) |
| `dotnet test Core.PM4.Tests -c Debug` | 0 | `Passed! - Failed: 0, Passed: 571, Skipped: 0, Total: 571, Duration: 5 m 7 s` |
| `dotnet test MinimapLab.Tests -c Release` | 0 | `Passed! - Failed: 0, Passed: 246, Skipped: 0, Total: 246, Duration: 17 s` |
| `dotnet test Core.PM4.Tests --filter Pm4FloorLinkerAndRulesTests` | 0 | `Passed! - Failed: 0, Passed: 11, Skipped: 0, Total: 11, Duration: 497 ms` |

CLI smoke (Slice 1B): `--pm4-version 2.4` rejected with exit `2` on all three CLIs; `1.0` and `3.3.5`
accepted and proceeded past version parsing to file validation on all three.

## Criterion → evidence matrix

| Task | Criterion | Evidence | Real output |
|---|---|---|---|
| T001 | `Pm4FloorTree` 3D AABB k-d tree, `FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096` | `Pm4FloorTree.cs`; `FloorTree_QueryReturnsOnlyOverlappingFloors` | 5,000-floor tree returns 10 candidates for a 3-floor query; `FindMax == 4096` asserted |
| T002 | `Pm4TileSight` 16-yd grid, model-local ray-tri occlusion, `0.33f` / `0.01f` / `1e-6f` | `Pm4TileSight.cs`; `Pm4TileSight_WallTriangleOccludesRay_AndSetFloorsGatesWmoBlockers` | Wall blocks, offset wall clears, `SetFloors` gates WMO blockers |
| T003 | `Pm4VertexPool` O(1) 27-cell hash at `0.01f` | `Pm4VertexPool.cs`; vertex-pool test | 0.01f merge asserted |
| T004 | `Pm4FloorLinker` `CPathPortalCover`, 3 passes, `LINK_MAX_GAP = 1.0f`, room clip, `m_front`, `int` cap, `DropOneWayLinks` | `Pm4FloorLinker.cs`; dense 375-floor test, `CPathPortalCover` test, `CollinearEdges_ProduceCollinearLink`, `CoveredOpening_SuppressesGapLink...` | Bounded `MSLK` (`< 100,000`, `<= 250`/floor, no byte wraparound), all retained links symmetric, `0x02` collinear link produced, covered gap suppressed |
| T005 | Delegate to the four classes; `Pm4MasteringVersion` 50°/53° WMO-only; whole-map `MPRL` cell lookup | `Pm4MasteringModels.cs`, `Pm4NavmeshMasterBuilder.cs` (1,461 lines); `Vanilla10` vs `Wrath335` test | `0.62015` normal.Z WMO face excluded at `1.0`, included at `3.3.5`; M2 and terrain unchanged at 53° |
| T006 | `PATHCHUNKLIQUIDS` 9×9 vertex wetness + format-2 ocean no-height; double-precision WMO cover-ray normal length | `Pm4MprrQuadtreeBuilder.cs`, `Pm4MapMasteringService.cs`; PATHCHUNKLIQUIDS test | One wet cell extends one cell up/left; height = mean of wet vertices; format-2 ocean writes no heights |
| T007 | Skip `MOGP 0x80` unreachable WMO groups | `Pm4AssetGeometryReaders.cs`; `MOGP 0x80` test | `ReadWmoGroupGeometry` returns `null` for `0x80`, geometry for `0` |
| T008 | `--pm4-version 1.0\|3.3.5` (default `3.3.5`) on MinimapLab/Converter/Inspect | Three CLI files + two `Program.cs` usage strings | Invalid value exit `2`; `1.0`/`3.3.5` accepted on all three |
| T009 | `Pm4FloorLinkerAndRulesTests.cs` + `Core.PM4.Tests` | 11 focused tests | `Failed: 0, Passed: 11`; full suite `571/571` |

## Guardrails verified

- Zero edits to frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs` (the `LkAdtReader` defect is
  reported, not fixed).
- Zero new members in `WorldScene` or `ViewerApp` (no viewer files touched in Phase 1).
- Every touched source file ≤ ~2,000 lines; `Pm4NavmeshMasterBuilder.cs` is 1,461 (was 1,985).
- Zero Python scripts created or modified; ML training remains paused.
- Zero hardcoded machine-local client paths.
- `WowViewer.Core.PM4` still has zero dependency on `WowViewer.Core.IO`.

## Operator-owned next steps (not run by the agent)

```powershell
# 1. Bounded AhnQiraj mastering smoke — expect seconds, not 213 s, and < 5 MB for 29_48.
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab `
  -c Release -- master-pm4 `
  --client-root <APPROVED_CLIENT_ROOT> --map AhnQiraj --tiles 29_48 `
  --out I:/parp/parp-tools/wow-viewer/output/tmp/spec330-ahnqiraj-smoke `
  --pm4-version 3.3.5

# 2. Vanilla 1.0 WMO floor mode on a 0.5.3/1.0 donor map.
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab `
  -c Release -- master-pm4 `
  --client-root <APPROVED_CLIENT_ROOT> --map <VANILLA_MAP> --tiles <X_Y> `
  --out I:/parp/parp-tools/wow-viewer/output/tmp/spec330-vanilla10-smoke `
  --pm4-version 1.0

# 3. Real-corpus restore-development run (Phase 2/4 gates still open).
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab `
  -c Release -- restore-development `
  --map-dir I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development `
  --out I:/parp/parp-tools/wow-viewer/output/tmp/spec330-restore
```

Acceptance for the operator smoke: `AhnQiraj_29_48.pm4` completes in seconds and is ~1–5 MB (not 121 MB),
with no `MSLK`/`MSPI` explosion. Live `WoWViewer` visual acceptance belongs to Phase 3.

## Follow-up: whole-map OOM fix (2026-12-31, operator-reported)

The first `master-pm4 --all-maps` run still grew without bound. Root cause was **not** the link
explosion (Phase 1 fixed that) but two unbounded retentions in `Pm4MapMasteringService`:

1. **Unbounded per-map asset cache.** `AssetCache` held every unique WMO's full collision geometry,
   every unique M2's collision geometry, and every unique WMO's full Stage-1 mastering result
   (`Stage1Wmos`) for the entire map. A 1,131-tile map with thousands of unique models retained
   gigabytes. Fixed with a bounded LRU:
   - `Pm4MasteringOptions.AssetCacheBudgetBytes` (default **512 MiB**; `0` disables caching).
   - Per-sub-cache budgets: 40% WMO, 20% M2, 40% Stage-1; least-recently-used entries are evicted
     once a sub-cache exceeds its share.
   - `--cache-budget-mb <n>` on `master-pm4` (MinimapLab).
2. **Per-tile provenance retained in the map report.** `Pm4TileMasteringResult.Provenance` kept a
   full `Pm4SurfaceProvenance` list for every tile when `--write-provenance` was not passed. Map
   runs now always clear the list after writing the JSON and keep only `ProvenanceCount`; the
   report writers use `ProvenanceCount`.

Verification after the fix:

| Command | Result |
|---|---|
| `dotnet build WowViewer.slnx -c Debug` | `0 Error(s)` |
| `dotnet test Core.PM4.Tests -c Debug` | `Failed: 0, Passed: 571, Total: 571` |
| `dotnet test MinimapLab.Tests -c Release` | `Failed: 0, Passed: 247, Total: 247` |
| `master-pm4 --map-dir .../development --map development --tiles 0_0,1_0,2_0 --cache-budget-mb 16 --jobs 4` | `tiles=3, skipped=463, warnings=0`; 3 `.pm4` written |

New regression test: `MasterMapFromArchive_BoundedCacheAndProvenanceCount_DoNotRetainPerTileProvenance`
in `Pm4M2CollisionReaderTests.cs` (asserts the 512 MiB default, cache-disabled path, empty per-tile
provenance, populated `ProvenanceCount`, and both output files).
