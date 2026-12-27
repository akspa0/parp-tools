# Wayfinder T0 Receipt — Titi Bit-Exact PM4 Placement Math Wired into M2 Matching (2026-12-27)

**Scope:** Wayfinder T0 (`wayfinder-no-wdl.md`), first priority per `activeContext.md`.
**Authority check:** Titi's `PM4.md` upstream fetched and diffed before work —
[`titi-upstream-check-2026-12-27b.md`](../../279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27b.md)
(no semantic delta vs the 2026-12-27 snapshot; +469/−329 vs local snapshot already recorded).

## What changed

| File | Change |
|---|---|
| [`Pm4TitiPlacementMath.cs`](../../../src/core/WowViewer.Core.PM4/Services/Pm4TitiPlacementMath.cs) | Fixed `BuildPlacementMatrix` component mapping to Titi's `R = Rz(rot[1])·Ry(rot[0])·Rx(rot[2])` (`rot[0]→Ry`, `rot[1]→Rz`, `rot[2]→Rx`); fixed `BakeScalePlusOne` to the two-decimal stored-scale rule; added `ScaleOf`, `ScaleOfFromNormalized`, `BuildStoredPosition`, `PlaceLocalVertexToStored`, `PlaceLocalVertexToWorld`, `PlaceM2TriangleCorners`, `TransformLocalBoundsToWorld`. |
| [`Pm4TitiPlacementAdapter.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4TitiPlacementAdapter.cs) | New shared adapter: `TransformM2Bounds` (restores baked `_obj0` scale via `BakeScalePlusOne` + `ScaleOf`, then transforms 8 AABB corners with Titi's law and builds the footprint hull) and `TransformWmoBounds`. |
| [`Pm4MatchSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MatchSupport.cs), [`Pm4AssetReferenceSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4AssetReferenceSupport.cs), [`Pm4CorrelateModelsSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4CorrelateModelsSupport.cs) | Replaced three duplicated double-precision `Matrix4x4` transform chains with `Pm4TitiPlacementAdapter`; removed the dead private helpers. |
| [`Pm4TitiPlacementMathTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4TitiPlacementMathTests.cs) | Corrected the tilted-matrix expectation to Titi's component mapping; added `ScaleOf`, corrected `BakeScalePlusOne`, yaw-law bit-exactness, 6,174-case tilted-placement bit-exact sweep, M2 triangle corner-order, and AABB transform tests. |

**Why `Pm4ModelMatcherCommand` / `Pm4PlacementMath` were not edited:** both consume already-placed
MSVT vertices (they never place local model vertices). The ADT-placement → world-bounds transform
used for M2/WMO matching lives in `Pm4MatchSupport` and its two sibling supports; that is where
Titi's placement law is now authoritative. MSCN dual summation + `MIN_CROSS` remain implemented in
`ComputeMergedPolygonNormalAndPoint` (6/6 tests) but are not on the matching path, which reads
stored `MSUR+0x04`/`+0x10` normals rather than recomputing them.

## Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | 0 errors, 608 warnings (pre-existing) |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4TitiPlacementMathTests"` | 0 | **13/13 passed** |
| `dotnet test I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --no-build` | 1 | `Core.PM4.Tests` **491/491**, `MinimapLab.Tests` **200/200**, `Core.Curation.Tests` **39/39**, `Core.Editor.Tests` **95/95**; `Core.Tests` 18 pre-existing unrelated failures (missing harvest manifests / client data / scratch path / semantic-label drift), 2,492 passed, 1 skipped |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| `R = Rz(rot[1])·Ry(rot[0])·Rx(rot[2])` float32 product grouping | `TiltedMatrix_UsesFloat32ProductGroupingAndTitiComponentMapping` asserts all 9 entries bit-for-bit; `TiltedPlacements_AreBitExactAgainstIndependentTitiLaw` checks **6,174/6,174** corners (7³ rotations × 3 scales × 3 vertices × 2 corner orders) against an independent transcription of PM4.md line 70, and confirms 64-bit angles diverge. |
| M2 corner 0 `(y+z)+x` vs corners 1–2 `(x+y)+z` | `M2CornerOrders_AreDistinctFloat32SumOrder`, `PlaceM2TriangleCorners_UsesCorner0AndCorner12Orders`, and the 6,174-case sweep (both orders). |
| `BakeScale` / `BakeScalePlusOne` / `ScaleOf` | `BakeScale_RoundTripAndPlusOne` (572→573, 849→849, 1→1) and `ScaleOf_UsesSixDecimalTextRoundTrip` (849→0.829102, 573→0.55957). |
| ADT placement → stored MSVT → world conversion | `PlaceLocalVertexToStored_ReproducesTitiYawLawBitExactly` on 37°/142°/295° reproduces `Pm4ModelMatcherTests`' independent Titi formula bit-for-bit in both stored and world frames. |
| AABB bounds + footprint hull on the matching path | `TransformLocalBoundsToWorld_MatchesPerCornerPlacement` (8/8 corners bit-exact, min/max exact); all three inspect supports now delegate to `Pm4TitiPlacementAdapter`. |

## Operator-owned proof gap

The upstream corpus counts (**48,999/48,999** tilted M2 corners, **22,849/22,889** WMO vertices)
require Titi's generator and the model files; they are not reproducible from this repository alone.
Bounded real-tile smoke of the wired `pm4 match` path (client MPQ read — operator-owned):

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 match `
  --input I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development_32_23.pm4 `
  --placements I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development_32_23_obj0.adt `
  --archive-root <approved-client-root> `
  --output I:/parp/parp-tools/wow-viewer/output/tmp/pm4-match-titi-32_23.json
```

No runtime, visual, or real-client proof is claimed from the build and unit tests above.
