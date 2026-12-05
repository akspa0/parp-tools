# WL* World-Alignment Regression Fix — 2026-12-05

## Symptom

After the Spec 304 Phase 3 "buried water" fix (`5cabee8d`), all WL* bodies coalesced and rendered outside the map; water effectively disappeared from the viewer.

## Root cause

`WlDisplayProcessor.ToWorld(raw, WowWorldAligned)` returned `(MapOrigin - raw.Y, MapOrigin - raw.X, raw.Z)`. Raw WL* X/Y are already renderer-range WoW world coordinates in `[-17066, +17066]` (measured on real `original_development` fixtures, e.g. `Clayton Test.wlw` raw `(16117.6, -16295.5)`). Subtracting `MapOrigin` produced `(33362, 949)` — outside the terrain's renderer range — so bodies were drawn far from their tiles. The Phase 3 tile binning was correct (swap only); only the vertex transform was wrong.

The old Phase 3 test encoded the bug by computing tile index as `world.X / TileWorldSize`, which compensated for the extra subtraction and let the 51/60 ADT-overlap metric pass while rendering was broken.

## Fix

- `WlDisplayProcessor.ToWorld` now returns `(raw.Y, raw.X, raw.Z)` — a pure axis swap, no `MapOrigin` subtraction.
- Updated `WlDisplayProcessor_ToWorld_UsesWowAlignedAxes` to assert the swap.
- Updated the real-corpus ADT-overlap test to derive tile index as `(MapOrigin - world.X) / TileWorldSize`, matching the terrain adapter convention.
- Added `WlWorldAlignmentRegressionTests`: aligned vertices stay inside renderer range on real fixtures, and aligned world tile matches the loader's bin tile (`Clayton Test.wlw` → `(62,1)`).

No frozen reader was modified. `WlLiquidRasterizer` was verified consistent with the loader's tile convention and left unchanged.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~WlWorldAlignmentRegressionTests\|FullyQualifiedName~WlDisplayProcessor\|FullyQualifiedName~WlWorldAlignment\|FullyQualifiedName~WlLiquidRasterizer"` | 0 | 10/10 passed |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q` | 0 | 2040 passed, 21 failed (pre-existing baseline), 1 skipped |

Live viewer visual confirmation remains operator-owned.
