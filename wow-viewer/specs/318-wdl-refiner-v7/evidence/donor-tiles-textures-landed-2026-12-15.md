# Receipt — Spec 318 donor tiles + textures (T007, T023–T025)

**Date**: 2026-12-15
**Status**: pass at source/evidence level. No real donor manifest was run; no viewer proof.

## Files changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` | `TextureLayer` (with `HeightNpz`), `DonorPatch` records; `ReadDonorTextures` manifest reader; `ApplyDonorHeights` (17×17 window override per donor chunk); donor texture application via `DonorBrushTextureTransfer.ApplyTile`; missing textures recorded with a named reason |
| `src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs` | new public `ApplyTile(path, chunk→DonorChunkTexture)` seam |
| `tests/WowViewer.Core.Tests/DevelopmentRefinerApplyTests.cs` | 4th test: manifest parse + missing texture paths recorded, not fabricated |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `dotnet build WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `0 Error(s)` |
| `dotnet test WowViewer.Core.Tests --filter FullyQualifiedName~DevelopmentRefinerApply` | 0 | `4 passed` |

## Design notes

- Donor height is applied by overriding the 17×17 window of each donor chunk in the predicted lattice before `PatchTileTerrainFromHeight257`; the donor NPZ path is resolved relative to the manifest directory.
- Donor textures (MTEX names + MCLY layers + MCAL alpha) are applied after the MCCV bake via the existing `DonorBrushTextureTransfer.ApplyTile` seam, which remaps donor texture IDs into the tile's MTEX table.
- A donor layer with no `texture_paths` is recorded (`texture_missing`) and skipped; no texture is fabricated.

## Honest limits

- No real donor-texture manifest was generated or run; the test uses a synthetic JSON manifest.
- The donor height override assumes the donor NPZ uses the same 257×257 grid coordinates as the target; no D4 transform or Z-fit is applied in this slice (the `DonorPatch` record carries those fields for a later slice).
- No `adt validate` or determinism proof yet (T030).
- No viewer proof; the operator owns the visual verdict.
