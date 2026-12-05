# §9.2 Receipt — Amendment A2 chunk position fix (2026-12-05)

**Operator feedback:** "42_49 was regenerated but still has the adjacent chunks not being one coherent, single ADT tile mesh... We have done the same fixes in our LK ADT writer when we convert from 0.5.3 mesh data, I think." and "it's the same story on 33_38".

## 1. Root cause

`Pm4AdtTerrainExporter` inherited `PosX`/`PosY` from `BlankAdtFactory.CreateBlank`, which uses a different convention from `AlphaToLkConverter`: swapped axes and no `MapOrigin` mirror. Measured on real `development_14_50.adt` chunk (0,0):

- Real: `Pos=(-9600.0, 9600.0)`
- Export before fix: `Pos=(7466.7, -9633.3)`

Chunks were therefore placed at wrong XY positions, leaving visible gaps between adjacent chunks.

## 2. Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` — added `ChunkPosition(cx, cy, tileX, tileY)` using the verified `AlphaToLkConverter` formula; exporter now writes those `PosX`/`PosY` instead of the blank factory's values.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4ChunkPositionProbeTests.cs` — `ExportedChunkPositionsMatchRealAdt` asserts all 256 exported chunk positions match the donor ADT within 0.01 yd.
- `evidence/a2-output/` — re-exported with corrected positions (4 tiles, 2 patched, 2 inferred).

## 3. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet test ... --filter "FullyQualifiedName~Pm4ChunkPositionProbeTests\|FullyQualifiedName~Pm4AdtTerrainSeamTests"` | 0 | 5/5 passed |
| `dotnet run ... pm4-investigation export-folder ...` | 0 | Re-exported 4 tiles (2 patched, 2 inferred) |
| `dotnet test ... --filter "FullyQualifiedName~Pm4ChunkPositionProbeTests\|FullyQualifiedName~Pm4AdtTerrainSeamTests\|FullyQualifiedName~Pm4TerrainFolderExporterTests"` | 0 | 6/6 passed |

## 4. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| Chunk positions match real ADT | All 256 exported `14_50` chunk `PosX`/`PosY` values match the donor ADT within 0.01 yd. |
| Seams remain contiguous | All 3 seam tests still pass after the position fix. |
| Folder regenerated | `a2-output/` re-exported with corrected positions; manifests updated. |

## 5. Residual / operator-owned

- Live viewer confirmation of the coherent mesh on `42_49` and `33_38` is operator-owned; reload the regenerated folder after rebuilding.
- No runtime, visual or FPS claim is made from this receipt.
