# §9.2 Receipt — Amendment A2 explicit edge snap (2026-12-05)

**Operator feedback:** "we just need to snap the chunks together on every edge."

## 1. Findings

- WDL tiles exist for `42_49`, `33_38` and `14_50` in both file-order and viewer-order lookups.
- Inferred tiles use `HybridTerrainHeightResolver.FromFallback(wdl, mprlWorld, ...)` — WDL lattice + MPRL contact residuals, not pure PM4. Donor tiles use real ADT MCVT.
- Ghidra-derived PM4 findings (MPRL contacts are step-height samples, not a dense field) explain why fallback Z is noisy and why an explicit snap is needed. Recorded in [`research.md §8d`](../research.md) without any machine-local path.

## 2. Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` — added `SnapChunkEdges`: for inferred tiles only, forces shared MCVT outer-grid edges to one absolute Z (mean of both sides). Donor tiles are excluded so authored seams stay bit-faithful.
- `evidence/a2-output/` — re-exported with the snap (4 tiles, 2 patched, 2 inferred).

## 3. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet test ... --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests\|FullyQualifiedName~Pm4ChunkPositionProbeTests\|FullyQualifiedName~Pm4AllEdgeProbeTests\|FullyQualifiedName~Pm4WorldEdgeProbeTests"` | 0 | 7/7 passed |
| `dotnet run ... pm4-investigation export-folder ...` | 0 | Re-exported 4 tiles |
| `dotnet test ... --filter "FullyQualifiedName~Pm4AdtTerrainSeamTests\|FullyQualifiedName~Pm4ChunkPositionProbeTests\|FullyQualifiedName~Pm4AllEdgeProbeTests\|FullyQualifiedName~Pm4WorldEdgeProbeTests\|FullyQualifiedName~Pm4TerrainFolderExporterTests"` | 0 | 8/8 passed |

## 4. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| Shared edges snapped | `SnapChunkEdges` averages both sides of every cx-adjacent column edge and cy-adjacent row edge across all 256 chunks; seam tests pass on real `14_50` and `33_38`. |
| Donor fidelity preserved | Snap is conditional on `!donorUsable`; `14_50` donor seams remain bit-faithful. |
| Folder regenerated | `a2-output/` re-exported after the snap; all 8 focused tests pass. |

## 5. Residual / operator-owned

- Live viewer confirmation of the coherent mesh on `42_49` and `33_38` is operator-owned.
- Cross-tile link recovery from MSLK links to missing tiles remains the next research item.
- No runtime, visual or FPS claim is made from this receipt.
