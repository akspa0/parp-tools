# Receipt — Spec 316 T035 MCAL alpha encoding (2026-12-13)

**Date**: 2026-12-13 · **Scope**: the MCAL half of T035. The donor archive now carries
`alpha_256` for LK tiles, and `donor-archive-transfer` encodes it into per-chunk LK
big-alpha MCAL with correct MCLY flags/offsets. **MDDF/MODF placements and MTEX names
remain open** (ragged lanes still not stored).

## 1. Files changed

| file | purpose |
|---|---|
| `src/core/WowViewer.Core.IO/Maps/LkAdtAlphaEncoder.cs` | new: slice a 256×256×4 tile alpha grid into 64×64 big-alpha blocks; build MCLY entries with `0x100` flag and cumulative `AlphaOffset` |
| `tests/WowViewer.Core.Tests/LkAdtAlphaEncoderTests.cs` | 4 tests: no-alpha opaque layers, block slicing + offsets, chunk-region read, layer-slot gap |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | reads `alpha_256`, calls `LkAdtAlphaEncoder.BuildLayers`, sets `AlphaMapData`/`AlphaMapSize`, reports `mcal` |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs` | LK default kinds gain `alpha_256`; `BuildAlpha256` decodes each chunk's MCAL via `AdtMcalDecoder` into the tile grid; absent-with-reason `mcal_missing` when no chunk carries MCAL |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)`, 577 warnings (pre-existing) |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~LkAdtAlphaEncoder\|FullyQualifiedName~DonorArchiveReader"` | 0 | `Passed! - Failed: 0, Passed: 7, Skipped: 0, Total: 7` |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~LkAdt"` | 0 | `Passed! - Failed: 0, Passed: 25, Skipped: 0, Total: 25` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| Layer 0 stays opaque | `BuildLayers_NoAlpha_ReturnsOpaqueLayers`: both layers flags 0, offsets 0, `alpha=null` |
| Overlay layers get a 64×64 big-alpha block | `BuildLayers_WithAlpha_SlicesBlocksAndSetsOffsets`: `alpha.Length == 8192` (2 × 4096) |
| MCLY flag/offset contract | same test: layer 1 `Flags=0x100`, `AlphaOffset=0`; layer 2 `Flags=0x100`, `AlphaOffset=4096` |
| Correct chunk region is sliced | `SliceChunkAlpha_ReadsTheRequestedChunkRegion`: a value written at chunk (1,2) texel (5,7) lands at `alpha[(5*64)+7]` |
| A gap in layer slots is preserved | `BuildLayers_PreservesLayerSlotGap`: slots `[0,2]` slice grid layer 2, not layer 1 |
| LK export carries alpha | `LkDefaultKinds` includes `alpha_256`; `BuildAlpha256` decodes `chunk.AlphaMapData` with `AdtMcalDecoder` (LK profile) and writes `[256,256,4]` |
| Transfer writes MCAL | `DonorArchiveTransferSupport` sets `AlphaMapData`/`AlphaMapSize` from `LkAdtAlphaEncoder.BuildLayers`; `LkAdtWriter` already emits MCAL when `AlphaMapData` is non-empty |

## 4. Open (not marked complete)

- **T035 placements/texture names.** `mddf`, `modf` and `mtex_texture_paths` are still
  registered ragged kinds with no writer. The transfer reports `placements=false` and
  `texture_names=false`; the archive cannot supply them yet.
- **End-to-end CLI proof.** The encoder is unit-tested and the transfer compiles; a real
  archive run that byte-matches a donor reference is operator-owned (T015/T016).
- **T036** PM4/MPRR archive wiring remains open.

## 5. Verdict

The MCAL half of T035 is landed at source/evidence level. A donor tile rebuilt from the
archive now carries terrain + MCCV + MCLY + MCAL; placements and MTEX names still require
the ragged storage lane.
