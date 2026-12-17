# Contract: ADT Writer (Epic 322)

**Producer**: `WowViewer.Core.IO.Maps` (`LkAdtWriter`, `AdtTerrainWriter`,
`ContiguousRegionWriter`).
**Consumers**: the spec-specific adapters (`DevelopmentChunkStitchSupport`,
`DevelopmentRebuildSupport`, `DevelopmentRefinerApplySupport`, `DevelopmentMergeSupport`,
`DevelopmentDonorTileTransferSupport`, `DevelopmentWholeTileReconstructSupport`,
`DevelopmentSwathReconstructSupport`, `DonorBrushTransfer`, `DonorBrushTextureTransfer`).

## Base writer obligations

- `LkAdtWriter.Write(LkAdtData, path)` writes a valid LK v18 ADT (`adt validate` passes).
- `LkAdtWriter` exposes the MCNK position relocation hook (ADR 319).
- `LkAdtWriter` exposes a byte-preserving mode (for the byte-copy donor transfer).
- `AdtTerrainWriter` patches terrain through the base writer.
- `ContiguousRegionWriter` writes a region with the perimeter blend through the base writer.

## Adapter obligations

- An adapter builds the `LkAdtData` model and calls the base writer.
- An adapter contains no MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O byte logic.
- An adapter's output is byte-identical to the old writer's output on the same inputs.

## Non-goals

- The WDT and WDL writers are separate formats (out of scope).
- The era converters (`AlphaToLkConverter`, `LkToAlphaConverter`, `CataclysmSplitToLkConverter`,
  `DatToLkAdtConverter`) are readers/converters, not second writers.
