# Phase 0 Research — Epic 322 ADT Writer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [audit report](../../docs/audits/data-harvesting-baseline-2026-12-17.md)

## R1 — The 19 writers and their roles

| Writer | Role | Format byte logic? |
|---|---|---|
| `LkAdtWriter` (721) | the base LK v18 writer | yes (the base) |
| `AdtTerrainWriter` | terrain patch writer | yes (terrain patch) |
| `ContiguousRegionWriter` | region write + perimeter blend | yes (region + blend) |
| `AlphaWdtWriter` (1,451) | alpha-era WDT/ADT writer | yes (alpha format) |
| `LkWdtWriter` | LK WDT writer | WDT (separate format) |
| `WdlWriter` (227) | WDL writer | WDL (separate format) |
| `AlphaToLkConverter` | alpha → LK conversion | reader/converter |
| `LkToAlphaConverter` | LK → alpha conversion | reader/converter |
| `CataclysmSplitToLkConverter` | Cata split → LK conversion | reader/converter |
| `DatToLkAdtConverter` | DAT v23 → LK conversion | reader/converter |
| `DonorBrushTransfer` | brush transfer | adapter |
| `DonorBrushTextureTransfer` | brush texture transfer | adapter |
| `DevelopmentChunkStitchSupport` (952) | chunk-stitch writer | adapter |
| `DevelopmentRebuildSupport` | development rebuild writer | adapter |
| `DevelopmentRefinerApplySupport` | refiner apply writer | adapter |
| `DevelopmentMergeSupport` | merge writer | adapter |
| `DevelopmentDonorTileTransferSupport` (279) | byte-copy donor transfer | adapter (byte-preserving) |
| `DevelopmentWholeTileReconstructSupport` | whole-tile reconstruct writer | adapter |
| `DevelopmentSwathReconstructSupport` | swath reconstruct writer | adapter |

**Decision**: the base is `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter`. The
adapters are the 9 spec-specific writers. The era converters stay as readers/converters. The WDT
and WDL writers are separate formats (out of scope).

## R2 — The patch hooks the base writer needs

- **MCNK position relocation** (ADR 319): the base writer must expose the post-copy patch hook.
- **Byte-preserving mode**: the byte-copy donor transfer must preserve unmodified bytes.
- **Perimeter blend**: the region writer already has it; the adapters reuse it.

## R3 — The byte-identical regression

**Decision**: a focused test writes a bounded set of real tiles through the old and new writers
and asserts byte equality. The test is the gate for every adapter migration.

## R4 — The viewer

No viewer change. The ADT format is unchanged.
