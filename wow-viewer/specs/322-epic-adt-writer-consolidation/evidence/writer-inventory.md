# Epic 322 T001 — ADT Writer Inventory

**Date**: 2026-12-17
**Scope**: read-only static inventory of the 19 ADT writers named in
[`research.md`](../research.md) R1, reconciled against the code under
`wow-viewer/src/core/WowViewer.Core.IO/` and `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`.
No production code was changed.

## Search commands used

- `list_files` on `wow-viewer/src/core/WowViewer.Core.IO/Maps` and
  `wow-viewer/tools/inspect/WowViewer.Tool.Inspect` (recursive).
- `search_files` (regex) over `wow-viewer/src/core/WowViewer.Core.IO` and
  `wow-viewer/tools/inspect/WowViewer.Tool.Inspect`, `*.cs`:
  - `class\s+\w*(Writer|Converter|Transfer|Support)\b`
  - `MCNK|MCVT|MCNR|MCAL|MCLY|MCCV|MH2O|MTEX|MDDF|MODF`
  - `LkAdtWriter|AdtTerrainWriter|ContiguousRegionWriter|MuseumPm4MapMerger|MccvMinimapBaker|AlphaWdtWriter|AlphaToLkConverter|LkToAlphaConverter|CataclysmSplitToLkConverter|DatToLkAdtConverter|DonorBrushTransfer|DonorBrushTextureTransfer|File\.WriteAllBytes|WriteChunk|BinaryPrimitives\.Write|FourCC|MCNK|MCVT|MCNR|MCAL|MCLY|MCCV|MH2O`
- Line counts: PowerShell `(Get-Content <file>).Count` for each file.

## Reconciliation of the "19 writers"

- The audit report (`docs/audits/data-harvesting-baseline-2026-12-17.md` §4.5) lists **17** writers.
- `research.md` R1 lists **19**: the 17 plus `LkWdtWriter` and `WdlWriter` (both are separate
  WDT/WDL formats, not ADT chunk writers, but they are in the 19-writer scope).
- The 19 rows below are the canonical list. An appendix lists additional ADT-writing helpers found
  by the search that are **not** in the 19 (e.g. `MuseumPm4MapMerger`, `MccvMinimapBaker`,
  `BlankAdtFactory`, `AdtAhdrWriter`, `GhostPortalAdtWriter`, `SplitAdtObjWriter`,
  `RosettaCompanionAdtSynthesizer`, `DonorArchiveTransferSupport`, `AlphaDonorTransferSupport`,
  `Pm4RestoreUnauthoredSupport`).

## Inventory table (19 writers)

| # | Writer | File path | Lines | Format byte logic it contains | Delegation vs writes bytes itself |
|---|---|---|---|---|---|
| 1 | `LkAdtWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs` | 721 | **Base LK v18 writer**: MVER, MHDR, MCIN, MTEX, MMDX/MMID, MWMO/MWID, MDDF, MODF, MH2O, MTXF, MCNK header (0x80), MCVT (145 floats), MCNR (448 bytes), MCLY, MCAL, MCSH, MCCV, MCSE, MCLV, MCRF. | **Writes bytes itself** (the base writer). |
| 2 | `AdtTerrainWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTerrainWriter.cs` | 286 | In-place byte patch of **MCVT** (145 floats) and **MCNR** (145×3 signed bytes) inside existing MCNK; locates MCVT/MCNR subchunks; does not rewrite the MCNK header. | **Writes bytes itself** (byte-level patch); does not call `LkAdtWriter`. |
| 3 | `ContiguousRegionWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` | 444 | No direct chunk byte logic. Builds the 257×257 lattice + 8-cell perimeter blend; terrain patch delegated to `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (MCVT/MCNR byte writer); MCCV via `MccvMinimapBaker`; blank base via `LkAdtWriter.Build(BlankAdtFactory.CreateBlank(...))`; split base via `CataclysmSplitToLkConverter` + `LkAdtWriter.Build`. | **Delegates** to `LkAdtWriter` (and `MuseumPm4MapMerger` / `MccvMinimapBaker`). |
| 4 | `AlphaWdtWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/AlphaWdtWriter.cs` | 1451 | **Alpha 0.5.3 format writer**: MVER, MPHD, MAIN, MHDR, MCIN, MTEX, MDDF, MODF, MCNK header, **MCVT** (grouped 81 outer + 64 inner, absolute Z), **MCNR** (81+64+13 pad), **MCLY**, **MCAL**, MCSH, **MCLQ** liquid, MCRF, MMDX/MMID/MWMO/MWID. | **Writes bytes itself** (separate alpha format; no delegation). |
| 5 | `LkWdtWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkWdtWriter.cs` | 113 | WDT only: MVER, MPHD, MAIN, MWMO, MODF. No ADT chunk logic. | **Writes bytes itself** (separate WDT format). |
| 6 | `WdlWriter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/WdlWriter.cs` | 227 | WDL only: MVER, MAOF, MARE, MAHO. No ADT chunk logic. | **Writes bytes itself** (separate WDL format). |
| 7 | `AlphaToLkConverter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/AlphaToLkConverter.cs` | 692 | Builds `LkAdtData` from `AlphaTileData`: **MCVT** heights (interleaved, relative to base), **MCNR** encoding (X,Z,Y signed bytes), **MCLY/MCAL** big-alpha conversion (flag 0x100, cumulative offsets), MCSH, MCNK flags, **MCCV**, MCLV, liquid, placements. | **Delegates** serialization to `LkAdtWriter.Build`; also `LkWdtWriter`/`WdlWriter` for containers. Model construction with format semantics; no raw chunk bytes. |
| 8 | `LkToAlphaConverter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkToAlphaConverter.cs` | 813 | Builds `AlphaTileData` from `LkAdtData`: heights, normals, **MCLY/MCAL** (RLE 0x200 handling), **MCLQ** liquid, flags, placements. | **No byte writing**; output consumed by `AlphaWdtWriter`. Does not call `LkAdtWriter`. |
| 9 | `CataclysmSplitToLkConverter` | `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/CataclysmSplitToLkConverter.cs` | 295 | Builds `LkAdtData` from a split family: **MCLY/MCAL** big-alpha rebuild (flag 0x100, cumulative offsets), MCSH pack to 512-byte bitmask, placements, terrain via `LkAdtReader`. | **Delegates** serialization to `LkAdtWriter.Build`. |
| 10 | `DatToLkAdtConverter` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/DatToLkAdtConverter.cs` | 415 | Builds `LkAdtData` from DAT: **MCVT** heights (divide 36, rebase), **MCNR** encoding (X,Z,Y), **MCLY/MCAL** (weights→sequential, flag 0x100), MCSH, **MCCV**, **MDDF/MODF**, MCNK flags/area/holes. | **Delegates** serialization to `LkAdtWriter` (per doc comment; no direct write). |
| 11 | `DonorBrushTransfer` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorBrushTransfer.cs` | 233 | No chunk byte logic. Builds 257×257 lattice, edge-conflict detection, mixed-parity fill, feather ring; terrain patch delegated to `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (MCVT/MCNR byte writer); WDT/WDL via `LkWdtWriter`/`WdlWriter`. | **Delegates** to `MuseumPm4MapMerger` (and `LkWdtWriter`/`WdlWriter`); does not call `LkAdtWriter`. |
| 12 | `DonorBrushTextureTransfer` | `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs` | 181 | Builds `LkAdtData` with donor **MCLY** layers + **MCAL** alpha + merged **MTEX** names. | **Delegates** serialization to `LkAdtWriter.Build`. No raw chunk bytes. |
| 13 | `DevelopmentChunkStitchSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentChunkStitchSupport.cs` | 952 | Builds `LkAdtData` (heights, normals, **MCLY/MCAL** via `LkAdtAlphaEncoder`, MCSH, **MCCV**, liquid, placements) and calls `LkAdtWriter.Build`; **also writes MCNK header bytes itself** in `RelocateMcnkPositions` (PosX/PosY at 0x68/0x6C) and byte-copies donor ADTs. | **Delegates** to `LkAdtWriter` **and writes MCNK header bytes itself**. |
| 14 | `DevelopmentRebuildSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` | 397 | No chunk byte logic. CLI over `ContiguousRegionWriter.WriteTile`; writes WDT via `LkWdtWriter`. | **Delegates** to `ContiguousRegionWriter` (and `LkWdtWriter`). |
| 15 | `DevelopmentRefinerApplySupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` | 243 | No chunk byte logic. Calls `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (MCVT/MCNR), `MccvMinimapBaker` (MCCV), `DonorBrushTextureTransfer.ApplyTile` (MCLY/MCAL/MTEX via `LkAdtWriter`). | **Delegates** to `ContiguousRegionWriter.ValidatePlan` + `MuseumPm4MapMerger` / `MccvMinimapBaker` / `DonorBrushTextureTransfer`. |
| 16 | `DevelopmentMergeSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentMergeSupport.cs` | 138 | No chunk byte logic. CLI over `MinimapMergeService.MergeDirectory`. | **Delegates** (no direct writer call in this file). |
| 17 | `DevelopmentDonorTileTransferSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentDonorTileTransferSupport.cs` | 279 | No chunk byte logic. Byte-exact copy of donor ADT bytes from MPQ (`File.WriteAllBytes`). | **Writes bytes itself** (raw byte copy, no format logic). |
| 18 | `DevelopmentWholeTileReconstructSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentWholeTileReconstructSupport.cs` | 434 | No chunk byte logic. Delegates to `DonorArchiveTransferSupport.TransferTile` (builds `LkAdtData` and calls `LkAdtWriter.Build`) and `MccvMinimapBaker` (MCCV). | **Delegates** (indirectly to `LkAdtWriter` via `DonorArchiveTransferSupport`). |
| 19 | `DevelopmentSwathReconstructSupport` | `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentSwathReconstructSupport.cs` | 796 | No chunk byte logic. Delegates to `AlphaDonorTransferSupport` (`AlphaToLkConverter` + `LkAdtWriter.Build`), `LkAdtReader` + `LkAdtWriter.Build` for split donor rebuild, `MccvMinimapBaker` (MCCV). | **Delegates** to `LkAdtWriter` (directly and via `AlphaDonorTransferSupport`). |

## Duplication summary

Format byte logic that appears in more than one writer:

- **Full MCNK/MCVT/MCNR/MCLY/MCAL/MCSH/MCCV/MH2O serialization**: `LkAdtWriter` (LK v18) and
  `AlphaWdtWriter` (alpha 0.5.3 variant). Two complete serializers for the same chunk family.
- **MCVT/MCNR in-place byte patch**: `AdtTerrainWriter` and `MuseumPm4MapMerger`
  (`PatchTileTerrainFromHeight257` / `TransplantTerrainOnly` / `WriteTerrain`). Two independent
  implementations of the same 145-float MCVT + 448-byte MCNR patch; `ContiguousRegionWriter`,
  `DonorBrushTransfer` and `DevelopmentRefinerApplySupport` all route through
  `MuseumPm4MapMerger`, while `AdtTerrainWriter` is a parallel path.
- **MCNK header PosX/PosY relocation**: `DevelopmentChunkStitchSupport.RelocateMcnkPositions`
  writes the 0x68/0x6C header fields directly; this is the hook T002 plans to move into
  `LkAdtWriter`.
- **MCLY/MCAL big-alpha encoding (flag 0x100, cumulative offsets)**: `AlphaToLkConverter`,
  `CataclysmSplitToLkConverter`, `DatToLkAdtConverter`, `LkAdtAlphaEncoder` (used by
  `DevelopmentChunkStitchSupport`), and `LkAdtWriter` (serialization).
- **MCNR encoding (X,Z,Y signed bytes)**: `AlphaToLkConverter`, `DatToLkAdtConverter`,
  `AdtTerrainWriter`, `MuseumPm4MapMerger`, `LkAdtWriter`.
- **MCCV 145×4 BGRA**: `LkAdtWriter`, `AlphaWdtWriter`, `MccvMinimapBaker`,
  `AdtMccvImageSampler`, `DevelopmentChunkStitchSupport` (`SliceMccv`),
  `DonorArchiveTransferSupport` (`SliceMccv`).
- **MH2O liquid**: `LkAdtWriter` (`BuildMh2oPayload`), `AlphaWdtWriter` (MCLQ),
  `AlphaToLkConverter` (`BuildLiquidData`), `DevelopmentChunkStitchSupport` (`BuildLiquid`).
- **MDDF/MODF**: `LkAdtWriter`, `AlphaWdtWriter`, `DatToLkAdtConverter`, `AlphaToLkConverter`,
  `LkToAlphaConverter`, `SplitAdtObjWriter`.
- **MTEX**: `LkAdtWriter`, `AlphaWdtWriter`, `DonorBrushTextureTransfer` (name merge),
  `DevelopmentChunkStitchSupport` (name merge).

## Appendix — additional ADT-writing files found outside the 19

These were found by the same search and also write ADT bytes or build ADT chunk payloads; they are
not in the 19-writer list but are relevant to the consolidation scope.

| File | Lines | Role |
|---|---|---|
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs` | 1729 | Byte-level MCVT/MCNR patch + MH2O synthesis; called by `ContiguousRegionWriter`, `DonorBrushTransfer`, `DevelopmentRefinerApplySupport`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs` | 808 | Byte-level MCCV overwrite/insert + MCNK/MCIN/MHDR offset fixes. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/BlankAdtFactory.cs` | 351 | Builds blank `LkAdtData` (MCNK/MCVT/MCNR/MCCV/MTEX) for `LkAdtWriter`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtAhdrWriter.cs` | 146 | Writes AHDR/DAT-family ADT bytes. |
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalAdtWriter.cs` | 406 | Writes ghost-portal ADT terrain. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/SplitAdtObjWriter.cs` | 184 | Writes split `_obj0` ADT (MDDF/MODF + empty MCNK). |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/RosettaCompanionAdtSynthesizer.cs` | 277 | Synthesizes companion ADT chunks. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | 705 | Builds `LkAdtData` (MCVT/MCNR/MCCV/MCLY/MCAL/liquid) and calls `LkAdtWriter.Build`. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AlphaDonorTransferSupport.cs` | 195 | Calls `AlphaToLkConverter.ConvertTile` + `LkAdtWriter.Build`. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4RestoreUnauthoredSupport.cs` | 953 | Serializes monolithic LK ADTs (MCCV bake, placement convergence). |
