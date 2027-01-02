# wowdev.wiki Drafts

These files are standalone, engine-agnostic format specifications and rendering guides built as deltas over public `wowdev.wiki` pages.

Each draft:

- Cites the baseline `wowdev.wiki` article(s) directly.
- Compares **`wowdev.wiki` assumptions vs. empirically verified / codebase modifications** up front.
- Documents standalone binary layouts, math, and **rendering pipelines** (`WL*`, `LIT`, `PM4`/`PD4`, `DAT`) before listing `wow-viewer`-specific **Reference Implementation Notes** at the end.

Confidence labels used in these drafts:

- **Verified**: backed by shared parser/rasterizer behavior, corpus measurements, or native-client/Ghidra evidence recorded in this repo.
- **Working interpretation**: used by active rendering/reconstruction pipelines and supported by corpus evidence, but not yet proven as the final native semantic name.
- **Open**: observed field or behavior that still needs deeper native or corpus proof.

## Current Drafts

| Draft | Baseline `wowdev.wiki` Page(s) | Scope |
|---|---|---|
| [`alpha-draft.md`](alpha-draft.md) | [Alpha](https://wowdev.wiki/Alpha) · [WDT](https://wowdev.wiki/WDT) · [WMO](https://wowdev.wiki/WMO) · [M2](https://wowdev.wiki/M2) | `0.5.3`–`0.5.5` `MPHD`, `MAIN`, headerless `MCNK` subchunks, `< 15000`B budget, `0x34`B `MCSE`, WMO v14, Alpha MDX, and wiki deltas |
| [`adt-v18-followups.md`](adt-v18-followups.md) | [ADT/v18](https://wowdev.wiki/ADT/v18) · [Alpha](https://wowdev.wiki/Alpha) · [WDT](https://wowdev.wiki/WDT) | `0x10000` 64-bit holes, `MCNK` advance quirks & sparse `MCCV`, split ADTs, `MAID`/`MDID`, `MH2O` LVF, `MCBB`/`MCDD`/WMO `MDDL`, and wiki deltas |
| [`lit-draft.md`](lit-draft.md) | [LIT](https://wowdev.wiki/LIT) · [DB/Light](https://wowdev.wiki/DB/Light) | `v2`/`v83`/`v84`/`v85` binary layout, interleaved AoS color tracks, `1/36` XZY & `FogEnd`, 2880-clock interpolation, local-zone blending, sun/sky/scene shader pipeline, and wiki deltas |
| [`pm4-pd4-draft.md`](pm4-pd4-draft.md) | [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4) | Current PM4/PD4 spec led by the 2026-12-05/06/07 probe findings (adaptive MPRR leaves, controlled `MPRL.PolygonEdgeIndex`, axis-corrected M2/MODF footprint alignment, the 2026-12-07 two-stage generation reconstruction and byte-reversed WMO chunk tags, coverage-gap status), the 2026-12-17 Titi delta (chunk order 502/502, MSVI/MSLK windows, MSUR `0x1C` = WMO MODF height, MSLK flag medians, MPRL position rule, MPRR steep/cover rules, MSHD `a`/`b`/`c` lead, *Ruled out* register), and the 2027-01-01 Titi alignment (`MVER 0x3010` in PM4 / `0x30` in PD4, `PATHCELL_FLAGS` bit semantics `0x01`/`0x02`/`0x04`/`0x08`/`0x10`/`0x20`, `SMPathRef` `u30+u2`, MSLK link-flag bit rules, PD4 chunk order; [receipt](../specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md)), the M2 placement reconstruction section, and the full overlay/compound rendering guide; paired with [`pm4-data-relationships.md`](pm4-data-relationships.md) and [PM4 Format Reference](../research/pm4-format-reference.md) |
| [`wl-draft.md`](wl-draft.md) | [WLW](https://wowdev.wiki/WLW) · [WLM](https://wowdev.wiki/WLM) · [WLQ](https://wowdev.wiki/WLQ) | `WLW`/`WLM`/`WLL`/`WLQ` binary spec, reverse `4×4` vertex grid, wiki deltas, coordinate alignment, 257×257 rasterization, `MCLQ`/`MH2O` conversion, and OpenGL rendering pipeline |
| [`dat-draft.md`](dat-draft.md) | [ADT/v22](https://wowdev.wiki/ADT/v22) · [ADT/v23](https://wowdev.wiki/ADT/v23) · [ADT/v18](https://wowdev.wiki/ADT/v18) | Generalized DAT `v22`/`v23`/`v26` spec, wiki deltas, `÷ 36` `AVTX`/`ANRM`/`ACVT` mesh pipeline, `AMAP` blend-weight→alpha math, and `ACDO` chunk-mean placement |
| [`dat-v26.wiki`](dat-v26.wiki) | [ADT/v22](https://wowdev.wiki/ADT/v22) · [ADT/v23](https://wowdev.wiki/ADT/v23) | Ready-to-paste MediaWiki page for DAT v26 (`wow_classic_beta` `1.60.1.69876`, backed by `specs/archived/237-adt-v26-terrain/evidence/`) |

## Other Formats Implemented in `WowViewer.Core.IO` / `WowViewer.Core.PM4`

| Format Family | Baseline `wowdev.wiki` | Canonical Repo Readers / Writers |
|---|---|---|
| **WDT (`MPHD`, `MAIN`, `MAID`)** | [WDT](https://wowdev.wiki/WDT) | `wow-viewer/src/core/WowViewer.Core.IO/Maps/WdtSummaryReader.cs`, `WdtTileIndexReader.cs`, `LkWdtWriter.cs`, `Casc/CascArchiveCatalog.cs` |
| **WDL (`MVER`, `MAOF`, `MARE`, `MAHO`)** | [WDL](https://wowdev.wiki/WDL) | `wow-viewer/src/core/WowViewer.Core.IO/Maps/WdlSummaryReader.cs`, `WdlWriter.cs` |
| **WL\* (`WLW`, `WLM`, `WLL`, `WLQ`)** | [WLW](https://wowdev.wiki/WLW) · [WLM](https://wowdev.wiki/WLM) · [WLQ](https://wowdev.wiki/WLQ) | `wow-viewer/src/core/WowViewer.Core/Maps/WlFile.cs` (canonical model), `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlFileReader.cs`, `Maps/WlFileWriter.cs`, `Maps/WlLiquidRasterizer.cs`, `Liquids/WlToLiquidConverter.cs` |
| **PHYS (5.0.1+ `.phys` physics)** | [M2/.phys](https://wowdev.wiki/M2/.phys) | `wow-viewer/src/core/WowViewer.Core.IO/Phys/PhysReader.cs` |
| **PM4 / PD4** | [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4) | `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs`, `Pd4ResearchReader.cs`, `Pm4BinaryWriter.cs` |
| **M2 / MDX / SKIN (`MDLX`, `1.0`–`12.x`)** | [M2](https://wowdev.wiki/M2) · [MDX](https://wowdev.wiki/MDX) | `wow-viewer/src/core/WowViewer.Core.IO/M2Chunked/M2ModelReaderDispatcher.cs`, `M2Era100/M2Era100ModelReader.cs`, `M2Era1121/M2Era1121ModelReader.cs`, `M2/M2ModelReader.cs`, `M2/M2SkinReader.cs`, `Mdx/MdxFile.cs` |
| **WMO (`v14`–`v17+`)** | [WMO](https://wowdev.wiki/WMO) | `wow-viewer/src/core/WowViewer.Core.IO/Wmo/WmoSummaryReader.cs`, `WmoGroupSummaryReader.cs`, `Converters/WmoV14ToV17Converter.cs`, `WmoV17ToV14Converter.cs` |
| **BLP (`BLP0`, `BLP1`, `BLP2`)** | [BLP](https://wowdev.wiki/BLP) | `wow-viewer/src/core/WowViewer.Core.IO/Blp/BlpSummaryReader.cs`, `Blp2Writer.cs`, `Wc3/Wc3Blp0Decoder.cs` |
| **DBC / DB2 (`WDBC`, `WDB2`, `WDC*`)** | [DBC](https://wowdev.wiki/DBC) · [WDC3](https://wowdev.wiki/WDC3) | `wow-viewer/src/core/WowViewer.Core.IO/Dbc/DbcReader.cs`, `DbcTableLoader.cs`, `Files/DbClientFileReader.cs` |
| **MPQ & CASC Archives** | [MPQ](https://wowdev.wiki/MPQ) · [CASC](https://wowdev.wiki/CASC) | `wow-viewer/src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs`, `AlphaArchiveReader.cs`, `Casc/CascStorage.cs` |
