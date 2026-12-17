# Data-Harvesting Tooling Audit & Baseline Single Path

**Date**: 2026-12-17
**Scope**: every path that reads, comprehends, harvests, matches or writes WoW client data in `wow-viewer/` (C# `WowViewer.Core.IO`, the C# tools, the Python `data-harvester`, the zarr donor archive).
**Audit script**: `codebase-audit` skill (`audit_codebase.py`, pruned walk) → `output/tmp/audit/data-harvesting-audit-2026-12-17.json`.
**Operator**: "I don't understand why the fuck we can't just read directly out of the game clients and into an output... audit the fuck out of all the data-harvesting tooling. Figure out the baseline single path for every fucking thing that we care about for reading and writing the files and comprehending things."

> **Consolidation result (2026-12-17, Epic 320):** the three MPQ readers are now one.
> `MpqArchiveCatalog` is the single MPQ implementation; `NativeMpqService` is a thin wrapper over it
> (no parsing of its own); `AlphaArchiveReader` keeps its public API for the viewer but delegates its
> MPQ parsing to `MpqArchiveCatalog.ReadPerAssetFileFromPath`; every tool call site (`inspect`,
> `converter`, `harvest`, `wdl-read`, `wmo-minimap`, `enrich`, `capture`) and
> `NativeValidationWorldSceneAdapter` now route through `IArchiveCatalog`. Evidence:
> `specs/320-epic-archive-layer-consolidation/evidence/consolidation-slice-2026-12-17.md`
> (build 0 errors; 122 archive tests pass; full suite 25 pre-existing unrelated failures).
> Remaining: operator-owned real-client byte-equality run (T011) and viewer smoke (T013).

> **Native client signal path (2026-12-17, Epic 321):** `inspect adt native-paint-dump --client`
> now covers a whole map (no `--tiles` required) and a comma-separated `--map` list, enumerating
> tiles from the map WDT (or probing 64×64 slots) with named skip reasons; the paint-region matcher
> reads the native 64×64 PAINT1 donor field when present (`donor_source = "native"`) and falls back
> to the zarr `alpha_256` (`donor_source = "alpha_256"`), with `donor_source` in the ledger/summary
> and the contact sheet. **Operator runs passed:** 3.0.1 Northrend 736/0, 0.5.3 all maps 1872/0
> (Alpha tiles read from the monolithic alpha WDT via `AlphaWdtReader`, not loose ADTs), dev 466/0;
> T006 parse verify 736/736 + 1872/1872, 0 errors, 0 mismatched maps; T011 native-vs-native re-run
> with a same-coordinate preference (dev `2_0` → Azeroth `2_0`, not `31_49`). **T012 direct
> client → output path landed:** `inspect development-direct-remix` writes a valid LK ADT from the
> client MPQ + native PAINT1 with no zarr fine read (9 synthetic tests). Evidence:
> `specs/321-epic-native-client-signal-path/evidence/{implementation-slice-2026-12-17,alpha-wdt-fix-2026-12-17,dump-verify,native-match,direct-path}.md`.
> Remaining: operator-owned T013 bounded real-client run + T014 viewer smoke.

> **ADT writer consolidation (2026-12-17, Epic 322):** the 19-writer inventory is recorded
> (`specs/322-epic-adt-writer-consolidation/evidence/writer-inventory.md`); `LkAdtWriter` gained the
> ADR 319 `RelocateMcnkPositions` hook and the byte-preserving mode (`BuildBytePreserving`/
> `WriteBytePreserving`); `DevelopmentChunkStitchSupport` and `DevelopmentDonorTileTransferSupport`
> now write through the base writer; the other 7 adapters were audited and are already thin; the
> adapter contract test (`AdtWriterAdapterTests`) asserts no raw chunk byte logic. Evidence:
> `specs/322-epic-adt-writer-consolidation/evidence/foundations-2026-12-17.md` and
> `evidence/adapters-2026-12-17.md` (build 0 errors; 2 adapter + 6 byte-equality + 16 stitch tests
> pass). Remaining: operator-owned byte-equality run (T012), `adt validate` (T013), viewer smoke
> (T014).
>
> **Harvest path consolidation (2026-12-17, Epic 323):** the 5 harvest paths are inventoried
> (`specs/323-epic-harvest-path-consolidation/evidence/harvest-inventory.md`); the single harvest
> path is `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr
> (`quickstart.md` corrected to the real CLI flags: `--out-frames`, `finalize --build-id`,
> `verify --rev-id`); the legacy `harvest` NPZ/stream paths (`harvest-tile`, `harvest-map`,
> `harvest-map-mpq`, `extract-unified`, `harvest-stream`) carry a deprecation notice naming the
> replacement and the removal condition (`evidence/deprecation.md`); the v50/v60 consumers' signal
> needs are mapped to the zarr archive with the `mddf`/`modf` gap named (`evidence/consumer-map.md`);
> the zarr v3 layout + address grammar contract is verified against the code
> (`contracts/zarr-address.md`) and linked from `DonorZarrArray`/`DonorArchiveAddress` and
> `plainfile.py`/`contracts.py`; the verify path now catches an incomplete or corrupt revision
> (`verify.py` + `tests/v316/test_verify.py`); the contract test asserts the C# and Python readers
> agree (`tests/v316/test_contract.py` + `DonorArchiveContractTests.cs`). The original tile's chunks
> predate the 3.0.1 tile by about 10 years; the native 64×64 paint (PAINT1) and the original chunk
> bytes are kept, not replaced by the downsampled zarr `alpha_256`. Remaining: operator-owned T006
> bounded D316 → zarr end-to-end run and viewer smoke.

---

## 0. TL;DR

**We can read directly out of the game clients, and we already do.** The C# `IArchiveCatalog` (`MpqArchiveCatalog` / `NativeMpqService` for MPQ, `CascStorage` for CASC) reads the client archives at full speed, and the C# readers (`LkAdtReader`, `AlphaWdtReader`, `WdlSummaryReader`, `BlpRgbReader`, `DbcReader`, `M2Reader`, `WmoRootReader`, `Pm4Reader`, `WlFileReader`, `LitReader`) comprehend them. The C# writers (`LkAdtWriter`, `AlphaWdtWriter`, `WdlWriter`, `Blp2Writer`, …) write them back.

**The stupidity is not the C# path. It is the detours around it:**

1. **Three MPQ readers** (`MpqArchiveCatalog` 1,416 lines, `NativeMpqService` 740 lines, `AlphaArchiveReader` 488 lines) instead of one `IArchiveCatalog`.
2. **Five harvest paths** (`harvest` tool NPZ/stream, `inspect donor-archive-export` D316 → zarr, `inspect adt native-paint-dump` PAINT1, `inspect adt chunk-dump`/`alpha-dump`/`mcvt-dump`/`mccv-dump` binaries) instead of one.
3. **The zarr detour**: the matching tooling reads the zarr archive's **downsampled 16×16 `alpha_256`** instead of the native 64×64 MCAL from the MPQ. The native paint dump (`adt native-paint-dump --client`) reads the MPQ directly, but only 20 donor tiles were dumped.
4. **The Python re-implementation**: `plainfile.py` mirrors `DonorZarrArray`, `contracts.py` mirrors `DonorArchiveAddress`, `pastes.py` re-implements chunk signature extraction. The C# side is the source of truth for file parsing; the Python side is for matching/ML.
5. **The ADT writer sprawl**: `LkAdtWriter`, `AdtTerrainWriter`, `ContiguousRegionWriter`, `AlphaWdtWriter`, `AlphaToLkConverter`, `LkToAlphaConverter`, `CataclysmSplitToLkConverter`, `DatToLkAdtConverter`, `DonorBrushTransfer`, `DonorBrushTextureTransfer`, `DevelopmentChunkStitchSupport`, `DevelopmentRebuildSupport`, `DevelopmentRefinerApplySupport`, `DevelopmentMergeSupport`, `DevelopmentDonorTileTransferSupport`, `DevelopmentWholeTileReconstructSupport`, `DevelopmentSwathReconstructSupport` — 17 writers for one ADT format.

**The baseline single path** (section 1) is:

```
Client root (MPQ/CASC) → IArchiveCatalog → typed reader → typed model → typed writer → output
```

The zarr archive is a **derived index** for fast search, not the source of truth. The matching tooling should read the **native** data directly from the client MPQ via the C# `IArchiveCatalog` (a C# dump or a C# matcher), not the downsampled zarr.

---

## 1. The baseline single path

### 1.1 The canonical pipeline

```mermaid
flowchart LR
    subgraph CLIENT["Game client (read-only)"]
        MPQ["MPQ archives<br/>Data/*.mpq"]
        CASC["CASC storage<br/>Data/data"]
    end

    subgraph ARCHIVE["Archive layer (C#)"]
        CAT["IArchiveCatalog<br/>MpqArchiveCatalog / NativeMpqService<br/>CascStorage"]
    end

    subgraph READ["Typed readers (C#)"]
        ADT["LkAdtReader / AlphaWdtReader<br/>CataclysmSplitToLkConverter"]
        WDT["AlphaWdtReader / WdtSummaryReader"]
        WDL["WdlSummaryReader"]
        BLP["BlpRgbReader"]
        DBC["DbcReader / DbcTableLoader"]
        M2["M2Reader / MdxReader"]
        WMO["WmoRootReader / WmoGroupReader"]
        PM4["Pm4Reader"]
        WL["WlFileReader"]
        LIT["LitReader"]
    end

    subgraph MODEL["Typed models (C#)"]
        M["LkAdtData / AlphaWdtData / WdlData<br/>BlpImage / DbcTable / M2Model / WmoRoot<br/>Pm4File / WlFileDocument / LitFile"]
    end

    subgraph WRITE["Typed writers (C#)"]
        WADT["LkAdtWriter / AdtTerrainWriter<br/>ContiguousRegionWriter"]
        WWDT["AlphaWdtWriter / LkWdtWriter"]
        WWDL["WdlWriter"]
        WBLP["Blp2Writer"]
        WCONV["AlphaToLkConverter / LkToAlphaConverter<br/>WmoV14ToV17Converter / M2ToMdxCommand"]
    end

    subgraph OUT["Output"]
        O["ADT / WDT / WDL / BLP / M2 / WMO / PM4 / WL* / LIT"]
    end

    MPQ --> CAT
    CASC --> CAT
    CAT --> ADT & WDT & WDL & BLP & DBC & M2 & WMO & PM4 & WL & LIT
    ADT & WDT & WDL & BLP & DBC & M2 & WMO & PM4 & WL & LIT --> M
    M --> WADT & WWDT & WWDL & WBLP & WCONV
    WADT & WWDT & WWDL & WBLP & WCONV --> O
```

**The rule**: a file is read once, through `IArchiveCatalog`, into a typed model; it is written once, through a typed writer. No Python parses ADT/WDT/WDL/M2/WMO/PM4 bytes. No second MPQ reader. No second ADT writer.

### 1.2 The data-type matrix (the baseline single path per type)

| Data type | Read from client | Comprehend (C#) | Write (C#) | CLI verb | Status |
|---|---|---|---|---|---|
| **ADT (LK v18)** | `IArchiveCatalog.ReadFile("World\\Maps\\<map>\\<map>_<x>_<y>.adt")` | `LkAdtReader` | `LkAdtWriter` | `inspect adt validate` / `inspect adt render` | **baseline** |
| **ADT (Alpha)** | same | `AlphaWdtReader` + `AlphaToLkConverter` | `AlphaWdtWriter` / `LkAdtWriter` | `converter convert-alpha-to-lk` | **baseline** |
| **ADT (Cata split)** | same (`_tex0`/`_obj0`) | `CataclysmSplitToLkConverter` | `LkAdtWriter` | `converter convert-split-adt-to-lk` | **baseline** |
| **ADT (DAT v23)** | `IArchiveCatalog.ReadFile("...dat")` | `DatToLkAdtConverter` | `LkAdtWriter` | `converter` (DAT path) | **baseline** |
| **WDT** | `IArchiveCatalog.ReadFile("World\\Maps\\<map>\\<map>.wdt")` | `AlphaWdtReader` / `WdtSummaryReader` | `AlphaWdtWriter` / `LkWdtWriter` | `inspect map inspect` | **baseline** |
| **WDL** | `IArchiveCatalog.ReadFile("World\\Maps\\<map>\\<map>.wdl")` | `WdlSummaryReader` | `WdlWriter` | `wdl-read read` / `wdl-read synth` | **baseline** |
| **BLP (minimap)** | `IArchiveCatalog.ReadFile("World\\Textures\\Minimap\\...")` | `BlpRgbReader` | `Blp2Writer` | `converter extract-minimap-tiles` | **baseline** |
| **DBC** | `IArchiveCatalog.ReadFile("DBFilesClient\\...")` | `DbcReader` / `DbcTableLoader` | — (read-only) | `inspect dbc dump` | **baseline** |
| **M2** | `IArchiveCatalog.ReadFile("...m2")` | `M2Reader` | `M2ToMdxCommand` | `inspect m2 inspect` | **baseline** |
| **MDX** | `IArchiveCatalog.ReadFile("...mdx")` | `MdxReader` | `MdxToM2Command` | `inspect mdx inspect` | **baseline** |
| **WMO** | `IArchiveCatalog.ReadFile("...wmo")` | `WmoRootReader` / `WmoGroupReader` | `WmoV14ToV17Converter` / `WmoV17ToV14Converter` | `inspect wmo inspect` | **baseline** |
| **PM4** | `IArchiveCatalog.ReadFile("...pm4")` | `Pm4Reader` | — (read-only) | `inspect pm4 inspect` | **baseline** |
| **WL\*** | `IArchiveCatalog.ReadFile("...wlw/.wlm/.wll")` | `WlFileReader` | `WlFileWriter` | `inspect` (WL path) | **baseline** |
| **LIT** | `IArchiveCatalog.ReadFile("...lit")` | `LitReader` | — (read-only) | `inspect lit inspect` | **baseline** |
| **Native paint (MCAL 64×64)** | `IArchiveCatalog.ReadFile("...adt")` | `AdtNativePaintDumpSupport` | — (dump) | `inspect adt native-paint-dump --client` | **baseline, but only 20 donor tiles dumped** |
| **Chunk heights (MCVT)** | `IArchiveCatalog.ReadFile("...adt")` | `AdtChunkDumpSupport` | — (dump) | `inspect adt chunk-dump` | **baseline** |
| **Alpha 16×16** | `IArchiveCatalog.ReadFile("...adt")` | `AdtAlphaDumpSupport` | — (dump) | `inspect adt alpha-dump` | **baseline** |
| **MCCV** | `IArchiveCatalog.ReadFile("...adt")` | `AdtMccvDumpSupport` | — (dump) | `inspect adt mccv-dump` | **baseline** |
| **Donor archive (derived)** | — | `DonorArchiveReader` (zarr) | — | `v316_dataset.py fetch/query` | **derived index, not source of truth** |

---

## 2. What exists today (the inventory)

### 2.1 C# archive readers (the duplication)

```mermaid
flowchart TB
    subgraph MPQ["MPQ readers (3)"]
        A["MpqArchiveCatalog<br/>1,416 lines<br/>listfile + hash + block + zlib/bzip2 + encryption"]
        B["NativeMpqService<br/>740 lines<br/>listfile + hash + block + zlib/bzip2 + implode"]
        C["AlphaArchiveReader<br/>488 lines<br/>static, primary-block scan for WDT/WDL"]
    end
    subgraph CASC["CASC readers (2)"]
        D["CascStorage<br/>332 lines<br/>TACTSharp + LocalCascArchiveReader"]
        E["LocalCascArchiveReader<br/>cached-handle local reads"]
    end
    subgraph IFACE["Interface"]
        F["IArchiveCatalog : IArchiveReader<br/>ReadFile / FileExists / LoadArchives / LoadListfile"]
    end
    A --> F
    B --> F
    D --> F
    C -. "static, not IArchiveCatalog" .-> F
    E --> D
```

**Finding**: `MpqArchiveCatalog` and `NativeMpqService` both implement `IArchiveCatalog` and both re-implement the MPQ hash table, block table, crypt table, zlib/bzip2 decompression and encryption. `AlphaArchiveReader` is a third static MPQ reader that scans the block table for WDT/WDL magic. The `inspect` tool uses `MpqArchiveCatalog` (via `OpenClientCatalog`), `wdl-read` and `development-donor-tile-transfer` use `NativeMpqService`, and `AlphaWdtReader` uses `AlphaArchiveReader`. **One `IArchiveCatalog` implementation should serve all three.**

### 2.2 C# map readers/writers (the sprawl)

```mermaid
flowchart LR
    subgraph READERS["ADT/WDT/WDL readers"]
        R1["LkAdtReader (655)"]
        R2["AlphaWdtReader (1,024)"]
        R3["WdtSummaryReader"]
        R4["WdlSummaryReader (221)"]
        R5["CataclysmSplitToLkConverter"]
        R6["DatToLkAdtConverter"]
        R7["MopAdtChunkParser"]
    end
    subgraph WRITERS["ADT/WDT/WDL writers (17)"]
        W1["LkAdtWriter (721)"]
        W2["AdtTerrainWriter"]
        W3["ContiguousRegionWriter"]
        W4["AlphaWdtWriter (1,451)"]
        W5["LkWdtWriter"]
        W6["WdlWriter (227)"]
        W7["AlphaToLkConverter"]
        W8["LkToAlphaConverter"]
        W9["CataclysmSplitToLkConverter"]
        W10["DatToLkAdtConverter"]
        W11["DonorBrushTransfer"]
        W12["DonorBrushTextureTransfer"]
        W13["DevelopmentChunkStitchSupport (952)"]
        W14["DevelopmentRebuildSupport"]
        W15["DevelopmentRefinerApplySupport"]
        W16["DevelopmentMergeSupport"]
        W17["DevelopmentDonorTileTransferSupport (279)"]
        W18["DevelopmentWholeTileReconstructSupport"]
        W19["DevelopmentSwathReconstructSupport"]
    end
    R1 & R2 & R3 & R4 & R5 & R6 & R7 --> W1 & W2 & W3 & W4 & W5 & W6 & W7 & W8 & W9 & W10 & W11 & W12 & W13 & W14 & W15 & W16 & W17 & W18 & W19
```

**Finding**: the *readers* are mostly clean (`LkAdtReader`, `AlphaWdtReader`, `WdlSummaryReader`). The *writers* are 19 different code paths, each re-implementing the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic. The proven base is `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter`; the rest are spec-specific wrappers that should be thin adapters over the base, not independent writers.

### 2.3 C# tools and commands

| Tool | Commands (count) | Role |
|---|---|---|
| `inspect` | ~100 | `adt` (validate, mcvt-dump, chunk-dump, mccv-dump, alpha-dump, native-paint-dump, lighting-match, wdl, render, terrain-shading, liquid-*), `archive`, `casc`, `blp`, `m2`, `mdx`, `wmo`, `pm4` (~60), `dbc`, `map`, `lit`, `light`, `audio`, `wtf`, `assets`, `donor-archive-export`, `donor-archive-transfer`, `development-*` (12), `brush-*` (6), `merge-unified`, `build-mixed-base`, `verify-g3/g4`, `export-unified-map`, `write-lineage`, `restore-unauthored`, `rosetta-*` |
| `converter` | ~30 | `convert-alpha-to-lk`, `convert-split-adt-to-lk`, `convert-lk-to-alpha`, `extract-minimap-tiles`, `convert-wmo-v17-to-v14`, `convert-wmo-v14-to-v17`, `convert-m2-to-mdx`, `convert-mdx-to-m2`, `validate-roundtrip`, `dataset-*` (7), `ml-*` (6), `terrain-*` (3), `mine-v10-*` (7) |
| `harvest` | ~20 | `harvest-tile`, `harvest-map`, `harvest-map-mpq`, `harvest-stream`, `synthetic-minimap`, `dump-dat`, `sun-diagnostic`, `control-corpus`, `inspect-minimap-blp`, `extract-unified`, `discover-maps`, `extract-holes`, `extract-tilesets`, `split-minimap-image`, `relief-to-map`, `dump-texture-names`, `capture-objects`, `curate` |
| `wdl-read` | 2 | `read` (WDL → NPZ), `synth` (terrain → WDL lattice) |
| `capture`, `enrich`, `population`, `mask-validate`, `validation-capture`, `wmo-minimap` | — | capture / enrichment / population / validation / WMO minimap |

### 2.4 Python harvester

| Package | Role | Reads | Writes |
|---|---|---|---|
| `v316` | Spec 316 donor archive | D316 frames (from C# `donor-archive-export`) | zarr archive (`output/zarr/donor-archive`) |
| `v317` | Spec 317 development rebuild | zarr, NPZ, ComfyUI | height NPZ, ledgers |
| `v318` | Spec 318 WDL refiner | zarr, NPZ, minimaps | corpus, model, ledgers |
| `v319` | Spec 319 northrend remix | PAINT1 dumps, zarr `alpha_256`, chunk-dump, alpha-dump | ledgers, stitch plan, contact sheets |
| `v60` | WDL refiner / mesh refiner | zarr, NPZ | NPZ |
| `v50`, `v23`, `v24`, `v25`, `spec102`–`spec121` | models / experiments | zarr, NPZ | NPZ, models |

**Finding**: the Python harvester is a *consumer* of C# dumps and the zarr archive. It never parses ADT/WDT/WDL bytes (good). But it re-implements the zarr reader (`plainfile.py`), the address grammar (`contracts.py`), and the chunk signature extraction (`pastes.py`), duplicating the C# `DonorZarrArray` / `DonorArchiveAddress`.

### 2.5 The zarr archive

```mermaid
flowchart LR
    subgraph REVS["5 revisions"]
        R1["3_3_5<br/>1 tile"]
        R2["0_5_3_3368<br/>1,872 tiles<br/>alpha_256 1,214 · height_257 1,863<br/>minimap_rgb 1,758 · normal_xyz 1,872"]
        R3["2_0_0_5610<br/>3,384 tiles<br/>alpha_256 2,292 · mcvt/mcnr 3,384"]
        R4["3_0_1_8303<br/>4,745 tiles<br/>alpha_256 3,218 (Northrend 736)<br/>mcvt/mcnr 4,745 · mccv_rgb 752"]
        R5["3_0_1_8334<br/>4,745 tiles<br/>same as 8303"]
    end
    subgraph FILES["Archive files"]
        CAT["catalog.parquet (424 MB)"]
        REV["revisions.parquet"]
        PASTES["pastes/ · pastes-alpha/ · pastes-alpha-0_5_3/ · pastes-alpha-3_0_1/"]
    end
    R1 & R2 & R3 & R4 & R5 --> CAT
    R1 & R2 & R3 & R4 & R5 --> REV
    R1 & R2 & R3 & R4 & R5 --> PASTES
```

**Finding**: the zarr archive is a **derived index** built from D316 frames. It stores `alpha_256` at **16×16 per chunk** (downsampled from the native 64×64 MCAL), `mcvt` at 145 floats per chunk, `mcnr` at 448 bytes per chunk, `height_257` at 257×257, `minimap_rgb` at 256×256. It is fast to query but **lossy** for the native paint. The native 64×64 paint is only in the PAINT1 dumps (20 donor tiles) and the client MPQs.

---

## 3. The current paths

### 3.1 The harvest path (client → zarr)

```mermaid
sequenceDiagram
    participant C as Client MPQ/CASC
    participant X as C# inspect donor-archive-export
    participant F as D316 frames
    participant P as Python v316_dataset.py build
    participant Z as zarr archive

    C->>X: IArchiveCatalog.ReadFile(ADT/WDT/WDL/BLP/PM4)
    X->>X: LkAdtReader / AlphaWdtReader / BlpRgbReader / Pm4Reader
    X->>F: D316 frames (33 required kinds + absent reasons)
    F->>P: read_frames()
    P->>Z: DonorArchiveStore.write_frame()
    P->>Z: finalize revision
    Z->>Z: catalog.parquet + signals/<map>/<kind>
```

**The detour**: the client MPQ is read by C#, written to D316 frames, read by Python, written to zarr, then read by Python again for matching. The zarr `alpha_256` is downsampled 16×16. The native 64×64 paint is lost.

### 3.2 The matching path (zarr → ledger)

```mermaid
sequenceDiagram
    participant Z as zarr archive
    participant P as Python v319 paint_regions
    participant D as dev-native-paint (PAINT1)
    participant L as paint-region-ledger

    D->>P: load_native_paint() (dev 64×64)
    Z->>P: alpha_256 (donor 16×16)
    P->>P: discover_paint_regions() (dev)
    P->>P: build_donor_coarse_index() (donor 16×16)
    P->>P: match_region() (coarse + masked verify)
    P->>L: paint-region-ledger.parquet
```

**The detour**: the donor side is the **downsampled 16×16 `alpha_256`**, not the native 64×64 MCAL. The dev side is the native 64×64 PAINT1 dump. The comparison is native-vs-downsampled, which is why the contact sheet's donor field is blocky. The native 64×64 donor paint is only in the 20 PAINT1 dumps.

### 3.3 The patching path (plan → ADT)

```mermaid
sequenceDiagram
    participant L as ledger / plan
    participant P as Python v319 stitch
    participant X as C# development-chunk-stitch
    participant Z as zarr archive
    participant C as Client MPQ
    participant O as output ADT

    L->>P: build_stitch_plan()
    P->>X: stitch-plan.json
    X->>Z: DonorArchiveReader (mcvt/mcnr/alpha/layers/mccv/liquid)
    X->>C: (byte-copy mode) NativeMpqService.ReadFile(ADT)
    X->>O: LkAdtWriter / ContiguousRegionWriter
```

**The detour**: the chunk-stitch mode reads the zarr archive (downsampled `alpha_256`, `mcvt`, `mcnr`), not the native ADT from the MPQ. The byte-copy mode reads the MPQ directly (good). The two modes use different sources for the same data.

---

## 4. The duplication and detours (the findings)

### 4.1 Three MPQ readers

| Reader | Lines | Used by | Implements `IArchiveCatalog`? |
|---|---:|---|---|
| `MpqArchiveCatalog` | 1,416 | `inspect` (`OpenClientCatalog`), `donor-archive-export`, `native-paint-dump --client` | yes |
| `NativeMpqService` | 740 | `wdl-read`, `development-donor-tile-transfer`, `harvest` | yes |
| `AlphaArchiveReader` | 488 | `AlphaWdtReader` | no (static) |
| `CascStorage` + `LocalCascArchiveReader` | 332 + — | `inspect casc`, `harvest` | yes |

**Finding**: three MPQ readers, two of which implement the same interface. The `AlphaArchiveReader` is a static one-off for alpha WDT/WDL. **One `IArchiveCatalog` implementation should serve all three.**

**Resolved 2026-12-17 (Epic 320):** `MpqArchiveCatalog` is the single MPQ implementation;
`NativeMpqService` is a thin wrapper; `AlphaArchiveReader` delegates to
`MpqArchiveCatalog.ReadPerAssetFileFromPath`; all tool call sites route through `IArchiveCatalog`.
See `specs/320-epic-archive-layer-consolidation/evidence/consolidation-slice-2026-12-17.md`.

### 4.2 Five harvest paths

| Path | Command | Output | Consumer |
|---|---|---|---|
| NPZ per tile | `harvest harvest-map-mpq` / `harvest-map` / `harvest-tile` | `<map>_<x>_<y>_harvest.npz` | v50/v60 models |
| Binary stream | `harvest harvest-stream` | binary stream | v50/v60 models |
| D316 frames | `inspect donor-archive-export` | `.d316` | `v316_dataset.py build` → zarr |
| PAINT1 | `inspect adt native-paint-dump` | `*_paint.bin` | v319 paint-region matcher |
| Chunk/alpha/mcvt/mccv dumps | `inspect adt chunk-dump` / `alpha-dump` / `mcvt-dump` / `mccv-dump` | `*_chunkdump.bin` / `*_alpha.bin` / … | v317/v318/v319 |

**Finding**: five harvest paths, each with its own format and its own reader. The D316 → zarr path is the most complete (33 required kinds, absent reasons, provenance). The PAINT1 path is the only one that preserves the native 64×64 paint. The NPZ/stream paths are legacy (v50/v60).

**Resolved 2026-12-17 (Epic 323):** the D316 → zarr path is the single harvest path; the legacy `harvest` NPZ/stream paths carry a deprecation notice naming the replacement and the removal condition (deprecated, not deleted); PAINT1 and the chunk/alpha/mcvt/mccv dumps stay as diagnostic/native-resolution dumps. Evidence: `specs/323-epic-harvest-path-consolidation/evidence/harvest-inventory.md`, `evidence/consumer-map.md`, `evidence/deprecation.md`.

### 4.3 The zarr detour

- The zarr `alpha_256` is **16×16 per chunk** (downsampled from the native 64×64 MCAL). The native paint is lost.
- The zarr `mcvt` is 145 floats per chunk (the native MCVT). The zarr `mcnr` is 448 bytes per chunk (the native MCNR). These are lossless.
- The zarr `height_257` is 257×257 (0.5.3 only). The zarr `minimap_rgb` is 256×256 (0.5.3 only).
- The zarr `mddf`/`modf` signals read 0 for all donors (a signal gap, T063 finding). The object placements are only in the ADT bytes.

**Finding**: the zarr archive is a **lossy derived index**. It is fine for coarse search, but the native 64×64 paint and the object placements must come from the client MPQ (or a native dump).

**Resolved 2026-12-17 (Epic 321):** the paint-region matcher now reads the native 64×64 PAINT1 donor field when a dump exists (`donor_source = "native"`) and falls back to `alpha_256` otherwise; the dump command covers whole maps / map lists. See `specs/321-epic-native-client-signal-path/evidence/implementation-slice-2026-12-17.md`.

### 4.4 The Python re-implementation

| Python | Mirrors C# | Finding |
|---|---|---|
| `v316/plainfile.py` (`PlainZarrArray`) | `DonorZarrArray` | duplicate zarr reader |
| `v316/contracts.py` (address grammar) | `DonorArchiveAddress` | duplicate address grammar |
| `v316/pastes.py` (chunk signatures) | — | Python-only signature extraction (fine, it is matching logic) |
| `v316/stream.py` (D316 frames) | `DonorArchiveExportSupport` (writer) | Python reader, C# writer (fine, it is the wire format) |

**Finding**: the zarr reader and the address grammar are duplicated in C# and Python. The C# side is the source of truth for file parsing; the Python side is for matching/ML. The duplication is small but should be documented as a contract (the zarr v3 layout and the address grammar are the contract).

**Resolved 2026-12-17 (Epic 323):** the zarr v3 layout and the address grammar are documented as the C#/Python contract (`specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md`); `DonorZarrArray`/`DonorArchiveAddress` and `plainfile.py`/`contracts.py` reference it; `tests/v316/test_contract.py` + `DonorArchiveContractTests.cs` assert the two readers agree.

### 4.5 The ADT writer sprawl

19 writers for one ADT format. The proven base is `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter`. The spec-specific writers (`DevelopmentChunkStitchSupport`, `DevelopmentRebuildSupport`, `DevelopmentRefinerApplySupport`, `DevelopmentMergeSupport`, `DevelopmentDonorTileTransferSupport`, `DevelopmentWholeTileReconstructSupport`, `DevelopmentSwathReconstructSupport`, `DonorBrushTransfer`, `DonorBrushTextureTransfer`) each re-implement the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic.

**Finding**: the writers should be thin adapters over the base writer, not independent implementations. The base writer is the single path.

**Resolved 2026-12-17 (Epic 322):** `LkAdtWriter` is the base with the ADR 319 relocation hook and byte-preserving mode; the 9 spec-specific adapters are thin (2 migrated, 7 already thin); `AdtWriterAdapterTests` enforces the contract. See `specs/322-epic-adt-writer-consolidation/evidence/adapters-2026-12-17.md`.

---

## 5. The gaps

| Gap | Evidence | Impact |
|---|---|---|
| Native 64×64 donor paint is only dumped for 20 tiles | `output/tmp/v319/donor-301-native-wide` (20 files) | the paint-region matcher compares native dev vs downsampled donor |
| The zarr `alpha_256` is 16×16 (lossy) | `alpha_256` shape `[64,64,256,256,4]` | the native paint is lost in the zarr |
| The zarr `mddf`/`modf` signals read 0 | T063 finding | object placements only in the ADT bytes |
| Three MPQ readers | `MpqArchiveCatalog`, `NativeMpqService`, `AlphaArchiveReader` | maintenance, inconsistent behavior |
| Five harvest paths | NPZ, stream, D316, PAINT1, chunk/alpha/mcvt/mccv dumps | format sprawl, duplicate readers |
| 19 ADT writers | `LkAdtWriter` + 18 wrappers | duplicate write logic, drift risk |
| The Python zarr reader / address grammar duplicate the C# | `plainfile.py`, `contracts.py` | contract drift risk |
| The `harvest` tool's NPZ/stream paths are legacy | v50/v60 models | superseded by D316 → zarr; **deprecated 2026-12-17 (Epic 323)** with a named replacement and removal condition |
| The `inspect` tool has ~100 commands | `Program.cs` | discoverability, maintenance |

---

## 6. The recommendation (the baseline single path per data type)

### 6.1 One archive layer

- **Keep** `IArchiveCatalog` as the single interface.
- **Consolidate** `MpqArchiveCatalog` and `NativeMpqService` into one MPQ implementation (the `MpqArchiveCatalog` is the more complete: listfile, hash, block, zlib/bzip2, encryption). `NativeMpqService` becomes a thin alias or is removed.
- **Fold** `AlphaArchiveReader` into the same `IArchiveCatalog` (the alpha WDT/WDL is just a virtual file read).
- **Keep** `CascStorage` as the CASC implementation of `IArchiveCatalog`.

### 6.2 One reader per data type

- **ADT**: `LkAdtReader` (LK v18), `AlphaWdtReader` (Alpha), `CataclysmSplitToLkConverter` (Cata split), `DatToLkAdtConverter` (DAT v23). These are the four era adapters; they are the baseline.
- **WDT**: `AlphaWdtReader` / `WdtSummaryReader`.
- **WDL**: `WdlSummaryReader`.
- **BLP**: `BlpRgbReader`.
- **DBC**: `DbcReader` / `DbcTableLoader`.
- **M2/MDX**: `M2Reader` / `MdxReader`.
- **WMO**: `WmoRootReader` / `WmoGroupReader`.
- **PM4**: `Pm4Reader`.
- **WL\***: `WlFileReader`.
- **LIT**: `LitReader`.

### 6.3 One writer per data type

- **ADT**: `LkAdtWriter` (the base) + `AdtTerrainWriter` (terrain patch) + `ContiguousRegionWriter` (region write). The spec-specific writers become thin adapters that build the `LkAdtData` model and call `LkAdtWriter`.
- **WDT**: `AlphaWdtWriter` / `LkWdtWriter`.
- **WDL**: `WdlWriter`.
- **BLP**: `Blp2Writer`.
- **M2/MDX**: `M2ToMdxCommand` / `MdxToM2Command`.
- **WMO**: `WmoV14ToV17Converter` / `WmoV17ToV14Converter`.
- **WL\***: `WlFileWriter`.

### 6.4 One harvest path (client → derived index)

- **Keep** `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr as the **derived index** path.
- **Add** a native-paint dump for the whole corpus (or the candidate donor maps) via `inspect adt native-paint-dump --client` — the C# MPQ read is fast; the 20-tile dump is the bottleneck.
- **Deprecate** the `harvest` tool's NPZ/stream paths (v50/v60 legacy) once the zarr archive covers the same signals.

### 6.5 One matching path (native, not downsampled)

- The matching tooling should read the **native 64×64 paint** from the client MPQ (via the C# `IArchiveCatalog` + `AdtNativePaintDumpSupport` or a new C# command that dumps the native paint for the whole corpus), not the downsampled zarr `alpha_256`.
- The zarr archive remains the **coarse index** (fast search), and the native paint is the **fine verification**.
- The C# side owns the file parsing; the Python side owns the matching/ML.

### 6.6 The baseline single path (the one sentence)

> **Read the client file once through `IArchiveCatalog`, comprehend it with the era-appropriate C# reader into a typed model, write it with the base C# writer; use the zarr archive only as a derived coarse index, and dump the native signals from the client MPQ for fine matching.**

---

## 7. The audit script output

`codebase-audit` skill (`audit_codebase.py`, pruned walk) on `wow-viewer/` (excluding `output/`, `models/`, `test_data/`, `artifacts/`, `from_cloud/`, `scratch/`, `data/`):

| Kind | Count |
|---|---:|
| module | 4,465 |
| command | 487 |
| gate | 1,437 |
| store | 348 |
| service | 67 |
| dependency | 70 |
| test | 797 |
| gap | 3,023 |

Report: `output/tmp/audit/data-harvesting-audit-2026-12-17.json`.
Wrapper: `output/tmp/audit/run_audit.py` (prunes the huge `output/` zarr tree; the stock script's `rglob` walks it).

**Note**: the 3,023 gaps are the generic "no matching test file" heuristic; the domain-specific gaps are in section 5.

---

## 8. Next steps (bounded, in order)

1. **Consolidate the MPQ readers**: make `MpqArchiveCatalog` the single `IArchiveCatalog` MPQ implementation; route `wdl-read`, `development-donor-tile-transfer`, `harvest` and `AlphaWdtReader` through it; delete `NativeMpqService` and `AlphaArchiveReader` (or make them thin aliases).
2. **Dump the native 64×64 paint for the whole corpus** (or the candidate donor maps: 3.0.1 Northrend + 0.5.3 + 2.0.0) via `inspect adt native-paint-dump --client` — operator-owned MPQ read; prepare the exact command.
3. **Re-run the paint-region matcher** with native 64×64 donor paint (the fine verification becomes native-vs-native).
4. **Collapse the ADT writers**: make the spec-specific writers thin adapters over `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter`.
5. **Deprecate the legacy `harvest` NPZ/stream paths** once the zarr archive covers the same signals.
   **Done 2026-12-17 (Epic 323):** the deprecation notice is in `Program.cs` (stderr + help text) and
   the removal condition is recorded in `specs/323-epic-harvest-path-consolidation/evidence/deprecation.md`;
   the paths stay working until the zarr covers the same signals (the `mddf`/`modf` gap is the named blocker).
6. **Document the zarr v3 layout and the address grammar as the C#/Python contract** (the two duplicated pieces).
   **Done 2026-12-17 (Epic 323):** `specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md`,
   linked from both implementations and covered by the contract test.

No code was changed in this audit; the report is the deliverable. (The consolidation epics 320–323
changed code; their evidence is linked at the top of this report.)
