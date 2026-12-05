# Spec 304 Phase 1 — Foundational Core Models & Reader/Writer Parity Receipt

**Date:** 2026-12-05
**Scope:** `T007`–`T016` (PM4 `MPRR` block parser, WL\* model consolidation + reader/writer, LIT reader/math fixes).
**Operator approval:** Phase 1 approved 2026-12-05 (`§9.1`).

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs` | Added `MprrBlockKind` and `MprrBlock16` (fixed 16-byte quadtree block, classification, leaf/internal accessors). |
| `wow-viewer/src/core/WowViewer.Core.PM4/Research/Pm4MprrAnalyzer.cs` | Replaced `0xFFFF` run slicing with `ParseBlocks` / `ParseFile` and a block-based `AnalyzeDirectory`. |
| `wow-viewer/src/core/WowViewer.Core.PM4/Models/Pm4GeometryStreamModels.cs` | Replaced `Pm4MprrReport` with block/leaf/internal/range-partition metrics. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` | Updated `pm4 mprr` output for the block-based report. |
| `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4PointReferenceProbeTests.cs` | Added `MprrBlock16` classification and real-development block tests. |
| `wow-viewer/src/core/WowViewer.Core/Maps/WlFile.cs` | Canonical `WlFileDocument`, `WlBlockRecord`, `WlWeldLink`, `ToDataWords()`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Liquids/WlFile.cs` | **Deleted** (duplicate model removed). |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlFileReader.cs` | Returns `WlFileDocument`; decodes `Data[0..63]` weld links, `Data[64..79]` padding, and 4/5-byte trailers. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlFileWriter.cs` | **New** byte-accurate writer. |
| `wow-viewer/src/core/WowViewer.Core.IO/Liquids/WlToLiquidConverter.cs` | Migrated to `WlFileDocument` / `WlBlockRecord` / `LiquidType`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlWeldSlotProbe.cs` | Migrated to `WlFileDocument` / `WlBlockRecord` / `WeldLinks` / `TailPadding`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlLiquidRasterizer.cs` | Migrated to `WlFileDocument` / `WlBlockRecord`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs` | Migrated to `WlFileDocument`. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AdtLiquidConvergenceSupport.cs` | Migrated to `WlFileDocument`. |
| `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/Program.cs` | Migrated to `WlFileDocument`. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/WlLiquidLoader.cs` | Uses `WlFileReader` / `WlFileDocument` / `WlBlockRecord`; metadata hash uses `ToDataWords()`. |
| `wow-viewer/tests/WowViewer.Core.Tests/AdtTensorPackLiquidTests.cs` | Migrated to canonical WL\* model. |
| `wow-viewer/tests/WowViewer.Core.Tests/LiquidConvergenceAnalyzerTests.cs` | Added 70/70 byte-exact round-trip and weld-link/trailer tests. |
| `wow-viewer/src/core/WowViewer.Core.IO/Lit/LitProfileReader.cs` | Pre-alpha v2 reads 60-byte header 0 + 64-byte header 1 as two real lights; DataSet 0/1 attached separately. |
| `wow-viewer/src/core/WowViewer.Core.IO/Lit/LitProfileModels.cs` | `IsDefault` accepts `ChunkRadius == 0`; `WorldOuterRadius = max(Radius, Dropoff)`. |
| `wow-viewer/src/core/WowViewer.Core/Lit/LitListEntrySummary.cs` | `OuterRadius = max(LightRadius, LightDropoff)`. |
| `wow-viewer/src/core/WowViewer.Core/Terrain/TerrainLightingMath.cs` | `ComputeFogRange` preserves negative `FogStartScalar` (upper clamp only). |
| `wow-viewer/tests/WowViewer.Core.Tests/LitProfileReaderTests.cs` | Updated v2 fixture; added real `areatest.lit` / `lights.lit` tests. |
| `wow-viewer/tests/WowViewer.Core.Tests/TerrainLightingMathTests.cs` | Added negative `FogStartScalar` test. |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q
# exit 0 — 0 Error(s)

dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --filter "FullyQualifiedName~Pm4PointReferenceProbeTests"
# exit 0 — Passed: 7, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~LiquidConvergenceAnalyzerTests|FullyQualifiedName~LitProfileReaderTests|FullyQualifiedName~TerrainLightingMathTests|FullyQualifiedName~AdtTensorPackLiquidTests"
# exit 0 — Passed: 37, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo
# exit 0 — Passed: 219, Failed: 0

dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4 mprr --input wow-viewer/test_data/development/World/Maps/development
# exit 0 — 502 files with MPRR; 4,287,660 blocks; 3,247,873 leaves; 1,039,787 internal; 76,463 flagged; 0 unclassified
```

Full `WowViewer.Core.Tests` run: **2,014 passed, 21 failed, 1 skipped**. The 21 failures are in untouched subsystems and reference missing external client/scratch paths or pre-existing logic (`EnrichmentStreamFormatTests`, `Wc3AssetExtractionTests`, `WtfLineClassifierTests`, `AdtV23SummaryReaderTests`, `TerrainHoleInvestigationTests`, `WmoRealDataTests`, `LkToAlphaRoundTripTests`). None touch WL\*, LIT, PM4 `MPRR`, or `TerrainLightingMath`.

## 3. Criterion → real-output evidence

| Task / criterion | Real output | Verdict |
|---|---|---|
| **T007** — `MprrBlock16` replaces `0xFFFF` run slicing | `pm4 mprr` on `test_data/development`: `4,287,660` blocks = `3,247,873` leaves + `1,039,787` internal + `76,463` flagged variants + `0` unclassified. | **PASS** |
| **T008** — `100%` ordered `512×512` leaves and `< N_blk` internal pointers | `3,247,873/3,247,873` ordered and inside `0..511`; `4,159,148/4,159,148` internal child pointers valid. Test `MprrBlocks_OnRealDevelopmentChunks_AreOrdered512LeavesAndValidInternalPointers` passes. | **PASS** |
| **T009** — consolidate duplicate `WlFile` models | Duplicate `WowViewer.Core.IO/Liquids/WlFile.cs` deleted; canonical `WlFileDocument` / `WlBlockRecord` / `WlWeldLink` in `WowViewer.Core/Maps/WlFile.cs`; solution builds with `0` errors. | **PASS** |
| **T010** — reader preserves raw fields, weld links, trailers | `WlFileReader_DecodesWeldLinksAndTrailingFooter` passes over all `70` corpus files: `16` links/block, `SubIndex ∈ 0..3`, valid neighbor indices, version 0 and 1/2 trailers present. | **PASS** |
| **T011** — byte-accurate `WlFileWriter` | `WlFileReaderWriter_RoundTripsAllRealWlFilesByteForByte` passes. | **PASS** |
| **T012** — `70/70` byte-exact round-trip + version 0/1/2 | Test asserts `70` files and versions `0` (`3`), `1` (`65`), `2` (`2`); every file byte-identical after read→write. | **PASS** |
| **T013** — LIT `IsDefault`, `FalloffEnd`, pre-alpha second header | `Read_RealAreatestLit_DecodesSecondLocalHeaderAndDataSetOne` passes: 2 lights, header 0 `IsDefault`, header 1 name `"a"` (`Radius 7920`, `Dropoff 12000`), DataSet 1 `9` tracks at `t=1440`, `FB0=12000`, `FB1=0.5`. `Read_RealLightsLit_TreatsDropoffAsOuterFalloffEnd` passes: `56/56` local lights have `Dropoff >= Radius` and `WorldOuterRadius == WorldDropoff`. | **PASS** |
| **T014** — preserve negative `FogStartScalar` | `ComputeFogRange_PreservesNegativeFogStartScalar` passes: `-0.5 → start 3000`, `-2.0 → start 6000` (end `2000`), while `2.0` still clamps to `0`. | **PASS** |
| **T015** — updated LIT/math tests | Focused suite `37/37` passes. | **PASS** |
| **T016** — Phase 1 receipt | This document. | **PASS** |

## 4. Notes and deviations

- `WlFileDocument.Block2Entries` is retained for the documented trailing block2 shape, but the measured corpus has `Block2Count == 0` in all `70` files. Unexpected trailing bytes are preserved verbatim in `Block2RawTail` so round-trip fidelity is not lost.
- `WlFileDocument` keeps `WlFileType` (WLW/WLM/WLQ/WLL) rather than introducing a second `WlFormatKind` enum; this preserves every existing consumer while still consolidating the document/block/weld types.
- `Pm4MprrReport` now reports block/leaf/internal/range-partition metrics. The old run-length fields were removed because the run framing was the bug being fixed.
- No `WorldScene` or `ViewerApp` members were added. No frozen reader or `AlphaWdtWriter.cs` was modified.
