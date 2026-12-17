# Epic 320 — Consolidation slice (T002, T004, T006–T010, T012, T014–T015) — 2026-12-17

## Files changed

### Tests (T002, T004)
- **New** `wow-viewer/tests/WowViewer.Core.Tests/ArchiveByteEqualityTests.cs` (T002): bounded
  real-client byte-equality regression scaffold. Resolves a client root at runtime
  (`WOWVIEWER_CLIENT_ROOT` → `AdtRealDataTestCatalog.GetStagedClients()` →
  `BlpTestPaths.Standard060DataPath`), returns early (skip) when none exists, loads both
  `MpqArchiveCatalog` (new path) and `NativeMpqService` (old path), selects ≤ 8 files per extension
  across `.adt .wdt .wdl .blp .dbc .m2 .mdx .wmo .pm4`, and asserts `FileExists`, `ReadFile` bytes
  and `ReadFileCopiesLowestFirst` agree.
- **Edited** `wow-viewer/tests/WowViewer.Core.Tests/MpqArchiveCatalogTests.cs` (T004): feature-parity
  tests for zlib, bzip2, encryption (None/Zlib/Bzip2 × FixKey), sector-based multi-sector and
  compressed+encrypted entries, hash-table probe collisions, locale-dir discovery, priority order +
  `ReadFileCopiesLowestFirst`, `LoadListfileEntries` filtering, and `LoadListfile` from disk. The
  test-only `CreateMpqArchive` helper gained `MpqCompression`, `Encrypted`, `FixKey`, `SectorBased`.

### Tool call-site routing (T006–T009)
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`: `TerrainStratigraphyScanCommand.cs`,
  `Program.cs`, `DevelopmentChunkStitchSupport.cs`, `DevelopmentDonorTileTransferSupport.cs` —
  `NativeMpqService` → `IArchiveCatalog` / `MpqArchiveCatalog`; `ListFiles("*")` concat replaced by
  `GetAllKnownFiles()`.
- `wow-viewer/tools/converter/WowViewer.Tool.Converter/`: `ValidateRoundTripCommand.cs`,
  `TerrainWeakSignalPatchCommand.cs`, `TerrainStratigraphyPatchCommand.cs`, `SplitAdtToLkCommand.cs`,
  `LkToAlphaCommand.cs`, `ExtractMinimapTilesCommand.cs`, `Program.cs` — routed to
  `IArchiveCatalog` / `MpqArchiveCatalog` / `MpqArchiveCatalogFactory`.
- `wow-viewer/tools/{harvest,wdl-read,wmo-minimap,enrich,capture}/`: routed to
  `IArchiveCatalog` / `MpqArchiveCatalog` / `MpqArchiveCatalogFactory`.
- `wow-viewer/src/core/WowViewer.Core.Renderer/Validation/NativeValidationWorldSceneAdapter.cs`:
  `NativeMpqServiceFactory` → `MpqArchiveCatalogFactory`.

### Single MPQ implementation (T010)
- `wow-viewer/src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs`: added
  `ReadPerAssetFileFromPath(string mpqDiskPath, IEnumerable<string> internalNames)` implementing the
  exact former `AlphaArchiveReader.ReadFromMpq` algorithm (header scan, hash/block tables, high block
  table, primary-block selection, WDT/WDL magic scan, largest-block fallback) using the existing
  private helpers; added `TryGetPerAssetFallbackPrimaryBlock` and `IsLikelyWdtOrWdl`. File is 1,637
  lines (under the ~2,000 cap). `ReadFile0FromPath` untouched.
- `wow-viewer/src/core/WowViewer.Core.IO/Files/AlphaArchiveReader.cs`: reduced to the public API
  (`ReadFromMpq` ×2, `ReadWithMpqFallback`, `BuildInternalNameCandidates`); `ReadFromMpq` delegates
  to `MpqArchiveCatalog.ReadPerAssetFileFromPath`; all private MPQ parsing removed.

### Contract link (T015)
- `wow-viewer/src/core/WowViewer.Core.IO/Files/IArchiveReader.cs`: doc comment links
  `specs/320-epic-archive-layer-consolidation/contracts/archive-catalog.md`.

## Verification (real output)

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors, 18 warnings (pre-existing NU1902 / UI_REFERENCE_CHECK) |
| Archive tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Archive"` | **Passed! Failed: 0, Passed: 122, Skipped: 0, Total: 122** (baseline 104; +17 parity +1 byte-equality) |
| AlphaArchiveReader tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AlphaArchiveReader"` | **Passed! Failed: 0, Passed: 6, Skipped: 0, Total: 6** |
| MpqArchiveCatalog tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~MpqArchiveCatalog"` | **Passed! Failed: 0, Passed: 29, Skipped: 0, Total: 29** |
| No `NativeMpqService` in routed tools | `findstr /S /N /C:"NativeMpqService"` over inspect/converter/harvest/wdl-read/wmo-minimap/enrich/capture + `NativeValidationWorldSceneAdapter.cs` | no matches |
| No MPQ parsing in `AlphaArchiveReader` | `findstr /N /C:"FindMpqHeader" /C:"ReadBlockTable" /C:"ReadHashTable" /C:"BuildCryptTable"` on `AlphaArchiveReader.cs` | no matches |

### Full test suite (T012)

`dotnet test I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --no-build --nologo -v q`:

- `WowViewer.Core.Editor.Tests`: **Passed 95 / Failed 0**
- `WowViewer.Core.Curation.Tests`: **Passed 39 / Failed 0**
- `WowViewer.Core.PM4.Tests`: **Passed 454 / Failed 0**
- `WowViewer.Core.Tests`: **Passed 2,432 / Failed 25 / Skipped 1**

The 25 `WowViewer.Core.Tests` failures are pre-existing and unrelated to the archive layer:
`ThreeWayMergeEngineUnifiedTests` (missing `terrain-manifest`), `UnifiedMergeServiceTests` (same),
`WtfLineClassifierTests` (2), `AdtV23SummaryReaderTests` (synthetic buffer), `LitSummaryReaderTests`,
`ModelFootprintReaderTests`, `EnrichmentStreamFormatTests`, `MccvTerrainShadowServiceTests`,
`TerrainHoleInvestigationTests` (real-data), `UiControlDocumentationTests` (UI reference check), and
`WmoRealDataTests.Read_NagrandFloatingRock_TBC_Inspect` (hardcoded scratch path
`C:\Users\akspa\.gemini\...\bottom.png`). The 10 other `WmoRealDataTests` (including the
`AlphaArchiveReader`-backed per-asset MPQ tests) pass.

## Honest limits / remaining

- **T011 byte-equality run on a real client set**: no real client root is present on this machine
  (`WOWVIEWER_CLIENT_ROOT` unset, `output/tmp/wowarchive-clients` absent, `testdata/0.6.0` absent),
  so the regression test returned early (skipped). Operator-owned: set `WOWVIEWER_CLIENT_ROOT` to a
  client root and rerun the Archive filter.
- **T013 operator viewer smoke**: not run (operator-owned).
- **T016 audit report update**: done in `docs/audits/data-harvesting-baseline-2026-12-17.md`.
- **T017 memory-bank/STATUS update**: done in `activeContext.md`, `progress.md`, `STATUS.md`.
