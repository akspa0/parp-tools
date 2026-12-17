# Phase 0 Research — Epic 320 Archive Layer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [audit report](../../docs/audits/data-harvesting-baseline-2026-12-17.md)

## R1 — Feature comparison of the three MPQ readers

| Feature | `MpqArchiveCatalog` (1,416) | `NativeMpqService` (740) | `AlphaArchiveReader` (488) |
|---|---|---|---|
| Implements `IArchiveCatalog` | yes | yes | no (static) |
| `IArchiveFileSourceResolver` | yes | no | no |
| `ReadFileCopiesLowestFirst` | yes | no (default single copy) | no |
| Hash table / block table / crypt table | yes | yes | yes |
| zlib/deflate | yes | yes | yes |
| bzip2 | yes (`BZip2InputStream`) | no | no |
| encryption / fix-key | yes | yes | yes |
| `FlagImploded` | no | constant only (no implode decoder) | no |
| listfile load / internal listfile | yes | yes | no |
| locale directories | yes | yes | no |
| priority order | yes (`ThenBy` path for determinism) | yes (`OrderBy` only) | n/a |
| primary-block scan for WDT/WDL | no | no | yes |
| `ReadWithMpqFallback` / `BuildInternalNameCandidates` | no | no | yes |

**Decision**: `MpqArchiveCatalog` is the superset (bzip2, `ReadFileCopiesLowestFirst`,
`IArchiveFileSourceResolver`, deterministic ordering). It becomes the single MPQ implementation.

**Rationale**: it already serves the `inspect` tool (`OpenClientCatalog`), `donor-archive-export`
and `native-paint-dump --client`; it has the most complete feature set and the deterministic
ordering.

**Alternatives considered**:
- Keep `NativeMpqService` as the single implementation: rejected — it lacks bzip2,
  `ReadFileCopiesLowestFirst`, `IArchiveFileSourceResolver` and the deterministic `ThenBy`.
- Keep both and add a facade: rejected — the duplication remains.

## R2 — Call-site map

`NativeMpqService` is used by:
- `tools/wmo-minimap` (3 sites)
- `tools/wdl-read` (1 site)
- `tools/inspect` (`TerrainStratigraphyScanCommand`, `Program.cs` 2 sites, `DevelopmentDonorTileTransferSupport`, `DevelopmentChunkStitchSupport`)
- `tools/harvest` (1 site)
- `tools/enrich` (1 site)
- `tools/converter` (`ValidateRoundTripCommand`, `TerrainWeakSignalPatchCommand`, `TerrainStratigraphyPatchCommand`, `SplitAdtToLkCommand`, `LkToAlphaCommand`, `ExtractMinimapTilesCommand`, `Program.cs`)
- `tools/capture` (`NativeMpqServiceFactory`)
- `src/core/WowViewer.Core.Renderer/Validation/NativeValidationWorldSceneAdapter.cs` (`NativeMpqServiceFactory`)

`AlphaArchiveReader` is used by:
- **the viewer**: `src/viewer/WoWViewer/DataSources/MpqDataSource.cs` (per-asset MPQ fallback),
  `src/viewer/WoWViewer/Terrain/Vlm/VlmDatasetExporter.cs` (per-asset MPQ fallback),
  `src/viewer/WowViewer.App.Defunct/AlphaEmbeddedAdtReader.cs`
- `src/core/WowViewer.Core.IO/Files/ArchiveCatalogSessionCache.cs` (loose per-asset MPQ fallback)
- `src/core/WowViewer.Core.IO/Converters/WmoV14ToV17Converter.cs`
- `tools/inspect/Program.cs` (multiple `ReadWithMpqFallback` sites)
- `tools/converter/TerrainWeakSignalPatchCommand.cs`
- tests (`AlphaArchiveReaderTests`, `WmoRealDataTests`, `WmoRootDetailReaderTests`, `WmoRenderDocumentReaderTests`)

**Decision**: `NativeMpqService` becomes a thin alias to `MpqArchiveCatalog` (or is removed and the
call sites use `MpqArchiveCatalog`). `AlphaArchiveReader` keeps its public API (the viewer uses it)
and its MPQ parsing delegates to the single implementation; the per-asset MPQ fallback behavior is
preserved.

**Rationale**: the viewer's per-asset MPQ fallback is a distinct use case (a loose `.ext.MPQ` file
with a primary-block scan); it must not change. The consolidation is about the *catalog* MPQ
readers, not the per-asset fallback helper.

## R3 — The `IArchiveCatalog` contract (frozen for the viewer)

The viewer reads through `IArchiveCatalog` (`ArchiveVirtualFileReader` → `ArchiveCatalogSessionCache`
→ `IArchiveCatalog`). The contract is:

- `bool FileExists(string virtualPath)`
- `byte[]? ReadFile(string virtualPath)`
- `void LoadArchives(IEnumerable<string> searchPaths)`
- `void LoadListfile(string path)`
- `void LoadListfileEntries(IEnumerable<string> entries)`
- `IReadOnlyList<string> ExtractInternalListfiles()`
- `IReadOnlyList<string> GetAllKnownFiles()`
- `IEnumerable<byte[]?> ReadFileCopiesLowestFirst(string virtualPath)` (default: single copy)

**Decision**: the contract is frozen; any change is additive and opt-in. The viewer's call sites
are not changed.

## R4 — The byte-equality regression

**Decision**: a focused test reads a bounded set of real client files (ADT, WDT, WDL, BLP, DBC, M2,
WMO, PM4) through the old and new paths and asserts byte equality. The test is the gate for the
consolidation.

**Rationale**: the consolidation is a refactor; the only acceptable behavior change is none.

## R5 — The `CascArchiveCatalog` adapter

`CascArchiveCatalog` already implements `IArchiveCatalog` over `CascStorage`. It stays unchanged.

## R6 — The `AlphaArchiveReader` wrapper

`AlphaArchiveReader` is a static helper with `ReadFromMpq`, `ReadWithMpqFallback`,
`BuildInternalNameCandidates`. The viewer and the tests call it directly. The plan keeps the public
API and delegates the MPQ parsing to the single implementation (or documents it as the per-asset
MPQ fallback helper, not a catalog reader).

**Decision**: keep the public API; delegate the MPQ parsing to the single implementation where
possible; document the per-asset fallback as a distinct use case.
