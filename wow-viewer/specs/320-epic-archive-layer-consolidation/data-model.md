# Phase 1 Data Model — Epic 320 Archive Layer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [research.md](research.md)

## Entities

### IArchiveCatalog (the frozen contract)

| Member | Signature | Notes |
|---|---|---|
| `FileExists` | `bool FileExists(string virtualPath)` | case-insensitive virtual path |
| `ReadFile` | `byte[]? ReadFile(string virtualPath)` | highest-priority copy; null when absent |
| `LoadArchives` | `void LoadArchives(IEnumerable<string> searchPaths)` | client roots; locale dirs; priority order |
| `LoadListfile` | `void LoadListfile(string path)` | external listfile |
| `LoadListfileEntries` | `void LoadListfileEntries(IEnumerable<string> entries)` | listfile lines |
| `ExtractInternalListfiles` | `IReadOnlyList<string> ExtractInternalListfiles()` | `(listfile)` blocks |
| `GetAllKnownFiles` | `IReadOnlyList<string> GetAllKnownFiles()` | known-file set |
| `ReadFileCopiesLowestFirst` | `IEnumerable<byte[]?> ReadFileCopiesLowestFirst(string virtualPath)` | default: single copy |

**Validation**: the contract is frozen for the viewer; any change is additive and opt-in.

### MpqArchiveCatalog (the single MPQ implementation)

| Field / method | Notes |
|---|---|
| `_archives` | the loaded MPQ archives, priority-ordered |
| `_hashToName` | hash → known name |
| `_scannedFiles` | scanned file entries |
| `LoadArchives` | client roots, `Data/`, locale dirs, priority order (`ThenBy` path) |
| `ReadFile` | hash lookup, block table, decompression (zlib/deflate, bzip2), encryption |
| `ReadFileCopiesLowestFirst` | all copies, lowest priority first |
| `IArchiveFileSourceResolver.TryResolveFileSource` | provenance |

**Validation**: the same virtual path resolves to the same bytes as the old readers.

### NativeMpqService (thin alias)

| Member | Notes |
|---|---|
| `NativeMpqServiceFactory.Create()` | returns `MpqArchiveCatalog` (or a thin alias) |
| `NativeMpqService` | thin alias; no duplicate MPQ parsing |

**Validation**: the call sites compile and behave identically.

### AlphaArchiveReader (per-asset MPQ fallback helper)

| Member | Notes |
|---|---|
| `ReadFromMpq(mpqPath, internalNames)` | per-asset MPQ read (primary-block scan) |
| `ReadWithMpqFallback(path)` | loose file or companion `.ext.MPQ` |
| `BuildInternalNameCandidates(path)` | internal name candidates |

**Validation**: the viewer's per-asset MPQ fallback behavior is unchanged.

### CascArchiveCatalog (the CASC implementation)

| Member | Notes |
|---|---|
| `CascArchiveCatalog` | `IArchiveCatalog` over `CascStorage` |
| `CascStorage` | TACTSharp + `LocalCascArchiveReader` |

**Validation**: unchanged.

### ArchiveCatalogSessionCache / ArchiveVirtualFileReader

| Member | Notes |
|---|---|
| `ArchiveCatalogSessionCache.GetOrCreate` | session cache keyed by roots + options + factory |
| `ArchiveVirtualFileReader.ReadVirtualFile` | archive read, then disk fallback |

**Validation**: unchanged.

## State transitions

None (read-only archive layer).

## Relationships

```mermaid
classDiagram
    class IArchiveCatalog {
        +FileExists(virtualPath) bool
        +ReadFile(virtualPath) byte[]
        +LoadArchives(searchPaths)
        +LoadListfile(path)
        +LoadListfileEntries(entries)
        +ExtractInternalListfiles() IReadOnlyList~string~
        +GetAllKnownFiles() IReadOnlyList~string~
        +ReadFileCopiesLowestFirst(virtualPath) IEnumerable~byte[]~
    }
    class MpqArchiveCatalog
    class NativeMpqService
    class CascArchiveCatalog
    class AlphaArchiveReader
    class ArchiveCatalogSessionCache
    class ArchiveVirtualFileReader

    IArchiveCatalog <|.. MpqArchiveCatalog
    IArchiveCatalog <|.. NativeMpqService
    IArchiveCatalog <|.. CascArchiveCatalog
    NativeMpqService ..> MpqArchiveCatalog : thin alias
    ArchiveCatalogSessionCache --> IArchiveCatalog
    ArchiveVirtualFileReader --> ArchiveCatalogSessionCache
    AlphaArchiveReader ..> MpqArchiveCatalog : delegates MPQ parsing
```
