# Contract: IArchiveCatalog (Epic 320)

**Status**: frozen for the viewer; additive changes only.
**Producer**: `WowViewer.Core.IO.Files` (`MpqArchiveCatalog`, `CascArchiveCatalog`).
**Consumers**: the viewer (`ArchiveVirtualFileReader` → `ArchiveCatalogSessionCache`), the tools
(`inspect`, `converter`, `harvest`, `wdl-read`, `capture`, `enrich`, `wmo-minimap`), the tests.

## Interface

```csharp
public interface IArchiveReader
{
    bool FileExists(string virtualPath);
    byte[]? ReadFile(string virtualPath);
}

public interface IArchiveCatalog : IArchiveReader, IDisposable
{
    void LoadArchives(IEnumerable<string> searchPaths);
    void LoadListfile(string path);
    void LoadListfileEntries(IEnumerable<string> entries);
    IReadOnlyList<string> ExtractInternalListfiles();
    IReadOnlyList<string> GetAllKnownFiles();
    IEnumerable<byte[]?> ReadFileCopiesLowestFirst(string virtualPath);
}
```

## Obligations

- `ReadFile` returns the highest-priority copy of the virtual path, or `null` when absent.
- `ReadFileCopiesLowestFirst` returns every copy in ascending priority order (lowest first).
- `LoadArchives` accepts client roots; it discovers `Data/`, locale directories and `*.mpq` files,
  and orders them by priority (base archives first, locale/patch archives last).
- `FileExists` is case-insensitive on the virtual path.
- `ExtractInternalListfiles` reads the `(listfile)` blocks from the loaded archives.
- `GetAllKnownFiles` returns the union of the listfile entries and the scanned files.
- `Dispose` releases the archive handles.

## Implementations

| Implementation | Format | Notes |
|---|---|---|
| `MpqArchiveCatalog` | MPQ | the single MPQ implementation |
| `CascArchiveCatalog` | CASC | the CASC implementation (unchanged) |
| `NativeMpqService` | MPQ | thin alias to `MpqArchiveCatalog` (no duplicate parsing) |

## Non-goals

- `AlphaArchiveReader` is a per-asset MPQ fallback helper (loose `.ext.MPQ` files), not a catalog
  implementation. Its public API is preserved for the viewer.
- No change to the viewer's call sites.
