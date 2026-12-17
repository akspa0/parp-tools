# Epic 320 — Baseline + first consolidation slice (2026-12-17)

## Baseline (T001)

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors, 403 warnings |
| Archive tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Archive"` | **Passed! Failed: 0, Passed: 104, Skipped: 0, Total: 104** |

## First consolidation slice (T003 + T005)

### T003 — `MpqArchiveCatalog` feature parity

`MpqArchiveCatalog` already had: hash table, block table, crypt table, zlib/deflate, bzip2,
encryption, listfile, locale dirs, priority order (`ThenBy` path), `ReadFileCopiesLowestFirst`,
`IArchiveFileSourceResolver`, `ScanMapMpqArchives`, `ScanWmoMpqArchives`.

Missing vs `NativeMpqService`: the nested per-model wrapper scan for `.mdx.mpq` / `.mdl.mpq` /
`.m2.mpq` (the `.wmo.mpq` scan already existed). Added `ScanNestedWrapperArchives` to
`MpqArchiveCatalog` and called it from `LoadArchives`; excluded the `.mdx.mpq` / `.mdl.mpq` /
`.m2.mpq` wrapper files from the top-level archive list (they are read through the scanned-file
path, not as catalog archives).

### T005 — `NativeMpqService` thin alias

`NativeMpqService.cs` is now a thin wrapper over `MpqArchiveCatalog` (no MPQ parsing of its own):
- `NativeMpqServiceFactory.Create()` returns `new MpqArchiveCatalog()`.
- `NativeMpqService` delegates every `IArchiveCatalog` member to an inner `MpqArchiveCatalog`.
- `ListFiles(pattern)` is kept as a compatibility helper over `GetAllKnownFiles()`.

### Verification after the slice

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors |
| Archive tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Archive"` | **Passed! Failed: 0, Passed: 104, Skipped: 0, Total: 104** |

## Remaining (not in this slice)

- T002/T004: the byte-equality regression + the feature-parity test.
- T006–T009: route the tool call sites through `IArchiveCatalog` (the `NativeMpqService` wrapper
  keeps them compiling; the routing is the next slice).
- T010: `AlphaArchiveReader` delegates its MPQ parsing to the single implementation (public API
  preserved for the viewer).
- T011–T013: the byte-equality run, the tool test suites, the operator viewer smoke.
- T014–T017: the consolidated test suite, the contract link, the cleanup + docs.
