# Implementation Plan: Epic 320 — Archive Layer Consolidation

**Branch**: `320-epic-archive-layer-consolidation` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/320-epic-archive-layer-consolidation/spec.md`

## Summary

Consolidate the three MPQ readers (`MpqArchiveCatalog` 1,416 lines, `NativeMpqService` 740 lines,
`AlphaArchiveReader` 488 lines) into one `IArchiveCatalog` MPQ implementation (`MpqArchiveCatalog`),
keep `CascArchiveCatalog` as the CASC implementation, and route every tool through
`IArchiveCatalog`. `NativeMpqService` becomes a thin alias; `AlphaArchiveReader` keeps its public
API (the viewer uses it for per-asset MPQ fallback) but delegates its MPQ parsing to the single
implementation. The consolidation is behavior-preserving: the same virtual path resolves to the
same bytes before and after. **The viewer must not break.**

## Technical Context

**Language/Version**: C# .NET 10 (`WowViewer.slnx`).

**Primary Dependencies**: `WowViewer.Core.IO` (`IArchiveCatalog`, `MpqArchiveCatalog`,
`NativeMpqService`, `AlphaArchiveReader`, `CascArchiveCatalog`, `ArchiveCatalogSessionCache`,
`ArchiveCatalogBootstrapper`), `ICSharpCode.SharpZipLib` (bzip2), `TACTSharp` (CASC).

**Storage**: client MPQ/CASC archives (read-only); no new storage.

**Testing**: `dotnet test` (focused `WowViewer.Core.Tests`), the byte-equality regression test.

**Target Platform**: Windows 11 local; the viewer is the consumer.

**Project Type**: library + CLI tools + viewer.

**Performance Goals**: no regression in archive read throughput; the consolidation must not add a
copy.

**Constraints**: the viewer must not break; the `IArchiveCatalog` contract is frozen for the
viewer; no new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

**Scale/Scope**: 3 MPQ readers → 1; ~89 call sites of `NativeMpqService`/`AlphaArchiveReader`
across the tools and the viewer.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "why can't we just read directly out of the game clients" | The single `IArchiveCatalog` MPQ implementation is the direct client read path; every tool uses it. |
| "our c# tooling is fast as fuck" | The consolidation keeps the C# read path; no Python detour is added. |
| "audit the fuck out of all the data-harvesting tooling" | The audit report (`docs/audits/data-harvesting-baseline-2026-12-17.md`) is the input; this epic fixes finding 4.1. |
| "do not break the viewer" | The `IArchiveCatalog` contract is frozen; `AlphaArchiveReader`'s public API is preserved; the byte-equality regression + operator viewer smoke are the gates. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (archive layer only).
- No source file above ~2,000 lines: **pass** (the consolidation reduces the total; `MpqArchiveCatalog` is 1,416 lines and stays under the cap).
- Data operations in C#: **pass** (the archive layer is C#).
- Operator owns viewer proof: **pass**.
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass** (the readers/writers are not frozen; the `IArchiveCatalog` contract is frozen for the viewer).

## Project Structure

### Documentation (this feature)

```text
specs/320-epic-archive-layer-consolidation/
├── spec.md
├── plan.md              # this file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── contracts/           # Phase 1
├── quickstart.md        # Phase 1
├── checklists/requirements.md
└── tasks.md             # Phase 2 (speckit-tasks)
```

### Source Code (repository root)

```text
wow-viewer/src/core/WowViewer.Core.IO/Files/
├── IArchiveReader.cs            # the frozen contract
├── MpqArchiveCatalog.cs         # the single MPQ implementation
├── NativeMpqService.cs          # thin alias (or removed)
├── AlphaArchiveReader.cs        # thin wrapper (public API preserved for the viewer)
├── ArchiveVirtualFileReader.cs  # the session-based reader
├── ArchiveCatalogSessionCache.cs
└── ArchiveCatalogBootstrapper.cs

wow-viewer/src/core/WowViewer.Core.IO/Casc/
├── CascArchiveCatalog.cs        # the CASC implementation (unchanged)
└── CascStorage.cs

wow-viewer/tools/*/              # the call sites to route
wow-viewer/src/viewer/WoWViewer/DataSources/MpqDataSource.cs  # the viewer's per-asset MPQ fallback (unchanged behavior)
wow-viewer/tests/WowViewer.Core.Tests/  # the byte-equality regression
```

**Structure Decision**: the archive layer stays in `WowViewer.Core.IO/Files`; the tools and the
viewer are call sites, not new code.

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase 0 — Research**: feature comparison of `MpqArchiveCatalog` vs `NativeMpqService` vs
   `AlphaArchiveReader`; the call-site map; the viewer's use of `AlphaArchiveReader`; the decision.
2. **Phase 1 — Design**: the `IArchiveCatalog` contract (frozen), the `MpqArchiveCatalog` feature
   set, the `NativeMpqService` alias, the `AlphaArchiveReader` wrapper, the `CascArchiveCatalog`
   adapter, the byte-equality regression test design.
3. **Phase 2 — Implementation**: add the missing features to `MpqArchiveCatalog`; make
   `NativeMpqService` a thin alias; make `AlphaArchiveReader` a thin wrapper; route the tools; add
   the regression test.
4. **Phase 3 — Verification**: build, tests, byte-equality regression, viewer smoke (operator-owned).

## Dependencies / Risks

- **Viewer risk**: `AlphaArchiveReader` is used by the viewer (`MpqDataSource.cs`,
  `VlmDatasetExporter.cs`, `AlphaEmbeddedAdtReader.cs`) for per-asset MPQ fallback. The plan keeps
  its public API and behavior; the wrapper delegates to the single MPQ implementation.
- **Feature gap risk**: `NativeMpqService` has implode decompression; `MpqArchiveCatalog` must
  cover it (or the call site must be adjusted with a named reason).
- **Behavior risk**: the priority order, locale directories and listfile handling must be
  identical; the byte-equality regression is the gate.
- **Scope risk**: the epic is a refactor; no new features, no format changes.
