# Epic 320 — Archive Layer Consolidation (one `IArchiveCatalog`)

**Feature Branch**: `320-epic-archive-layer-consolidation`
**Created**: 2026-12-17
**Status**: Draft
**Input**: Audit finding 4.1 — three MPQ readers (`MpqArchiveCatalog` 1,416 lines, `NativeMpqService` 740 lines, `AlphaArchiveReader` 488 lines) implement the same MPQ format; `CascStorage` is the CASC reader. Source: [`data-harvesting-baseline-2026-12-17.md`](../../docs/audits/data-harvesting-baseline-2026-12-17.md).

## Why this epic

The C# archive layer already reads the game clients directly and fast. The mess is that it does so
**three times** for MPQ:

| Reader | Lines | Used by | Implements `IArchiveCatalog`? |
|---|---:|---|---|
| `MpqArchiveCatalog` | 1,416 | `inspect` (`OpenClientCatalog`), `donor-archive-export`, `native-paint-dump --client` | yes |
| `NativeMpqService` | 740 | `wdl-read`, `development-donor-tile-transfer`, `harvest` | yes |
| `AlphaArchiveReader` | 488 | `AlphaWdtReader` | no (static) |
| `CascStorage` + `LocalCascArchiveReader` | 332 + — | `inspect casc`, `harvest` | yes |

Every MPQ edge case (hash table, block table, crypt table, zlib/bzip2, encryption, listfile,
priority order) is fixed in one reader and missed in another. The viewer reads through
`IArchiveCatalog`; the tools read through three different implementations.

**Goal**: one MPQ implementation of `IArchiveCatalog` (`MpqArchiveCatalog`), one CASC implementation
(`CascStorage`), every tool routed through `IArchiveCatalog`. `NativeMpqService` and
`AlphaArchiveReader` become thin aliases or are removed. **The viewer must not break.**

## User Scenarios & Testing *(mandatory)*

### User Story 1 — One MPQ reader (Priority: P1)

As a tool author, I want one `IArchiveCatalog` MPQ implementation so that every tool reads the
client archives the same way and a fix applies everywhere.

**Why this priority**: it is the foundation for every other cleanup epic (321–323) and removes the
largest duplication in the archive layer.

**Independent Test**: grep the codebase for the MPQ hash-table / crypt-table implementation; it
appears once. Every tool that reads a client archive compiles against `IArchiveCatalog`.

**Acceptance Scenarios**:

1. **Given** the consolidated tree, **When** a tool reads `World\Maps\<map>\<map>_<x>_<y>.adt`
   through `IArchiveCatalog`, **Then** it gets the same bytes as the old `MpqArchiveCatalog` path.
2. **Given** the consolidated tree, **When** `wdl-read`, `development-donor-tile-transfer`,
   `harvest` and `AlphaWdtReader` read a client file, **Then** they route through the single
   `IArchiveCatalog` implementation.
3. **Given** the consolidated tree, **When** the viewer loads a map, **Then** it renders identically
   to before (operator-owned visual proof).

---

### User Story 2 — Behavior-preserving migration (Priority: P2)

As an operator, I want the existing tools to keep working identically after the consolidation, so
that no harvest, transfer or viewer path regresses.

**Why this priority**: the consolidation is a refactor; the only acceptable behavior change is none.

**Independent Test**: a byte-equality regression test compares the old and new paths on a bounded
set of real client files (ADT, WDT, WDL, BLP, DBC, M2, WMO, PM4).

**Acceptance Scenarios**:

1. **Given** a bounded set of real client files, **When** the old and new readers read them,
   **Then** the bytes are identical.
2. **Given** the existing tool test suites, **When** they run after the consolidation, **Then** they
   pass unchanged.
3. **Given** the viewer smoke test, **When** the operator runs it, **Then** the map loads and
   renders identically.

---

### User Story 3 — One test suite for the archive layer (Priority: P3)

As a maintainer, I want the MPQ reader to have one test suite and one set of edge-case fixes, so
that a regression is caught once.

**Why this priority**: it is the long-term payoff of the consolidation.

**Independent Test**: the archive-layer tests cover the hash table, block table, crypt table,
zlib/bzip2, encryption, listfile and priority order in one place.

**Acceptance Scenarios**:

1. **Given** the consolidated archive layer, **When** the test suite runs, **Then** it covers the
   MPQ edge cases in one place.
2. **Given** a new MPQ edge case, **When** it is fixed, **Then** the fix is in one implementation.

---

### Edge Cases

- A client root with multiple MPQ archives and locale directories (priority order must be preserved).
- An encrypted or single-unit MPQ block.
- A missing listfile (the reader must still resolve known names).
- A CASC install with a missing local file (`CascReadStatus.NotLocal`).
- A tool that currently uses `NativeMpqService`'s specific behavior (e.g., implode decompression) —
  the consolidated reader must cover it or the tool must be adjusted with a named reason.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `MpqArchiveCatalog` MUST be the single MPQ implementation of `IArchiveCatalog`.
- **FR-002**: `NativeMpqService` MUST be removed or become a thin alias to `MpqArchiveCatalog` (no
  duplicate MPQ parsing).
- **FR-003**: `AlphaArchiveReader` MUST be removed or become a thin wrapper over `IArchiveCatalog`
  (no duplicate MPQ parsing).
- **FR-004**: `CascStorage` MUST remain the CASC implementation of `IArchiveCatalog`.
- **FR-005**: Every tool that reads a client archive (`inspect`, `wdl-read`, `harvest`,
  `development-donor-tile-transfer`, `AlphaWdtReader`) MUST route through `IArchiveCatalog`.
- **FR-006**: The `IArchiveCatalog` contract (`ReadFile`, `FileExists`, `LoadArchives`,
  `LoadListfile`, `ExtractInternalListfiles`, `GetAllKnownFiles`) MUST NOT change in a way that
  breaks the viewer.
- **FR-007**: The consolidation MUST be behavior-preserving: the same virtual path resolves to the
  same bytes before and after.
- **FR-008**: A regression test MUST compare the old and new paths on a bounded set of real client
  files.
- **FR-009**: The viewer's archive reads MUST be unchanged (the viewer already uses
  `IArchiveCatalog`).

### Key Entities

- **IArchiveCatalog**: the single archive interface (`ReadFile`, `FileExists`, `LoadArchives`,
  `LoadListfile`, `ExtractInternalListfiles`, `GetAllKnownFiles`).
- **MpqArchiveCatalog**: the single MPQ implementation.
- **CascStorage**: the CASC implementation.
- **ArchiveCatalogSessionCache**: the session cache used by `ArchiveVirtualFileReader`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: One MPQ reader implementation in the codebase (the MPQ hash-table / crypt-table
  implementation appears once).
- **SC-002**: All tools build and their existing tests pass.
- **SC-003**: The byte-equality regression test passes on the bounded real client set.
- **SC-004**: The viewer loads a map and renders identically (operator-owned visual proof).
- **SC-005**: No tool loses a client-read capability (every old reader's call site is routed or
  removed with a named reason).

## Assumptions

- `MpqArchiveCatalog` is the more complete MPQ reader (listfile, hash, block, zlib/bzip2,
  encryption); `NativeMpqService`'s implode support is either already covered or added to
  `MpqArchiveCatalog`.
- The viewer already reads through `IArchiveCatalog`; the consolidation does not change the viewer's
  call sites.
- The operator owns the viewer smoke test and any real-client proof.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

## Viewer-safety constraints (binding)

1. The `IArchiveCatalog` contract is frozen for the viewer; any change is additive and opt-in.
2. The viewer's archive reads must be byte-identical before and after.
3. The operator's viewer smoke test is the gate; builds and unit tests never prove runtime.
4. No change to the viewer's map loading, streaming or rendering paths.

## Proof gates

| Gate | Pass condition | Evidence |
|---|---|---|
| G1 | One MPQ implementation; all tools route through `IArchiveCatalog` | grep + build |
| G2 | Byte-equality regression on the bounded real client set | test output |
| G3 | Existing tool test suites pass | test output |
| G4 | Viewer loads and renders identically | operator-owned visual proof |
