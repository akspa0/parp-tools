# Implementation Plan: Epic 323 — Harvest Path Consolidation

**Branch**: `323-epic-harvest-path-consolidation` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/323-epic-harvest-path-consolidation/spec.md`

## Summary

Make `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr the single
harvest path; mark the legacy `harvest` NPZ/stream paths deprecated with a named replacement;
document the zarr v3 layout and the address grammar as the C#/Python contract. **The viewer must
not break.**

## Technical Context

**Language/Version**: C# .NET 10 (the exporter) + Python 3.14 (the store/reader).

**Primary Dependencies**: `DonorArchiveExportSupport` (C#), `harvester/v316/stream.py`,
`harvester/v316/store.py`, `harvester/v316/plainfile.py`, `harvester/v316/contracts.py`,
`DonorZarrArray` (C#), `DonorArchiveAddress` (C#).

**Storage**: the zarr archive `output/zarr/donor-archive/` (derived index).

**Testing**: `dotnet test`, `pytest tests/v316`, the verify path.

**Target Platform**: Windows 11 local.

**Project Type**: C# CLI + Python store.

**Performance Goals**: no regression in the harvest path.

**Constraints**: the viewer must not break; the legacy paths are deprecated, not deleted, until the
zarr covers the same signals; no new members in `WorldScene`/`ViewerApp`; no source file above
~2,000 lines.

**Scale/Scope**: 5 harvest paths → 1; 2 duplicated contracts (zarr layout, address grammar).

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "fix this codebase up, so it's less of a mess" | 5 harvest paths → 1; the legacy paths are deprecated; the contract is documented. |
| "do not break the viewer" | No viewer change; the harvest path writes only under `wow-viewer/output/`. |
| "our c# tooling is fast as fuck" | The C# exporter is the harvest path; the Python store is the derived index. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (harvest path only).
- No source file above ~2,000 lines: **pass** (the consolidation reduces the total).
- Data operations in C#: **pass** (the exporter is C#; the store is Python for the zarr index).
- Operator owns viewer proof: **pass**.
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass** (the readers/writers are not frozen).

## Project Structure

### Documentation (this feature)

```text
specs/323-epic-harvest-path-consolidation/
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
wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── DonorArchiveExportSupport.cs   # the single harvest exporter (C#)

wow-viewer/data-harvester/src/harvester/v316/
├── stream.py                      # the D316 frame reader
├── store.py                       # the zarr writer
├── plainfile.py                   # the zarr reader (mirror of DonorZarrArray)
├── contracts.py                   # the address grammar (mirror of DonorArchiveAddress)
└── verify.py                      # the verify path

wow-viewer/tools/harvest/WowViewer.Tool.Harvest/
└── Program.cs                     # the legacy NPZ/stream paths (deprecation notice)
```

**Structure Decision**: the exporter stays in the `inspect` tool; the store stays in
`harvester/v316`; the legacy `harvest` tool gets a deprecation notice.

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase 0 — Research**: inventory the 5 harvest paths; map the legacy consumers' signal needs
   to the zarr archive (or a named gap); identify the duplicated contracts.
2. **Phase 1 — Design**: the single harvest path; the deprecation notice; the zarr/address
   contract document.
3. **Phase 2 — Implementation**: add the deprecation notice; write the contract document; map the
   legacy consumers; add the verify test.
4. **Phase 3 — Verification**: build, tests, the verify path, the viewer smoke (operator-owned).

## Dependencies / Risks

- **Legacy consumer risk**: the v50/v60 models use the NPZ/stream paths; the deprecation is
  gradual (notice first, removal when the zarr covers the same signals).
- **Signal gap risk**: the zarr `mddf`/`modf` signals read 0; the gap is named, not silently
  dropped.
- **Contract drift risk**: the C# and Python zarr readers must implement the same contract; the
  contract document is the authority.
- **Viewer risk**: none (no viewer change).
