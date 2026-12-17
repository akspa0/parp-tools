# Implementation Plan: Epic 321 — Native Client Signal Path

**Branch**: `321-epic-native-client-signal-path` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/321-epic-native-client-signal-path/spec.md`

## Summary

Dump the native 64×64 paint (PAINT1) for the candidate donor maps (3.0.1 Northrend + 0.5.3 +
2.0.0) directly from the client MPQ via `IArchiveCatalog`, and make the paint-region matcher's fine
verification native-vs-native. The zarr archive stays as the coarse index. **The viewer must not
break.**

## Technical Context

**Language/Version**: C# .NET 10 (the dump command) + Python 3.14 (the matcher).

**Primary Dependencies**: `IArchiveCatalog` (Epic 320), `AdtNativePaintDumpSupport` (the existing
PAINT1 dump), `harvester/v319/paint_regions.py` (the matcher), `harvester/v319/native_swaths.py`
(the PAINT1 parser).

**Storage**: PAINT1 dumps under `output/tmp/v319/`; the zarr archive (coarse index).

**Testing**: `dotnet test`, `pytest tests/v319`, the contact sheet.

**Target Platform**: Windows 11 local.

**Project Type**: C# CLI + Python matcher.

**Performance Goals**: the native paint dump for the candidate donor maps in bounded time; the
matcher's fine verification native-vs-native.

**Constraints**: the viewer must not break; the operator owns the MPQ read job; no training/GPU.

**Scale/Scope**: 3.0.1 Northrend (736 tiles) + 0.5.3 (1,214 tiles) + 2.0.0 (2,292 tiles) = 4,242
tiles; the native paint dump is ~4,242 PAINT1 files.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "why can't we just read directly out of the game clients and into an output" | The native paint dump reads the client MPQ directly via `IArchiveCatalog`; the matcher verifies native-vs-native. |
| "the game binary reads the files out of the mpq's just fine, why can't we?" | We can: `adt native-paint-dump --client` already reads the MPQ; this epic widens it to the whole corpus and wires the matcher to it. |
| "our c# tooling is fast as fuck" | The dump is C#; the matcher reads the native dumps. |
| "do not break the viewer" | No viewer change; the dump is a read-only C# command. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (dump + matcher only).
- No source file above ~2,000 lines: **pass** (the dump support is 227 lines; the matcher is 679 lines).
- Data operations in C#: **pass** (the MPQ read and the PAINT1 dump are C#; the matcher is Python).
- Operator owns viewer proof: **pass**.
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass** (the readers/writers are not frozen).

## Project Structure

### Documentation (this feature)

```text
specs/321-epic-native-client-signal-path/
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
└── AdtNativePaintDumpSupport.cs   # the PAINT1 dump (widen to the whole corpus)

wow-viewer/data-harvester/src/harvester/v319/
├── native_swaths.py               # the PAINT1 parser (unchanged)
└── paint_regions.py               # the matcher (native-vs-native fine verification)

wow-viewer/data-harvester/scripts/
├── v319_paint_region_match.py     # the matcher CLI
└── v319_paint_region_contact.py   # the contact sheet
```

**Structure Decision**: the dump stays in the `inspect` tool; the matcher stays in
`harvester/v319`; no new project.

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase 0 — Research**: the native paint dump's current coverage (20 tiles); the matcher's
   donor-field source (zarr `alpha_256`); the candidate donor maps; the dump command shape.
2. **Phase 1 — Design**: the dump command (map list, tile list, build, output dir, determinism);
   the matcher's native donor-field source; the contact sheet.
3. **Phase 2 — Implementation**: widen the dump; wire the matcher to the native paint; update the
   contact sheet; add the tests.
4. **Phase 3 — Verification**: the bounded dump run (operator-owned MPQ read), the matcher run, the
   contact sheet, the viewer smoke (operator-owned).

## Dependencies / Risks

- **Operator-owned MPQ read**: the whole-corpus dump is a long/billed run; the operator runs it.
- **Disk**: ~4,242 PAINT1 files (each ~1–4 MB) under `output/tmp/v319/`; the operator confirms the
  output root.
- **Era handling**: the alpha-era (0.5.3) and LK-era (3.0.1) ADT layouts differ; the dump must
  handle both.
- **Viewer risk**: none (no viewer change).
