# Implementation Plan: Epic 322 — ADT Writer Consolidation

**Branch**: `322-epic-adt-writer-consolidation` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/322-epic-adt-writer-consolidation/spec.md`

## Summary

Collapse the 19 ADT writers into the proven base (`LkAdtWriter` + `AdtTerrainWriter` +
`ContiguousRegionWriter`) plus thin adapters. The spec-specific writers build the `LkAdtData` model
and call the base writer; the format byte logic (MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O) lives in one
place. The consolidation is behavior-preserving: the same inputs produce byte-identical outputs.
**The viewer must not break.**

## Technical Context

**Language/Version**: C# .NET 10.

**Primary Dependencies**: `LkAdtWriter`, `AdtTerrainWriter`, `ContiguousRegionWriter`,
`LkAdtReader`, `AlphaWdtReader`, `CataclysmSplitToLkConverter`, `DatToLkAdtConverter`,
`AlphaToLkConverter`, `LkToAlphaConverter`, `DonorBrushTransfer`, `DonorBrushTextureTransfer`,
`DevelopmentChunkStitchSupport`, `DevelopmentRebuildSupport`, `DevelopmentRefinerApplySupport`,
`DevelopmentMergeSupport`, `DevelopmentDonorTileTransferSupport`,
`DevelopmentWholeTileReconstructSupport`, `DevelopmentSwathReconstructSupport`.

**Storage**: output ADTs under `wow-viewer/output/`.

**Testing**: `dotnet test`, `adt validate`, the byte-identical regression.

**Target Platform**: Windows 11 local.

**Project Type**: library + CLI tools.

**Performance Goals**: no regression.

**Constraints**: the viewer must not break; the ADT format is unchanged; no new members in
`WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

**Scale/Scope**: 19 writers → 1 base + adapters.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "fix this codebase up, so it's less of a mess" | 19 writers → 1 base + thin adapters; the format logic lives once. |
| "do not break the viewer" | The ADT format is unchanged; the byte-identical regression + operator viewer smoke are the gates. |
| "our c# tooling is fast as fuck" | The base writer is the fast path; the adapters add no copy. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (writers only).
- No source file above ~2,000 lines: **pass** (the consolidation reduces the total).
- Data operations in C#: **pass** (the writers are C#).
- Operator owns viewer proof: **pass**.
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass** (the readers/writers are not frozen).

## Project Structure

### Documentation (this feature)

```text
specs/322-epic-adt-writer-consolidation/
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
wow-viewer/src/core/WowViewer.Core.IO/Maps/
├── LkAdtWriter.cs                 # the base writer
├── AdtTerrainWriter.cs            # the terrain patch writer
├── ContiguousRegionWriter.cs      # the region writer (perimeter blend)
├── AlphaWdtWriter.cs              # the alpha-era writer (separate format)
├── LkToAlphaConverter.cs          # the era converter
├── AlphaToLkConverter.cs          # the era converter
├── CataclysmSplitToLkConverter.cs # the era converter
├── DatToLkAdtConverter.cs         # the era converter
├── DonorBrushTransfer.cs          # adapter
├── DonorBrushTextureTransfer.cs   # adapter
└── ...

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
├── DevelopmentChunkStitchSupport.cs        # adapter
├── DevelopmentRebuildSupport.cs            # adapter
├── DevelopmentRefinerApplySupport.cs       # adapter
├── DevelopmentMergeSupport.cs              # adapter
├── DevelopmentDonorTileTransferSupport.cs  # adapter (byte-copy)
├── DevelopmentWholeTileReconstructSupport.cs # adapter
└── DevelopmentSwathReconstructSupport.cs   # adapter
```

**Structure Decision**: the base writer stays in `WowViewer.Core.IO/Maps`; the spec-specific
writers stay in the `inspect` tool as thin adapters.

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase 0 — Research**: inventory the 19 writers; identify the format byte logic in each; map
   the differences (model construction vs format logic); identify the patch hooks the base writer
   needs (MCNK position relocation, byte-preserving mode, perimeter blend).
2. **Phase 1 — Design**: the base writer's patch hooks; the adapter contract; the byte-identical
   regression.
3. **Phase 2 — Implementation**: add the patch hooks to the base writer; migrate the adapters one
   at a time; add the regression test.
4. **Phase 3 — Verification**: build, tests, `adt validate`, the byte-identical regression, the
   viewer smoke (operator-owned).

## Dependencies / Risks

- **Byte-identical risk**: the adapters must produce the same bytes; the regression is the gate.
- **Patch-hook risk**: the base writer must expose the hooks the adapters need (MCNK position
  relocation, byte-preserving mode, perimeter blend) before the adapters can be collapsed.
- **Era risk**: the alpha/Cata/DAT writers are era adapters, not second writers; the plan keeps
  them as readers/converters.
- **Viewer risk**: none (the ADT format is unchanged).
