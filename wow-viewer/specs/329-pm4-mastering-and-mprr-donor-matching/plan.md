# Implementation Plan: PM4/PD4 Mastering, MPRR Donor Matching & Provenance Object Placement

**Branch**: `329-pm4-mastering-and-mprr-donor-matching` | **Date**: 2026-12-31 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/329-pm4-mastering-and-mprr-donor-matching/spec.md`

## Summary

Implement Titi-faithful PM4 and PD4 binary mastering in `WowViewer.Core.PM4` (reusing `Pm4TitiPlacementMath` and keeping legacy `Pm4BinaryWriter.Write` intact), add read-only WMO/ADT extraction helpers and `Pm4MapMasteringService` in `WowViewer.Core.IO` (no edits to frozen readers), expose mastering across `MinimapLab`, `Converter`, `Inspect`, and the `WoWViewer` Export Workbench, add multi-channel D4 MPRR donor matching (`Pm4MprrDonorMatcher` + `MinimapLab match-mprr-donors`), and add provenance-tagged WMO/M2 object identification & rigid placement (`Pm4ProvenanceObjectMatcher` + `MinimapLab decode-pm4-objects` emitting `Pm4MatchedPlacementManifest`).

## Technical Context

**Language/Version**: C# / .NET 10 (`net10.0`), PowerShell 7 for operator commands

**Primary Dependencies**: `WowViewer.Core`, `WowViewer.Core.PM4` (no `Core.IO` dependency), `WowViewer.Core.IO` (`IArchiveCatalog`, ADT/WMO/M2/MDX readers), `System.Numerics`, `System.Text.Json`, `SixLabors.ImageSharp` (in `MinimapLab` for diagnostic PNG output, matching existing `MacroMinimapMatcher` conventions)

**Storage**: Loose files only (`.pm4`, `.pd4`, `.adt`, `.json`, `.png`). No MPQ/CASC writes; no new datastores.

**Testing**: xUnit (`WowViewer.Core.PM4.Tests`, `WowViewer.Core.Tests`, `WowViewer.Tool.MinimapLab.Tests`)

**Target Platform**: Windows / cross-platform .NET 10 CLI & `WoWViewer` desktop app

**Project Type**: Core libraries + CLI tools + desktop viewer export integration

**Constraints**:
- Preserve frozen MPQ/ADT/WMO/M2/MDX readers and `AlphaWdtWriter.cs`.
- Zero new members in `WorldScene` or `ViewerApp`; keep source files ≤ ~2,000 lines (`MapBuilderCommand.cs` delegation hook ≤ ~15 lines).
- Titi `PM4.md` / `MakePathing.md` (2026-12-31) is the naming and semantics authority.
- Amendment A4 donor guard: reject `3.3.5` donor roots by default unless `--allow-any-era`; never overwrite authentic Tier 1 tiles; never mirror placed WMO/M2 objects.
- Canonical corpus: `wow-viewer/test_data/original_development/World/Maps/development` (PM4 zero-padded, ADT unpadded).
- Do not run `Pm4RegionObjectGrouperTests` in filtered runs (pre-existing >180 s hang unrelated to Spec 329).

## Constitution Check

*GATE: Passed.*

- **I. Library-first**: Pure mastering, binary writing, MPRR matching, and provenance matching live in `WowViewer.Core.PM4` (zero `Core.IO` dependency). Archive/ADT/WMO/M2/MDX adapters live in `WowViewer.Core.IO`. CLIs and UI stay thin.
- **II. Frozen readers**: No edits to frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs`. Full WMO `MLIQ`/`MOGP`/`MOBN`/`MOBR` and legacy `MCLQ` extraction use new read-only helper classes in `WowViewer.Core.IO`.
- **III. God-class & file-size limits**: Zero new members in `WorldScene` or `ViewerApp`. `MapBuilderCommand.cs` receives only a small delegation hook to a new helper/service.
- **IV. Loose outputs only**: `.pm4`, `.pd4`, `.adt`, `.json`, `.png` — never MPQ/CASC.
- **V. C# data tooling**: Zero Python scripts added or modified.
- **VI. Evidence honesty**: Agent runs build + unit/CLI tests with real output; real-client MPQ runs and live viewer smoke are explicitly marked operator-owned.

## Project Structure

### Documentation (this feature)

```text
specs/329-pm4-mastering-and-mprr-donor-matching/
├── spec.md
├── checklists/
│   └── requirements.md
├── plan.md
├── data-model.md
├── tasks.md
└── evidence/
    └── implementation-receipt-2026-12-31.md
```

### Source Code (repository root: `wow-viewer/`)

```text
src/core/WowViewer.Core.PM4/
├── Mastering/
│   ├── Pm4MasteringModels.cs          # DTOs, options, provenance, mastered tile/PD4 models
│   ├── Pm4MprrQuadtreeBuilder.cs      # Titi 5x5 lattice, 0.601815f, liquid, cover ray, collapse
│   └── Pm4NavmeshMasterBuilder.cs     # BuildStage1Wmo, BuildTile, MprrOnly, 8-level k-d cut, links
├── Matching/
│   ├── Pm4MprrDonorMatcher.cs         # 4-channel D4 mosaic matcher (macro + fine)
│   └── Pm4ProvenanceObjectMatcher.cs  # Template extraction, rigid D4 / yaw sweep, Chamfer+IoU, 4-yd dedup
└── Services/
    └── Pm4BinaryWriter.cs             # Keep Write(); add WriteMastered() and WritePd4()

src/core/WowViewer.Core.IO/PM4Terrain/
├── Pm4AssetGeometryReaders.cs         # Read-only WMO MLIQ/MOGP/MOBN/MOBR + MCLQ/MDX helpers (no frozen edits)
└── Pm4MapMasteringService.cs          # MasterTile, MasterTileFromAdt, MasterMapDirectory, BuildMprrGridFromAdt

tools/minimap-lab/WowViewer.Tool.MinimapLab/
├── Pm4MasterCommand.cs                # master-pm4 CLI + post-build hook helper for build-map
├── MprrDonorMatchCommand.cs           # match-mprr-donors CLI (A4 guard, JSON + PNG)
├── Pm4ProvenanceMatchCommand.cs       # decode-pm4-objects CLI (Pm4MatchedPlacementManifest + Tier 1 guard)
├── MapBuilderCommand.cs               # Small ~15-line --master-pm4 hook
└── Program.cs                         # Route master-pm4, match-mprr-donors, decode-pm4-objects

tools/converter/WowViewer.Tool.Converter/
├── Pm4MasterCommand.cs                # master-pm4 CLI wrapper
└── Program.cs                         # Route master-pm4

tools/inspect/WowViewer.Tool.Inspect/
├── Pm4MasterCommandSupport.cs         # pm4 master CLI wrapper
└── Program.cs                         # Route pm4 master

src/viewer/WoWViewer/Workbench/Services/Export/
├── ExportWorkbenchService.cs          # "Master & Export PM4 Tile(s)..." button
└── Pm4WorkbenchService.Exports.cs     # ExportMasteredPm4Tiles()

tests/WowViewer.Core.PM4.Tests/
├── Pm4MasteringRoundTripTests.cs
├── Pm4MprrDonorMatcherTests.cs
└── Pm4ProvenanceObjectMatcherTests.cs

tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/
└── Pm4MasteringAndMatchingCliTests.cs
```

## Complexity Tracking

No constitution violations. The new `Pm4AssetGeometryReaders.cs` avoids touching frozen WMO/ADT readers while giving mastering exact `MLIQ`/`MOGP`/`MOBN`/`MOBR`/`MCLQ` inputs.
