# Spec 329 Implementation Receipt (2026-12-31)

**Feature**: PM4/PD4 Mastering in Export, MPRR Donor Matching & Provenance-Tagged PM4 Object Identification & Placement  
**Spec**: [spec.md](../spec.md) · **Plan**: [plan.md](../plan.md) · **Data Model**: [data-model.md](../data-model.md) · **Tasks**: [tasks.md](../tasks.md)

> [!IMPORTANT]
> Per `AGENTS.md` §9.2, this receipt covers **agent-owned build, unit, round-trip, and synthetic CLI verification only**. Real-client MPQ runs, real-corpus mastering/matching, and live `WoWViewer` visual acceptance remain **operator-owned** and are listed below as PowerShell 7 commands.

## Files Created (Spec 329)

### Core PM4 (`wow-viewer/src/core/WowViewer.Core.PM4/`)
- `Mastering/Pm4MasteringModels.cs`
- `Mastering/Pm4MprrQuadtreeBuilder.cs` (includes fix in `ClassifySquare` decoupling the 1,000 yd vertical `inside` cover ray from the `highG + 2.0f` `near` box ceiling, matching Titi `PM4.md`)
- `Mastering/Pm4NavmeshMasterBuilder.cs`
- `Matching/Pm4MprrDonorMatcher.cs` (599 lines)
- `Matching/Pm4ProvenanceObjectMatcher.cs` (642 lines)

### Core IO (`wow-viewer/src/core/WowViewer.Core.IO/`)
- `PM4Terrain/Pm4AssetGeometryReaders.cs` (541 lines — read-only WMO `MLIQ`/`MOGP`/`MOBN`/`MOBR`, legacy `MCLQ` via `AdtMclqReader`, 0.5.3 MDX collision via `MdxCollisionReader`, raw `MDDF`/`MODF` scale1024; zero edits to frozen readers)
- `PM4Terrain/Pm4MapMasteringService.cs`

### CLIs (`wow-viewer/tools/`)
- `minimap-lab/WowViewer.Tool.MinimapLab/Pm4MasterCommand.cs` (`master-pm4` + `RunPostBuildMaster`)
- `minimap-lab/WowViewer.Tool.MinimapLab/MprrDonorMatchCommand.cs` (`match-mprr-donors` — Amendment A4 `3.3.5` guard, JSON + PNG)
- `minimap-lab/WowViewer.Tool.MinimapLab/Pm4ProvenanceMatchCommand.cs` (`decode-pm4-objects` — `Pm4MatchedPlacementManifest`, optional `--apply-to-map-dir` Tier 1 skip guard)
- `converter/WowViewer.Tool.Converter/Pm4MasterCommand.cs` (`master-pm4`)
- `inspect/WowViewer.Tool.Inspect/Pm4MasterCommandSupport.cs` (`pm4 master`)

### Tests
- `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MasteringRoundTripTests.cs` (12 tests)
- `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4MprrDonorMatcherTests.cs` (23 tests)
- `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ProvenanceObjectMatcherTests.cs` (12 tests)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/Pm4MasteringAndMatchingCliTests.cs` (7 tests)

### Spec Kit Docs
- `wow-viewer/specs/329-pm4-mastering-and-mprr-donor-matching/{spec.md,plan.md,data-model.md,tasks.md,checklists/requirements.md}`
- `wow-viewer/specs/329-pm4-mastering-and-mprr-donor-matching/evidence/implementation-receipt-2026-12-31.md` (this file)

## Files Edited (Spec 329 Only)

- `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4BinaryWriter.cs` (legacy `Write` preserved unchanged; added `WriteMastered` and `WritePd4`)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs` (1,742 → 1,759 lines; added `MasterPm4`/`MasterPm4MprrOnly`/`MasterPm4GeneratePd4` + small post-`CopyGuideOverlayFiles` hook)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs` (routed `master-pm4`, `match-mprr-donors`, `decode-pm4-objects`; wired `--master-pm4*` in `RunBuildMap`; updated usage)
- `wow-viewer/tools/converter/WowViewer.Tool.Converter/Program.cs` (+4 lines: `master-pm4` route + usage)
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` (+4 lines: `pm4 master` route + usage)
- `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Pm4Workbench/Pm4WorkbenchService.Exports.cs` (added `ExportMasteredPm4Tiles()`)
- `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Export/ExportWorkbenchService.cs` (added `Master & Export PM4 Tile(s)...##Pm4MasterExport` button)
- `wow-viewer/specs/STATUS.md` and `wow-viewer/memory-bank/activeContext.md`

### Guardrails Verified
- Zero edits to frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs`.
- Zero new members in `WorldScene` or `ViewerApp`.
- `MapBuilderCommand.cs` remains under 2,000 lines (1,759 lines).
- Zero Python scripts created or modified.
- `WowViewer.Core.PM4` has zero dependency on `WowViewer.Core.IO`.

## Verification Commands & Output

Ran unsandboxed (`BypassSandbox: true` required on Windows for .NET CLI telemetry registry access):

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo --verbosity minimal
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --filter "FullyQualifiedName~Pm4MasteringRoundTripTests|FullyQualifiedName~Pm4MprrDonorMatcherTests|FullyQualifiedName~Pm4ProvenanceObjectMatcherTests|FullyQualifiedName~Pm4TitiPlacementMathTests|FullyQualifiedName~MprrTerrainGridTitiStructureTests"
dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build --nologo --verbosity minimal
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --filter "FullyQualifiedName~Pm4IdentityAndLeafTreeTests|FullyQualifiedName~Pm4AdtTerrainExportTests|FullyQualifiedName~Pm4TerrainWeakSignalAmplifierTests"
```

- **Exit code**: `0` (Duration: 47 s)
- **`WowViewer.slnx` Debug build**: `0 Error(s)`, `402 Warning(s)` (all pre-existing; 0 warnings in new Spec 329 files; 12.72 s final stage)
- **`WowViewer.Core.PM4.Tests` (filtered 5 classes)**: `Failed: 0, Passed: 82, Skipped: 0, Total: 82` (662 ms)
- **`WowViewer.Tool.MinimapLab.Tests` (full)**: `Failed: 0, Passed: 223, Skipped: 0, Total: 223` (23 s)
- **`WowViewer.Core.Tests` (filtered 3 PM4 classes)**: `Failed: 0, Passed: 15, Skipped: 0, Total: 15` (4 s)

> [!NOTE]
> `Pm4RegionObjectGrouperTests` was intentionally excluded from the filtered `WowViewer.Core.PM4.Tests` run because of a pre-existing >180 s hang on `AnalyzeDirectory_DevelopmentCorpus_NonEmptyRegionsHaveObjects` unrelated to Spec 329.

## Criterion → Evidence Matrix

| Criterion | Evidence | Real Output |
|---|---|---|
| **FR-001..005 / SC-001**: Exact Blizzard PM4 chunk order, 16-byte `MPRR`, legacy `Write` preserved | `Pm4MasteringRoundTripTests` (`WriteMastered_EmitsExactBlizzardChunkOrder_...`, `LegacyWrite_PreservesChunkSequenceAnd4ByteMprrEntries`) | 12/12 passed |
| **FR-003 / SC-002**: PD4 `MVER = 0x30`, `MCRC`, 24-byte `MSLK`, swapped `(v.Y, v.X, v.Z)` `MSVT` round-trip | `Pm4MasteringRoundTripTests` (`BuildAndWritePd4_RoundTripsVersionMcrcMslk24AndSwappedMsvt`) | Passed (zero `Pd4ResearchReader` diagnostics) |
| **FR-004 / SC-003**: MPRR leaf types (`0x03`/`0x05`/`0x09`/`0x11`/`0x19`/`0x29`), `-0.25 yd` truncation (`0xFFFF`), 256 `0x11` empty roots, minimal collapse, 1,000 yd `inside` ray | `Pm4MasteringRoundTripTests` + `Pm4MprrQuadtreeBuilder.ClassifySquare` fix | Passed |
| **FR-006..008 / SC-006**: Read-only `MLIQ`/`MOGP`/`MOBN`/`MOBR`/`MCLQ`/`MDX` helpers, `Pm4MapMasteringService`, `MinimapLab`, `Converter`, `Inspect`, `WoWViewer` export wiring | `WowViewer.slnx` Debug build + `Pm4MasteringAndMatchingCliTests` (`Program_HelpAndMissingArgs_HandlesNewCommandsCleanly`) | Build 0 errors; CLI tests 7/7 passed |
| **FR-009 / SC-004**: 4-channel D4 `MPRR` donor matching (macro + fine, JSON + PNG) | `Pm4MprrDonorMatcherTests` (23) + `Pm4MasteringAndMatchingCliTests` (`SyntheticTiles_WritesJsonAndPng_AndRecoversRank1Match`) | 23/23 + PNG/JSON rank-1 passed |
| **FR-010**: Amendment A4 donor-era guard (reject `3.3.5` unless `--allow-any-era`) | `Pm4MasteringAndMatchingCliTests` (`MprrDonorMatchCommand_Rejects335DonorRoot_...`, `Pm4ProvenanceMatchCommand_Rejects335DonorRoot_ByDefault`) | Exit 2 + `"Amendment A4"` stderr verified |
| **FR-011..012 / SC-005**: Provenance WMO + M2 templates, rigid D4 rebase, mirrored yaw sweep (`Scale > 0`), Chamfer + `MSUR+0x1C` + `MPRR` IoU, 4-yd dedup, `Pm4MatchedPlacementManifest`, Tier 1 skip guard | `Pm4ProvenanceObjectMatcherTests` (12) + `Pm4MasteringAndMatchingCliTests` (`EmitsValidPm4MatchedPlacementManifest_ForWmoAndM2`, `ApplyToMapDir_SkipsAuthenticTier1Tiles`) | 12/12 + manifest & Tier 1 skip passed |

## Disclosed Simplifications

- `Pm4NavmeshMasterBuilder.BuildAdjacencyAndPools`: `HasClearSight` is currently a lightweight non-blocking stub (no collision-ray occlusion during link generation).
- `Pm4NavmeshMasterBuilder.BuildGroundContacts`: omits the 30-degree redundant-contact elimination pass.
- `Pm4NavmeshMasterBuilder.BuildStage1WmoInternal`: retains lone unlinked polygons so single-room/minimal WMOs preserve their surfaces.

## Operator-Owned Next Steps (PowerShell 7)

Replace placeholder client/donor paths with your local approved roots (no machine-local paths are hardcoded in source or docs).

```powershell
# Variables (replace placeholders with approved 3.0.1 / 0.5.3 client & loose donor map paths)
$Repo = "I:\parp\parp-tools\wow-viewer"
$ClientRoot301 = "<path-to-3.0.1-client-root>"
$DonorAdtDir = "<path-to-loose-donor-adt-dir>"
$DonorMapName = "Northrend"
$TargetPm4Dir = "$Repo\test_data\original_development\World\Maps\development"
$OutRoot = "$Repo\output\spec329-run"

# 1. Fast donor MPRR generation from donor ADTs + client MPQs
dotnet run --project "$Repo\tools\minimap-lab\WowViewer.Tool.MinimapLab" -c Debug -- `
  master-pm4 `
  --map-dir "$DonorAdtDir" `
  --map "$DonorMapName" `
  --client-root "$ClientRoot301" `
  --mprr-only `
  --write-provenance `
  --out "$OutRoot\donor-pm4\$DonorMapName"

# 2. Match target development MPRR against donor MPRR (rejects 3.3.5 unless --allow-any-era)
dotnet run --project "$Repo\tools\minimap-lab\WowViewer.Tool.MinimapLab" -c Debug -- `
  match-mprr-donors `
  --target-pm4-dir "$TargetPm4Dir" `
  --donor-pm4-dir "$DonorMapName=$OutRoot\donor-pm4\$DonorMapName" `
  --out "$OutRoot\mprr-matches"

# 3. Decode provenance-tagged WMO + M2 placements onto target PM4 tiles (skips authentic Tier 1 tiles)
dotnet run --project "$Repo\tools\minimap-lab\WowViewer.Tool.MinimapLab" -c Debug -- `
  decode-pm4-objects `
  --target-pm4-dir "$TargetPm4Dir" `
  --donor-matches "$OutRoot\mprr-matches\mprr-donor-matches.json" `
  --donor-map-dir "$DonorAdtDir" `
  --client-root "$ClientRoot301" `
  --target-map development `
  --apply-to-map-dir "$OutRoot\applied-placements" `
  --out "$OutRoot\pm4-placements.json"

# 4. Rebuild map consuming PM4 placements and mastering PM4/PD4 output
dotnet run --project "$Repo\tools\minimap-lab\WowViewer.Tool.MinimapLab" -c Debug -- `
  build-map `
  --pred-dir "<path-to-pred-dir>" `
  --map development `
  --guide-map-dir "$TargetPm4Dir" `
  --pm4-placements "$OutRoot\pm4-placements.json" `
  --master-pm4 `
  --master-pm4-pd4 `
  --out "$OutRoot\rebuilt-map"

# 5. Standalone Converter / Inspect mastering wrappers
dotnet run --project "$Repo\tools\converter\WowViewer.Tool.Converter" -c Debug -- `
  master-pm4 --map-dir "$TargetPm4Dir" --map development --client-root "$ClientRoot301" --pd4 --write-provenance --out "$OutRoot\converter-pm4"

dotnet run --project "$Repo\tools\inspect\WowViewer.Tool.Inspect" -c Debug -- `
  pm4 master --map-dir "$TargetPm4Dir" --map development --client-root "$ClientRoot301" --mprr-only --out "$OutRoot\inspect-pm4"
```

**Live viewer proof (operator-owned):** Open `WoWViewer`, load a loose map directory, open the Export & Report Workbench, click **`Master & Export PM4 Tile(s)...`**, and confirm `.pm4` and `.provenance.json` outputs plus visual overlay parity.

---

## Amendment A1 — Exact 7-DOF Kabsch/Umeyama & `Pm4TitiPlacementMath` Inverse Placement Refinement (2026-12-31)

**Amendment:** [AMENDMENT-2026-12-31-exact-7dof-placement-refinement.md](../AMENDMENT-2026-12-31-exact-7dof-placement-refinement.md)

### Files Created / Edited (Amendment A1)
- **CREATED** `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4ExactPlacementSolver.cs` (`WorldToStored`, `StoredToWorld`, `InvertPlacementToLocal`, `ExtractEulerDegrees`, double-precision Jacobi 7-DOF `Solve7DofUmeyama` with coplanar rank-2 `SO(3)` guarantee, trimmed ICP `RefineIcp`, WMO `MSUR+0x1C` Z lock, M2 integer `scale1024` snap with per-candidate rigid re-fit verified via `Pm4TitiPlacementMath`)
- **CREATED** `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ExactPlacementSolverTests.cs` (7 tests)
- **EDITED** `wow-viewer/src/core/WowViewer.Core.PM4/Matching/Pm4ProvenanceObjectMatcher.cs` (`EnableExact7DofRefinement = false` default, trailing defaulted fields on options/match records, `TryRefineMatch7Dof`, `ComputeConsensusWmoZ`)
- **EDITED** `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4ProvenanceMatchCommand.cs` (7-DOF refinement ON by default; `--no-refine-7dof` and `--allow-wmo-scale` flags; refinement summary telemetry; `Pm4MatchedPlacementManifest` JSON schema unchanged)
- **EDITED** `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/Pm4MasteringAndMatchingCliTests.cs` (added `Pm4ProvenanceMatchCommand_Refine7Dof_EnabledByDefaultAndDisabledWithFlag` using a non-self-occluding 4-face walkable pyramid to avoid fixed 2.0 yd clearance cuts; synchronized `InvokeCapturingConsole` with non-disposed `StringWriter` to prevent concurrent `ObjectDisposedException` flakes)

### Verification Receipt (Amendment A1, exit 0, `BypassSandbox: true`)
```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo --verbosity minimal
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --filter "FullyQualifiedName~Pm4ExactPlacementSolverTests|FullyQualifiedName~Pm4ProvenanceObjectMatcherTests|FullyQualifiedName~Pm4MasteringRoundTripTests|FullyQualifiedName~Pm4MprrDonorMatcherTests|FullyQualifiedName~Pm4TitiPlacementMathTests|FullyQualifiedName~MprrTerrainGridTitiStructureTests"
dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build --nologo --verbosity minimal
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --nologo --verbosity minimal --filter "FullyQualifiedName~Pm4IdentityAndLeafTreeTests|FullyQualifiedName~Pm4AdtTerrainExportTests|FullyQualifiedName~Pm4TerrainWeakSignalAmplifierTests"
```
- **Exit code:** `0` (Duration: 49 s)
- **`WowViewer.slnx` Debug build:** `0 Error(s)`, `20 Warning(s)` (all pre-existing; 11.91 s)
- **`WowViewer.Core.PM4.Tests` (filtered 6 classes):** `Failed: 0, Passed: 89, Skipped: 0, Total: 89` (693 ms)
- **`WowViewer.Tool.MinimapLab.Tests` (full):** `Failed: 0, Passed: 224, Skipped: 0, Total: 224` (23 s)
- **`WowViewer.Core.Tests` (filtered 3 PM4 classes):** `Failed: 0, Passed: 15, Skipped: 0, Total: 15` (5 s)

> **Proof boundary (`AGENTS.md` §9.2):** Real-corpus `decode-pm4-objects` accuracy against `original_development` `.pm4` files and live `WoWViewer` visual inspection remain operator-owned. Pass `--no-refine-7dof` to disable refinement or `--allow-wmo-scale` to allow WMO scale fitting.

---

## Fix — Multi-Era `MD20`/`MD21` Collision & Bounds Reader for `3.0.1.8303` `v264` (`+0x0C` Header Shift, 2026-12-31)

- **Root cause:** `3.0.1.8303` `MD20` v264 (`0x108`) models retain the pre-3.0.2 `+0x0C`-byte header layout (`vertices` at `0x44`/`0x48`, embedded `views` at `0x4C`/`0x50`, `colors` at `0x54`/`0x58`, `textures` at `0x5C`/`0x60`, `transparency` at `0x64`/`0x68`). Frozen `M2ModelReaderDispatcher` routed all `0x108` files to `M2ModelReader` (`Δ = 0x00`), causing `ofsVertices = 0x260` (608) to be read as `ColorCount` and `ofsTextures` (43008–50128) as `TextureTransformCount`.
- **Files changed (zero edits to frozen M2 readers):**
  - `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` — added `Pm4RawM2Collision` and `ReadM2Collision(ReadOnlySpan<byte>, string?)` auto-detecting `Δ ∈ {0x00, 0x0C, 0x14, 0x04}` and unwrapping `MD21` chunked headers without reading color/texture-transform animation tracks.
  - `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4MapMasteringService.cs` — routed `MD20`/`MD21` in `LoadOrGetM2` through `Pm4AssetGeometryReaders.ReadM2Collision` (retaining `BoundsMin`/`BoundsMax` even when collision arrays are empty for `MSHD` drawn-box fidelity).
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/Pm4M2CollisionReaderTests.cs` — 5 new tests covering `v264 Δ=0x00`, `v264 Δ=0x0C` (with realistic pre-3.0.2 traps), `v256 Δ=0x14`, zero-collision `Δ=0x0C`, and `MD21` unwrapping.
- **Verification (exit 0, `BypassSandbox: true`, 47 s):**
  - `WowViewer.slnx` Debug build: `0 Error(s)`, `602 Warning(s)` (pre-existing).
  - `WowViewer.Tool.MinimapLab.Tests`: `Failed: 0, Passed: 229, Skipped: 0, Total: 229` (23 s).
  - `WowViewer.Core.PM4.Tests` (`Pm4ExactPlacementSolverTests|Pm4ProvenanceObjectMatcherTests|Pm4MasteringRoundTripTests|Pm4MprrDonorMatcherTests`): `Failed: 0, Passed: 54, Skipped: 0, Total: 54` (372 ms).
- **Follow-up fix (2026-12-31):** Expanded `ReadM2Collision` to `Δ ∈ {0x00, 0x0C, 0x14, 0x04, 0x08}`, recognized Blizzard's `(+FLT_MAX, -FLT_MAX)` empty `CAaBox` initializer (sanitizing to `Vector3.Zero`), scored radii softly, allowed degenerate `(0, 0, 0)` collision normals, and added `version=0x..., len=0x...` to any remaining parse warning. Added 3 tests in `Pm4M2CollisionReaderTests.cs` (`WowViewer.slnx` Debug: 0 errors / 602 pre-existing warnings; `WowViewer.Tool.MinimapLab.Tests`: **232/232 passed**, 22 s).
- **Split `_tex0.adt`/`_obj0.adt` fix (2026-12-31):** Real `master-pm4` run mastered 465/466 tiles with **0 M2 warnings** (down from 633); tile `(1, 0)` (`development_1_0.adt`) hit `srcOffset = -2147480057` inside frozen `LkAdtReader.ReadMcnkChunk` when reading headerless `KNCM` chunks ≥ 128 B from `_tex0.adt`. Fixed in `Pm4MapMasteringService.cs` by passing `tex0Bytes: null` and stripping `MCNK`/`KNCM` chunks from `_obj0.adt` via `StripHeaderlessObj0Mcnks`. Verified: `WowViewer.slnx` Debug `0 Error(s)`, `WowViewer.Tool.MinimapLab.Tests` **234/234 passed** (23 s, incl. authentic `development_1_0.adt` test).

---

## Follow-up — Mastering Performance, Direct Patching, Deterministic `restore-development` & M2 Library Matching (2026-12-31)

### Files Created / Edited
- **Mastering & MPRR matcher speedups:** `Pm4MprrQuadtreeBuilder.cs`, `Pm4MapMasteringService.cs`, `Pm4MasterCommand.cs`, `MprrDonorMatchCommand.cs`, `Pm4MprrDonorMatcher.cs`, `Pm4MasteringRoundTripTests.cs` (64×64 CSR spatial grid fixing large raid WMO freeze, tile-footprint culling, `--resume`, `--jobs`, `OccupiedTiles` routing, live progress, fast aligned MPRR scoring).
- **Direct archive provenance matching & ADT patching:** `Pm4ProvenanceObjectMatcher.cs`, `Pm4ProvenanceMatchCommand.cs`, `Pm4AdtPlacementPatcher.cs`, `Pm4ProvenanceObjectMatcherTests.cs`, `Pm4MasteringAndMatchingCliTests.cs` (direct archive donor template extraction without donor PM4 re-mastering, clamped M2 scale bounds, direct LK v18 ADT patching with Tier 1 & split-companion protection).
- **5-tier Amendment A4 deterministic `restore-development` CLI:** `MuseumPm4MapMerger.cs`, `DevelopmentDeterministicRestoreCommand.cs`, `DevelopmentDeterministicRestoreTests.cs` (Tier 1 authentic split→LK v18, Tier 2 joint minimap+MPRR `Rot0` donors, Tier 3 WDL+MPRL+MCCV + repeatable `--pm4-placements`, Tier 4 ghost portals, Tier 5 WDL+MCCV; rejects 3.3.5 by default).
- **Whole-client M2 library matching (`match-pm4-objects --include-m2`):** `Pm4M2LibraryMatcher.cs`, `Pm4ModelLibraryIndex.cs`, `Pm4ModelMatcherCommand.cs`, `Program.cs` (indexes unique `.m2` collision meshes via `Pm4AssetGeometryReaders.ReadM2Collision` and matches PM4 class `0x03` hulls via 3-stage scale-invariant prefilter, scaled Chamfer yaw sweep, and 7-DOF Kabsch/Umeyama + trimmed ICP with integer `1/1024` scale snapping).

### Verification Receipt (exit 0 on targeted builds & tests)
- `dotnet build I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` — Exit 0 (`0 Error(s)`, 2 `NU1902` warnings).
- `dotnet build I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug` — Exit 0 (`0 Error(s)`, 2 `NU1902` warnings).
- `dotnet test ...WowViewer.Core.PM4.Tests.csproj --no-build --filter "FullyQualifiedName~Pm4Mastering|FullyQualifiedName~Pm4Provenance|FullyQualifiedName~Pm4ExactPlacement|FullyQualifiedName~Pm4MprrDonor"` — Exit 0 (**56/56 passed**, 1 s).
- `dotnet test ...WowViewer.Tool.MinimapLab.Tests.csproj --no-build --filter "FullyQualifiedName~DevelopmentDeterministicRestore|FullyQualifiedName~Pm4"` — Exit 0 (**39/39 passed**, 1 s).
- Full `WowViewer.slnx` Debug build hit `MSB3027`/`MSB3021` file lock on `WoWViewer.csproj` output only because `ParpToolsWoWViewer.exe` (PID 30464) was open during the build; all core/PM4/IO/MinimapLab/test projects built with 0 errors.

> **Proof boundary (`AGENTS.md` §9.2):** Real-corpus `match-pm4-objects --include-m2`, `restore-development`, and live `WoWViewer` visual inspection remain operator-owned.

---

## Follow-up 2 — PD4 Stage-1 Object Library, Self-Matching `original_development`, & Cataclysm 4.0.1 Split-ADT Donors (2026-12-31)

### Files Created / Edited
- **In-memory Cataclysm split-ADT conversion:** `CataclysmSplitToLkConverter.cs` (added `Convert(byte[] rootBytes, byte[]? tex0Bytes, byte[]? obj0Bytes, int tileX, int tileY, string? virtualStem = null)`; disk overload delegates to it).
- **Self-tile exclusion & `--include-self-authored`:** `Pm4MprrDonorMatcher.cs` (skips exact self-tile and overlapping self-blocks on the same map while allowing shifted copies on the same map), `MprrDonorMatchCommand.cs` (`--include-self-authored`, `--donor-require-adt`, companion root ADT check so PM4-only missing tiles are never donors).
- **PD4 Stage-1 WMO object library:** `Pm4Pd4LibraryBuilder.cs` (NEW — runs `Pm4NavmeshMasterBuilder.BuildStage1Wmo`, optionally saves `.pd4` binaries + `pd4-manifest.json`, loads `.pd4` files back with exact `(raw.Y, raw.X, raw.Z)` axis restoration matching `Pm4BinaryWriter.WritePd4Msvt`, keeps non-liquid `(GroupKey & 0x04) == 0` surfaces), wired via `--use-pd4`, `--save-pd4-dir`, `--load-pd4-dir` in `Pm4ModelLibraryIndex.cs`, `Pm4ModelMatcherCommand.cs`, and `Program.cs` (library version `3` when PD4 is used).
- **Self-donors, multi-root complete PM4 provenance & 4.0.1 split donors:** `DevelopmentDeterministicRestoreCommand.cs` (repeatable `--donor-mprr-root`, `development` self-donor routing through `tier1Families`/`CataclysmSplitToLkConverter`, archive split-ADT conversion), `Pm4MapMasteringService.cs` (`ExtractDonorTemplatesFromDirectory`), `Pm4ProvenanceMatchCommand.cs` (repeatable `--donor-root`, prefers complete pre-mastered PM4 + `.provenance.json`, then self-authored ADTs in `targetPm4Dir`, then client MPQ archive extraction across 3.0.1/4.0.1/0.5.3).
- **Tests:** `Pm4MprrDonorMatcherTests.cs` (`MatchTilesFine_AndMacroRegions_ExcludeSelfTileAndOverlappingSelfBlock_ButMatchShiftedCopyOnSameMap`), `DevelopmentDeterministicRestoreTests.cs` (`RestoreDevelopment_SelfMatchesAuthenticDevelopmentTileAsTier2Donor`, `CataclysmSplitToLkConverter_InMemoryBytesOverload_ProducesIdenticalAdt`, `Pm4Pd4LibraryBuilder_BakesStage1Pd4_SavesAndReloadsAndMatchesPm4Hull`).

### Verification Receipt (exit 0, `BypassSandbox: true`)
- `dotnet build I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug` — Exit 0 (`0 Error(s)`, 20 pre-existing warnings).
- `dotnet test ...WowViewer.Core.PM4.Tests.csproj --no-build --filter "FullyQualifiedName~Pm4Mastering|FullyQualifiedName~Pm4Provenance|FullyQualifiedName~Pm4ExactPlacement|FullyQualifiedName~Pm4MprrDonor"` — Exit 0 (**57/57 passed**, 1 s).
- `dotnet test ...WowViewer.Tool.MinimapLab.Tests.csproj --filter "FullyQualifiedName~DevelopmentDeterministicRestore|FullyQualifiedName~Pm4"` — Exit 0 (**42/42 passed**, 915 ms).

> **Proof boundary (`AGENTS.md` §9.2):** Real-corpus complete PM4 mastering for 3.0.1/4.0.1, PD4 library generation, `match-mprr-donors --include-self-authored`, `decode-pm4-objects`, `restore-development`, and live `WoWViewer` visual inspection remain operator-owned.

---

## Follow-up 3 — Deterministic Z-Anchoring & Relief Scaling for WDL-Less Donor Tiles (`WL*` / `MPRL` / `MPRR` / Neighbor Propagation, 2026-12-31)

### Root Cause (from operator viewer screenshot)
Tier 2 donor ADTs copied verbatim at their source continent's raw Z (`+300..+500 yd` in Northrend) formed towering cliff pedestals above adjacent terrain and leftover `WL*` (`.wlw`/`.wlm`/`.wlq`) water planes.

### Files Created / Edited
- `GuidedTerrainFusionService.cs` — exposed `LoadWlGuides` as `internal static` (zero logic changes).
- `DevelopmentDonorZAligner.cs` (NEW) — deterministic affine elevation fit (`z' = zScale * z + deltaZ`, `zScale ∈ [0.25, 1.50]`, WDL-less relief clamp default `75 yd` via `--donor-max-relief-no-wdl`) using WDL 17×17, `WL*` bed/bank + water-to-water `MH2O` locks, PM4 `MPRL` contacts, PM4 `MPRR` wet liquid heights, and shared borders of already-anchored neighbors; updates chunk heights/base heights, recomputes `MCNR` normals when `|zScale - 1| > 0.01`, transforms `AdtLiquidLayer` heights, and shifts `MDDF`/`MODF` rigidly onto aligned ground height (preserving building bounding-box height). Also provides `BuildWlOnlyField257` for WDL-less Tier 3 PM4 tiles with no `MPRL`.
- `DevelopmentDeterministicRestoreCommand.cs` — loads `WL*` guides, splits Tier 2 into load + multi-pass deterministic Z-alignment (Pass 1 direct anchors incl. Tier 1/WDL-only neighbors, propagation loop across newly anchored Tier 2 neighbors, isolated fallback to donor `p10 = 0 yd`), adds `ZScale`/`DeltaZ`/`ZAnchorSource` to report JSON, and grounds WDL-less/MPRL-less Tier 3 tiles with `WL*`.
- `Program.cs` — documented `[--donor-max-relief-no-wdl 75]` in `restore-development` usage.
- `DevelopmentDeterministicRestoreTests.cs` — added `DonorZAligner_NoWdlDonorAnchoredByWlGuideAndNeighbor_EliminatesCliffPedestalAndKeepsObjectsGrounded` and `DonorZAligner_MultiPassPropagation_AlignsAdjacentWdlLessDonorTileFromWlAnchoredNeighbor`.

### Verification Receipt (exit 0, `BypassSandbox: true`)
- `dotnet build I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` — Exit 0 (`0 Error(s)`, 2 `NU1902` warnings).
- `dotnet test ...WowViewer.Tool.MinimapLab.Tests.csproj --no-build --filter "FullyQualifiedName~DevelopmentDeterministicRestore|FullyQualifiedName~Pm4"` — Exit 0 (**44/44 passed**, 1 s).

> **Proof boundary (`AGENTS.md` §9.2):** Real-corpus `restore-development` visual inspection of aligned donor tiles and `WL*` shorelines in `WoWViewer` remains operator-owned.

---

## Follow-up 4 — Full-Navmesh Mastering Spatial Accelerators, Stage-1 WMO Cache & Disk-Flush Memory Relief (2026-12-31)

### Root Cause (from operator screenshot of `AhnQiraj` `(30, 47)` taking `206,774 ms`)
Full mastering (`mprrOnly=False`) ran eager `2^16`-node k-d tree allocations per pass, O(N²) `MergeCoplanarPolygons` + `List.RemoveAt`, O(N²) `BuildAdjacencyAndPools`, unindexed `BuildGroundContacts` scanning all 30,000+ MPRR leaves per polygon, repeated Stage-1 WMO builds across placements and PD4 export, and retained flushed `Provenance` lists in RAM for every tile in a map.

### Files Created / Edited
- `Pm4MasteringSpatialIndex.cs` (NEW) — `LazyKdTree` (splits only when leaf items > 16, zero per-query `HashSet<int>` allocs via `visitStamp`), `SpatialPolyGrid2D` (XY spatial hash grid with overflow list for giant slabs), and `MprrChunkLeafIndex` (`16×16` chunk binning of open MPRR leaves).
- `Pm4NavmeshMasterBuilder.cs` — wired `LazyKdTree`, `SpatialPolyGrid2D`, and `MprrChunkLeafIndex`; added optional `precomputedStage1Wmos` parameter on `BuildTile` (keeping 5-arg overload for compatibility); removed dead eager k-d tree code.
- `Pm4MapMasteringService.cs` — added thread-safe `ConcurrentDictionary<string, Lazy<Pm4Stage1WmoResult>> Stage1Wmos` cache on `AssetCache` (reused by both `BuildTile` and `WritePd4`), and cleared in-memory `Provenance` on `MasterMapDirectory`/`MasterMapFromArchive` once `.pm4.provenance.json` is flushed to disk.
- `Pm4MasterCommand.cs` — prints `saved` per tile every 5 tiles or when `ElapsedMs >= 250`.
- `Pm4MasteringRoundTripTests.cs` — added 3,248-tri 2-story raid WMO full-navmesh benchmark (`FullNavmeshMastering_LargeMultiFloorWmo_CompletesFastWithoutMemoryExplosion`, `< 5000 ms`).

### Verification Receipt (exit 0, `BypassSandbox: true`)
- `dotnet test ...WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Pm4Mastering|FullyQualifiedName~Pm4Provenance|FullyQualifiedName~Pm4ExactPlacement|FullyQualifiedName~Pm4MprrDonor"` — Exit 0 (**57/57 passed**, 1 s).
- `dotnet build ...WowViewer.Tool.MinimapLab.Tests.csproj -c Release` — Exit 0 (`0 Error(s)`, 61 pre-existing warnings). *(Debug copy of `MinimapLab.dll` was locked by operator's running PID 5204.)*
- `dotnet test ...WowViewer.Tool.MinimapLab.Tests.csproj -c Release --no-build --filter "FullyQualifiedName~DevelopmentDeterministicRestore|FullyQualifiedName~Pm4"` — Exit 0 (**44/44 passed**, 850 ms).

> **Proof boundary (`AGENTS.md` §9.2):** Real-corpus `AhnQiraj` / all-maps `master-pm4` wall-clock speedup and RAM footprint remain operator-owned (run the `Release` binary with `--resume`).
