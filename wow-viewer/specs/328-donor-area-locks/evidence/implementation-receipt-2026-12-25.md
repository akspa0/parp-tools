# Spec 328 Implementation Receipt — 2026-12-25

**Scope**: T001–T016 (UI-authored donor-area locks, terrain-conforming liquid transfer, texture/MCCV dropout fixes).
**Branch**: `328-donor-area-locks`. **Status**: implementation landed; live viewer smoke and full-map visual acceptance remain operator-owned (§9.2).

## Commands and exit status

| Command | Exit | Real output |
|---|---|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)`, `18 Warning(s)` (pre-existing NU1902 + UI_REFERENCE_CHECK stale-entry warnings) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 | `Passed! - Failed: 0, Passed: 140, Skipped: 0, Total: 140, Duration: 1 s` |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DonorLock"` | 0 | `Passed! - Failed: 0, Passed: 13, Skipped: 0, Total: 13, Duration: 72 ms` |
| `pwsh -NoProfile -File eng/ui/Update-UiReference.ps1 -Write` | 0 | `Wrote I:\parp\parp-tools\wow-viewer\docs\WoWViewer\UI-REFERENCE.md` |
| `pwsh -NoProfile -File eng/ui/Verify-UiReference.ps1` | 0 | `UI_REFERENCE_CHECK PASSED errors=0 warnings=8` (7 pre-existing stale entries + `Export Locked Donors`, which lives in `ArchaeologyPanelService.PhaseLayers.cs`, outside the manager-owned inventory roots) |

## Criterion → evidence table

| Criterion | Evidence | Result |
|---|---|---|
| FR-001/FR-002 UI export of locked donor placements | `CartographyDonorLockExportService.cs` + `Export Locked Donors` button in `ArchaeologyPanelService.PhaseLayers.cs:956`; `DonorLockManifest.cs` v1 deterministic UTF-8 JSON; `CartographyDonorLockExportTests.cs` (locked-only filtering, channel/mask fidelity, layer order, empty project, two-run byte identity) | PASS (13/13 focused core tests) |
| FR-003–FR-006 authoritative lock resolution | `DonorLockResolver.cs` (last-writer-wins by `(layer_index, list order)`, named diagnostics `invalid_coordinate`, `invalid_chunk_mask_hex`, `empty_chunk_mask`, `no_op_lock`, `superseded_by_index`, `unresolved_donor`); `DonorLockApplicationService.cs` (runtime client roots from donor manifest or loose guide ADTs, no hardcoded roots); `DonorLockResolverTests.cs` | PASS (7 resolver tests, 140/140 MinimapLab tests) |
| FR-007 terrain-conforming liquid | `MapSurfaceTransferService.DonorLiquidGroundToleranceYards = GuidedWaterwayPriorService.WdlBuriedPlaneCeilingYards = 8/3 = 2.6666667 yd` (Spec 327 empirical buried-`WL*` ceiling); `IsLiquidLayerTerrainConforming` checks every existing liquid cell corner against target fused `height257` after Z-rebasing; `RejectedFloatingLiquidChunks` counter; authentic target liquid preserved | PASS (27/27 `MapSurfaceTransferTests`) |
| FR-008–FR-010 texture/MCCV dropout fix | Atomic donor texture + D4-transformed donor MCCV (`TransformMccv145`) unless authentic MCCV exists; deterministic neutral BGRA `(127,127,127,255)` fallback; `SanitizeMcnkFlags` sets `0x40` when MCCV present; `CountTextureMccvDropouts` post-transfer invariant; `TextureMccvDropouts` counter | PASS (0 dropouts in tested tiles) |
| FR-011–FR-013 objects, determinism, reporting | `DonorLockApplicationService` suppresses automatic objects in locked chunks and counts `SuppressedLockedAreaObjects`; `MapBuilderCommand.cs` logs `Lock transfer:` and writes `lock_transfer`, `suppressed_locked_area_objects`, `rejected_floating_liquid_chunks`, `texture_mccv_dropouts` to JSON summary; two-run byte identity proven in `DonorLockResolverTests.cs` and `CartographyDonorLockExportTests.cs` | PASS (unit-level determinism) |
| FR-014 Tier 1 `_obj0`/PM4 unchanged | Uncommitted 2026-12-24 Tier 1 WMO propagation + PM4 hull exclusion in `MapObjectTransferService.cs` / `Pm4ModelMatcherCommand.cs` preserved verbatim; lock suppression applied only at the `BuildGuided` boundary | PASS (no edits to those files by Spec 328) |
| File-size / god-class constraints | `MapBuilderCommand.cs` 1,997 lines; `MapSurfaceTransferService.cs` 1,325; `DonorLockApplicationService.cs` 832; `DonorLockResolver.cs` 278; `ArchaeologyPanelService.PhaseLayers.cs` 1,157; no new `WorldScene`/`ViewerApp` members | PASS |
| UI inventory | `eng/ui/ui-controls.json` + regenerated `docs/WoWViewer/UI-REFERENCE.md`; `Verify-UiReference.ps1` errors=0 | PASS |

## Files changed by Spec 328

- `src/core/WowViewer.Core/Maps/DonorLockManifest.cs` (new)
- `src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs` (new)
- `src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs`
- `tests/WowViewer.Core.Tests/Maps/DonorLockManifestTests.cs`, `CartographyDonorLockExportTests.cs` (new), `WowViewer.Core.Tests.csproj`
- `tools/minimap-lab/WowViewer.Tool.MinimapLab/DonorLockResolver.cs`, `DonorLockApplicationService.cs` (new), `MapBuilderCommand.cs`, `MapSurfaceTransferService.cs`, `Program.cs`
- `tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MapSurfaceTransferTests.cs`, `DonorLockResolverTests.cs` (new)
- `eng/ui/ui-controls.json`, `docs/WoWViewer/UI-REFERENCE.md`
- `specs/328-donor-area-locks/*`

## Proof gaps (operator-owned)

- No live viewer click-through of `Export Locked Donors` or visual acceptance of locked areas.
- No bounded real-corpus `build-map` run with an exported lock manifest; the liquid tolerance constant is inherited from Spec 327's empirical buried-`WL*` measurement rather than re-measured on a new donor-liquid control.
- No full-map two-run tile SHA-256 comparison on real data (unit-level determinism only).
- Uncommitted 2026-12-24 Tier 1 object-matching work remains uncommitted in the working tree; preserve it when committing Spec 328.
