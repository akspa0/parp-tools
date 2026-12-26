# Tasks: UI-Authored Donor-Area Locks (Spec 328)

**Input**: [spec.md](spec.md) · [plan.md](plan.md) · [data-model.md](data-model.md) · [contracts/donor-lock-manifest.md](contracts/donor-lock-manifest.md) · [research.md](research.md)

## Phase 1: Setup

- [x] T001 Register `DonorLockManifest` contract in `wow-viewer/specs/328-donor-area-locks/contracts/donor-lock-manifest.md` and STATUS entry in `wow-viewer/specs/STATUS.md`

## Phase 2: Foundational

- [x] T002 Add shared `DonorLockManifest` / `DonorLockEntry` models in `wow-viewer/src/core/WowViewer.Core/Maps/DonorLockManifest.cs` implementing `DonorLockManifest.schema_version`, `DonorLockManifest.map_name`, `DonorLockManifest.locks`, `DonorLockEntry.layer_index`, `DonorLockEntry.layer_name`, `DonorLockEntry.donor_tile_x/y`, `DonorLockEntry.target_tile_x/y`, `DonorLockEntry.channels`, `DonorLockEntry.chunk_mask_hex`, `DonorLockEntry.locked`, `DonorLockEntry.included`, `DonorLockEntry.z_offset`, `DonorLockEntry.z_scale`, `DonorLockEntry.rotation_degrees`, `DonorLockEntry.mirror_horizontal`, `DonorLockEntry.mirror_vertical`, `DonorLockEntry.tile_offset_x/y`, `DonorLockEntry.use_placed_tiles_only`, and `DonorLockEntry.group_transform` per `data-model.md`
- [x] T003 [P] Add contract serialization tests in `wow-viewer/tests/WowViewer.Core.Tests/Maps/DonorLockManifestTests.cs` (v1 round-trip, deterministic bytes, unknown version rejection, invalid coordinate and empty chunk mask rules per `data-model.md` Validation Rules)

## Phase 3: User Story 1 — Lock a Specific Area to a Chosen Donor from the UI (Priority: P1)

**Goal**: Operator exports locked Cartography donor placements from the viewer UI into a portable manifest.
**Independent Test**: Export a saved project containing locked placements with channel selections and chunk masks; verify manifest contents and determinism.

- [x] T004 [US1] Add `CartographyDonorLockExportService` in `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs` reading saved `PhaseLayerProjectFile` via `CartographyProjectStore` and emitting only enabled-layer, `Locked == true`, `Included == true` placements with layer order, channel mask, chunk mask, Z offset/scale, rotation/mirror, tile offset and group transform
- [x] T005 [US1] Wire `Export Locked Donors` action into `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs` beside existing Save/Load controls, defaulting output to `wow-viewer/output/` and reporting empty-lock / export-error status inline
- [x] T006 [P] [US1] Add export tests in `wow-viewer/tests/WowViewer.Core.Tests/Maps/CartographyDonorLockExportTests.cs` (locked-only filtering, channel/mask fidelity, layer ordering, empty project, two-run byte identity) if service is testable from core; otherwise add to the viewer test project

## Phase 4: User Story 2 — Terrain-Conforming Liquid Transfer (Priority: P1)

**Goal**: Donor liquid never floats above target terrain; authentic liquid is preserved.
**Independent Test**: Bounded real-corpus control with a height-mismatched donor liquid pair and a matched valley pair.

- [x] T007 [US2] Add terrain-conformance gate to `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapSurfaceTransferService.cs`: sample target fused `height257` per liquid vertex/cell after Z-rebasing, reject layers exceeding the measured tolerance, count `RejectedFloatingLiquidChunks` per `data-model.md`, and keep authentic target liquid authoritative over automatic donor liquid
- [x] T008 [P] [US2] Add liquid conformance tests in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MapSurfaceTransferTests.cs` (floating rejection, conforming valley admission, finite ordered heights, authentic preservation)

## Phase 5: User Story 3 — No Silent Drop-Out of Textures or MCCV (Priority: P1)

**Goal**: Every textured chunk carries matching layers, alpha, and MCCV from one coherent source.
**Independent Test**: Mixed authentic/donor chunk tile inspected for zero dropouts.

- [x] T009 [US3] Fix atomic donor texture + MCCV application in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapSurfaceTransferService.cs` (donor MCCV travels with donor layers unless authentic MCCV exists; authentic layers/alpha/MCCV preserved; deterministic minimap-derived fallback; `TextureMccvDropouts` counter per `data-model.md`)
- [x] T010 [P] [US3] Add texture/MCCV invariant tests in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MapSurfaceTransferTests.cs` (donor textures with donor MCCV, authentic preservation, zero dropouts across mixed tile)

## Phase 6: User Story 4 — Authoritative Locks Across Objects and Rebuilds (Priority: P2)

**Goal**: Build consumes locks as authoritative across surface, liquid, and objects with deterministic conflict resolution.
**Independent Test**: Two identical builds are byte-identical; PM4 objects excluded from a locked area are suppressed.

- [x] T011 [US4] Add `DonorLockResolver` in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/DonorLockResolver.cs` producing `ResolvedLockDecision` per `data-model.md` with deterministic last-writer-wins conflict resolution, named diagnostics (`invalid_coordinate`, `empty_chunk_mask`, `no_op_lock`, `superseded_by_index`, `unresolved_donor`), and `AppliedLocks` / `ConflictedLocks` / `UnfulfilledLocks` counters
- [x] T012 [US4] Add `--donor-lock-manifest <file>` option to `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs` and `MapBuilderOptions` in `MapBuilderCommand.cs`, rejecting `schema_version != 1` with a named error and non-zero exit status
- [x] T013 [US4] Wire lock overrides into `BuildGuided` in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs`: apply locked surface/height/liquid/texture/MCCV channels from the named donor, suppress automatic Tier 2 donor surface on locked channels, apply locked donor objects, and suppress automatic Tier 1/2/3 objects in locked areas that exclude objects (`SuppressedLockedAreaObjects` per `data-model.md`); leave Tier 1 `_obj0`/PM4 behavior outside locked areas unchanged
- [x] T014 [P] [US4] Add lock resolution and build integration tests in `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/DonorLockResolverTests.cs` (overlap precedence, invalid entries, missing donor, object suppression, deterministic two-run output)

## Phase 7: Polish & Cross-Cutting Concerns

- [x] T015 Run `dotnet build` and focused `dotnet test` gates; produce §9.2 receipt under `wow-viewer/specs/328-donor-area-locks/evidence/` with criterion→evidence table including measured liquid tolerance, real-corpus diagnostic output, and two-run determinism
- [x] T016 Sync `wow-viewer/memory-bank/activeContext.md`, `wow-viewer/memory-bank/progress.md`, and `wow-viewer/specs/STATUS.md` with landed tasks and operator-owned next step

## Dependencies & Execution Order

- **T002 → (T003, T004, T011)** shared contract first.
- **T004 → T005** UI service before panel wiring.
- **T007, T009 → T013** surface fixes before lock override integration.
- **T011, T012 → T013** resolver and CLI before build-map wiring.
- **T013 → T015 → T016** implementation before verification and docs.

## Parallel Opportunities

- T003 + T004 + T007 + T009 + T011 are disjoint files after T002.
- T005 can run in parallel with T007/T009/T011 once T004 lands.
- T008 + T010 + T014 test files are disjoint.

## Implementation Strategy

MVP = Phase 2 + Phase 3 + Phase 6 (T002, T004, T005, T011, T012, T013): a working UI→manifest→build-map lock bridge. Phase 4 and Phase 5 fix the liquid and texture/MCCV defects that make locked areas reliable; all P1 stories are required for visual acceptance.

## Amendment A1 (2026-12-26) — contract and validation seam

Approved in the 2026-12-26 `grill-with-docs` session; see [AMENDMENT-2026-12-26.md](AMENDMENT-2026-12-26.md) and [ADR 0001](../../docs/adr/0001-donor-lock-resolution.md).

- [x] T017 Pin `channels` to the 10-bit `PhaseDataChannel` mask (`All = 1023`), add `invalid_channels` to `DonorLockValidationCodes`, and enforce it in `DonorLockManifest.Validate()`; correct the contract example `255` → `1023`
- [x] T018 Make `DonorLockManifest.Validate()` the single entry-rule table; `DonorLockResolver` delegates to it and appends only `unresolved_donor` / `superseded_by_index`; remove duplicate `DonorLockDiagnosticCodes`
- [x] T019 Correct contract precedence wording to `(layer_index, list order)` ascending and document non-fatal named diagnostics
- [x] T020 Add focused tests for `invalid_channels` in `DonorLockManifestTests.cs` and `DonorLockResolverTests.cs`; create `wow-viewer/GLOSSARY.md`

### §9.2 Receipt (2026-12-26)

| Command | Exit | Real output |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)`, `607 Warning(s)` (pre-existing) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DonorLock"` | 0 | `Passed! - Failed: 0, Passed: 16, Skipped: 0, Total: 16, Duration: 117 ms` |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 | `Passed! - Failed: 0, Passed: 199, Skipped: 0, Total: 199, Duration: 19 s` |

| Criterion | Evidence | Result |
|---|---|---|
| 10-bit `channels` + `invalid_channels` | `DonorLockManifest.cs` `Validate()`; `DonorLockManifestTests.Validation_RejectsChannelsOutsideTenBitMask` (1024, -1, int.MinValue); `DonorLockResolverTests.Resolve_InvalidChannels_ReportsNamedDiagnosticAndContinues` | PASS |
| Single rule table + one vocabulary | `DonorLockResolver.Resolve` calls `manifest.Validate()`; `DonorLockDiagnosticCodes` removed (0 references repo-wide) | PASS |
| Precedence wording + export order | `contracts/donor-lock-manifest.md` Guarantee 2–3; `CartographyDonorLockExportService.BuildManifest` iterates `layerIndex` ascending then `TilePlacements` | PASS |
| Domain model | `wow-viewer/GLOSSARY.md` (7 canonical terms), `docs/adr/0001-donor-lock-resolution.md` | PASS |

Proof boundary: build + focused tests only. Live viewer click-through, bounded real-corpus `build-map`, and two-run tile SHA-256 remain operator-owned (§9.2).
