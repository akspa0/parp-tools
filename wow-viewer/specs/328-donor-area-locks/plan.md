# Implementation Plan: UI-Authored Donor-Area Locks

**Branch**: `328-donor-area-locks` · **Spec**: [spec.md](spec.md)

## Summary

Extend the existing Cartography layer-project UI with an explicit "Export Locked Donors" action that writes a versioned, portable lock manifest, and make `MinimapLab build-map` honor that manifest as authoritative over automatic donor matching, surface/liquid transfer, and object/PM4 transfer for the selected channels. In the same pass, fix the two transfer defects exposed during 2026-12-24 debugging: floating donor liquid (single chunk-center Z delta with no terrain conformance) and silent texture/MCCV drop-out (split donor textures from vertex colors, partial Tier 1 fill).

## Technical Context

- **Language / runtime**: C# (.NET 10), existing `WowViewer.slnx`; ImGuiNET viewer UI; JSON manifests.
- **Primary components**:
  - `src/core/WowViewer.Core/Maps/PhaseComposition.cs`, `PhaseLayerProjectFile.cs` — locked `PhaseTilePlacement`, `PhaseChunkMask`, `PhaseDataChannel`.
  - `src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs` — Layers panel with Save/Load.
  - `src/viewer/WoWViewer/Terrain/CartographyProjectStore.cs` — project path.
  - `tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs`, `MapSurfaceTransferService.cs`, `MapObjectTransferService.cs`, `DonorMatcherCommand.cs`, `Program.cs`.
- **Constraints**: No new members in `WorldScene` or `ViewerApp`; no source file above ~2,000 lines; frozen readers (`AlphaWdtWriter.cs` etc.) untouched; client roots are runtime config, never hardcoded; data tooling is C#; all generated files under `wow-viewer/output/` or spec evidence; `[x]` requires a §9.2 receipt with real output.

## Operator Intent Check

- **Operator's stated problem**: object matching to `original_development` `_obj0`/PM4 is being debugged (uncommitted Tier 1 WMO propagation + 3D footprint protection in `MapObjectTransferService.cs` and `Pm4ModelMatcherCommand.cs` — preserve, do not overwrite); liquid transfer is broken with water floating everywhere; textures and MCCV randomly drop out; operator wants to lock specific areas to donor map layers from the UI based on minimap evidence of earlier versions.
- **Decision**: build the UI→manifest→build-map lock bridge plus liquid/texture/MCCV transfer fixes; preserve uncommitted Tier 1 object work and leave existing Tier 1 `_obj0`/PM4 behavior intact outside locked areas (FR-014).
- **Proof ownership**: agent owns builds, focused unit tests, bounded synthetic/small real-corpus runs; operator owns live viewer smoke, visual acceptance, GPU/training, and full-map builds.

## Phase 0: Research & Decisions

See [research.md](research.md).

- Lock source of truth: existing saved Cartography `.layers.json` (`PhaseLayerProjectFile`) and `PhaseCompositionPolicy` lock semantics. No new datastore, no new UI surface.
- Manifest format: versioned JSON in `WowViewer.Core.Maps` shared by viewer and minimap-lab; see [contracts/donor-lock-manifest.md](contracts/donor-lock-manifest.md).
- Liquid conformance: measured against target fused `height257` (see research.md for threshold derivation protocol); reject or clamp donor liquid whose rebased surface exceeds local terrain tolerance; preserve authentic liquid.
- Texture/MCCV pairing: donor textures carry donor MCCV atomically; authentic MCCV wins over donor MCCV unless an explicit lock requests `VertexColors`; deterministic minimap-derived MCCV fallback otherwise.

## Phase 1: Data Model & Contracts

See [data-model.md](data-model.md) and [contracts/donor-lock-manifest.md](contracts/donor-lock-manifest.md).

## Phase 2: Implementation Slices (dependency ordered)

1. **Slice A — Core contract + UI export** (viewer + core): `DonorLockManifest` model in `WowViewer.Core.Maps`; `CartographyDonorLockExportService` in viewer workbench services; "Export Locked Donors" button in `ArchaeologyPanelService.PhaseLayers.cs` next to Save/Load; unit tests for locked-only export, channel/mask fidelity, layer ordering, empty-project behavior.
2. **Slice B — Lock resolution + build-map wiring** (minimap-lab): `--donor-lock-manifest <file>` on `build-map`; `DonorLockResolver` producing per-tile/per-chunk channel winners with deterministic conflict resolution and named diagnostics; suppress automatic Tier 2 surface and automatic Tier 1/2/3 objects in locked areas; report lock counters.
3. **Slice C — Terrain-conforming liquid + texture/MCCV dropout fixes** (minimap-lab): terrain-conformance gate in `MapSurfaceTransferService` (with named rejection counter), atomic donor texture+MCCV application, authentic preservation, zero-dropout invariant check and counter; locked donor override path for surface channels.
4. **Slice D — Verification & receipt**: focused C# tests for all three slices, bounded real-corpus diagnostic, §9.2 receipt with criterion→evidence table, `STATUS.md` + `activeContext.md` sync.

## Phase 3: Validation Gates

- `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` → 0 errors.
- Focused `dotnet test` on `WowViewer.Core.Tests`, viewer tests, and `MinimapLab.Tests` → all passing.
- Deterministic lock export: two exports of the same project are byte-identical.
- Deterministic build: two assemblies with the same lock manifest produce byte-identical tiles.
- Bounded real-corpus transfer control: zero floating-liquid chunks, zero silent texture/MCCV dropouts, 100% valid locked placements applied.
- Operator-owned: live viewer smoke and visual acceptance of the assembled map.

## Dependencies & Boundaries

- Does not modify frozen MPQ/ADT/WMO/M2/MDX readers or `AlphaWdtWriter.cs`.
- Does not modify uncommitted Tier 1 object-propagation work except to add lock-aware suppression at the call boundary.
- No new datastores; reads donor map layers through existing C# MPQ/Alpha WDT resolution.
