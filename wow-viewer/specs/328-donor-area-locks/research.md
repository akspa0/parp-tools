# Research & Decisions — Spec 328

## R1 — Where do UI locks come from?

**Decision**: Use the existing Cartography layer project (`PhaseLayerProjectFile` / `CartographyProjectStore`) and `PhaseTilePlacement.Locked` / `ChunkMask` / `Channels` / `ZOffset` / `ZScale` / `GroupTransform` as the single source of truth. Add an export action next to the existing Save/Load controls in the Layers panel; no separate UI surface and no new datastore.

**Rationale**: The operator already authors donor-to-target placements via `MinimapDonorToolService` and `DonorTilePickerService`, can set per-placement `Locked` and 16×16 `ChunkMask`, and saves the stack to `<output>/projects/cartography/<map>.layers.json`. `PhaseCompositionPolicy.IsTargetLockedByLayer` already defines lock semantics for live composition.

**Alternatives considered**: A separate lock editor panel (duplicates state, violates "one authoritative home"); exporting from in-memory only (loses persistence/reproducibility).

## R2 — Manifest wire contract

**Decision**: Versioned JSON (`schema_version = 1`) carrying ordered lock entries with `layer_index`, `layer_name` (donor map identifier), `donor_tile_x/y`, `target_tile_x/y`, `channels` (`PhaseDataChannel` bitmask as integer + human-readable names), `chunk_mask_hex` (64 hex chars, 16×16 bits, null = whole tile), `locked`, `included`, `z_offset`, `z_scale`, `rotation_degrees`, `mirror_h/v`, `group_transform`. Resolved targets/layers preserve list order; last writer wins on conflict and conflicts are reported.

**Rationale**: `PhaseLayerProjectFile` already serializes these fields; sharing the contract in `WowViewer.Core.Maps` avoids a Python/duplicate parser and keeps the data tooling in C#.

## R3 — Liquid conformance threshold

**Decision**: Gate donated liquid against the local target fused height field. For each liquid vertex/cell after Z-rebasing, require the liquid surface to be at or below `targetGround + tolerance` for admission; if above, reject the liquid layer for that chunk (or clamp its surface to `targetGround + tolerance` only when a locked liquid override explicitly requests it). Reject `0`-count and non-finite surfaces. Derive the default tolerance from a bounded real-tile control over `original_development` + donor liquid tiles and record the measured value in the evidence receipt; never silently accept a floating layer.

**Rationale**: `MapSurfaceTransferService.ApplyDonorTileSurface` currently applies one chunk-center `dz = ComputeChunkCenterHeightDelta(...)` to all liquid vertices. When donor and target relief differ, that plane floats over ridges. Spec 327 already established the empirical buried-`WL*` gating pattern (`curZ < surfZ + 2.667 yd` in `GuidedWaterwayPriorService.cs`); liquid conformance uses the same evidence-first approach.

**Alternatives considered**: Per-vertex conforming (would reshape authored flat water into terrain-following sheet and break WMO water); accepting all donor liquid (current broken behavior); dropping all donor liquid (loses legitimate waterways).

## R4 — Texture / MCCV dropout root cause

**Decision**: Three coupled fixes: (1) when donor texture layers are applied, apply donor MCCV atomically from the same donor unless authentic target MCCV exists and no `VertexColors` lock overrides; (2) preserve authentic target layers/alpha/MCCV/liquid over automatic donor fill; (3) add a post-transfer per-chunk invariant check (`HasTextureData` ⇒ layers + alpha + MCCV) with a named dropout counter and deterministic minimap-derived fallback where neither authentic nor donor vertex color exists.

**Rationale**: `ApplyDonorTileSurface` currently writes `existing?.AuthenticMccvColors` unconditionally into the output chunk, so a donor-supplied textured chunk with no authentic MCCV gets none; `SanitizeMcnkFlags` then clears the MCCV flag. `TransferTier2DonorSurfaces` skips whole tiles with `AreAllChunksTextured`, and `needTexture`/`needLiquid` only fill absent channels, causing patchwork.

## R5 — Object precedence in locked areas

**Decision**: Lock resolution runs before Tier 1/2/3 object transfer. For any target chunk covered by a valid lock whose channels include `Doodads` or `WorldObjects`, locked donor placements are used; for chunks covered by a valid lock whose channels exclude objects, automatic object candidates whose footprint intersects that chunk are suppressed and counted (`SuppressedLockedAreaObjects`). Outside locked areas, existing Tier 1 `_obj0` propagation and PM4 3D footprint protection remain unchanged (FR-014).

**Rationale**: Preserves the 2026-12-24 object-matching work (currently uncommitted) without entangling it with the new lock feature.

## R6 — Preserving uncommitted work

**Decision**: The working tree carries uncommitted Tier 1 WMO propagation and PM4 hull exclusion changes in `MapObjectTransferService.cs`, `MapBuilderCommand.cs`, `Pm4ModelMatcherCommand.cs`. All Spec 328 edits are additive at separate call boundaries; do not stage, reset, or revert those changes.

## Open Measurement

- Default liquid conformance tolerance in yards: to be measured on a bounded real-tile control before finalizing the constant; recorded in the implementation receipt.
