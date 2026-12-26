# Feature Specification: UI-Authored Donor-Area Locks for Development Map Assembly

**Feature Branch**: `328-donor-area-locks`

**Created**: 2026-12-25

**Status**: Draft

**Input**: User description: "read memory bank files, we were debugging the issues with matching objects properly to the original_development obj0 adt data, and pm4 data, and - liquid transfer is a bit broken, as is random drop-out of textures and mccv! liquids are floating all over the place, we need a way to lock in specific areas to be donor'd from the donor map layers from the ui, since I can place appropriate versions of terrain that are based on the data that the minimap indicates is an earlier version of."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Lock a Specific Area to a Chosen Donor from the UI (Priority: P1)

The operator inspects the development minimap, identifies a region whose imagery matches an earlier version of the terrain available in a donor map layer, places that donor onto the target area in the viewer's Cartography / minimap donor tool, marks the placement locked, and saves the layer project. When the map is subsequently assembled, that exact area is built from the chosen donor's terrain, surface layers, vertex color, liquid, and placements instead of whatever the automatic donor matcher would have picked.

**Why this priority**: This is the core request. Automatic matching cannot resolve earlier-version terrain that the operator can identify visually from the minimap; without authoritative locks, every rebuild fights the operator's visual decisions.

**Independent Test**: Place one locked donor tile (or a locked sub-tile chunk region) from a known donor layer onto a development target, export the lock set, run the map assembly, and verify that the assembled target's chosen channels match the locked donor exactly while unlocked tiles are unchanged from the automatic pipeline.

**Acceptance Scenarios**:

1. **Given** a saved Cartography layer project containing at least one locked donor-to-target placement with an explicit channel selection, **When** the operator exports the lock set, **Then** the export succeeds and lists every locked placement with its donor source, target, channel selection, chunk mask, and any Z offset/scale and transform.
2. **Given** an exported lock set and an assembled map, **When** a locked target area is inspected, **Then** its locked channels are taken exclusively from the specified donor and automatic donor or PM4 placement does not overwrite them.
3. **Given** two locked placements that overlap the same target chunk, **When** the lock set is resolved, **Then** precedence is deterministic (later layer in the stack wins over earlier, and within a layer a later explicit placement wins), and the resolution is reported without silently discarding a conflicting lock.
4. **Given** a locked placement whose donor tile cannot be read or has no usable surface data, **When** the map is assembled, **Then** the lock is reported as unfulfilled with an explicit reason and the area falls back to the normal pipeline rather than silently producing a blank or broken tile.

---

### User Story 2 - Terrain-Conforming Liquid Transfer (Priority: P1)

Liquid donated from a matched donor currently appears floating above dry terrain or buried under hills because a single per-chunk vertical offset is applied without checking the target ground. When surface transfer runs, liquid surfaces must be consistent with the target terrain: donated liquid is admitted only where the target terrain can plausibly contain that water surface, and authentic original liquid is preserved rather than displaced by donor liquid.

**Why this priority**: Floating water is one of the two visible defects blocking visual acceptance of the assembled map; it also corrupts any locked area that selects the liquid channel.

**Independent Test**: Run surface transfer on a tile pair with a known height mismatch (donor water in a valley mapped onto a target hill), and verify the donor water is rejected or clamped so that no water surface sits above the local target terrain beyond a documented tolerance; then run a matched valley pair and verify the water is transferred with its surface conforming to the target terrain.

**Acceptance Scenarios**:

1. **Given** a donor liquid layer and a target chunk whose ground height is above the donor liquid surface after Z-rebasing by more than the allowed tolerance, **When** surface transfer runs, **Then** that liquid layer is not donated into that chunk and the reason is counted in the transfer report.
2. **Given** a donor liquid layer whose surface is within tolerance of the target terrain and a valid locked liquid override, **When** surface transfer runs, **Then** the liquid heights are rebased to the target terrain and vertex heights remain finite and ordered (minimum height <= maximum height).
3. **Given** an authentic original ADT chunk that already carries liquid, **When** automatic donor surface transfer runs, **Then** the authentic liquid is preserved and not replaced by a floating donor liquid.

---

### User Story 3 - No Silent Drop-Out of Textures or MCCV (Priority: P1)

Texture layers, alpha maps, and vertex colors (MCCV) currently disappear on some chunks during assembly when a chunk lacks authentic MCCV or when partial donor coverage leaves gaps. Every chunk in a built tile must end up with a coherent surface: either authentic layers and MCCV, donor layers and donor MCCV from the same source, or a deterministic minimap-derived fallback — never an unexplained blank or mixed partial chunk.

**Why this priority**: Random texture and vertex-color drop-out is the other visible defect blocking visual acceptance, and it also makes locked donor areas unreliable.

**Independent Test**: Build a tile with mixed authentic and donor chunks (including a donor with textures but no authentic MCCV, and a donor with no textures), then inspect all 256 chunks for the invariant that textured chunks have both layers and vertex color data and that no chunk silently loses previously assigned layers or MCCV.

**Acceptance Scenarios**:

1. **Given** a donor chunk with texture layers and donor vertex color, **When** it is applied to a target chunk that has neither, **Then** the target receives the donor layers, alpha, and vertex color together from the same donor.
2. **Given** a target chunk with authentic texture layers or authentic MCCV, **When** automatic donor surface transfer runs, **Then** neither is overwritten or dropped by a lower-priority donor.
3. **Given** a built tile, **When** its chunk surface table is inspected, **Then** every textured chunk has matching layer indices, alpha data, and vertex color, and the count of chunks with dropped or mismatched surface data is zero.

---

### User Story 4 - Authoritative Locks Across Objects and Rebuilds (Priority: P2)

A locked donor area is stable across repeated builds and governs object placement as well as terrain surface. Automatic PM4 or donor object transfer must not inject conflicting objects into a locked area unless the operator explicitly includes the object channel, and two runs with the same lock set must produce identical output.

**Why this priority**: Without object and determinism guarantees, visual acceptance of locked areas regresses on every rebuild.

**Independent Test**: Build the same map twice with the same lock set and compare per-tile output hashes; then add a PM4 object candidate inside a locked area with objects excluded and verify the candidate is suppressed.

**Acceptance Scenarios**:

1. **Given** the same inputs and lock set, **When** the map is assembled twice, **Then** every generated tile file is byte-identical.
2. **Given** a locked area whose channel selection excludes objects, **When** PM4 or donor object transfer runs, **Then** no automatic object is added inside that locked area and the suppression is counted in the transfer report.
3. **Given** a locked area whose channel selection includes objects, **When** the map is assembled, **Then** the locked donor's placements are rebased into the target frame and take precedence over automatic candidates in that area.

---

### Edge Cases

- A lock whose target or donor coordinate is outside `[0, 63]`, or whose chunk mask is empty, is rejected with a named reason and does not affect other locks.
- A locked donor source from an Alpha (0.5.3) WDT, a standard LK (3.0.1/3.3.5) MPQ, or a loose guide ADT is resolved through the existing donor resolution path without hardcoding machine-local client roots.
- A lock that covers only part of a tile leaves unlocked chunks of that tile on the automatic pipeline, with a documented seam behavior at the lock boundary.
- A saved Cartography project with no locked placements exports an empty lock set and the map assembly behaves exactly as before.
- A locked area with `Channels = None` contributes nothing and is reported as a no-op rather than blocking automatic transfer.
- Corrupt or unreadable donor tiles are skipped with a named reason; a failed lock never crashes the build.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The viewer UI MUST provide an explicit action to export the current layer project's locked donor placements as a portable lock manifest, including layer order, donor map identifier, donor tile coordinate, target tile coordinate, channel selection, chunk mask, Z offset/scale, and transforms.
- **FR-002**: The lock manifest MUST be human-readable, versioned, and reloadable by the map assembly step without depending on viewer runtime state or machine-local paths.
- **FR-003**: The map assembly MUST accept the lock manifest as an optional input and treat valid locked placements as authoritative over automatic donor matching, automatic surface transfer, and automatic object/PM4 transfer for the selected channels only.
- **FR-004**: For each locked placement, the map assembly MUST resolve the specified donor tile (including Cataclysm split `_tex0`/`_obj0` companions and Alpha WDT tiles) and apply only the selected channels to the masked target chunks.
- **FR-005**: Lock conflict resolution MUST be deterministic and MUST report every ignored or superseded lock with a named reason.
- **FR-006**: When a locked placement names a donor or target that cannot be resolved, the assembly MUST record a named unfulfilled-lock diagnostic and continue building the remaining tiles.
- **FR-007**: Automatic liquid transfer MUST gate donated liquid against the target terrain height after Z-rebasing, admitting liquid only where the surface is within a documented tolerance of the local target ground, and MUST count rejected liquid chunks in the transfer report.
- **FR-008**: Surface transfer MUST NOT replace authentic original texture layers, alpha, MCCV, or liquid with automatic donor data; donor data fills missing channels only, except where an explicit lock overrides.
- **FR-009**: When donor texture layers are applied, the same donor's MCCV (or a deterministic MCCV derived from that donor's surface) MUST be applied with them so layers and vertex colors cannot be split across sources.
- **FR-010**: The assembly MUST guarantee that every textured chunk has valid layer references, alpha data, and vertex color, and MUST report zero silent texture/MCCV dropouts.
- **FR-011**: Automatic object transfer MUST respect locked areas' channel selections: objects are suppressed inside locked areas whose channel selection excludes objects, and explicit locked object placements take precedence over automatic candidates.
- **FR-012**: The assembly report MUST record lock counts (applied, conflicted, unfulfilled, suppressed objects), liquid rejection counts, and surface dropout counts alongside existing tier statistics.
- **FR-013**: Repeated assembly with identical inputs and lock manifest MUST be byte-identical for all generated tile files.
- **FR-014**: Existing Tier 1 authentic `_obj0` / PM4 object-matching behavior outside locked areas MUST remain unchanged.

### Key Entities *(include if feature involves data)*

- **Donor Lock Manifest**: Versioned collection of lock entries produced from the layer project; each entry binds a target tile (and optional 16×16 chunk mask) to a donor map/tile and a channel selection.
- **Lock Entry**: A single authoritative donor-to-target binding with layer order, channel mask (height, texture/MCAL/MCLY/MCSH, MCCV, liquid/MH2O, objects/MDDF/MODF), optional chunk mask, Z offset/scale, and dihedral transform.
- **Surface Transfer Report**: Per-run counters covering authentic and donor textured/liquid chunks, rejected floating-liquid chunks, and texture/MCCV dropouts.
- **Cartography Layer Project**: Human-editable saved stack of donor layers with explicit placed tiles, lock flags, and channel settings; the source of truth for exporting locks.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An operator can place a donor on the minimap, lock it, save, export, and assemble a map in one uninterrupted workflow with no manual file editing.
- **SC-002**: 100% of valid locked placements in a bounded test set are applied to their selected channels in the assembled output; 0 locked placements are silently ignored.
- **SC-003**: In a bounded real-corpus run, 0 chunks have textured layers without matching alpha and vertex color, and 0 authentic original texture/MCCV/liquid chunks are overwritten by automatic donor data.
- **SC-004**: In a bounded floating-liquid control (donor water rebased onto terrain well above it), 100% of implausible donor liquid chunks are rejected or clamped, and 0 water surfaces float above the local target ground beyond tolerance.
- **SC-005**: Two consecutive assemblies with the same lock manifest produce 100% byte-identical tile files.
- **SC-006**: All existing automated surface, object, and PM4 matcher tests remain passing after the change.

## Assumptions

- The viewer's Cartography layer project and minimap donor placer are the UI of record for authoring locked areas; this spec extends them with export and manifest consumption rather than introducing a separate UI surface.
- The development map is the target; `test_data/original_development` is the authentic base, and donor map layers are read through existing C# MPQ / Alpha WDT resolution with client roots supplied at runtime.
- Channel granularity for v1 is the existing `PhaseDataChannel` set (heightmap, texture layers, shadows, holes, vertex color, liquid, doodads, world objects), plus per-placement chunk masks where already supported.
- Terrain-conforming liquid tolerance is derived from measured real-tile controls rather than guessed; a bounded diagnostic run records the chosen threshold.
- All generated artifacts stay under `wow-viewer/output/` or the owning spec's evidence directory; operator-owned runs (real client proof, visual smoke, GPU jobs) are not performed by the agent.
