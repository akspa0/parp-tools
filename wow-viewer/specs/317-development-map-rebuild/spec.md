# Feature Specification: Development Map Rebuild from Minimaps

**Feature Branch**: `317-development-map-rebuild`

**Created**: 2026-12-14

**Status**: Draft

**Input**: User description: "Get the development map working. The minimaps are the only real hint for how things need to be read, decoded or segmented. Pair every minimap to its real tile, use the v50/v60 dataset curation tooling to filter bad data, and rebuild the map from a minimap image tile with a depth model (DepthAnything, models under `j:\fresh\models\`). Fix the writer so it stops producing isolated 3x3 chunk pastes with empty surroundings; the output must be contiguous, smooth, textured and MCCV-coloured, and must not mar the real landscape we already have."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Rebuild a tile from its minimap (Priority: P1)

An operator opens the development map in the viewer and sees a complete, smooth, textured, MCCV-coloured terrain instead of isolated 3x3 chunk patches surrounded by empty tiles. Each tile's terrain is derived from its own minimap image, not from a random donor chunk.

**Why this priority**: This is the immediate deliverable. Without it, every other lane is built on a patchwork base that the operator rejects.

**Independent Test**: Pick a development tile with a minimap but no real ADT. Run the rebuild. The output tile is non-flat, textured/MCCV-coloured, and its height correlates with the minimap's shading. Repeat on a tile with a real ADT and confirm the real terrain is preserved.

**Acceptance Scenarios**:

1. **Given** a development tile with a minimap and no real ADT, **When** the rebuild runs, **Then** the output tile is non-flat, fully coloured, and contiguous with its neighbours.
2. **Given** a development tile with a real ADT, **When** the rebuild runs, **Then** the real terrain is preserved byte-for-byte and only missing data is filled.
3. **Given** a minimap tile, **When** the depth model estimates height, **Then** the estimated height is within the agreed MAE of the real tile's height where a real tile exists.

---

### User Story 2 - Contiguous regions, not 3x3 patchwork (Priority: P1)

The writer must produce contiguous terrain regions of at least 4x4 chunks (the engine's tile read granularity), never isolated 3x3 chunk pastes with empty surroundings. A pasted region must meet its neighbours smoothly.

**Why this priority**: The current writer's 3x3 patches are the specific defect the operator keeps rejecting. Fixing it is a prerequisite for any acceptable output.

**Independent Test**: Run the writer on a bounded tile set. Assert that every written region is at least 4x4 chunks, that no written chunk is surrounded by empty chunks, and that the seam between written and preserved terrain is manifold (shared heights and normals agree).

**Acceptance Scenarios**:

1. **Given** a brush/region match, **When** the writer runs, **Then** the whole region (>=4x4 chunks) is written, not just the matched members.
2. **Given** a written region adjacent to preserved terrain, **When** the writer finishes, **Then** the shared edge heights and normals agree and no cliff/spike appears.
3. **Given** a written region, **When** the output is inspected, **Then** no written chunk is surrounded by empty chunks.

---

### User Story 3 - Curation gates filter bad data (Priority: P2)

The v50/v60 dataset curation tooling (buckets, height-normal mismatch, non-finite signals, has-flag truthfulness) is applied to every donor tile and every rebuilt tile, so bad data never enters the final map.

**Why this priority**: The v316 tooling currently lacks the curation gates the v50/v60 datasets had. Without them, bad donors and bad reconstructions silently enter the output.

**Independent Test**: Feed a known-bad donor (non-finite heights, height-normal mismatch) through the pipeline. The curation gate rejects it and records the reason. Feed a known-good donor; it passes.

**Acceptance Scenarios**:

1. **Given** a donor tile with non-finite heights, **When** the pipeline runs, **Then** the donor is rejected with a named reason and never written.
2. **Given** a rebuilt tile, **When** curation runs, **Then** the tile's bucket and mismatch findings are recorded in the run manifest.

---

### User Story 4 - Brush database and visual minimap model (Priority: P3)

The long-term goal: a known database of the game's unique brushes/pastes, and a visual model that reads a minimap and identifies which brushes/pastes it contains, so the map can be rebuilt from the minimap alone.

**Why this priority**: This is the full vision, but it depends on the P1/P2 deliverables being correct first.

**Independent Test**: Given a minimap tile, the model returns the brush/paste identities it detects, and the rebuild using those brushes matches the real tile within the agreed MAE.

**Acceptance Scenarios**:

1. **Given** a minimap tile, **When** the visual model runs, **Then** it returns the detected brush/paste identities with confidence.
2. **Given** the detected brushes, **When** the rebuild runs, **Then** the result matches the real tile within the agreed MAE.

---

### Edge Cases

- A minimap tile with no real ADT and no donor match: the tile must be rebuilt from the minimap depth model, not left empty.
- A minimap tile that is flat (ocean/void): the rebuild must produce a flat tile, not a fabricated hill.
- A donor tile whose height-normal relationship is inconsistent: the curation gate must reject it.
- A written region that crosses a tile boundary: the seam must be manifold on both tiles.
- A minimap whose shading is ambiguous (multiple depth interpretations): the model must report low confidence rather than guess.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST pair every development minimap tile with its real ADT tile (where one exists) and record the pairing.
- **FR-002**: The system MUST estimate a 257x257 height field from a minimap image tile using a depth model (DepthAnything or an equivalent tuned model).
- **FR-003**: The system MUST write contiguous terrain regions of at least 4x4 chunks; it MUST NOT write isolated 3x3 chunk pastes with empty surroundings.
- **FR-004**: The system MUST preserve real base terrain byte-for-byte and only fill missing data.
- **FR-005**: The system MUST apply the v50/v60 curation gates (buckets, height-normal mismatch, non-finite signals, has-flag truthfulness) to every donor and rebuilt tile, and reject bad data with a named reason.
- **FR-006**: The system MUST bake MCCV from the minimap so every output tile is coloured, even when donor textures do not resolve.
- **FR-007**: The system MUST feather the seam between written and preserved terrain so shared heights and normals agree.
- **FR-008**: The system MUST record per-tile provenance (source, model, confidence, curation result) in a run manifest.
- **FR-009**: The system MUST be deterministic: two runs on the same inputs produce byte-identical outputs.

### Key Entities

- **Minimap tile**: a 256x256 image for one development tile, paired with its real ADT tile where one exists.
- **Height field**: the 257x257 absolute-Z lattice for one tile, estimated from the minimap or taken from a real ADT.
- **Brush/paste**: a multi-chunk/multi-tile region of sculpted-and-painted terrain, identified by its cell-level match and stored in the brush database.
- **Curation record**: the bucket and mismatch findings for one tile, used to accept or reject it.
- **Run manifest**: the per-tile provenance and curation results for one rebuild run.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of written regions are at least 4x4 chunks and contiguous; 0 isolated 3x3 patches.
- **SC-002**: 100% of output tiles are coloured (MCCV or textures); 0 gray tiles.
- **SC-003**: On tiles with a real ADT, the rebuilt height MAE is within the agreed threshold (target <= 8 yd).
- **SC-004**: 100% of rejected donors carry a named curation reason; 0 silent drops.
- **SC-005**: Two runs on the same inputs produce byte-identical outputs.
- **SC-006**: The operator can open the output map in the viewer and see a smooth, contiguous, textured landscape with no patchwork.

## Assumptions

- The development minimaps are the authoritative per-tile visual signal; they exist for 2,252 tiles.
- The v50/v60 curation tooling in `data-harvester/` is the reference for the gates.
- DepthAnything models are available under `j:\fresh\models\`; tuning is allowed.
- The real base terrain (976 tiles with span >= 1 yd) is preserved; only missing data is rebuilt.
- The brush database and visual minimap model are the long-term goal; this spec's P1/P2 are the immediate deliverable.
