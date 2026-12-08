# Feature Specification: Corpus-Wide Tile Regeneration

**Feature Branch**: `310-corpus-tile-regeneration`

**Created**: 2026-12-08

**Status**: Draft

**Input**: Operator request: "we have images that are aligned to the map tile grid from earlier and
random eras of the game. If we provide these tile images, we would want to be able to search the
entire game corpus and have each and every tile matched visually, to regenerate a map from all the
found donor tiles... options for what to transpose or create, from what clients we have in a folder...
the viewer to gain the ability to just point at a folder of clients and switch between their data
for the currently loaded map, with a simple set of options to choose from for regenerating a
specific era or the full corpus at once. We just need to index the data stored in the game clients
a bit better than what exists on the surface (listfile)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Corpus index (Priority: P1)

An operator points the tool at a folder of game clients. The tool indexes every map's tile data
(minimaps, terrain, textures, layers, liquid) by build, map and tile, so later steps can query
"which clients have a tile at this location" without guessing from the listfile.

**Independent Test**: Point at a folder containing at least two clients; the index lists each
build, map and tile with its available data kinds, and a query for one tile returns every client
that carries it.

**Acceptance Scenarios**:

1. **Given** a client folder, **When** the indexer runs, **Then** it records build, map, tile and
   the data kinds present (minimap, terrain, textures, layers, alpha, liquid).
2. **Given** a tile that exists in two clients, **When** it is queried, **Then** both clients are
   returned with their data kinds.

### User Story 2 - Visual tile matching across the corpus (Priority: P1)

For every tile of the map being regenerated, the tool finds the visually closest tile anywhere in
the indexed corpus, across eras, recording the donor build, donor map, donor tile, similarity and
any rotation/mirror/offset needed.

**Independent Test**: For a known tile with a donor in another era, the matcher returns that donor
above the similarity gate; a tile with no donor is listed unmatched.

**Acceptance Scenarios**:

1. **Given** an indexed corpus and a source map, **When** matching runs, **Then** each source tile
   gets the best donor per build and a chosen donor under the era-preference rule.
2. **Given** a tile with no donor at or above the gate, **When** the ledger is written, **Then** the
   tile is listed unmatched rather than given a weak donor.

### User Story 3 - Selective regeneration (Priority: P2)

An operator chooses what to transpose from the donors — terrain and normals, textures, layer
masks/alpha, liquid — and whether to regenerate one era or the whole corpus. Only data that is
missing in the target is replaced; existing data is kept.

**Independent Test**: A regeneration run with "terrain only" changes MCVT/MCNR on the selected
tiles and leaves textures/layers byte-identical; a second run with "textures only" does the
opposite.

### User Story 4 - Viewer data-source switch (Priority: P2)

In the viewer, the operator points at a folder of clients and switches the loaded map's data source
between them, or regenerates a chosen era/corpus into the current map, without restarting.

**Independent Test**: With two clients indexed, the viewer switches the loaded map from one client's
data to the other's and redraws with the new source.

## Edge Cases

- A client that carries no minimaps cannot be matched visually; it is indexed for its other data.
- A donor tile that is rotated or mirrored against the source is still matched and the transform is
  recorded.
- A tile whose donor data is partial (terrain but no textures) fills only the missing fields.
- Two clients that share a build are not double-counted.

## Requirements *(mandatory)*

- **FR-001**: The system MUST index any operator-provided folder of clients by build, map and tile,
  recording the data kinds present per tile.
- **FR-002**: The index MUST be queryable per tile to list every client that carries it.
- **FR-003**: The matcher MUST compare each source tile against the whole indexed minimap corpus
  and record the best donor per build.
- **FR-004**: The matcher MUST handle rotation, mirror and sub-tile translation between source and
  donor, and record the transform used.
- **FR-005**: The matcher MUST prefer the earliest era that clears the similarity gate.
- **FR-006**: Regeneration MUST expose independent options for terrain+normals, textures, layer
  masks/alpha, and liquid.
- **FR-007**: Regeneration MUST replace only data that is missing or explicitly selected; existing
  data is preserved.
- **FR-008**: Regeneration MUST be selectable for one era or the whole corpus in one run.
- **FR-009**: The viewer MUST accept a client-folder root and switch the loaded map's data source
  without a restart.
- **FR-010**: Every regeneration MUST emit a transactional lineage manifest (source build, map,
  tile, transform, fields changed, hashes).

## Success Criteria *(mandatory)*

- **SC-001**: The index covers every client in the folder and every tile each client carries.
- **SC-002**: A tile present in two clients is returned by one query with both sources.
- **SC-003**: For a known cross-era donor, the matcher ranks that donor first above the gate.
- **SC-004**: A terrain-only regeneration leaves 100% of texture/layer bytes identical; a
  texture-only run leaves 100% of terrain bytes identical.
- **SC-005**: A regeneration run emits a lineage manifest naming the source and changed fields for
  every touched tile.
- **SC-006**: The viewer switches between two client sources for the same map in one session.

## Assumptions

- The operator supplies the client folder; client roots remain runtime configuration.
- Minimaps are the primary visual signal; terrain/WDL are secondary gates.
- The existing matcher (`multi_era_donor_matcher.py`), cell matcher (`wdl_cell_matcher_fast.py`) and
  lineage probe (`donor_restoration_probe.py`) are the starting tooling.
- No runtime, visual or client proof is claimed by the indexing or matching steps.

## Out of Scope

- Training the minimap→texture/layer model (a later spec).
- Modifying the donor clients.
- Reconstructing data that no donor carries.