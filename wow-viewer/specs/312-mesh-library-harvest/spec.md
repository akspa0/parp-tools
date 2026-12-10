# Feature Specification: Mesh Library Harvest & Minimap Mesh Identification

**Feature Branch**: `312-mesh-library-harvest`

**Created**: 2026-12-09

**Status**: Draft

**Input**: User description: "use speckit - I think I figured out a means of building a fast regeneration tool - harvest the mcvt heightmap data from a bunch of clients and their maps, divvy up that data into terrain cell mesh data, and collections of macro groups of that data, so we build a known library of cell and chunk and ADT mesh data that is fully structured and indexed and all known pattterns are stored in a tensorstore with the zarr v3 driver, in structured jsonl or otherwise, with a sqlite db and fts5, alongside gemmaembedding2 -based embeddings that we can search through, instantly, and identify any minimap's mesh data from, through image analysis only."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Harvest and index a terrain mesh library (Priority: P1)

As a terrain-restoration engineer, I want to harvest the MCVT heightmap data from a corpus of client maps and split it into reusable terrain cells, chunk meshes and ADT-sized macro-groups, so that a structured, searchable library of known mesh patterns exists instead of re-deriving terrain from scratch each time.

**Why this priority**: Without the indexed library, every regeneration starts from raw PM4/WDL inference. A one-time harvest that produces a queryable library is the foundation the other stories depend on, and it delivers value on its own (a catalog of known terrain patterns with provenance).

**Independent Test**: Run a bounded harvest over a small set of on-hand client maps; confirm the output contains cell/chunk/ADT records with source provenance and that the same harvest run twice produces an identical index digest.

**Acceptance Scenarios**:

1. **Given** a configured set of client map roots, **When** a bounded harvest runs, **Then** every readable ADT contributes its MCVT heightmap split into terrain cells, chunk meshes and ADT macro-groups, each carrying source map/tile provenance.
2. **Given** an ADT in the corpus with no MCVT payload or an unreadable file, **When** the harvest runs, **Then** that tile is skipped with a recorded reason and the harvest continues without corrupting the index.
3. **Given** two harvest runs over the same inputs with the same configuration, **When** both complete, **Then** the resulting index digests are identical (deterministic, byte-stable records).
4. **Given** a harvest interrupted partway, **When** it is resumed, **Then** already-indexed tiles are not duplicated and the final index matches a clean single run.

---

### User Story 2 - Identify a minimap's mesh from image analysis alone (Priority: P1)

As a terrain-restoration engineer, I want to supply a minimap image and have the system return the mesh pattern(s) it most likely corresponds to, using image analysis against the indexed library, so that I can identify the underlying terrain without any PM4, WDL or companion ADT for that tile.

**Why this priority**: This is the core capability the operator asked for — "identify any minimap's mesh data from, through image analysis only." It is independently valuable: a user can classify a minimap even before any regeneration is attempted.

**Independent Test**: Feed a known minimap whose source ADT is in the library; confirm the top-ranked candidate is the matching mesh with a reported confidence, and that a minimap with no corresponding pattern returns an explicit "no confident match" result rather than a fabricated one.

**Acceptance Scenarios**:

1. **Given** a harvested library and a minimap image from a tile in that library, **When** identification runs, **Then** the system returns a ranked list of candidate mesh patterns with similarity scores and source provenance, with the true pattern in the top results.
2. **Given** a minimap with no corresponding mesh in the library, **When** identification runs, **Then** the system reports "no confident match" and does not invent a pattern.
3. **Given** an ambiguous minimap matching several near-identical patterns, **When** identification runs, **Then** all plausible candidates are returned with scores so the operator can decide, rather than a single silent guess.
4. **Given** the same minimap queried twice, **When** identification runs both times, **Then** results are identical (deterministic ranking).

---

### User Story 3 - Regenerate an ADT from a matched mesh (Priority: P2)

As a terrain-restoration engineer, I want to feed an identified mesh pattern into the existing ADT regeneration path so that a target tile's terrain can be produced from a known library match instead of slow inference, so that regeneration is fast and grounded in real harvested geometry.

**Why this priority**: This is the payoff of the library — "fast regeneration." It depends on Stories 1 and 2 but is independently testable by supplying a known mesh match directly.

**Independent Test**: Supply a matched mesh for a target tile and run regeneration; confirm the produced ADT has a valid 256-chunk MCVT mesh, passes structural validation, and is produced faster than the current WDL+MPRL+MPRR inference baseline.

**Acceptance Scenarios**:

1. **Given** an identified mesh pattern and a target tile, **When** regeneration runs, **Then** a structurally valid ADT terrain mesh is produced with provenance recording the source pattern.
2. **Given** a matched mesh whose dimensions do not fit the target tile, **When** regeneration runs, **Then** the system reports the mismatch and does not emit a malformed ADT.
3. **Given** the same mesh and target, **When** regeneration runs twice, **Then** outputs are byte-identical.

---

### User Story 4 - Provenance, determinism and operator verification (Priority: P3)

As the operator, I want every harvested pattern, match and regenerated tile to carry provenance and be verifiable, so that I can trust and audit the library and keep expensive jobs under my control.

**Why this priority**: Governance and trust are required before the library can be used for real restoration; it is independently testable by auditing records and receipts.

**Independent Test**: Audit a harvest + match + regeneration run end to end; confirm every record traces to a source map/tile, every claim has a receipt with real output, and no GPU/billed job ran without operator authorization.

**Acceptance Scenarios**:

1. **Given** any library record or match result, **When** audited, **Then** its source map, build and tile are traceable.
2. **Given** a completed run, **When** its receipt is checked, **Then** it contains commands, exit status and a criterion-to-evidence table with real output.
3. **Given** a job that would consume GPU or billed resources, **When** the tool is asked to run it, **Then** it prepares the exact command and stops for operator approval instead of executing it.

---

### Edge Cases

- A client map root is missing, unreadable or contains no ADTs — the harvest records the condition and continues with the remaining roots.
- Two or more maps contain byte-identical mesh patterns — the library keeps one canonical pattern with multiple provenance links rather than silent duplicates.
- A minimap is low-resolution, heavily compressed or partially occluded — identification returns lower-confidence ranked candidates and never fabricates a match.
- The embedding model is unavailable or the environment is offline — the tool reports the dependency clearly and falls back to non-embedding structured/full-text search where possible, marking the reduced-confidence mode.
- The corpus is large enough to exceed memory — harvesting and indexing proceed in bounded batches with resumable state.
- An index is corrupted or partially written — the tool detects it and can rebuild from source records without data loss.
- A matched mesh has holes or liquid flags the target does not expect — regeneration preserves the match's structure and records the difference rather than silently dropping it.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST harvest MCVT heightmap data from a configured set of client map roots and split it into terrain-cell, chunk-mesh and ADT-macro-group records.
- **FR-002**: System MUST store every harvested record with source provenance (map, build, tile) and a content-derived identity so identical patterns can be deduplicated.
- **FR-003**: System MUST persist the structured mesh library in an indexed array store using the zarr v3 driver (with structured JSONL as an alternate representation), so patterns can be read by coordinate or identity.
- **FR-004**: System MUST persist a searchable metadata index with full-text search capability for pattern attributes and provenance.
- **FR-005**: System MUST generate and store embedding vectors for minimap images and mesh patterns using the operator-named gemma-embedding-2 model family, so similarity search can rank candidates.
- **FR-006**: System MUST accept a minimap image and return a ranked list of candidate mesh patterns with similarity scores and provenance, using image analysis alone (no PM4/WDL/companion ADT input).
- **FR-007**: System MUST return an explicit "no confident match" result when no candidate meets a configurable confidence threshold, and MUST NOT fabricate a pattern.
- **FR-008**: System MUST support a configurable confidence threshold and a maximum number of returned candidates.
- **FR-009**: System MUST feed an identified mesh pattern into the existing ADT regeneration path to produce a structurally valid 256-chunk terrain mesh for a target tile.
- **FR-010**: System MUST validate regenerated ADTs for chunk count, MCVT vertex count and shared-edge continuity before declaring success.
- **FR-011**: System MUST be deterministic: identical inputs and configuration produce identical index digests, match rankings and regenerated ADT bytes.
- **FR-012**: System MUST support resumable, bounded-batch harvesting so large corpora and interrupted runs do not duplicate or lose records.
- **FR-013**: System MUST keep all generated artifacts under a project-managed output root and MUST NOT hardcode machine-local client paths into source or tests.
- **FR-014**: System MUST treat existing frozen ADT/MCVT readers as read-only inputs and MUST NOT modify them.
- **FR-015**: System MUST prepare exact commands for GPU, training or billed operations and stop for operator approval rather than executing them.
- **FR-016**: System MUST emit a §9.2-style receipt for each harvest, identification and regeneration run with commands, exit status and a criterion-to-evidence table using real output.
- **FR-017**: System MUST detect a corrupted or partial index and support rebuilding it from source records.

### Key Entities *(include if feature involves data)*

- **Terrain Cell**: The smallest reusable MCVT heightmap unit, with its height samples, source map/build/tile and content identity.
- **Chunk Mesh**: A 16×16-cell chunk assembled from terrain cells, with edge-continuity metadata and provenance.
- **ADT Macro-Group**: An ADT-sized collection of chunk meshes forming a known whole-tile pattern, with provenance and a content identity.
- **Mesh Library Index**: The persisted, structured, searchable store of cells, chunks and macro-groups (array store + full-text metadata + embeddings).
- **Minimap Embedding**: The vector representation of a minimap image used for similarity search.
- **Match Result**: A ranked candidate (mesh pattern, score, provenance) or an explicit no-confident-match outcome for a queried minimap.
- **Harvest Run**: A bounded, resumable ingestion operation over configured client roots, with a manifest and digest.
- **Regeneration Proposal**: A target tile plus the matched mesh and the resulting validated ADT, with provenance and a receipt.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A bounded harvest of a configured client corpus completes and produces cell, chunk and ADT records for 100% of readable ADTs, with every record carrying source provenance.
- **SC-002**: For 95% of minimaps whose source pattern is in the library, the correct mesh appears in the top-ranked results returned by image-only identification.
- **SC-003**: A minimap with no corresponding library pattern returns an explicit no-confident-match result in 100% of cases, with zero fabricated patterns.
- **SC-004**: Ranked identification results are returned quickly enough to feel instantaneous to the operator (sub-second for a single query on a bounded library), with measured query latency recorded in the receipt.
- **SC-005**: Regeneration from a matched mesh produces a structurally valid 256-chunk ADT in measurably less time than the current WDL+MPRL+MPRR inference baseline on the same target set.
- **SC-006**: Two identical harvest runs produce identical index digests, and two identical identification or regeneration runs produce identical outputs.
- **SC-007**: 100% of library records, match results and regenerated tiles are traceable to a source map, build and tile in an audit.
- **SC-008**: Zero GPU, training or billed jobs execute without recorded operator approval; exact commands are prepared instead.

## Deferred / Out of Scope (operator directive 2026-12-09)

The operator clarified that a **minimap identification model is still needed "in between it all"** — between the harvested mesh library and fast regeneration — but that this model is **far out in the distance and is deferred for now**. Concretely:

- **User Story 2 (image-only minimap→mesh identification), FR-005, FR-006, FR-007, FR-008 and SC-002/SC-003/SC-004 are deferred.** They remain documented as the intended long-term direction but are NOT part of the current work.
- The current, active work is the **regeneration task** (Slice H of Epic 311): fixing generated-ADT chunk joins, copying Museum MCCV, and texture/alpha transfer. This spec does not supersede or redirect that work.
- Near-term scope for this spec, when resumed, is the harvest/index foundation (Story 1) and regeneration-from-a-known-match (Story 3) with a supplied match; automatic image-based identification is a later phase gated on the deferred model.

## Assumptions

- The client map corpus is already on hand or operator-configured; client roots are runtime configuration and are never hardcoded into source or portable tests.
- The operator-named gemma-embedding-2 model family is the intended embedding backend; the design may keep the backend pluggable, but the default must be that family.
- Existing frozen ADT/MCVT readers are consumed read-only; this feature builds a new library layer above them.
- Regeneration output stays under a project-managed output root and reuses the existing ADT writer and validation path where possible.
- This feature complements Specs 310 (Corpus-Wide Tile Regeneration) and 311 (Donor-Map Restoration); it does not supersede their receipts or claims.
- GPU, training and billed operations are operator-owned; the tool prepares commands and waits for approval.
- "Instantly" is interpreted as sub-second single-query latency on a bounded library, with larger-corpus targets set during planning and recorded in the receipt.
