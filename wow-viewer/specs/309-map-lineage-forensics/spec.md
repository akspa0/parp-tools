# Feature Specification: Map Lineage & Editor-Construction Forensics

**Feature Branch**: `309-map-lineage-forensics`

**Created**: 2026-12-08

**Status**: Draft

**Input**: Operator observation: "ADTs will have a band of map chunks along their perimeter that are flagged for water... another aspect of determining parent/child relationships between the entire map corpus... build out a map lineage tool that maps out precisely when and where things were created and sourced from... top-down analysis of the data files to determine how they all had to have been constructed... The map chunk flags directly say to the wow map generator that an ocean exists, and at the very least, that means a band of data, which is abused elsewhere for either an undo buffer or means of stuffing junk data (erased map terrain data, mainly!) into somewhere on the map where it could be recovered."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Water-band signature (Priority: P1)

An operator wants to know which ADTs carry the perimeter water band that older or copy/pasted maps
show (DeadminesInstance, Designer Island), because that band is a lineage fingerprint and a likely
place erased terrain data was stuffed.

**Independent Test**: Run the band detector over a map corpus; every tile reports its perimeter and
interior water-flag rates, and tiles with a perimeter-only band are listed separately.

**Acceptance Scenarios**:

1. **Given** a map folder, **When** the detector runs, **Then** each tile reports perimeter water
   chunks, interior water chunks, and a `bandOnly` flag.
2. **Given** the development corpus, **When** the detector runs, **Then** the result is recorded
   even if no band is found, so the absence is evidence too.

### User Story 2 - Chunk-flag + MPRR lineage correlation (Priority: P2)

An operator wants to correlate MCNK flags and MPRR leaf types across maps to find parent/child
relationships that are not visible on the surface.

**Independent Test**: For a candidate parent/child pair, the flag/leaf-type correlation separates
them from an unrelated pair.

### User Story 3 - Editor-construction timeline (Priority: P3)

An operator wants a map lineage graph: which map, tile or chunk was copied from which, and in what
order, to reconstruct how the editor built the corpus.

**Independent Test**: The lineage graph lists at least one parent→child edge with evidence, and
unrelated maps have no edge.

## Requirements *(mandatory)*

- **FR-001**: The system MUST read MCNK flags per chunk and classify the perimeter ring vs interior.
- **FR-002**: The system MUST treat the water flags (`0x08` MCLQ, `0x40` MH2O) as the band signal and
  report the band rate per tile and per map.
- **FR-003**: The system MUST correlate MCNK flags and MPRR leaf types across candidate map pairs.
- **FR-004**: The system MUST emit a lineage manifest with parent→child edges and their evidence.
- **FR-005**: The system MUST run read-only and write only under a project output root.

## Success Criteria *(mandatory)*

- **SC-001**: The band detector runs over every ADT in a map folder and reports per-tile counts.
- **SC-002**: A candidate parent/child pair separates from an unrelated pair on the flag/leaf-type
  correlation.
- **SC-003**: The lineage manifest names at least one evidenced edge, or states that none was found.

## Assumptions

- The development corpus and any already-extracted loose map folders are the only inputs. No client
  MPQ is read or indexed; dungeon maps are usable only when they already exist as loose files on
  hand.
- The MCNK flag values differ between the development split format and standard LK (both use the
  same `+0x00` flag offset); the detector must handle both.
- No runtime, visual or client proof is claimed by this feature.

## Out of Scope

- Reading or indexing client MPQs or listfiles.
- Recovering erased terrain data (that is the weak-signal rehydration lane, Spec 304 US5).
- Training any model.
- Modifying the map corpus.

## Amendments

### 2026-12-08 — museum-free self-reference lane (operator instruction)

The operator added a requirement during the Phase 1–2 slice:

> "PM4 MPRR data that matches other map regions by minimap alone — cross-reference the development
> map onto itself, so we can regenerate data that may exist in other parts of the very same map we
> are trying to regenerate — only using PM4 data and the original development map data, as the
> inputs, since we do not want any 'poisoned' data from the museum to influence this stage of data
> regeneration. We should produce various outputs that are representative of the intended
> regeneration here, showing terrain cells that we accurately identify and match to specific builds
> or versions of data."

Scope: a **museum-free self-reference lane** that uses only PM4 MPRR data and the original
development map data (no Museum input) to match cells/tiles of the development map against other
regions of the same map, and emits a provenance manifest of matched cells with source tile and
build/version. This is a Phase 3 extension (S2b) and is not part of the frozen T010–T021 contract.
It is recorded here for a separate bounded sub-agent slice; no code for it is written in the
Phase 1–2 receipt.

### 2026-12-09 — no client MPQ reads (operator directive)

The operator directed that client MPQs must not be read or indexed directly. The corpus is the data
already on hand: the development/Museum loose ADT folders, the v60 zarr stores, and the PM4 files.
Dungeon maps are usable only when they already exist as loose files; no MPQ extraction is in scope.
The Phase 2 extraction recorded in `tasks.md` T020 is historical and is not a forward requirement.