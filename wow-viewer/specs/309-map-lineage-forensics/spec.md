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

- The development corpus is the first target; dungeon maps must be extracted from the client MPQs.
- The MCNK flag layout differs between the development split format and standard LK; the detector
  must handle both.
- No runtime, visual or client proof is claimed by this feature.

## Out of Scope

- Recovering erased terrain data (that is the weak-signal rehydration lane, Spec 308).
- Training any model.
- Modifying the map corpus.