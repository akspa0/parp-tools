# Feature Specification: Hybrid Donor-Map Restoration

**Feature Branch**: `307-hybrid-donor-map-restoration`

**Created**: 2026-12-08

**Status**: Draft

**Input**: User description: "Restore the development map by anchoring its terrain and objects to donor-era maps (3.0.1 first, then 3.3.5, then 4.0.1 alpha), using PM4 object hulls to derive the sub-tile alignment offset, then transfer terrain mesh only while leaving every other field untouched."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Multi-era donor matching (Priority: P1)

An operator wants, for each development tile, the donor-era tile that is most likely the same
location, so they can inspect candidate lineages before any data is moved.

**Why this priority**: Without a donor candidate there is nothing to restore. This is the entry
point for the whole feature.

**Independent Test**: Run the matcher over the development minimaps and the donor eras and read
the ledger; every development tile with a donor has an era, a donor tile, and a similarity.

**Acceptance Scenarios**:

1. **Given** the development minimaps and the 3.0.1 and 3.3.5 donor minimaps, **When** the matcher
   runs at a 0.90 gate, **Then** it records each development tile's best donor per era and prefers
   3.0.1 when both clear the gate.
2. **Given** a development tile with no donor at or above the gate, **When** the ledger is written,
   **Then** the tile is listed as unmatched rather than given a weak donor.

---

### User Story 2 - WDL and PM4-anchored alignment (Priority: P1)

An operator wants each candidate pair checked against real terrain and real objects, because the
tiles are not aligned between maps and a visual score alone is not trustworthy.

**Why this priority**: The 0.90 visual gate still admits wrong tiles; the WDL gate and the object
anchor are what stop a wrong mesh from being copied.

**Independent Test**: For a known anchor (the Strand of the Ancients block), the feature reports the
sub-tile offset between the development block and the donor block, derived from PM4 object hulls,
and the WDL comparison at that offset agrees within the stated tolerance.

**Acceptance Scenarios**:

1. **Given** a visual match, **When** the WDL gate compares the development tile's WDL to the donor
   tile's WDL, **Then** the match is rejected unless the lattices agree within tolerance.
2. **Given** a development block and a donor block, **When** object anchoring runs, **Then** it
   reports a translation (including a sub-tile fractional offset) that maps the development PM4
   objects onto the donor objects.
3. **Given** an anchor offset, **When** the WDL cells are compared at that offset, **Then** the
   agreement is reported per block so the operator can accept or reject it.

---

### User Story 3 - Mesh-only terrain transfer (Priority: P2)

An operator wants a regenerated development map that has real donor terrain but keeps every other
field — textures, layers, shadows, liquid, holes, area ids, object placements — exactly as it was.

**Why this priority**: A map that loses its objects or liquid is not usable; the transfer must be
additive to the mesh only.

**Independent Test**: After the transfer, the output ADTs validate, their top-level chunk set and
every non-mesh field match the source byte-for-byte, and only MCVT/MCNR differ.

**Acceptance Scenarios**:

1. **Given** an accepted anchor offset, **When** the transfer runs, **Then** only MCVT and MCNR are
   overwritten and every other chunk is preserved.
2. **Given** a transferred tile, **When** it is validated, **Then** it passes the chunk walk with no
   lost chunks and no garbage tag.
3. **Given** a tile with no accepted donor, **When** the map is written, **Then** the tile is left
   untouched.

---

### User Story 4 - Third donor era (Priority: P3)

An operator wants the 4.0.1 alpha era included, because pieces of it (LostIsles pre-alpha) exist in
the development map despite predating Cataclysm by years.

**Why this priority**: Expands coverage; the first two eras already cover the majority.

**Independent Test**: With 4.0.1 alpha minimaps present, the matcher reports a third era and the
ledger includes its matches.

**Acceptance Scenarios**:

1. **Given** a 4.0.1 alpha minimap set, **When** the matcher runs, **Then** the era appears in the
   ledger with its own match count.

---

### Edge Cases

- A development tile whose WDL is absent cannot be gated; it is reported, not silently accepted.
- A donor tile whose WDL is absent is skipped for the gate.
- A visual match that clears 0.90 but fails the WDL gate is rejected and recorded with its delta.
- A tile whose donor ADT carries trailing zero padding is trimmed before any patch.
- A tile with MPRR liquid leaves but no `MH2O` gets an `MH2O` chunk from the grounded liquid height.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The matcher MUST compare development minimaps against each donor era independently
  and record the best donor tile per era.
- **FR-002**: The matcher MUST default to a similarity gate of 0.90 and MUST allow the gate to be
  lowered later without code changes.
- **FR-003**: The selection MUST prefer the earliest era that clears the gate (3.0.1 before 3.3.5
  before 4.0.1 alpha).
- **FR-004**: The WDL gate MUST compare a development tile's WDL lattice to the matched donor tile's
  WDL lattice and reject matches outside a configurable tolerance.
- **FR-005**: The alignment MUST treat the maps as translationally offset by a sub-tile amount, not
  rescaled and not tile-aligned.
- **FR-006**: The alignment MUST be derivable from PM4 object hulls anchored to donor object
  placements, and MUST report the offset per pasted block.
- **FR-007**: The transfer MUST overwrite only MCVT and MCNR and MUST preserve every other chunk,
  including `MH2O`, `MFBO`, `MCCV`, `MCLV`, `MCLY`, `MCAL`, `MCSH`, `MTEX`, `MMDX`/`MMID`,
  `MWMO`/`MWID`, `MDDF`, and `MODF`.
- **FR-008**: The transfer MUST skip any tile without an accepted donor.
- **FR-009**: The pipeline MUST trim trailing zero padding from source ADTs before patching.
- **FR-010**: The pipeline MUST fill a missing `MH2O` from the MPRR liquid height where the tile has
  liquid leaves and the liquid height is grounded.
- **FR-011**: The system MUST expose the matcher, the WDL gate, and the transfer as inspectable
  commands that report their counts and exit non-zero on error.
- **FR-012**: The system MUST record, per tile, the donor era, donor tile, similarity, WDL delta,
  and anchor offset used.

### Key Entities

- **Donor Match**: a development tile, a donor era, a donor tile, and a similarity score.
- **WDL Gate Result**: a donor match plus the maximum WDL height difference between the two tiles.
- **Anchor Offset**: a pasted block, the development tile range, the donor tile range, and the
  sub-tile translation.
- **Mesh Transfer Record**: a development tile, the donor tile and offset, and which chunks changed.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: At a 0.90 gate, at least 1,800 of the 2,252 development minimap tiles are assigned a
  donor from 3.0.1 or 3.3.5 (current: 1,894).
- **SC-002**: Every assigned donor is either accepted or rejected by the WDL gate, with the delta
  recorded; no donor is accepted without a WDL comparison or an anchor offset.
- **SC-003**: For the Strand of the Ancients anchor, the derived sub-tile offset reproduces the
  development block's terrain inside the donor block within the gate tolerance.
- **SC-004**: 100% of transferred ADTs validate with no lost top-level chunk and no garbage tag.
- **SC-005**: 100% of transferred ADTs have every non-mesh field byte-identical to the source.
- **SC-006**: The transfer is reproducible: two runs from the same inputs produce identical bytes.

## Assumptions

- Donor minimaps for 3.0.1 and 3.3.5 are available locally; 4.0.1 alpha minimaps may not be and the
  era is skipped cleanly until they are.
- Donor terrain arrays are read from the v60 zarr stores rather than the client MPQs, for speed.
- The operator supplies or confirms anchor pairs (e.g. Strand of the Ancients `52_21`..`56_25` ↔
  `29_26`..`34_31`) until automatic anchoring is reliable.
- Visual similarity measures texture and colour; it is a candidate generator, not proof of identity.
- No runtime, visual, FPS, audio or client behaviour is proven by this feature; those remain
  operator-owned.

## Out of Scope

- Rescaling terrain. The copy/paste re-aligned onto optimal square tiles; it did not change scale.
- Copying objects, textures, liquid, or holes from the donor; the transfer is mesh-only.
- Training any model.