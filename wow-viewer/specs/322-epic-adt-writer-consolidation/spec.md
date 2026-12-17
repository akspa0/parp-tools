# Epic 322 — ADT Writer Consolidation (one write path, thin adapters)

**Feature Branch**: `322-epic-adt-writer-consolidation`
**Created**: 2026-12-17
**Status**: Draft
**Input**: Audit finding 4.5 — 19 ADT writers, each re-implementing the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic. Source: [`data-harvesting-baseline-2026-12-17.md`](../../docs/audits/data-harvesting-baseline-2026-12-17.md).

## Why this epic

The ADT format has **19 writers**:

| Writer | Role |
|---|---|
| `LkAdtWriter` (721 lines) | the base LK v18 writer |
| `AdtTerrainWriter` | terrain patch writer |
| `ContiguousRegionWriter` | region write + perimeter blend |
| `AlphaWdtWriter` (1,451 lines) | alpha-era WDT/ADT writer |
| `LkWdtWriter` | LK WDT writer |
| `WdlWriter` (227 lines) | WDL writer |
| `AlphaToLkConverter` | alpha → LK conversion |
| `LkToAlphaConverter` | LK → alpha conversion |
| `CataclysmSplitToLkConverter` | Cata split → LK conversion |
| `DatToLkAdtConverter` | DAT v23 → LK conversion |
| `DonorBrushTransfer` | brush transfer |
| `DonorBrushTextureTransfer` | brush texture transfer |
| `DevelopmentChunkStitchSupport` (952 lines) | chunk-stitch writer |
| `DevelopmentRebuildSupport` | development rebuild writer |
| `DevelopmentRefinerApplySupport` | refiner apply writer |
| `DevelopmentMergeSupport` | merge writer |
| `DevelopmentDonorTileTransferSupport` (279 lines) | byte-copy donor transfer |
| `DevelopmentWholeTileReconstructSupport` | whole-tile reconstruct writer |
| `DevelopmentSwathReconstructSupport` | swath reconstruct writer |

Each re-implements the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic. A fix to one (e.g., the
MCNK position relocation, ADR 319) must be applied to all. The proven base is `LkAdtWriter` +
`AdtTerrainWriter` + `ContiguousRegionWriter`.

**Goal**: the spec-specific writers become **thin adapters** over the base writer (build the
`LkAdtData` model, call the base writer). One write path for the ADT format. **The viewer must not
break.**

## User Scenarios & Testing *(mandatory)*

### User Story 1 — One ADT write path (Priority: P1)

As a maintainer, I want one ADT write path so that a fix to the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O
logic applies everywhere.

**Why this priority**: it removes the largest drift risk in the map tooling.

**Independent Test**: grep the codebase for the MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O write logic; it
appears once (in the base writer). The spec-specific writers call the base writer.

**Acceptance Scenarios**:

1. **Given** the consolidated tree, **When** a spec-specific writer writes a tile, **Then** it
   builds the model and calls the base writer.
2. **Given** the consolidated tree, **When** the MCNK position relocation is applied, **Then** it
   is applied in one place.
3. **Given** the consolidated tree, **When** the viewer loads an output ADT, **Then** it renders
   identically (operator-owned visual proof).

---

### User Story 2 — Behavior-preserving migration (Priority: P2)

As an operator, I want the existing outputs (`development-rebuild`, `development-chunk-stitch`,
`development-donor-tile-transfer`, `development-merge`, `development-refiner-apply`) to be
byte-identical after the consolidation.

**Why this priority**: the consolidation is a refactor; the only acceptable behavior change is none.

**Independent Test**: a regression test compares the old and new outputs byte-for-byte on a bounded
set of real tiles.

**Acceptance Scenarios**:

1. **Given** a bounded set of real tiles, **When** the old and new writers write them, **Then** the
   bytes are identical.
2. **Given** the existing tool test suites, **When** they run after the consolidation, **Then** they
   pass unchanged.
3. **Given** `adt validate`, **When** it runs on the outputs, **Then** it passes.

---

### User Story 3 — Thin adapters (Priority: P3)

As a maintainer, I want the spec-specific writers to be thin adapters (build the model, call the
base writer), so that the spec logic is separate from the format logic.

**Why this priority**: it is the long-term payoff of the consolidation.

**Independent Test**: each spec-specific writer is a small adapter (no MCNK/MCVT/MCNR/MCAL/MCLY/
MCCV/MH2O byte logic).

**Acceptance Scenarios**:

1. **Given** a spec-specific writer, **When** it is inspected, **Then** it contains no format byte
   logic (only model construction + base writer call).
2. **Given** a new spec-specific writer, **When** it is added, **Then** it reuses the base writer.

---

### Edge Cases

- A writer that currently patches raw bytes (e.g., the MCNK position relocation) — the base writer
  must expose the patch hook.
- A writer that preserves unmodified bytes (e.g., the byte-copy donor transfer) — the base writer
  must support a byte-preserving mode.
- A writer that writes a different era (alpha, Cata split, DAT v23) — the era adapter is a reader
  or converter, not a second writer.
- A writer that writes a WDT/WDL — those are separate formats; the epic covers the ADT writers.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter` MUST be the base ADT
  write path.
- **FR-002**: The spec-specific writers (`DevelopmentChunkStitchSupport`, `DevelopmentRebuildSupport`,
  `DevelopmentRefinerApplySupport`, `DevelopmentMergeSupport`, `DevelopmentDonorTileTransferSupport`,
  `DevelopmentWholeTileReconstructSupport`, `DevelopmentSwathReconstructSupport`,
  `DonorBrushTransfer`, `DonorBrushTextureTransfer`) MUST become thin adapters over the base writer.
- **FR-003**: The consolidation MUST be behavior-preserving: the same inputs produce byte-identical
  outputs.
- **FR-004**: The viewer MUST NOT be affected (the ADT format is unchanged).
- **FR-005**: A regression test MUST compare the old and new outputs byte-for-byte on a bounded set
  of real tiles.
- **FR-006**: The base writer MUST expose the patch hooks the adapters need (MCNK position
  relocation, byte-preserving mode, perimeter blend).
- **FR-007**: The era adapters (`AlphaToLkConverter`, `LkToAlphaConverter`,
  `CataclysmSplitToLkConverter`, `DatToLkAdtConverter`) MUST remain readers/converters, not second
  writers.

### Key Entities

- **LkAdtData**: the typed ADT model.
- **LkAdtWriter**: the base writer.
- **AdtTerrainWriter**: the terrain patch writer.
- **ContiguousRegionWriter**: the region writer (perimeter blend).
- **Spec-specific adapter**: a thin writer that builds the model and calls the base writer.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: One ADT write path (the base writer) with thin adapters.
- **SC-002**: The bounded real-tile outputs are byte-identical before and after.
- **SC-003**: `adt validate` passes on the outputs.
- **SC-004**: The viewer loads the outputs identically (operator-owned visual proof).
- **SC-005**: The format byte logic (MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O) appears once.

## Assumptions

- `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter` are the proven base (they already
  pass `adt validate` and the determinism gates).
- The spec-specific writers' differences are model construction, not format logic.
- The operator owns the viewer proof.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

## Viewer-safety constraints (binding)

1. The ADT format is unchanged; the viewer's map loading and rendering paths are untouched.
2. The byte-identical regression is the gate for every adapter migration.
3. The operator's viewer smoke test is the gate; builds and unit tests never prove runtime.

## Proof gates

| Gate | Pass condition | Evidence |
|---|---|---|
| G1 | One ADT write path; format byte logic appears once | grep + build |
| G2 | Byte-identical outputs on the bounded real-tile set | test output |
| G3 | `adt validate` passes on the outputs | validate output |
| G4 | Viewer loads the outputs identically | operator-owned visual proof |
