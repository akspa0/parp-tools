# Epic 323 — Harvest Path Consolidation (one harvest path, one contract)

**Feature Branch**: `323-epic-harvest-path-consolidation`
**Created**: 2026-12-17
**Status**: Draft
**Input**: Audit findings 4.2 and 4.4 — five harvest paths (NPZ/stream, D316 → zarr, PAINT1, chunk/alpha/mcvt/mccv dumps) and the Python re-implementation of the zarr reader / address grammar. Source: [`data-harvesting-baseline-2026-12-17.md`](../../docs/audits/data-harvesting-baseline-2026-12-17.md).

## Why this epic

The harvest layer has **five paths**:

| Path | Command | Output | Consumer |
|---|---|---|---|
| NPZ per tile | `harvest harvest-map-mpq` / `harvest-map` / `harvest-tile` | `<map>_<x>_<y>_harvest.npz` | v50/v60 models |
| Binary stream | `harvest harvest-stream` | binary stream | v50/v60 models |
| D316 frames | `inspect donor-archive-export` | `.d316` | `v316_dataset.py build` → zarr |
| PAINT1 | `inspect adt native-paint-dump` | `*_paint.bin` | v319 paint-region matcher |
| Chunk/alpha/mcvt/mccv dumps | `inspect adt chunk-dump` / `alpha-dump` / `mcvt-dump` / `mccv-dump` | `*_chunkdump.bin` / `*_alpha.bin` / … | v317/v318/v319 |

The D316 → zarr path is the most complete (33 required kinds, absent reasons, provenance). The
PAINT1 path is the only one that preserves the native 64×64 paint. The NPZ/stream paths are legacy
(v50/v60). The Python zarr reader (`plainfile.py`) and address grammar (`contracts.py`) duplicate
the C# `DonorZarrArray` / `DonorArchiveAddress`.

**Goal**: one harvest path (client → D316 → zarr as the derived index), deprecate the legacy
NPZ/stream paths, document the zarr/address contract. **The viewer must not break.**

## User Scenarios & Testing *(mandatory)*

### User Story 1 — One harvest path (Priority: P1)

As a maintainer, I want one harvest path (client → D316 → zarr) so that the derived index is built
one way.

**Why this priority**: it removes the format sprawl and the duplicate readers.

**Independent Test**: the D316 → zarr path is the documented harvest path; the legacy NPZ/stream
paths are marked deprecated with a named replacement.

**Acceptance Scenarios**:

1. **Given** a client root and a build, **When** the harvest runs, **Then** it uses
   `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr.
2. **Given** the legacy `harvest` NPZ/stream paths, **When** they are inspected, **Then** they are
   marked deprecated with a named replacement.
3. **Given** the zarr archive, **When** it is queried, **Then** the address grammar and the zarr v3
   layout are documented as the C#/Python contract.

---

### User Story 2 — Deprecate the legacy paths (Priority: P2)

As an operator, I want the legacy `harvest` NPZ/stream paths deprecated (not deleted until the zarr
covers the same signals), so that no model pipeline breaks.

**Why this priority**: the legacy paths are still used by the v50/v60 models; they must be retired
safely.

**Independent Test**: the legacy paths carry a deprecation notice naming the replacement and the
removal condition; the v50/v60 consumers are listed.

**Acceptance Scenarios**:

1. **Given** the legacy `harvest` NPZ/stream paths, **When** they are inspected, **Then** they
   carry a deprecation notice naming the replacement.
2. **Given** the v50/v60 consumers, **When** they are inspected, **Then** their signal needs are
   mapped to the zarr archive (or a named gap).
3. **Given** the zarr archive covers the same signals, **When** the legacy paths are removed,
   **Then** no consumer breaks.

---

### User Story 3 — One contract (Priority: P3)

As a maintainer, I want the zarr v3 layout and the address grammar documented as the C#/Python
contract, so that the two implementations do not drift.

**Why this priority**: it is the long-term payoff of the consolidation.

**Independent Test**: the contract document names the zarr v3 layout, the address grammar, the
signal kinds and the dtype/shape for each kind; the C# and Python implementations reference it.

**Acceptance Scenarios**:

1. **Given** the contract document, **When** a new signal kind is added, **Then** the contract is
   updated in the same change.
2. **Given** the C# `DonorZarrArray` and the Python `PlainZarrArray`, **When** they are compared,
   **Then** they implement the same contract.

---

### Edge Cases

- A legacy consumer that needs a signal the zarr archive does not carry (e.g., the `mddf`/`modf`
  gap) — the gap is named, not silently dropped.
- A signal kind whose dtype/shape differs between the C# exporter and the Python store — the
  contract is the authority.
- A zarr revision that is incomplete or corrupt — the verify path must catch it.
- A client root with multiple builds — the build id is part of the address.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr MUST be
  the single harvest path.
- **FR-002**: The legacy `harvest` NPZ/stream paths MUST be marked deprecated with a named
  replacement and a removal condition.
- **FR-003**: The zarr v3 layout and the address grammar MUST be documented as the C#/Python
  contract.
- **FR-004**: The Python zarr reader and address grammar MUST be documented as mirrors of the C#
  (or consolidated).
- **FR-005**: The viewer MUST NOT be affected.
- **FR-006**: The legacy consumers' signal needs MUST be mapped to the zarr archive (or a named
  gap).
- **FR-007**: The zarr verify path MUST catch an incomplete or corrupt revision.

### Key Entities

- **D316 frame**: the `donor-stream-v1` wire format (magic `D316`, body length, header JSON,
  payload).
- **DonorArchiveStore**: the Python zarr writer.
- **DonorZarrArray** / **PlainZarrArray**: the C# / Python zarr readers.
- **DonorArchiveAddress**: the address grammar (`<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>`).
- **Signal kind**: the 33 required kinds + the derived/optional kinds.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: One harvest path documented and used.
- **SC-002**: The legacy paths are marked deprecated with a named replacement.
- **SC-003**: The zarr/address contract is documented.
- **SC-004**: The viewer is unchanged (operator-owned visual proof).
- **SC-005**: The legacy consumers' signal needs are mapped to the zarr archive (or a named gap).

## Assumptions

- The D316 → zarr path is the most complete harvest path (33 required kinds, absent reasons,
  provenance).
- The legacy `harvest` NPZ/stream paths are still used by the v50/v60 models; they are deprecated,
  not deleted, until the zarr covers the same signals.
- The operator owns the viewer proof and any long harvest run.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

## Viewer-safety constraints (binding)

1. No viewer change; the viewer's map loading and rendering paths are untouched.
2. The harvest path writes only under `wow-viewer/output/`.
3. The operator's viewer smoke test is the gate; builds and unit tests never prove runtime.

## Proof gates

| Gate | Pass condition | Evidence |
|---|---|---|
| G1 | One harvest path documented and used | docs + CLI |
| G2 | Legacy paths deprecated with a named replacement | deprecation notice |
| G3 | zarr/address contract documented | contract doc |
| G4 | Viewer unchanged | operator-owned visual proof |
