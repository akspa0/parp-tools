# Epic 321 — Native Client Signal Path (read directly from the client, not the downsampled zarr)

**Feature Branch**: `321-epic-native-client-signal-path`
**Created**: 2026-12-17
**Status**: Draft
**Input**: Audit finding 4.3 — the matching tooling reads the zarr archive's downsampled 16×16 `alpha_256` instead of the native 64×64 MCAL from the client MPQ; the native paint dump reads the MPQ directly but only 20 donor tiles were dumped. Source: [`data-harvesting-baseline-2026-12-17.md`](../../docs/audits/data-harvesting-baseline-2026-12-17.md).

## Why this epic

The operator's core complaint: "I don't understand why the fuck we can't just read directly out of
the game clients and into an output... the game binary reads the files out of the mpq's just fine,
why can't we?"

**We can.** `inspect adt native-paint-dump --client` already reads the native 64×64 MCAL straight
from the client MPQ via `IArchiveCatalog`. The problem is that the matching tooling does not use it
for the whole corpus:

- The zarr `alpha_256` is **16×16 per chunk** (downsampled from the native 64×64 MCAL). The native
  paint is lost.
- The native 64×64 paint is only in the 20-tile `donor-301-native-wide` dump.
- The paint-region matcher compares **native dev 64×64** against **downsampled donor 16×16** — the
  contact sheet's donor field is blocky for that reason.
- The zarr `mddf`/`modf` signals read 0 for all donors (T063 finding); the object placements are
  only in the ADT bytes.

**Goal**: the matching tooling reads the **native** signals directly from the client MPQ (via the
C# `IArchiveCatalog`), not the downsampled zarr. The zarr archive remains a **derived coarse
index** for fast search; the native paint is the **fine verification**. **The viewer must not
break.**

## User Scenarios & Testing *(mandatory)*

### User Story 1 — Native 64×64 paint for the whole corpus (Priority: P1)

As an operator, I want the native 64×64 paint dumped directly from the client MPQ for the candidate
donor maps (3.0.1 Northrend + 0.5.3 + 2.0.0), so the matcher compares native-vs-native.

**Why this priority**: it is the direct fix for the operator's complaint and the prerequisite for
native-vs-native matching.

**Independent Test**: run the C# native-paint dump over a bounded map (e.g., 3.0.1 Northrend) and
confirm the PAINT1 files are written, deterministic, and parse with the existing
`load_native_paint`.

**Acceptance Scenarios**:

1. **Given** a client root and a map, **When** the native-paint dump runs, **Then** it writes one
   PAINT1 file per tile with the native 64×64 MCAL and the full MCLY layer stack.
2. **Given** the same inputs, **When** the dump runs twice, **Then** the outputs are byte-identical.
3. **Given** a bounded tile list, **When** the dump runs, **Then** it completes in bounded time and
   reports written/skipped counts.

---

### User Story 2 — Native-vs-native fine verification (Priority: P2)

As an operator, I want the paint-region matcher to verify candidates against the native 64×64
donor paint, not the downsampled 16×16 zarr, so the match score is honest.

**Why this priority**: it makes the matcher's fine verification native-vs-native and the contact
sheet legible.

**Independent Test**: re-run the paint-region matcher with the native donor paint; the donor field
in the contact sheet is 64×64 (not upsampled 16×16) and the masked similarity is computed on native
pixels.

**Acceptance Scenarios**:

1. **Given** the native donor paint, **When** the matcher verifies a candidate, **Then** the donor
   field is native 64×64.
2. **Given** the native donor paint, **When** the contact sheet renders, **Then** both panels are
   native 64×64.
3. **Given** the zarr coarse index, **When** the matcher searches, **Then** the coarse search still
   uses the zarr `alpha_256` (fast) and the fine verification uses the native paint.

---

### User Story 3 — Direct donor reads for development-map restoration (Priority: P3)

**Operator correction, 2026-12-17.** Restore `development` from the authentic `original_development`
base. Prioritize verified 0.5.3 and exact 2.0.1 sources for historical fills. Development-map
evidence determines where a donor tile or region belongs. PAINT1 supplies decoded paint matching
evidence. Original game bytes are the source of terrain and paint. A restored development
piece can be tested in a separate 3.0.1 overlay at its matching location.
[Early-era restoration review](evidence/paint1-restoration-review-2026-12-17.md)

**Operator policy, 2026-12-17.** Stop donor replacement for tiles the Spec 317 rebuild already
covers; only fill tiles the rebuild does not cover. The rebuild output has 1,337 tiles; 159
WDT-indexed slots are not covered, of which 135 have neither an original root ADT nor a rebuild
tile. `62_2` is covered by the rebuild, so the T013 staged tile is a diagnostic control only.
[Coverage policy](evidence/rebuild-coverage-policy-2026-12-17.md)

**Independent test.** Stage the evidenced missing development tile `62_2` from 0.5.3.3368
Azeroth `29_52`, read through the monolithic Alpha WDT.

**Acceptance scenarios**

1. **Given** a plan naming the development target and the matched Alpha donor, **when** the C#
   transfer runs, **then** the staged `development_<x>_<y>.adt` has the target MCNK positions
   and retains the donor's native texture layers and decoded paint after LK encoding.
2. **Given** the result is integrated into a copy of the original development map, **when** the
   operator loads it in the viewer, **then** the filled tile renders in its intended location with
   its texture layers and placements. Existing development data outside the selected footprint
   remains intact.

---

### Edge Cases

- A donor tile whose ADT is absent from the client (named skip, not a silent hole).
- A donor tile with no MCAL overlay (the native paint is empty; the matcher must not treat it as a
  match).
- A client root with multiple MPQ archives (priority order).
- A 0.5.3 donor (alpha-era ADT) vs a 3.0.1 donor (LK-era ADT) — the native paint dump must handle
  both eras.
- The zarr coarse index and the native paint must agree on the tile address (build, map, tile).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: A C# command MUST dump the native 64×64 paint (PAINT1) for a whole map/corpus
  directly from the client MPQ via `IArchiveCatalog`.
- **FR-002**: The dump MUST be deterministic and bounded (tile list, map list, build).
- **FR-003**: The dump MUST handle both the alpha-era and the LK-era ADT layouts.
- **FR-004**: The matcher MUST read the native 64×64 paint for the fine verification
  (native-vs-native).
- **FR-005**: The zarr archive MUST remain the coarse index (fast search); the native paint is the
  fine verification.
- **FR-006**: The contact sheet MUST show native-vs-native fields.
- **FR-007**: The viewer MUST NOT be affected (no viewer change).
- **FR-008**: The native paint dump MUST report written/skipped counts and a named reason for each
  skip.

### Key Entities

- **PAINT1**: the native paint dump format (6-byte magic + tileX/tileY/chunkCount + 256 chunks ×
  layerCount × (textureId, flags, alphaMapOffset, effectId, 4,096 decoded alpha samples)).
- **NativePaint**: the parsed tile (256 layer stacks).
- **PaintRegion**: a 4-connected component of painted chunks (the matching unit).
- **DonorCoarseIndex**: the zarr `alpha_256` coarse index.
- **NativePaintDump**: the C# dump command.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The native paint dump covers the candidate donor maps (3.0.1 Northrend + 0.5.3 +
  2.0.0) in bounded time.
- **SC-002**: The matcher's fine verification is native-vs-native (the donor field is 64×64, not
  upsampled 16×16).
- **SC-003**: The contact sheet shows native-vs-native fields.
- **SC-004**: The viewer is unchanged (operator-owned visual proof).
- **SC-005**: The dump is deterministic (two runs byte-identical).

## Assumptions

- The C# `adt native-paint-dump --client` path already reads the MPQ directly; the epic widens it
  to the whole corpus and wires the matcher to it.
- The operator owns the MPQ read job (long/billed) and the viewer proof.
- The zarr archive stays as the coarse index; no zarr re-harvest is required for this epic.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.

## Viewer-safety constraints (binding)

1. No viewer change; the viewer's map loading and rendering paths are untouched.
2. The native paint dump is a read-only C# command; it writes only under `wow-viewer/output/`.
3. The operator's viewer smoke test is the gate; builds and unit tests never prove runtime.

## Proof gates

| Gate | Pass condition | Evidence |
|---|---|---|
| G1 | Native paint dump covers the candidate donor maps; deterministic | dump output + SHA-256 |
| G2 | Matcher fine verification is native-vs-native | contact sheet + ledger |
| G3 | Viewer unchanged | operator-owned visual proof |
