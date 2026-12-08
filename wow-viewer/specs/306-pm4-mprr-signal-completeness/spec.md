# Feature Specification — PM4/MPRR Signal Completeness and Missing-ADT Input

**Feature ID** 306-pm4-mprr-signal-completeness
**Created** 2026-12-08
**Status** Planning complete, implementation pending operator selection
**Operator input** Add PM4 as another input signal for tiles where ADTs do not exist in the original
development corpus (the 2021 WoWMuseum restoration sampled this data but never published the decode
method). Determine whether MPRR is fully decoded, whether hidden signals remain, and whether the
512×512 grid is subdivided as deeply as intended. Use the automated probes system to answer the
questions.

## Evidence entering the spec

- The harvested development corpora (`output/datasets/development_elevation_corpus.npz`,
  `residual_elevation_corpus.npz`) carry 230 train + 40 val tiles with 256² minimap `rgb` and 257²
  ground-truth `z`/`z_gt`/`z_init`. **211 of 270** tiles join to a real PM4 file by stem.
- The 2026-12-08 real-data probes (`pm4-minimap-terrain-correlation-real-data-2026-12-08.md`) found:
  PM4 collision weakly identifies minimap object pixels (+0.02 over shuffled/wrong-tile) but omitting
  it does not improve height correlation; MPRR steepness is a weak relief proxy (r=+0.29 vs shuffled
  +0.14) but not a residual predictor; the WDL prior underestimates relief by ~196 yd and residual is
  relief-dominated (r=+0.64).
- MPRR is a 512×512 implicit quadtree of classification leaves (0x03 walkable, 0x05 steep, 0x09/0x19/
  0x29 liquid, 0x11 object-covered), with height only as quarter-yard liquid surface. The adaptive
  quadtree (leaves 1..32, depth 0..5, 256 roots) is confirmed on four fixtures
  (`phase-2d-mprr-adaptive-quadtree-2026-12-05.md`).
- The Spec 279 research harness (`pm4 research status|validate|run|next|drive|spec`) is the
  automated probe system: a 37-row coverage-gap register, a manifest of registered probes, and a
  report/recommend-only loop. It does not invent hypotheses; questions come from the register.
- Titi's PM4.md is the naming/semantics authority; the 2026-12-08 upstream delta is recorded in
  `titi-upstream-delta-2026-12-08.md` (new `Ruled out: do not retry` register).

## User Scenarios & Testing

### User Story 1 — Use PM4 where no ADT exists (Priority P1)

As a dataset builder, I can supply PM4-derived signals for a tile that has no companion ADT in the
original development corpus, so the WoWMuseum-style restoration has an input where it previously had
none.

**Independent test** On the 59 corpus tiles with no joined PM4 and the 211 that join, compare a
PM4-only input path against the existing ADT/WDL path on tiles where the ADT is absent.

1. **Given** a tile with a PM4 file but no companion ADT, **when** the input contract is assembled,
   **then** the PM4-derived channels are present, labelled inferred, and the missing-ADT condition is
   recorded rather than silently zero-filled.
2. **Given** a tile with both PM4 and ADT, **when** the same contract is assembled, **then** the ADT
   remains the measured target and PM4 is an additional input, with provenance distinguishing them.

### User Story 2 — Establish whether MPRR is fully decoded (Priority P1)

As a format investigator, I can state which MPRR fields are decoded, which are partially decoded, and
which are unknown, with a falsifiable test for each open field.

**Independent test** Run the registered MPRR probes and the coverage-gap register rows; every open
MPRR field has a named rival and a control.

1. **Given** an MPRR field or bit, **when** its probe runs, **then** the receipt records the byte/bit
   span, the supported interpretation, the controls, and a disposition (Resolved / Partially answered
   / Refuted / Open).
2. **Given** a field with no registered probe, **when** the harness `next` ranks it, **then** a
   probe-spec is emitted rather than a guess.

### User Story 3 — Test whether the 512×512 grid is subdivided as deeply as intended (Priority P1)

As a format investigator, I can tell whether the observed leaf-size distribution and maximum depth
match the format's intended subdivision, or whether deeper leaves exist that our parser is missing.

**Independent test** Compare the observed leaf-size histogram and max depth against the full 512×512
partition on all 616 PM4 files, with a synthetic worst-case control.

1. **Given** the full PM4 corpus, **when** the quadtree is built, **then** the leaf-size histogram,
   max depth, and partition completeness (no gaps, no overlaps, exact area) are reported per tile.
2. **Given** a tile whose partition is incomplete or whose max depth is below the theoretical 9
   (512→1), **when** it is flagged, **then** the receipt distinguishes a parser gap from a genuine
   format limit.

### User Story 4 — Detect hidden MPRR signals (Priority P2)

As a format investigator, I can test whether the MPRR block bytes beyond node type and liquid height
carry any repeatable signal, using the automated probe loop.

**Independent test** For each unused MPRR byte/bit, run a correlation probe against known terrain
signals (height, slope, liquid, object cover) with shuffled and wrong-tile controls.

1. **Given** an unused MPRR byte, **when** its probe runs, **then** the receipt states whether it
   carries a repeatable signal above controls, or is padding/reserved.
2. **Given** a negative result, **when** it is recorded, **then** it enters the `Ruled out` register
   so it is not retried.

### Edge cases

- Tiles with PM4 but no ADT, no WDL, or no minimap; partial or stale streams; multiple build revisions.
- MPRR blocks with reserved/sentinel values, non-power-of-two leaf sizes, or partitions that do not
  sum to 512×512.
- Liquid-height bit present but zero; object-covered leaves with no matching placement.
- File-order versus viewer-order tile axes; swapped WDL slots.

## Requirements

### Functional requirements

- **FR-001** Define a PM4-derived input contract for tiles lacking a companion ADT: which MPRR
  channels (classification, steep, liquid, object-covered) and MPRL contacts are admissible, how they
  are labelled inferred, and how the missing-ADT condition is recorded.
- **FR-002** Join the harvested corpora to the real PM4 corpus by tile stem and report the join rate,
  the missing-ADT tiles, and the tiles with PM4 but no corpus entry.
- **FR-003** Register and run MPRR completeness probes through the Spec 279 research harness: leaf-size
  histogram, max depth, partition completeness, and per-field decode status.
- **FR-004** Test whether the 512×512 grid is subdivided as deeply as intended, distinguishing a
  parser gap from a format limit, with a synthetic worst-case control.
- **FR-005** Test each unused MPRR byte/bit for a repeatable signal against known terrain signals,
  with shuffled and wrong-tile controls; record negatives in the `Ruled out` register.
- **FR-006** Measure the incremental value of the PM4 input over the existing ADT/WDL path on tiles
  where both exist, and the standalone value on tiles where the ADT is absent.
- **FR-007** Keep all probes read-only; no production reader/writer change, no training, GPU, harvest
  or capture without operator authorization.

### Key entities

- **Pm4InputContract** records the admissible PM4 channels, their inferred labels, and the
  missing-ADT condition for a tile.
- **MprrCompletenessReport** records leaf-size histogram, max depth, partition completeness and
  per-field decode status for a tile or corpus.
- **MprrFieldProbe** connects an unused byte/bit to its rival, controls and disposition.
- **JoinManifest** records corpus↔PM4 tile joins, missing-ADT tiles, and PM4-only tiles.

## Success criteria

- **SC-001** Every corpus tile is classified as joined / PM4-only / ADT-only / neither, with counts
  that sum to the corpus size, reproducible from the join script.
- **SC-002** Every MPRR field has a decode status backed by a §9.2 receipt with a named rival and
  controls; no field is claimed decoded without held-out evidence.
- **SC-003** The leaf-size histogram and max depth are reported for all 616 PM4 files; any tile whose
  partition is incomplete or whose max depth is below the theoretical maximum is flagged and
  classified as parser gap or format limit.
- **SC-004** Every unused MPRR byte/bit has a probe result above or below controls, and every negative
  is recorded in the `Ruled out` register.
- **SC-005** The PM4 input contract is evaluated on tiles with and without a companion ADT, with
  baseline-relative metrics and provenance distinguishing measured from inferred samples.
- **SC-006** No production reader/writer, spec status, or registry is changed by the probes; all
  outputs are read-only receipts and reports.

## Assumptions and boundaries

- The first pass is read-only research over the existing harvested corpora and PM4 files. Broader
  harvests, GPU and training jobs, and live client witnessing are operator-owned.
- Spec 279 retains the format claim ledger and the research harness; Spec 270 owns placement matching;
  Spec 305 owns terrain regeneration; Epic 254 owns production dataset/model integration.
- Titi's PM4.md remains the naming/semantics authority; external claims are not local receipts.
- Existing readers and archive inputs remain read-only; no new `WorldScene`/`ViewerApp` members; no
  source file above ~2,000 lines.
- The 2021 WoWMuseum restoration is context, not a data source we can query; its decode method was
  never published.
