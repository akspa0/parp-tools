# Feature Specification — PM4 Slack, Window and MPRR-Z Audit

**Feature ID** 324-pm4-slack-window-audit
**Created** 2026-12-17
**Status** Specified; read-only research, implementation pending operator selection
**Operator input** "We must do more deep diving into the pm4 data, or else we will leave a lot of
useful info on the table. MPRR data has no Z component (it's probably meant to only be inferred
from the MPRL or 'ck24' ... we have the Z for where the object sits, either on top of, or under the
terrain mesh). We may need to look at the PM4 data a bit more, to discern if there isn't hidden
MPRR data contained in bands of data in the PM4 that we still haven't detected or decoded yet ...
we should be looking in all the padding or 'slack space' that we consider to be unused or useless
data ... we still think there are 'windows' of data, but we never confirmed that was the case ...
Also, we need to update against Titi's repo!"

## Evidence entering the spec

- Titi's PM4.md upstream delta 2026-12-17: 1,504 insertions, 215 deletions (330 → 1,619 lines);
  recorded in [`titi-upstream-delta-2026-12-17.md`](../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md).
  The doc now states terrain heights are not stored in PM4 (they are the ADT's), verifies the
  chunk order on 502/502 files, verifies the MSVI/MSLK window layout on 309 files, and adds a
  large *Ruled out: do not retry* register plus an 11-item *What is left* list.
- Spec 306 T007–T009: MPRR `+0x06/+0x07` are constant zero across 4,287,660 blocks; every other
  MPRR byte maps to a known field. Receipt
  [`mprr-hidden-byte-probe-2026-12-08.md`](../306-pm4-mprr-signal-completeness/evidence/mprr-hidden-byte-probe-2026-12-08.md).
- Spec 279 phases 2D (MPRR adaptive quadtree), 2E (MPRL `0x14`), 2G/2I (MSHD rectangle), 2J (MSUR
  placement Z), 2W (MSUR terrain height source), 2X (MSUR finer classes), 2Y (MSLK upper half), 2Z
  (MDBH payloads), 3A (MDOS/MDSF association).
- Titi's companion `PM4-odd-cases.md` upstream delta 2026-12-17: 108 insertions, 165 deletions;
  it now lists the unexplained cases with `camGoto` lines, including the **MSHD `b` tile groups**
  (e.g. `b = 974` on 27_38…31_42, `b = 3262` on 35_42…47_51) and the type `0x19`/`0x29` cell
  lists. Fetched copy `wow-viewer/output/tmp/titi-pm4-odd-cases-upstream-2026-12-17.md`.
- Operator observation 2026-12-17 (viewer, `development.wdt`): when MPRR is rendered with no ADT
  (WDL-derived terrain), the MPRR data does not always correlate with the WDL; MPRR `steep` is
  sometimes a few points higher than the WDL-derived mesh and looks more precise. MPRR may be tied
  to MCAL/MCLY (terrain shadow / hillshade), minimaps, normals or the terrain mesh beyond what the
  current visualization shows.
- The Spec 279 research harness (`pm4 research status|validate|run|next|drive|spec`) and the
  coverage-gap register are the automated probe system; new probes are registered in
  `specs/279-decode-pm4-format/evidence/research-manifest.json`.

## User Scenarios & Testing

### User Story 1 — Audit every constant/reserved field for hidden signal (Priority P1)

As a format investigator, I can state, for every constant or reserved field in every PM4 chunk,
whether it is truly constant across the whole corpus or carries a repeatable signal, so that no
"slack space" is left unexamined.

**Independent test** Run a read-only variance probe over all 616 PM4 files for each constant field
(MSHD's five zero `u32`s, MSLK `0x02` 0, MPRL `0x02` −1 and `0x06` 0x8000, MSUR `0x03` 0, MPRR leaf
`0x06` 0, MSHD `a`/`b`/`c`) and report the observed value distribution per field.

1. **Given** a constant field, **when** the probe runs over all 616 files, **then** the receipt
   reports the field's offset, width, expected constant, observed distinct values, counts, and a
   disposition (constant / signal / insufficient data).
2. **Given** a field that is not constant, **when** it is reported, **then** the receipt names a
   rival interpretation and a control (shuffled / wrong-tile) before any meaning is claimed.
3. **Given** a negative result, **when** it is recorded, **then** it enters the Spec 279
   `Ruled out` register so it is not retried.

### User Story 2 — Test for inter-chunk padding and gaps (Priority P1)

As a format investigator, I can tell whether any bytes in a PM4 file are not covered by a chunk or
a record, so that hidden data between chunks is either found or ruled out.

**Independent test** For every PM4 file, compare the file size with the sum of chunk headers and
payloads, and compare each chunk's declared size with the sum of its records; report any uncovered
byte range.

1. **Given** a PM4 file, **when** the coverage probe runs, **then** it reports the file size, the
   chunk-covered byte count, and any uncovered range with its offset and length.
2. **Given** an uncovered range, **when** it is non-empty, **then** the receipt reports its bytes
   and a rival interpretation; **when** it is empty, **then** the result is recorded as a negative.

### User Story 3 — Confirm MPRR carries no terrain Z and test the placement-Z reconstruction (Priority P1)

As a format investigator, I can state whether MPRR carries any Z beyond the liquid height, and
whether the object placement Z is reconstructible from MPRL position Z plus the ADT terrain Z.

**Independent test** For every tile with MPRR and MPRL, compare the MPRL position Z against the ADT
terrain height at the contact point and against the placement Z (MSUR `0x1C` / MODF `position[1]`);
test the leaf types `0x19/0x29/0x20` for any height-like signal.

1. **Given** an MPRR leaf, **when** the Z probe runs, **then** the receipt reports whether any
   field other than the liquid height correlates with terrain height above controls.
2. **Given** an MPRL record, **when** the reconstruction runs, **then** the receipt reports the
   residual between the MPRL Z and the ADT terrain Z at the contact, and between the placement Z
   and the ADT terrain Z, with a named rival for each.
3. **Given** a leaf type `0x19/0x29/0x20`, **when** it is tested, **then** the receipt states
   whether it encodes height or only a classification.

### User Story 4 — Confirm the MSUR window layout (Priority P1)

As a format investigator, I can state whether the MSUR → MSVI / MSLK / MSVT windows are contiguous
and back-to-back across the whole object corpus, so that the "windows" observation is either
confirmed or refuted with numbers.

**Independent test** For every PM4 file with object geometry (309 files), check that each MSUR
window starts where the previous one ended, that the windows cover MSVI and MSLK exactly, and that
MSVT is in first-use order.

1. **Given** an object file, **when** the window probe runs, **then** the receipt reports the MSUR
   count, the MSVI and MSLK window contiguity, any gap or overlap with its index, and whether MSVT
   is in first-use order.
2. **Given** a gap or overlap, **when** it is found, **then** the receipt reports the file, the
   MSUR index, and the byte/index range.

### User Story 5 — Test the MSHD multi-tile rectangle hypothesis (Priority P2)

As a format investigator, I can test Titi's new lead that MSHD `a`/`c` behave like the overlap of a
multi-tile rectangle with the tile and `b` is constant over a group of neighbouring tiles.

**Independent test** For the tile groups the doc names (e.g. (31,38)…(31,42) with `b = 974`), fit
the rectangle hypothesis to `a`/`c` and compare against the object geometry extent and the
neighbouring-tile group.

1. **Given** a tile group, **when** the rectangle probe runs, **then** the receipt reports the
   fitted rectangle, the residual against `a`/`c`, and whether `b` is constant over the group.
2. **Given** a tile outside the named groups, **when** the probe runs, **then** the receipt reports
   whether the same rule holds or the group is an exception.

### User Story 6 — Reconcile our claim ledger with Titi's new register (Priority P2)

As a format investigator, I can see that every open question in Titi's *What is left* maps to a
Spec 279/306/324 probe or a named disposition, and that no probe duplicates a *Ruled out* item.

**Independent test** Produce a reconciliation table: each of the 11 open questions and each
*Ruled out* line that touches our ledger maps to a probe id or a disposition.

1. **Given** an open question, **when** the reconciliation runs, **then** the table names the
   owning spec, the probe id (or "none"), and the disposition.
2. **Given** a *Ruled out* item, **when** it matches one of our planned probes, **then** the probe
   is dropped or re-scoped and the reason is recorded.

### User Story 7 — Test MPRR against MCAL/MCLY, minimap, normals and terrain mesh (Priority P2)

As a format investigator, I can test whether MPRR cell types (walkable, steep, covered, liquid)
correlate with the ADT's MCAL/MCLY layer masks, the minimap luminance/gradient, the MCNR normals,
or the terrain mesh, and quantify where the WDL-derived terrain disagrees with MPRR.

**Independent test** On tiles with a companion ADT and minimap, compare the MPRR cell-type mask
against MCAL/MCLY layer masks, minimap luminance/gradient, MCNR normal Z, and the ADT terrain
mesh; compare the MPRR steep mask against the WDL-derived steep mask and report the disagreement.

1. **Given** a tile with MPRR and a companion ADT, **when** the comparison runs, **then** the
   receipt reports the correlation (and shuffled/wrong-tile controls) between MPRR cell types and
   MCAL/MCLY masks, minimap luminance/gradient, MCNR normal Z, and the terrain mesh.
2. **Given** a tile with MPRR and a WDL, **when** the steep masks are compared, **then** the
   receipt reports the disagreement count and where MPRR steep is higher than the WDL-derived mesh.
3. **Given** a correlation above controls, **when** it is reported, **then** the receipt names a
   rival interpretation (e.g. both derive from the same ADT normals) before any causal claim.

### Edge cases

- Empty/stub PM4 files (114 of 616 have `blocks = 0`); tiles with no object geometry (309 of 502)
  or no terrain (388 of 502).
- Chunk ids byte-reversed; MDBI/MDBF only on tile `00_00`.
- Multiple build revisions; MVER 12304; float32 vs float64; quarter-yard liquid height; `0xFFFF`
  and `0x3FFF` sentinels.
- Tile-border and missing-neighbour cases; MPRL records pointing at a missing tile.
- A constant field that is constant on 615 files and differs on one (report the outlier, do not
  average it away).

## Requirements

### Functional requirements

- **FR-001** Enumerate every constant/reserved field in every chunk (MSHD's five zero `u32`s, MSLK
  `0x02` 0, MPRL `0x02` −1 and `0x06` 0x8000, MSUR `0x03` 0, MPRR leaf `0x06` 0, MSHD `a`/`b`/`c`)
  and test its variance across all 616 PM4 files; report any non-constant value with its
  distribution and a named rival.
- **FR-002** Test for inter-chunk padding and gaps: file size vs chunk-covered bytes, chunk size vs
  sum of records, and any uncovered byte range.
- **FR-003** Confirm MPRR stores no terrain Z beyond the liquid height; test whether MPRL position
  Z plus the ADT terrain Z reconstructs the object placement Z; test leaf types `0x19/0x29/0x20`
  for any height-like signal.
- **FR-004** Confirm the MSUR → MSVI / MSLK / MSVT window layout (contiguous, back-to-back, no
  gaps/overlaps, first-use vertex order) across all 309 object files; report exceptions.
- **FR-005** Test the MSHD `a`/`b`/`c` multi-tile rectangle hypothesis against the doc's lead
  (`a`/`c` follow the object geometry extent, r = 0.72; shared by neighbouring tile groups; `b`
  constant over the group).
- **FR-006** Reconcile the Spec 279 claim ledger and coverage-gap register with Titi's *Ruled out*
  register and *What is left* list; every open question gets a probe or a named disposition.
- **FR-007** Keep all probes read-only; no production reader/writer change, no training, GPU,
  harvest or capture without operator authorization.
- **FR-008** Record every negative in the Spec 279 `Ruled out` register; every positive updates the
  claim ledger with a §9.2 receipt.
- **FR-009** Test MPRR cell types against MCAL/MCLY layer masks, minimap luminance/gradient, MCNR
  normal Z and the ADT terrain mesh, and quantify the MPRR-vs-WDL steep disagreement, with
  shuffled and wrong-tile controls.

### Key entities

- **SlackFieldAudit** — field, chunk, offset, width, expected constant, observed distribution,
  variance, disposition.
- **ChunkCoverageReport** — per file, file size, chunk-covered bytes, uncovered ranges, chunk size
  vs record sum.
- **MprrZReport** — per tile, MPRR leaf types, liquid heights, MPRL Z vs ADT terrain Z vs placement
  Z residuals.
- **WindowLayoutReport** — per file, MSUR count, MSVI/MSLK window contiguity, gaps/overlaps, MSVT
  first-use order.
- **MshdRectangleReport** — per tile group, `a`/`b`/`c` values, fitted rectangle, object extent
  correlation.
- **ClaimReconciliation** — doc open question → owning spec, probe id, disposition.
- **MprrTerrainSignalReport** — per tile, MPRR cell-type mask vs MCAL/MCLY, minimap, MCNR and
  terrain-mesh correlations, and the MPRR-vs-WDL steep disagreement.

## Success criteria

- **SC-001** Every constant/reserved field in every chunk is tested across all 616 files; any
  non-constant value is reported with its distribution and a rival; every negative is in the
  `Ruled out` register.
- **SC-002** The inter-chunk padding/gap test covers all 616 files; any uncovered byte is reported
  with its offset and length.
- **SC-003** The MPRR Z test reports, per tile, whether MPRR carries any Z beyond the liquid height,
  and the residual between MPRL Z + ADT terrain Z and the placement Z; a named rival is tested for
  each.
- **SC-004** The window layout audit covers all 309 object files; any gap, overlap or non-first-use
  vertex is reported with its file and index.
- **SC-005** The MSHD `a`/`b`/`c` hypothesis is tested on the tile groups the doc names; the result
  is a receipt with a disposition.
- **SC-006** Every open question in Titi's *What is left* maps to a Spec 279/306/324 probe or a
  named disposition; no probe duplicates a *Ruled out* item.
- **SC-007** No production reader/writer, spec status, or registry is changed by the probes; all
  outputs are read-only receipts and reports.
- **SC-008** The MPRR↔MCAL/MCLY/minimap/normals/terrain-mesh comparison is reported with
  correlation and controls, and the MPRR-vs-WDL steep disagreement is quantified per tile.

## Assumptions and boundaries

- The first pass is read-only research over the existing 616 PM4 files and the harvested corpora.
  Broader harvests, GPU and training jobs, and live client witnessing are operator-owned.
- Titi's PM4.md is the naming/semantics authority; the 2026-12-17 delta is recorded in
  [`titi-upstream-delta-2026-12-17.md`](../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md).
  External claims are not local receipts.
- Spec 279 retains the format claim ledger and the research harness; Spec 306 retains the
  missing-ADT input contract; Spec 270 owns placement matching; Spec 305 owns terrain regeneration;
  Epic 254 owns production dataset/model integration.
- The 2021 WoWMuseum restoration is context, not a data source we can query; its decode method was
  never published.
- Existing readers and archive inputs remain read-only; no new `WorldScene`/`ViewerApp` members; no
  source file above ~2,000 lines.
