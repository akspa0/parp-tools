# Research — Spec 324 PM4 Slack, Window and MPRR-Z Audit

**Date**: 2026-12-17 | **Spec**: [spec.md](spec.md) | **Plan**: [plan.md](plan.md)

## Decisions

### D1 — Corpus and inputs

- **Decision**: use `wow-viewer/test_data/original_development/World/Maps/development` (616 `.pm4`
  files, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`, confirmed on disk 2026-12-17) as the PM4
  corpus; `development.wdl` is in the same map directory and the minimaps are under
  `original_development/World/Textures/Minimap`.
- **Rationale**: `original_development` is the authentic development corpus; `test_data/development`
  is a derived tree and is never the original corpus. The split companions carry MCLY/MCAL (`_tex0`)
  and MDDF/MODF (`_obj0`); the root ADT carries MCVT/MCNR only.
- **Alternatives considered**: `test_data/development` (a derived copy; rejected by the operator's
  canonical-corpus rule).

### D2 — Probe harness

- **Decision**: add the new probes as thin C# support classes in `WowViewer.Tool.Inspect`, register
  them in `specs/279-decode-pm4-format/evidence/research-manifest.json`, and run them through the
  existing `pm4 research` harness (`status|validate|run|next|drive|spec`).
- **Rationale**: the harness is the automated probe system; registering the probes keeps the
  coverage-gap register and the receipts in one place.
- **Alternatives considered**: ad-hoc scripts (rejected: not registered, not reproducible).

### D3 — US1 constant/reserved-field audit

- **Decision**: one probe (`pm4 slack-field-audit`) enumerates the fields named in FR-001
  (MSHD five zero `u32`s, MSLK `0x02`, MPRL `0x02`/`0x06`, MSUR `0x03`, MPRR leaf `0x06`, MSHD
  `a`/`b`/`c`) and reports the observed value distribution per field across all 616 files.
- **Rationale**: a single pass over the corpus answers "is any slack field carrying signal".
- **Rivals**: a non-constant field could be a build/version marker, a per-tile coordinate, or a
  real signal; the receipt names the rival and a control before any meaning is claimed.

### D4 — US2 inter-chunk padding/gap audit

- **Decision**: one probe (`pm4 chunk-coverage`) compares the file size with the sum of chunk
  headers + payloads and each chunk's declared size with the sum of its records; any uncovered
  byte range is reported with offset and length.
- **Rationale**: directly answers the operator's "padding or slack space" question.
- **Rivals**: an uncovered range could be alignment padding, a trailing chunk, or hidden data; the
  receipt reports the bytes and the rival.

### D5 — US3 MPRR Z and placement-Z reconstruction

- **Decision**: one probe (`pm4 mprr-z`) tests (a) every MPRR leaf field for a terrain-Z signal
  beyond the liquid height, (b) MPRL position Z vs the ADT terrain height at the contact point and
  vs the placement Z (MSUR `0x1C` / MODF `position[1]`), and (c) leaf types `0x19`/`0x29`/`0x20`
  for a height-like signal.
- **Rationale**: the operator's hypothesis is that MPRR has no Z and the Z is inferred from MPRL
  or `ck24`; the probe tests that directly.
- **Rivals**: MPRL Z could be the object origin, the contact point, or the terrain height; the
  receipt reports the residual for each and names the rival.

### D6 — US4 MSUR window layout

- **Decision**: one probe (`pm4 msur-window`) checks, for every object file (309), that each MSUR
  window starts where the previous one ended, that the windows cover MSVI and MSLK exactly, and
  that MSVT is in first-use order.
- **Rationale**: confirms or refutes the operator's "windows of data" observation with numbers.
- **Rivals**: a gap could be a deliberate alignment or a missing surface; the receipt reports the
  file, MSUR index and byte/index range.

### D7 — US5 MSHD rectangle

- **Decision**: reuse the existing `mshd-rectangle` and `mshd-rectangle-origin` probes; do not
  duplicate them.
- **Rationale**: they already implement the shared multi-tile rectangle test with controls.

### D8 — US6 claim reconciliation

- **Decision**: a reconciliation table maps each of Titi's 11 *What is left* items and each
  *Ruled out* line that touches our ledger to a Spec 279/306/324 probe or a named disposition.
- **Rationale**: avoids duplicate probes and records the disposition of every open question.

### D9 — US7 MPRR vs MCAL/MCLY/minimap/normals/terrain mesh

- **Decision**: one probe (`pm4 mprr-terrain-signal`) compares the MPRR cell-type mask against
  MCAL/MCLY layer masks, minimap luminance/gradient, MCNR normal Z and the ADT terrain mesh, and
  compares the MPRR steep mask against the WDL-derived steep mask; shuffled and wrong-tile
  controls are reported.
- **Rationale**: directly tests the operator's observation that MPRR `steep` is sometimes a few
  points higher than the WDL-derived mesh and looks more precise.
- **Rivals**: both could derive from the same ADT normals; the receipt names that rival before any
  causal claim.

## Existing evidence to reuse

- Titi `PM4.md` 2026-12-17 delta: `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md`.
- Spec 306 T007–T009: MPRR `+0x06/+0x07` constant zero across 4,287,660 blocks — do not re-run.
- Spec 279 phases 2D, 2E, 2G/2I, 2J, 2W, 2X, 2Y, 2Z, 3A — the claim ledger and the *Ruled out*
  register.
- Spec 279 research manifest: `specs/279-decode-pm4-format/evidence/research-manifest.json`.

## Open questions resolved

- Corpus path: confirmed 616 PM4 files at `wow-viewer/test_data/original_development/World/Maps/development`
  (466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`).
- Harness: `pm4 research` is the probe runner; new probes register in the manifest.
- No NEEDS CLARIFICATION remain for the read-only first pass.
