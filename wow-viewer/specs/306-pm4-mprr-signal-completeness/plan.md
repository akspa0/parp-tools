# Implementation Plan — PM4/MPRR Signal Completeness and Missing-ADT Input

**Feature ID** 306-pm4-mprr-signal-completeness
**Plan date** 2026-12-08
**Spec** [spec.md](spec.md)

## Approach

Read-only research first, in four bounded phases. Each phase produces a §9.2 receipt and is
independently validatable. No production code, training, GPU, harvest or capture without operator
authorization. The Spec 279 research harness is the automated probe system; new probes are registered
in `specs/279-decode-pm4-format/evidence/research-manifest.json` and run through
`pm4 research run|next|drive`.

## Phase 0 — Join manifest and missing-ADT inventory (FR-002, SC-001)

- Extend `data-harvester/scripts/check_dev_corpus_join.py` to classify every corpus tile as
  joined / PM4-only / ADT-only / neither, and emit a JSON join manifest under `output/tmp/`.
- Report the 59 non-joined tiles and the PM4-only tiles (PM4 present, no corpus entry).
- **Deliverable:** `output/tmp/pm4-corpus-join-manifest.json` + a short receipt.
- **Validation:** counts sum to corpus size; re-run is deterministic.

## Phase 1 — MPRR completeness (FR-003, FR-004, SC-002, SC-003)

- Add a read-only `inspect pm4 mprr-completeness` probe (or extend `mprr-leaf-shape`) that, for every
  PM4 file, reports: leaf-size histogram, max depth, partition completeness (area sum, gaps,
  overlaps), and per-field decode status.
- Add a synthetic worst-case control: a hand-built 512×512 quadtree at maximum depth 9 (1×1 leaves)
  to prove the parser can represent the deepest legal subdivision.
- Classify any incomplete partition or sub-maximal depth as parser gap vs format limit.
- **Deliverable:** `specs/279-decode-pm4-format/evidence/phase-3b-mprr-completeness-2026-12-08.md`.
- **Validation:** all 616 files processed; histogram sums to 262,144 cells per tile; control passes.

## Phase 2 — Hidden MPRR signal probes (FR-005, SC-004)

- Enumerate the MPRR block bytes not yet decoded (beyond +0x03 node type and +0x04 liquid height).
- For each, register a probe that correlates the byte/bit against known terrain signals (height,
  slope, liquid, object cover) with shuffled and wrong-tile controls.
- Record negatives in the `Ruled out: do not retry` register.
- **Deliverable:** one receipt per tested field, plus register updates.
- **Validation:** each probe has a named rival, controls, and a disposition.

## Phase 3 — PM4 input contract and incremental value (FR-001, FR-006, SC-005)

- Define the PM4-derived input contract for missing-ADT tiles (which channels, inferred labels,
  missing-ADT condition).
- Measure incremental value over the ADT/WDL path where both exist, and standalone value where the
  ADT is absent, using the existing real-data probes as the baseline.
- **Deliverable:** `specs/306-pm4-mprr-signal-completeness/evidence/pm4-input-contract-2026-12-08.md`.
- **Validation:** baseline-relative metrics with provenance; no training.

## Risks and mitigations

- **KD-tree OOM** (seen 2026-12-08): rasterize vertices directly, never cluster with `query_pairs` on
  large tiles.
- **Console encoding**: keep probe output ASCII (no `∩`, `→` in printed strings).
- **Scope creep into training**: Phase 3 stops at the deterministic contract; learned refinement is
  Spec 305 / Epic 254 and operator-owned.
- **Stale fixtures**: always join to the real PM4 corpus, never the stub `test_data` WDTs.

## Boundaries

- Read-only on all source; no frozen reader changes; no new `WorldScene`/`ViewerApp` members.
- Spec 279 owns the format ledger and harness; Spec 270 owns placement matching; Spec 305 owns
  regeneration; Epic 254 owns production integration.
- Titi's PM4.md is the naming authority; external claims are not local receipts.
