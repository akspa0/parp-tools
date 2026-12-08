# Tasks — PM4/MPRR Signal Completeness and Missing-ADT Input

**Feature ID** 306-pm4-mprr-signal-completeness
**Plan** [plan.md](plan.md) · **Spec** [spec.md](spec.md)

`[x]` requires a §9.2 receipt with real output. Builds and unit tests never prove runtime, visual,
FPS, audio or client behaviour. All tasks are read-only unless marked operator-owned.

## Phase 0 — Join manifest and missing-ADT inventory

- [ ] T001 Extend `data-harvester/scripts/check_dev_corpus_join.py` to classify every corpus tile as
      joined / PM4-only / ADT-only / neither and emit `output/tmp/pm4-corpus-join-manifest.json`.
      Receipt: counts sum to corpus size; deterministic re-run.
- [ ] T002 Report the 59 non-joined tiles and the PM4-only tiles (PM4 present, no corpus entry).

## Phase 1 — MPRR completeness

- [x] T003 Existing `inspect pm4 mprr-leaf-shape` already reports leaf-size histogram, max depth and
      partition completeness per file. Receipt: `evidence/mprr-subdivision-depth-2026-12-08.md`
      (5 tiles: maxDepth=5 reaching 1×1 leaves, exact partition, 0 gaps/overlaps).
- [ ] T004 Add a synthetic worst-case control: a hand-built 512×512 quadtree at max depth 5 (1×1
      leaves) to prove the parser represents the deepest legal subdivision. (Note: 32×32 root → 1×1
      is depth 5, not 9; the 512×512 grid has 256 roots of 32×32.)
- [ ] T005 Run over all 616 PM4 files; classify any incomplete partition or sub-maximal depth as
      parser gap vs format limit. Receipt: `phase-3b-mprr-completeness-2026-12-08.md`.
- [ ] T006 Register the completeness probe in `research-manifest.json` and run `pm4 research run`.

## Phase 2 — Hidden MPRR signal probes

- [ ] T007 Enumerate MPRR block bytes not yet decoded (beyond +0x03 node type, +0x04 liquid height).
- [ ] T008 For each unused byte/bit, register a probe correlating it against height, slope, liquid and
      object cover, with shuffled and wrong-tile controls.
- [ ] T009 Record every negative in the `Ruled out: do not retry` register; one receipt per field.

## Phase 3 — PM4 input contract and incremental value

- [ ] T010 Define the PM4-derived input contract for missing-ADT tiles (channels, inferred labels,
      missing-ADT condition). Receipt: `evidence/pm4-input-contract-2026-12-08.md`.
- [ ] T011 Measure incremental value over the ADT/WDL path where both exist, and standalone value
      where the ADT is absent, using the existing real-data probes as baseline.
- [ ] T012 Update `specs/STATUS.md` and the Spec 279 coverage-gap register with dispositions.

## Operator-owned (not agent tasks)

- [ ] O001 Any training, GPU, harvest, long capture or real-client proof.
- [ ] O002 Any production reader/writer change or dataset/model integration (Epic 254).
