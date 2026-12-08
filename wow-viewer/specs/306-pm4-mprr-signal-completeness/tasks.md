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
- [x] T005 Ran all 616 PM4 files. 114 are empty stubs (blocks=0); all 502 with data partition exactly
      (0 gaps, 0 overlaps, all square power-of-two leaves). Depth varies: 288 reach 1×1 (depth 5),
      127 depth 4, 11 depth 3, 76 flat depth 0. Receipt:
      `evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md`.
- [ ] T006 Register the completeness probe in `research-manifest.json` and run `pm4 research run`.

## Phase 2 — Hidden MPRR signal probes

- [x] T007 Enumerated MPRR block bytes: only +0x06/+0x07 are not decoded (padding).
- [x] T008 Ran `mprr_hidden_byte_probe.py` on all 616 files: +0x06/+0x07 constant zero across
      4,287,660 blocks; every other byte maps to a known field. Receipt:
      `evidence/mprr-hidden-byte-probe-2026-12-08.md`.
- [x] T009 Negative recorded: no hidden MPRR signal; +0x06/+0x07 are padding. (Register update
      pending — the `Ruled out` register lives in the Spec 279 evidence set.)

## Phase 3 — PM4 input contract and incremental value

- [ ] T010 Define the PM4-derived input contract for missing-ADT tiles (channels, inferred labels,
      missing-ADT condition). Receipt: `evidence/pm4-input-contract-2026-12-08.md`.
- [ ] T011 Measure incremental value over the ADT/WDL path where both exist, and standalone value
      where the ADT is absent, using the existing real-data probes as baseline.
- [ ] T012 Update `specs/STATUS.md` and the Spec 279 coverage-gap register with dispositions.

## Operator-owned (not agent tasks)

- [ ] O001 Any training, GPU, harvest, long capture or real-client proof.
- [ ] O002 Any production reader/writer change or dataset/model integration (Epic 254).
