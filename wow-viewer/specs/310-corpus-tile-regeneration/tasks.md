# Tasks: Corpus-Wide Tile Regeneration

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

**Operator correction 2026-12-09:** no client MPQ is read or indexed; the corpus is the data on hand
(v60 zarr stores and loose ADT folders); terrain only for now.

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Corpus index (data on hand)

- [ ] T001 `corpus_index_probe.py`: enumerate builds → maps → tiles → terrain data from an operator
      dataset folder (v60 zarr stores and loose ADT folders); write a queryable manifest. No MPQ or
      listfile reads.
- [ ] T002 Query test: a tile present in two datasets returns both sources.

## Phase 1 — Corpus-wide matching

- [ ] T010 Extend the minimap matcher to rank every indexed donor per source tile across builds.
- [ ] T011 Apply the era-preference rule and write a corpus ledger.
- [ ] T012 Refine the chosen donor with the FFT whole-field cell matcher; record the transform.
- [ ] T013 Controls: shuffled donor labels, wrong-map donors.

## Phase 2 — Selective terrain transfer

- [ ] T020 Transfer MCVT/MCNR only, replacing only missing/selected data; preserve every other byte.
- [ ] T021 Lineage manifest per run (source, transform, fields, hashes).
- [ ] T022 Verify: every non-terrain byte identical on a terrain-only run.

## Phase 3 — Whole-corpus terrain run

- [ ] T030 Run one era and the whole corpus; report per-era/per-tile counts.
- [ ] T031 Receipt: index coverage, match rates, transfer counts, validate pass rate, lineage.

## Deferred (not in this phase)

- Textures, layer masks/alpha and liquid transfer.
- Viewer data-source switch and regeneration buttons.

## Open questions

- Q1: Which datasets does the operator's folder contain, and do they carry minimaps?
- Q2: Does the minimap gate alone separate cross-era donors, or is the cell/WDL gate always needed?
- Q3: Should regeneration write a new map folder or patch the current one in place?
