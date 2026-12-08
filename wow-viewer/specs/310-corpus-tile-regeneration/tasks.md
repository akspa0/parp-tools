# Tasks: Corpus-Wide Tile Regeneration

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Corpus index

- [ ] T001 `corpus_index_probe.py`: enumerate builds → maps → tiles → data kinds from an operator
      client folder; write a queryable manifest.
- [ ] T002 Query test: a tile present in two clients returns both sources.

## Phase 1 — Corpus-wide matching

- [ ] T010 Extend the minimap matcher to rank every indexed donor per source tile across builds.
- [ ] T011 Apply the era-preference rule and write a corpus ledger.
- [ ] T012 Refine the chosen donor with the FFT whole-field cell matcher; record the transform.
- [ ] T013 Controls: shuffled donor labels, wrong-map donors.

## Phase 2 — Selective transfer: terrain + normals

- [ ] T020 Transfer MCVT/MCNR only, replacing only missing/selected data; preserve every other byte.
- [ ] T021 Lineage manifest per run (source, transform, fields, hashes).
- [ ] T022 Verify: texture/layer bytes identical on a terrain-only run.

## Phase 3 — Textures, layers/alpha, liquid

- [ ] T030 Transfer MTEX/MCLY/MCAL/MCSH where missing/selected.
- [ ] T031 Transfer MH2O/liquid where missing/selected.
- [ ] T032 Verify: terrain bytes identical on a texture-only run; `adt validate` passes.

## Phase 4 — Viewer data-source switch

- [ ] T040 Add a client-folder root to the data-source session.
- [ ] T041 Switch the loaded map's data source between clients without a restart.
- [ ] T042 Regeneration actions call the pipeline with the current map as target.

## Phase 5 — Whole-corpus run

- [ ] T050 Run one era and the whole corpus; report per-era/per-tile counts.
- [ ] T051 Receipt: index coverage, match rates, transfer counts, validate pass rate, lineage.

## Open questions

- Q1: Which clients does the operator's folder contain, and do they carry listfiles?
- Q2: Does the minimap gate alone separate cross-era donors, or is the cell/WDL gate always needed?
- Q3: Should regeneration write a new map folder or patch the current one in place?