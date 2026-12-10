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

## Phase 4 — Full data port into the proof map (Epic 311 amendment 2026-12-10)

Operator finding: the MPRR-generated terrain looks good, but texturing from the original corpus,
rebuilt ghost tiles and object placements are still missing from the proof map. This phase is bound
by Epic 311 Slice I; Museum is an approved input for this amendment only (no Museum ADT terrain as a
height source).

- [ ] T040 Port MTEX/MCLY/MCAL/MCSH from `original_development` ADTs into the proof map for every
      tile that carries them; report coverage and texture-file resolvability (loose overlay root or
      client archive).
- [ ] T041 Bring the 44 PM4-link ghost tiles with portal geometry into the proof map as rebuilt ADTs
      (15 geometry-less tiles reported, not fabricated); provenance per tile.
- [ ] T042 Carry MDDF/MODF object placements from the original corpus and approved Museum tiles into
      the proof map; generated PM4-only tiles are terrain-only today — close that gap or report it.
- [ ] T043 Emit `development.wdl` automatically with the WDT (Slice F wrote WDT only, breaking
      spawn-area selection); final folder must be viewer-openable with WDT + WDL + ADTs + textures.
- [ ] T044 Bring MH2O from the original corpus and approved Museum tiles where present; bring `WL*`
      liquid bodies for tiles that have them (70 files / 118 tiles); generated PM4-only tiles with
      MPRR liquid leaves but no MH2O get the grounded MPRR liquid height. Report per-tile liquid
      source; never fabricate a surface.
- [ ] T045 Gates: `adt validate` 100%; WDT/WDL declared tile counts agree; per-field provenance for
      terrain/texturing/ghost/objects/liquids; two runs SHA-256 identical; operator visual proof.

## Deferred (not in this phase)

- Donor liquid transfer beyond the original corpus / Museum / WL* sources above.
- Viewer data-source switch and regeneration buttons.
- Donor texture transfer onto base tiles (Slice G) and approved-client ADT height adapter (D2) —
  queued after Slice I.

## Open questions

- Q1: Which datasets does the operator's folder contain, and do they carry minimaps?
- Q2: Does the minimap gate alone separate cross-era donors, or is the cell/WDL gate always needed?
- Q3: Should regeneration write a new map folder or patch the current one in place?
