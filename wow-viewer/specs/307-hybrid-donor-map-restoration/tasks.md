# Tasks: Hybrid Donor-Map Restoration

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Evidence already gathered

- [x] T001 Multi-era donor matcher at a 0.90 gate. `multi_era_donor_matcher.py`:
      1,747 dev→3.0.1, 1,878 dev→3.3.5, 1,894/2,252 development tiles get a donor; ledger at
      `output/multi_era_donor_matches.json`. Receipt
      `../306-pm4-mprr-signal-completeness/evidence/donor-match-wdl-gate-2026-12-08.md`.
- [x] T002 WDL gate. `wdl_gate_donor_matches.py`: 1,184 evaluable 3.0.1 matches, 0 accepted at any
      tolerance up to 2 yd, median max|dZ| 81.5 yd. Same receipt.
- [x] T003 Cell-level translation search. `wdl_terrain_cell_matcher.py`: 100 sampled tiles, 46 exact
      17×17 matches, mostly flat-on-flat; translation alone is insufficient. Same receipt.
      **Extended 2026-12-08:** full 1,496-tile run with all 8 dihedral transforms (rotation +
      mirror) plus translation: 612 exact 17×17 matches (609 identity, 2 `rot270`, 1 `rot90`),
      645 within 1 yd, 651 within SSD 256; per-tile ledger `output/wdl_cell_matches.json` with
      `windowY`/`windowX`/`ssd`/`transform`. Receipt
      `evidence/per-tile-cell-match-2026-12-08.md`.
- [x] T004 Museum ADT zero padding. 22 files, 16..324 trailing zero bytes; trimmed to 2,364/2,364
      valid. Receipt
      `../306-pm4-mprr-signal-completeness/evidence/museum-invalid-adts-and-multi-era-matching-2026-12-08.md`.
- [x] T005 MH2O fill from the grounded MPRR liquid height: 24 of 26 tiles filled. Receipt
      `../306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md`.
- [x] T006 C# `pm4-investigation wdl-search --dev-wdl --donor-wdl [--tolerance]`.

## Phase 1 — Anchor derivation

- [ ] T010 Extract development PM4 object positions: per `GroupObjectId`, the `MSCN` portal point at
      `len(MSUR) + id`. Probe `pm4_object_positions_probe.py`, report the count and the position
      range per tile.
- [ ] T011 Extract donor object placements from the v60 zarr (`mddf_placement_data`,
      `modf_placement_data`) in world coordinates. Probe `donor_object_positions_probe.py`.
- [ ] T012 Anchor SotA: derive the translation between development `52_21`..`56_25` and donor
      `29_26`..`34_31` from T010/T011. Report the offset, the residual after a similarity fit (to
      confirm no scale), and the object match rate.
- [ ] T013 WDL check at the derived offset: development WDL cells vs donor WDL cells inside the
      block; report max|dZ|. Accept only if within tolerance.
- [ ] T014 C# `pm4-investigation donor-anchor --dev-pm4 <dir> --donor-zarr <dir> --tile-range ...`
      porting T012/T013.

## Phase 2 — Mesh transfer

- [ ] T020 Sampler: donor `height_257` → 145 MCVT positions per chunk with the offset in dense-cell
      space. Unit test against a synthetic lattice.
- [ ] T021 `donor-mesh-transfer`: for each accepted (tile, offset), patch MCVT/MCNR only via
      `MuseumPm4MapMerger`'s byte-level writer; skip unaccepted tiles.
- [ ] T022 `patched_development` export: only changed tiles + WDT + PM4 files.
- [ ] T023 Verify: `inspect adt validate` 100% pass; non-mesh fields byte-identical; two runs
      byte-identical.

## Phase 3 — Third era

- [ ] T030 Add a 4.0.1 alpha minimap directory to `DONORS`; run the matcher; report the match count.
- [ ] T031 Gate the 3.3.5 and 4.0.1 arms against their own WDLs (the gate currently covers 3.0.1).

## Phase 4 — Full run

- [ ] T040 Full anchor + transfer run over every development tile with an accepted donor.
- [ ] T041 Receipt with per-era counts, per-block offsets, validate pass rate, and the byte-identity
      check.
- [ ] T042 Update the PM4 draft and `memory-bank/` with the final numbers.

## Open questions

- Q1: Does the donor `height_257` resolution match the development MCVT, or does sampling need a
  resample kernel? (T020 answers it.)
- Q2: Can anchoring be automatic for blocks with few objects, or does every block need an operator
  anchor? (T012/T014 answer it.)
- Q3: Where are the 4.0.1 alpha minimaps, if they exist locally? (T030.)