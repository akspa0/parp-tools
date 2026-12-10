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

- [x] T010 Extract development PM4 object positions: per `GroupObjectId`, the `MSCN` portal point at
      `len(MSUR) + id`. Probe `pm4_object_positions_probe.py`: 616 files, 305 tiles, 824,318 objects,
      0 out-of-range. Receipt `evidence/object-anchor-and-wdl-gate-2026-12-08.md`.
- [x] T011 Extract donor object placements. The v60 Northrend placement arrays are empty (2/425
      MDDF rows, 40/275 MODF rows), so the non-museum donor set is the development map's own
      `_obj0.adt` MDDF/MODF: 426 files, 233 tiles, 64,435 placements. Probe
      `donor_object_positions_probe.py`. Same receipt.
- [x] T012 Anchor: self-consistency (PM4 objects vs dev placements) median 15.24 yd, 96.0% within
      100 yd; self-donor minimap+MPRR cross-reference 309 exact WDL matches (303 flat); museum WDL
      anchor best offset (18,−1), mean |dZ| 42.92 yd, wrong-block 58× worse. Probe
      `donor_anchor_probe.py`. Same receipt.
- [x] T013 WDL gate at the derived offset. **Operator tolerance override 2026-12-09:** the gate is
      now 50 yd (configurable `--tolerance`). Self-donor arm **accepted**: 1,073/1,260 (85.2%) within
      50 yd, median 21.81 yd; at 100 yd 1,235/1,260 (98.0%). Museum-donor arm still rejected on data
      grounds (different map/scale, empty v60 placements; 0/25 within 50 or 100 yd, median 266.20 yd).
      Probe `wdl_gate_probe.py --tolerance 50`. Receipt
      `evidence/object-anchor-and-wdl-gate-2026-12-08.md` (2026-12-09 addendum).
- [ ] T014 C# `pm4-investigation donor-anchor --dev-pm4 <dir> --donor-zarr <dir> --tile-range ...`
      porting T012/T013.

## Phase 2 — Mesh transfer

- [x] T020 Sampler: donor `height_257` → 145 MCVT positions per chunk with the offset in dense-cell
      space. `DonorHeight257Sampler` + `DonorHeight257SamplerTests` (6/6 pass). Receipt: files
      `src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs` and
      `tests/WowViewer.Core.Tests/DonorHeight257SamplerTests.cs`; command
      `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorHeight257SamplerTests"`
      exit 0, 6 passed; criterion→evidence: identity/zero-offset sampling equals the donor at every
      MCVT vertex, same-parity round-trip, flat normals `(0,0,127)` + 13-byte padding, Rot180 corner
      mapping, single-tile neighborhood equivalence, and all 8 dihedral names parse. Also fixed the
      interrupted session's compile error (deconstruction `default`) and the far-corner `(256,256)`
      neighborhood fallback.
- [x] T021 `donor-mesh-transfer`: for each accepted (tile, offset), patch MCVT/MCNR only via
      `MuseumPm4MapMerger`'s byte-level writer; skip unaccepted tiles. Public
      `ReadDevelopmentAdtHeight257` + `PatchTileTerrainFromHeight257`; CLI
      `inspect pm4-investigation donor-mesh-transfer`. Development root ADTs carry no `MCIN`, so the
      patch walks `MCNK`/`KNCM` directly and still calls the existing `WriteTerrain`. Receipt:
      `evidence/donor-mesh-transfer-2026-12-09.md`.
- [x] T022 `patched_development` export: only changed tiles + WDT + PM4 files. Bounded run wrote 6
      non-flat tiles, `development.wdt`, 616 `*.pm4`; unchanged tiles deleted and counted. Same
      receipt.
- [x] T023 Verify: `inspect adt validate` 100% pass; non-mesh fields byte-identical; two runs
      byte-identical. 6/6 validate pass, `nonMeshDiffs=0` on all 6 tiles, SHA-256 identical across
      two runs, 3 synthetic tests green. Same receipt.

## Phase 3 — Third era

- [ ] T030 Add a 4.0.1 alpha minimap directory to `DONORS`; run the matcher; report the match count.
- [ ] T031 Gate the 3.3.5 and 4.0.1 arms against their own WDLs (the gate currently covers 3.0.1).

## Phase 4 — Full run

- [x] T040 Full anchor + transfer run over every development tile with an accepted donor. 50 yd gate:
      1,073 accepted pairs, **59 tiles written**, 1,014 skipped (missing/zero-byte ADT), 13,028
      chunks replaced, 2,076 kept, WDT + 616 PM4 copied. Output
      `output/exports/patched_development/t040-full`. Receipt
      `evidence/donor-mesh-transfer-2026-12-09.md` (T040 section).
- [x] T041 Receipt with per-era counts, per-block offsets, validate pass rate, and the byte-identity
      check. `inspect adt validate` **59/59 passed**; non-mesh byte identity **`nonMeshDiffs=0` on all
      59 tiles, `failures=0`**. Same receipt.
- [ ] T042 Update the PM4 draft and `memory-bank/` with the final numbers.

## Epic 311 Slice I-3 — object placement port (2026-12-10)

Bound by Epic 311 amendment 2026-12-10. Operator finding: the proof map is missing objects. Museum
is an approved input for this amendment only (no Museum ADT terrain as a height source).

- [ ] T050 Carry MDDF/MODF object placements from the original corpus and approved Museum tiles into
      the proof map; generated PM4-only tiles are terrain-only today — close that gap or report it
      explicitly with counts.
- [ ] T051 Verify: `adt validate` 100%; placement counts per source; two runs identical; operator
      visual proof of objects in the viewer.

## Open questions

- Q1: Does the donor `height_257` resolution match the development MCVT, or does sampling need a
  resample kernel? (T020 answers it.)
- Q2: Can anchoring be automatic for blocks with few objects, or does every block need an operator
  anchor? (T012/T014 answer it.)
- Q3: Where are the 4.0.1 alpha minimaps, if they exist locally? (T030.)