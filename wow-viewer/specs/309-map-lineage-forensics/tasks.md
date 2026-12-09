# Tasks: Map Lineage & Editor-Construction Forensics

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Band detector

- [x] T001 `adt_water_band_probe.py`: read 256 MCNK flags per ADT, split perimeter (60) vs interior
      (196), report water-flag rates and `bandOnly`. First run over the development corpus (352
      tiles) found **no perimeter-only band**; 49 tiles with perimeter water are fully-water ocean
      tiles. Receipt `evidence/water-band-probe-2026-12-08.md`. **Corrected 2026-12-08 (T010/T011):**
      the Phase 0 mask `0x48` counted MCCV (`0x40`) as water; the development corpus has 0 liquid
      flag bits and 55 `MH2O` perimeter-only liquid tiles. See
      `evidence/flag-layout-and-dungeon-band-2026-12-08.md`.

## Phase 1 — Flag layout (complete 2026-12-08)

- [x] T010 Pin the MCNK flag offset/value for the development split format (`0x8000` observed) and
      standard LK; add a unit test against a known tile. **Pinned:** flags at MCNK `+0x00` in both
      formats; liquid mask `0x3C`; `0x40` = HasMccv; `0x8000` = development constant, not water.
      `McnkFlagLayout.cs` + `McnkFlagLayoutTests` (2/2 pass; known tile SHA-256 recorded).
      Receipt `evidence/flag-layout-and-dungeon-band-2026-12-08.md`.
- [x] T011 Re-run the band detector with the pinned layout. Development corpus: 352 tiles, 0 flag
      bandOnly, **55** `MH2O` liquidBandOnly tiles. The Phase 0 "no perimeter-only band" result does
      not survive as stated; the Phase 0 mask `0x48` counted MCCV (`0x40`) as water.

## Phase 2 — Dungeon/map band scan on loose maps on hand (complete 2026-12-08)

- [x] T020 (historical) Dungeon/map ADTs were extracted from the 3.3.5 client MPQs into
      `output/exports/lineage_maps/` (36 `DeadminesInstance`, 29 `ExteriorTest`, SHA-256 manifests).
      **Superseded 2026-12-09 by operator directive:** no client MPQ is read or indexed. The
      extracted loose folders are now treated as data on hand; no further MPQ extraction is in
      scope. No `DesignerIsland` map exists in the client (measured negative; the operator's
      Designer Island is a `.wlw` file).
- [x] T021 Run the band detector on the loose maps on hand; record the band pattern.
      `DeadminesInstance`: 19 bandOnly / 27 perimeter-water / 8 interior-water tiles, 1,782 flagged
      chunks vs 1 actual `MCLQ` chunk. `ExteriorTest` control: 0/0/0.

## Phase 3 — Flag/leaf-type correlation

- [ ] T030 Build per-tile feature vectors (MCNK flag histogram + MPRR leaf-type histogram).
- [ ] T031 Correlate candidate map pairs with shuffled and wrong-era controls.

## Phase 4 — Lineage manifest

- [ ] T040 Emit `lineage.json` with parent→child edges and evidence; no edge without a control.
- [ ] T041 Receipt with the band, correlation and lineage results.

## Open questions

- Q1: **Answered 2026-12-08.** `0x8000` is a constant on every development chunk, not water. The
  flag word is at `+0x00`; liquid mask is `0x3C`; `0x40` is HasMccv. The development split format
  carries liquid in the top-level `MH2O` chunk, not in the MCNK flags.
- Q2: **Answered 2026-12-08.** Yes. LK `DeadminesInstance` has 19 perimeter-only water-band tiles
  (27 perimeter-water, 8 interior-water) with 1,782 flagged chunks but only 1 actual `MCLQ` chunk.
  The `ExteriorTest` control has 0/0/0.
- Q3: Do MCNK flags + MPRR leaf types separate a known parent/child pair from an unrelated pair?