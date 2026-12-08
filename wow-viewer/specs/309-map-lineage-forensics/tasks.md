# Tasks: Map Lineage & Editor-Construction Forensics

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Band detector

- [x] T001 `adt_water_band_probe.py`: read 256 MCNK flags per ADT, split perimeter (60) vs interior
      (196), report water-flag rates and `bandOnly`. First run over the development corpus (352
      tiles) found **no perimeter-only band**; 49 tiles with perimeter water are fully-water ocean
      tiles. Receipt `evidence/water-band-probe-2026-12-08.md`.

## Phase 1 — Flag layout

- [ ] T010 Pin the MCNK flag offset/value for the development split format (`0x8000` observed) and
      standard LK; add a unit test against a known tile.
- [ ] T011 Re-run the band detector with the pinned layout.

## Phase 2 — Dungeon/map extraction

- [ ] T020 Extract dungeon/map ADTs (DeadminesInstance, Designer Island) from the client MPQs into
      a project output root.
- [ ] T021 Run the band detector on the extracted maps; record the band pattern.

## Phase 3 — Flag/leaf-type correlation

- [ ] T030 Build per-tile feature vectors (MCNK flag histogram + MPRR leaf-type histogram).
- [ ] T031 Correlate candidate map pairs with shuffled and wrong-era controls.

## Phase 4 — Lineage manifest

- [ ] T040 Emit `lineage.json` with parent→child edges and evidence; no edge without a control.
- [ ] T041 Receipt with the band, correlation and lineage results.

## Open questions

- Q1: Is the development `0x8000` flag the water bit, or a different field at `+0x00`?
- Q2: Does DeadminesInstance show the perimeter water band the operator describes?
- Q3: Do MCNK flags + MPRR leaf types separate a known parent/child pair from an unrelated pair?