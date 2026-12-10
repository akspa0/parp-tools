# Tasks: Clean Development Map Rebuild

**Spec**: [spec.md](spec.md) · **Plan**: [plan.md](plan.md) · **Created**: 2026-12-08

Phases are ordered. `[x]` requires a §9.2 receipt with real output.

## Phase 0 — Premise audit

- [x] T001 Museum-vs-development terrain audit. `map_source_audit_probe.py`: 352 tiles, 13,066,240
      chunk-vertex comparisons, 98.13% within 0.1 yd, 330/352 faithful, 9 bad tiles. Receipt
      `evidence/premise-audit-2026-12-08.md`.

## Phase 1 — Development ADT reader

- [x] T010 `ReadDevelopmentAdtHeights`: development root ADT MCVT reader (reversed fourCC, `TVCM`,
      interleaved, relative to the MCNK base height at `+0x70`; `ofsHeight` points at the data).
- [x] T011 Unit test: synthetic Museum + development ADT pair; dev absolute 25 yd written as
      `25 - 10 = 15` relative; MCNK header and MTEX byte-identical; trailing zeros stripped.
      `CleanDevelopmentMapTests` passes.

## Phase 2 — Clean builder

- [x] T020 `MergeWithDevelopmentTerrain`: Museum base, dev-ADT MCVT/MCNR patch, ghost tiles, MH2O
      fill, trailing-zero trim. Also fixed the interleaved `McvtToDense`/`EncodeNormals` order.
- [x] T021 CLI `inspect pm4-investigation clean-development-map`.
- [x] T022 Focused tests: byte-level patch preserves non-mesh bytes; base-height conversion.

## Phase 3 — Real run

- [x] T030 Run over `test_data/WoWMuseum/335-dev` + `test_data/development` into
      `output/exports/clean_development`: 2,303 tiles, 405 patched, 1,898 Museum-only, 37 ghost
      rebuilt, 22 without geometry, 616 PM4 files, WDT 2,297.
- [x] T031 `inspect adt validate`: `files=2303 passed=2303 FAILED=0`.
- [x] T032 Non-mesh byte identity: 2,302/2,303 clean; the one difference is `61_2` (3 bytes in
      `MHDR.ofsMH2O`, the pointer for the appended MH2O chunk).
- [x] T033 The 9 bad tiles: `within 0.01 yd 13,066,240/13,066,240 (1.0000)`, `mean |dZ| 0.000000`,
      `max 0.000061`; all 9 `mean |dZ| = 0.000000`.
- [x] T034 Two runs byte-identical: 2,994 files each, `differing=0 missing=0` (SHA-256).

## Phase 4 — Receipt and continuity

- [x] T040 §9.2 receipt: `evidence/clean-development-rebuild-2026-12-08.md`.
- [x] T041 Update `memory-bank/activeContext.md`, `progress.md` and `specs/STATUS.md`.

## Phase 5 — WL* terrain prior

**Status:** complete — receipt
[`evidence/wl-terrain-prior-builder-2026-12-08.md`](evidence/wl-terrain-prior-builder-2026-12-08.md).
76 `WL*` tiles recorded, 61 real-terrain, 15 prior-only (15 written), probe 15/15 flat and in band,
0 overlap, `adt validate` 2303/2303, two runs byte-identical.

- [x] T050 Read `WLW`/`WLM`/`WLL` plane Z per tile in the clean builder and record it. Result
      `WlTerrainPrior` + `wl_terrain_prior_manifest.json`: 70 files, 76 tiles.
- [x] T051 For a tile with a `WL*` body and no terrain signal (absent/empty ADT, `WLW` at 0 sea
      level), write a flat MCVT prior at the plane and mark the tile `prior-only`. Precedence:
      real dev terrain > ghost > Museum > `WL*` prior. 15 prior-only, 15 written.
- [x] T052 Probe: report every prior-only tile, its plane Z and the ±2.7 yd band; verify the prior
      is within the band and never counted as real terrain. `inspect pm4-investigation
      wl-terrain-prior`: 15/15 flat, 0 overlap, 0 failures.

## Open questions

- Q1: Do the 15 geometry-less ghost tiles stay byte-identical? **Answered:** 22 without link
  geometry keep the Museum terrain; non-mesh bytes preserved.
- Q2: Does the Museum base height differ from the development base height on any tile? **Answered:**
  yes (e.g. `25_34` dev base `-652.9` vs Museum `0.0`); the builder converts
  `devAbsolute - museumBase`, so the absolute terrain is exact.

## Epic 311 Slice I-2 — ghost-tile rebuild port (2026-12-10)

Bound by Epic 311 amendment 2026-12-10. Operator finding: the proof map does not bring over the
rebuilt ghost tiles. Museum is an approved input for this amendment only (no Museum ADT terrain as a
height source).

- [ ] T060 Bring the 44 PM4-link ghost tiles with portal geometry into the proof map as rebuilt ADTs
      (15 geometry-less tiles reported, not fabricated); per-tile provenance from PM4 links and/or
      the approved Museum rebuild.
- [ ] T061 Verify: `adt validate` 100% on the ghost tiles; WDT/WDL declare them; two runs identical;
      operator visual proof of the rebuilt terrain.

## Residual gaps

- 53 development ADTs are zero-byte placeholders; those tiles keep Museum terrain.
- 22 ghost tiles have no PM4 link geometry; they keep Museum terrain.
- The 61 dev ADTs outside the WDT are out of scope.
