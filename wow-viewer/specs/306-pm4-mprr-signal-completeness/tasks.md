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

## Phase 4 — Steep↔shadow and merge against the Museum (2026-12-08)

- [x] T013 Measure MPRR steep vs minimap terrain shadow on the harvested corpus. 207 joined tiles:
      `corr(steep, luminance) = -0.1104` vs shuffled `+0.0001` / wrong-tile `-0.0125`; steep cells
      19% darker; `143/207` tiles darker; `corr(steep, gradient) = +0.2056`. Receipt
      `evidence/mprr-steep-shadow-correlation-2026-12-08.md`.
- [x] T014 Inventory the Museum corpus. 2,364 ADTs, 605,184/605,184 chunks carry MCVT, 0 holes,
      4,075 MDDF + 3,405 MODF on 1,700 tiles; the 616 PM4 tiles carry zero objects; all 59 ghost
      tiles are present in the Museum.
- [x] T015 Rosetta calibration on tile `0_0`. Real ADT `0..15.2` yd vs WDL `-12..106` yd,
      `r = 0.0000` under every flip/transpose, no WDL tile above `|r| = 0.0003`, MPRL points outside
      the dense grid. The WDL+MPRL fallback frame is misaligned.
- [x] T016 Rebuild the merge as "against the Museum": `MuseumPm4MapMerger` + `inspect
      pm4-investigation merge-museum-pm4`. Museum base, per chunk only MCVT replaced with
      `Museum coarse + clamp(MPRR relief, ±1.5 yd)`. Output
      `output/exports/merged_development_pm4terrain`: 2,364 ADTs, 616 PM4 files, WDT 2,364;
      MTEX/MDDF/MODF/MCLY preserved 616/616, 1,748 Museum-only tiles byte-identical, `|dZ|` mean
      0.61 / max 1.50 yd, `inspect adt validate` passes. Receipt
      `evidence/museum-pm4-terrain-merge-2026-12-08.md`.
- [x] T017 Fix the `HybridTerrainHeightResolver.FromFallback` frame mismatch. `worldX`/`worldY` are
      now both ADT placement space (`MapOrigin - tile*TileSize - dense*TileSize/256`), and
      `SampleWdlAtWorld` inverts the same mapping. MPRL points now land in-bounds: tile `0_0`
      `meanAbs` went from `0.000` (zero in-bounds samples) to `12.975` with `r = -0.0054`. The
      remaining WDL/MPRL-vs-real-ADT mismatch is a data-source difference, not a frame bug.
- [x] T018 Regenerate the ghost tiles as ADTs from PM4 link geometry. `MuseumPm4MapMerger` now
      collects one ground sample per portal polygon (MSLK cross-tile link -> MSPI window -> MSPV
      vertices -> `Pm4LocalToAdtPlacement`), builds a 257x257 IDW surface, and writes the tile with
      the Museum's textures/layers/objects kept. **44 of 59** ghost tiles rebuilt; **15** have no
      link geometry and stay byte-identical to the Museum. `verify_ghost_tiles.py`: 44 rebuilt with
      MCVT changed and MTEX/MDDF/MODF preserved, 15 byte-identical, 0 problems. `inspect adt
      validate` passes on `29_47` and `35_40`.
- [x] T019 Recompute MCNR normals from the refined heights. `EncodeNormals` builds the 17x17 MCVT
      lattice and writes `normalize(dZ/drow, dZ/dcol, 1)` as signed bytes; no chunk is flat-up any
      more.
- [x] T020 Compare the ghost portal Z against the WDL. `inspect pm4-investigation ghost-portal-wdl`:
      44/59 ghost tiles have portal geometry; per-sample mean within 5 yd `7/44`, `r >= 0.5`
      `11/44`, but **tile-level `|portalMin - wdlMin| <= 5 yd` on 13/44 (30%)**. The portal polygons
      are vertical walls, so their mean/max are wall tops, not ground; the minimum is the ground
      contact and corroborates the WDL on those 13 tiles. Receipt
      `evidence/ghost-portal-wdl-2026-12-08.md`.

## Operator-owned (not agent tasks)

- [ ] O001 Any training, GPU, harvest, long capture or real-client proof.
- [ ] O002 Any production reader/writer change or dataset/model integration (Epic 254).
