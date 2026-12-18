# Feature Specification — Development-Map Terrain Lane

**Feature ID** 325-development-map-terrain-lane
**Created** 2026-12-18
**Status** Specified; read-only measurement first, training gated
**Operator input** "use speckit, get on the right fucking path, please, and commit to git."
Preceded by the 2026-12-18 corrections: the development-map lane uses development-map data only;
0.5.3 is the pre-alpha restoration lane's data; no new datastores; read client data from the MPQs
directly; all builds have minimaps in their MPQs via `md5translate.trs` / `minimap.trs`.

## Evidence entering the spec

- [`reconstruction-approach-audit.md`](../../docs/WoWViewer/reconstruction-approach-audit.md) —
  22 approaches with measured outcomes, 11 untried gaps, and the final decision (§4).
- [`minimap-to-height-information-limit-2026-12-18.md`](../318-wdl-refiner-v7/evidence/minimap-to-height-information-limit-2026-12-18.md)
  — the 0.5.3 minimap→height regression plateaued at `grad_rel ≈ 1.07` (worse than flat); the
  0.5.3 minimap luma vs the true hillshade is 0.2035 at best.
- 2026-12-18 target-domain probe: the development map's own minimaps carry ~2× the shading signal
  of the 0.5.3 minimaps (raw luma vs hillshade 0.386 vs 0.2035; high-pass 0.44 vs 0.21 at k=41);
  luma vs height is −0.078.
- Spec 264 receipt: 78–82 % of minimap luminance contrast is texture-splat alpha (`MCAL`), not
  terrain shading; `MinimapShadowStripper` removes it; the alpha-decoupled shadow + calibrated
  elevation reached r=0.80 on `development_16_33` (historical, receipt reset).
- 2026-12-18 MPQ probe: `extract-minimap-tiles` on the 3.0.1.8303 client for Northrend read
  `md5translate.trs` (60,074 entries) and extracted 736/736 minimap tiles.
- Coverage: 1,496 WDT-indexed slots; 352 have an original root ADT; 1,144 do not; the Museum
  corpus has all 1,496; the Spec 317 rebuild has 1,337.

## User Scenarios & Testing

### User Story 1 — Target-domain paired set from the development map's own files (Priority P1)

As a reconstruction engineer, I can load the development map's own paired tiles (root ADT height
+ minimap + `_tex0.adt` alpha + `_obj0.adt` placements) directly from the loose
`original_development` files, with no datastore, so that the lane is measured on the target
domain and not on a donor build.

**Independent test** Enumerate the 352 root ADTs that have a minimap; load each tile's 257×257
height, 256×256 RGB minimap, and (where present) the 256×256 alpha mask; report the counts and
the non-flat subset.

1. **Given** a development root ADT and its minimap, **when** the loader runs, **then** it returns
   the 257×257 height in yards and the 256×256 RGB minimap, and reports the tile as flat or
   non-flat.
2. **Given** a tile with a `_tex0.adt`, **when** the loader runs, **then** it returns the 256×256
   composite alpha mask; **given** no `_tex0.adt`, **then** the alpha mask is absent and the tile
   is still usable.
3. **Given** the lane, **when** it runs, **then** it reads only the development map's own files
   and creates no datastore.

### User Story 2 — Read-only target-domain ceiling measurement (Priority P1)

As a reconstruction engineer, I can measure, on the development map's own 352 root ADTs +
minimaps, how well the minimap predicts the true hillshade and the true height — raw luma vs the
alpha-decoupled shadow signal — so that the decision to train (or not) rests on a measured
target-domain ceiling.

**Independent test** For each non-flat development tile, compute the true hillshade from the root
ADT height, correlate it with the raw luma and with the `MinimapShadowStripper` output (raw and
high-pass), and correlate both with the true height; report per-tile and aggregate values with
shuffled and wrong-tile controls.

1. **Given** a non-flat development tile, **when** the measurement runs, **then** it reports the
   raw-luma and shadow-signal correlations against the hillshade and the height, raw and
   high-pass.
2. **Given** the aggregate, **when** it is reported, **then** it includes the mean, median, and
   the fraction of tiles above the gate, plus the shuffled and wrong-tile controls.
3. **Given** the measurement, **when** it completes, **then** it writes a receipt and creates no
   datastore and runs no training.

### User Story 3 — Gate the training on the measured ceiling (Priority P1)

As the operator, I can see a pass/fail gate on the measured held-out correlation, so that no GPU
time is spent on a model the target-domain signal does not support.

**Independent test** Apply the gate to the measurement: held-out r ≥ 0.7 passes; below it, the
lane records the fail and stops.

1. **Given** the measurement, **when** the held-out correlation is ≥ 0.7, **then** the lane
   proceeds to a target-domain model trained on the 352 tiles with cross-validation.
2. **Given** the measurement, **when** the held-out correlation is < 0.7, **then** the lane
   records the fail, runs no training, and states that the development map's terrain is the
   Museum base + the 1,337-tile rebuild and the 1,144 tiles are not recoverable from the minimap.
3. **Given** a pass, **when** the model is trained, **then** it is evaluated on held-out
   development tiles and the MAE and r are recorded.

### User Story 4 — Client data from the MPQs, never a datastore (Priority P2)

As a reconstruction engineer, I can read any client build's minimaps and terrain directly from
the MPQs (`MpqArchiveCatalog` + `Md5TranslateResolver`), so that no zarr/v60 datastore is built
and no data is recompressed.

**Independent test** Run the existing `extract-minimap-tiles` on a client root and confirm the
minimap count from `md5translate.trs`; confirm no datastore is written.

1. **Given** a client root, **when** the minimap reader runs, **then** it resolves the tile via
   `md5translate.trs` / `minimap.trs` and reads the BLP from the MPQ.
2. **Given** the lane, **when** it needs client data, **then** it reads the MPQ directly and
   writes no zarr/v60 store.

## Requirements

### Functional Requirements

- **FR-001** The development-map lane MUST read only the development map's own files: the
  `original_development` root ADTs, minimaps, `_tex0.adt`, `_obj0.adt`, `development.wdl`, the
  Museum base, the 1,337-tile rebuild, and `development_synthesized_wdl.npz`.
- **FR-002** The lane MUST NOT create a new datastore (no zarr, no v60 store, no recompression).
- **FR-003** Client data (any build) MUST be read from the MPQs directly via
  `MpqArchiveCatalog` + `Md5TranslateResolver`; the minimap index is `md5translate.trs` /
  `minimap.trs`.
- **FR-004** The measurement MUST report, per tile and aggregate, the correlation of the raw luma
  and the alpha-decoupled shadow signal against the true hillshade and the true height, raw and
  high-pass, with shuffled and wrong-tile controls.
- **FR-005** The training gate MUST be held-out r ≥ 0.7; below the gate, no training runs.
- **FR-006** If the gate passes, the model MUST be trained on the 352 development tiles with
  cross-validation and evaluated on held-out development tiles (MAE in yards, r).
- **FR-007** The 0.5.3 / 2.0.0 / 3.0.1 / 3.3.5 / 4.0.1 builds MUST NOT be used in the
  development-map lane; they belong to the pre-alpha restoration lane.
- **FR-008** The measurement MUST be read-only: no ADT is written, no training is run.

### Key Entities

- **Development tile** — a WDT-indexed slot; 352 have an original root ADT, 1,144 do not.
- **Height lattice** — the 257×257 `MCVT` height in yards from the root ADT.
- **Minimap** — the 256×256 RGB authored minimap PNG.
- **Alpha mask** — the 256×256 composite `MCAL`/`MCLY` splat alpha from `_tex0.adt` (333 tiles).
- **Shadow signal** — the `MinimapShadowStripper` output (albedo-decoupled luma).
- **Hillshade** — the Lambert shading of the true height at the best light direction.
- **Measurement receipt** — the per-tile and aggregate correlations, controls, and gate decision.

## Success Criteria

### Measurable Outcomes

- **SC-001** The measurement runs on the development map's 352 root ADTs + minimaps and writes a
  receipt with per-tile and aggregate correlations (raw luma and shadow signal vs hillshade and
  height, raw and high-pass) and the shuffled / wrong-tile controls.
- **SC-002** The gate decision (pass/fail) is recorded with the measured held-out r.
- **SC-003** No datastore is created; the measurement reads the loose `original_development` files
  directly.
- **SC-004** If the gate passes, the trained model's held-out MAE (yards) and r are recorded; if
  it fails, the fail is recorded and no training is run.

## Assumptions

- The development map's own 352 root ADTs are the only target-domain ground truth; the 1,144
  tiles without a root ADT have no ground truth.
- The Museum base (all 1,496 slots) and the 1,337-tile rebuild are the fallback state for the
  tiles the minimap cannot recover.
- The 0.5.3/3.0.1/3.3.5 builds are the pre-alpha lane's data and are out of scope here.
- The existing `DevelopmentGroundTruthExtractor` and `MinimapShadowStripper` are the starting
  points; no new datastore is needed.
