# Feature Specification: Clean Development Map Rebuild

**Feature Branch**: `308-clean-development-map-rebuild`

**Created**: 2026-12-08

**Status**: Implemented — source/evidence complete; operator visual proof owed

**Input**: Operator instruction: "you may have been patching a bad, fake wowmuseum development map. I need you to build a clean new map folder with all the patches applied to fix the bad tiles and patch them properly as you did in the last major pm4 work." Scope confirmed as option A: Museum base (1,496 WDT tiles), replace MCVT/MCNR from the real development ADTs on all 352 overlapping tiles, then ghost-tile + MH2O + trim, byte-level patch, everything else preserved.

## Premise audit (measured 2026-12-08)

`data-harvester/scripts/map_source_audit_probe.py` compared the Museum map against the real
development ADTs on every tile present in both:

- 352 tiles compared, 13,066,240 chunk-vertex comparisons.
- 12,821,379 / 13,066,240 (98.13%) within 0.1 yd; median |dZ| 0.0000 yd.
- 330 / 352 tiles faithful (mean |dZ| <= 0.1 yd).
- 9 tiles genuinely wrong (mean |dZ| > 5 yd): `25_34` 70.95, `15_34` 38.40, `18_34` 38.29,
  `26_34` 35.47, `48_17` 13.23, `25_35` 7.63, `18_37` 7.53, `18_36` 7.50, `18_35` 7.50.
- Borderline: `26_52` 4.73, `28_36` 3.18, `16_34` 2.53.

The Museum is therefore **not** fake terrain; it is a faithful copy for 94% of overlapping tiles.
The real defect is the 9 bad tiles plus the missing dev-only tiles. The development WDT marks
1,496 tiles and the Museum covers all 1,496; the dev ADT corpus supplies authentic terrain for 352
of them. 61 dev ADTs lie outside the WDT (`13..24 x 53..57` plus `63_59`) and are out of scope.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Authentic terrain on every overlapping tile (Priority: P1)

An operator wants the clean map's terrain to come from the real development ADTs wherever those
exist, so no tile carries a wrong height.

**Independent Test**: For every tile with a development root ADT, the output MCVT absolute heights
equal the development ADT's MCVT absolute heights, and every non-mesh byte equals the Museum byte.

**Acceptance Scenarios**:

1. **Given** a Museum tile and a development root ADT for the same tile, **When** the rebuild runs,
   **Then** the output MCVT/MCNR are replaced and every other byte is preserved.
2. **Given** the 9 bad tiles, **When** the rebuild runs, **Then** their mean |dZ| against the
   development ADT is 0.0000 yd.

### User Story 2 - Ghost tiles, liquid and the WL* terrain prior (Priority: P2)

An operator wants the 59 absent tiles rebuilt from PM4 portal links, missing `MH2O` filled from the
grounded MPRR liquid height, and the `WL*` liquid bodies used as a terrain prior: a `WL*` body
places water at a Z height, and the map design keeps terrain within about **±2.7 yd** of the water
plane. Where a `WLW` body sits at 0 sea level and no terrain signal exists, that plane is still a
usable prior for the missing terrain.

**Independent Test**: The 44 ghost tiles with link geometry differ from the Museum; the 15 without
geometry are byte-identical; tiles with MPRR liquid leaves and no `MH2O` gain one; a tile with a
`WL*` body and no terrain signal gets a flat prior at the water plane, within ±2.7 yd.

**Why this priority**: The `WL*` plane is the only remaining reference for terrain where the
development ADTs are absent and the donor pass has nothing to copy. It is the input the future
minimap-based deterministic model will refine.

### User Story 3 - Clean, valid, reproducible folder (Priority: P2)

An operator wants a fresh output folder that validates and is reproducible.

**Independent Test**: `inspect adt validate` passes on 100% of output ADTs; two runs produce
identical bytes; trailing zero padding is stripped.

## Requirements *(mandatory)*

- **FR-001**: The rebuild MUST use the Museum map as the structural base (LK format, objects,
  textures, layers, shadow, liquid, holes, area ids).
- **FR-002**: For every tile with a development root ADT, the rebuild MUST replace only MCVT and
  MCNR, writing the development ADT's absolute heights as `devAbsolute - museumBaseHeight`.
- **FR-003**: Every other byte MUST be preserved exactly, including `MH2O`, `MFBO`, `MCCV`, `MCLV`,
  `MCLY`, `MCAL`, `MCSH`, `MTEX`, `MMDX`/`MMID`, `MWMO`/`MWID`, `MDDF`, `MODF`, `MCIN`, `MHDR`.
- **FR-004**: The rebuild MUST rebuild the 44 ghost tiles with PM4 link geometry and leave the 15
  without geometry byte-identical.
- **FR-005**: The rebuild MUST fill a missing `MH2O` from the MPRR liquid height where the tile has
  liquid leaves.
- **FR-006**: The rebuild MUST strip trailing zero padding from every ADT.
- **FR-007**: The rebuild MUST be exposed as `inspect pm4-investigation clean-development-map` and
  exit non-zero on error.
- **FR-008**: The rebuild MUST be reproducible: two runs from the same inputs produce identical bytes.
- **FR-009**: The rebuild MUST read the `WLW`/`WLM`/`WLL` liquid bodies and use each body's plane
  Z as a terrain prior: terrain is expected within **±2.7 yd** of the water plane.
- **FR-010**: Where a tile has a `WL*` body and no terrain signal (`WLW` at 0 sea level, absent or
  empty ADT), the rebuild MUST write a flat prior at the water plane and record the tile as
  prior-only, not as real terrain.
- **FR-011**: The prior MUST be overridable by the future minimap-based deterministic model; it is
  an input, not a claim of real terrain.

## Success Criteria *(mandatory)*

- **SC-001**: 100% of output ADTs pass `inspect adt validate`.
- **SC-002**: 100% of rebuilt tiles have every non-mesh field byte-identical to the Museum source.
- **SC-003**: The 9 bad tiles have mean |dZ| 0.0000 yd against the development ADT.
- **SC-004**: Two runs produce identical bytes.
- **SC-005**: The 44 ghost tiles differ and the 15 geometry-less ghost tiles are byte-identical.
- **SC-006**: Every tile with a `WL*` body and no terrain signal is recorded as prior-only, with a
  flat prior at the water plane; the prior is within ±2.7 yd of the plane by construction.

## Assumptions

- The Museum map is the structural base; its objects/textures/layers are kept.
- The development root ADTs use reversed fourCC (`REVM`/`RDHM`/`KNCM`/`TVCM`/`RNCM`); their MCVT is
  interleaved and stored relative to the MCNK base height at `+0x70` (measured 2026-12-08).
- No runtime, visual, FPS, audio or client behaviour is proven by this feature.

## Out of Scope

- The 61 dev ADTs outside the WDT.
- Converting the development map to a standalone LK map.
- Copying donor-era terrain (Spec 307).
- Training any model.
