# Implementation Plan: Hybrid Donor-Map Restoration

**Spec**: [spec.md](spec.md) · **Branch**: `307-hybrid-donor-map-restoration` · **Created**: 2026-12-08

## What already exists (measured 2026-12-08)

- `multi_era_donor_matcher.py`: 0.90 gate, 1,747 dev→3.0.1 and 1,878 dev→3.3.5 matches; 1,894/2,252
  development tiles get a donor. Ledger at `output/multi_era_donor_matches.json`.
- `wdl_gate_donor_matches.py`: rejects all 1,184 evaluable 3.0.1 matches (median max|dZ| 81.5 yd).
- `wdl_terrain_cell_matcher.py`: translation-only search; 46/100 sampled tiles hit an exact 17×17
  cell match, mostly flat-on-flat.
- `MuseumPm4MapMerger`: byte-level MCVT/MCNR patch, trailing-zero trim, MH2O fill from MPRR liquid.
- v60 zarr stores: `height_257`, `wdl_outer_17`, `mddf_*`, `modf_*`, `wmo_model_*` per donor map.
- C# `inspect pm4-investigation wdl-search`.

## Gaps

1. No PM4-object anchor that derives the sub-tile offset.
2. No terrain-cell transfer from a donor `height_257` into a development MCVT.
3. 4.0.1 alpha minimaps absent.
4. No end-to-end patched-development export that is mesh-only.

## Technical approach

### Anchor derivation (FR-005/FR-006)

A pasted block is a translation with a fractional tile offset. Derive it by matching PM4 object
hulls on the development map to donor object placements:

1. Extract development PM4 object positions: per `GroupObjectId`, the object's `MSCN` portal point
   (`MSCN[len(MSUR) + id]`) gives its world position.
2. Extract donor object placements: `mddf_placement_data` (M2) and `modf_placement_data` (WMO) from
   the donor zarr store, in world coordinates.
3. For a known block pair (e.g. SotA `52_21`..`56_25` ↔ `29_26`..`34_31`), compute the translation
   that minimises the summed nearest-neighbour distance between the two object sets. The offset is
   fractional (sub-tile); confirm no scale by checking the residual after a similarity fit.
4. Validate: at the derived offset, the development WDL cells inside the block must agree with the
   donor WDL cells within the gate tolerance.

### Terrain transfer (FR-007/FR-008)

For each accepted (tile, offset):

1. Read the donor `height_257` for the donor tile(s) the offset spans.
2. For each development MCNK, sample the donor 257 lattice at the 145 MCVT positions, with the
   offset applied in dense-cell space.
3. Write only MCVT/MCNR via the existing byte-level patch; leave every other chunk untouched.
4. Skip tiles with no accepted donor.

### Era expansion (FR-003)

Add a 4.0.1 alpha minimap directory to `DONORS`; the matcher already iterates the list. Skip the era
cleanly when the directory is absent.

## Phases

- **Phase 0** — Anchor derivation probe (read-only): PM4 objects vs donor placements, offset for
  SotA, residual check. Receipt required.
- **Phase 1** — C# anchor + transfer: `pm4-investigation donor-anchor` and `donor-mesh-transfer`.
- **Phase 2** — Mesh-only export: a `patched_development` folder with only changed tiles, validated.
- **Phase 3** — 4.0.1 alpha era.
- **Phase 4** — Full run + receipts.

## Validation

- `inspect adt validate` on the patched folder: 100% pass.
- Non-mesh fields byte-identical to source: verifier.
- Reproducibility: two runs produce identical bytes.

## Risks

- Automatic anchoring may be ambiguous where a block has few objects; operator anchors are the
  fallback.
- The donor `height_257` may be at a different resolution than the development MCVT; sampling must
  be explicit and tested.
- A wrong anchor produces a plausible but wrong mesh; the WDL check at the offset is mandatory.