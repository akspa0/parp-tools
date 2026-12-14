# Handoff — development reconstruction attempts rejected 2026-12-14

**Status: ALL RECONSTRUCTION OUTPUTS REJECTED BY OPERATOR. No accepted output exists.**
This is an honest failure record for the next agent. Do not present any of the outputs below as
a solution; they are retained only as evidence of what was tried and why it failed.

## What the operator actually wants (final statement)

> "build a prior ADT mesh and then patch it with donor data and then smooth that data out so it
> sorta links back to the original WDL data in some way that enables the mesh that we generate to
> resemble something the WDL data would have been appropriate for... Maybe we need to build a
> model, now, from all the grounded data we have harvested into the Zarr archives, and build a
> literal universal converter that understands minimap as input and ADT as output?"

And, before that:

> "we want contiguous meshes, not your fruitcake-ass weird as fuck 9-chunk pastes that don't
> include adjacent chunks. use the 3.0.1 builds we have in the zarr archive."

So the target is **not** a donor copy/paste pipeline. It is a learned or structured converter:
minimap (and WDL) in → complete ADT out, with the WDL as a geometric prior, donor detail as a
residual, and smoothing/anchor-restoration so the generated mesh is consistent with the WDL
lattice. Contiguous meshes, not chunk patches. 3.0.1 builds are the named donor era.

## What was tried and rejected

| Attempt | Output | Operator verdict |
|---|---|---|
| `brush-fill --same-tile` | `development-reconstruction-2026-12-13/` | "cheese grater" — scattered squares, no coherent terrain |
| `brush-apply --from-datastore` | `development-reconstruction-datastore-full-2026-12-13/` | 18,469 chunk writes on a flat base — scattered patches |
| LK-era whole-tile copy (all 1,496 replaced) | `development-whole-tile-full-2026-12-14/` | real dev tiles replaced with donors sunk to −500…−1200 yd; no 0.5.3 data; raw alpha MCAL; no Z-fit; no target MCCV |
| Preserve + 0.5.3 Azeroth + Z-fit + minimap MCCV | `development-corrected-full-2026-12-14/` | flat gray plane with white spikes; still not the target |
| Preserve + 3.0.1 whole-tile + Z-fit + minimap MCCV | `development-301-bounded-2026-12-14/` | flat tiles for flat targets; still a copy pipeline, not a converter |

All receipts are retained under
[`specs/316-multi-era-donor-harvest/evidence/`](../specs/316-multi-era-donor-harvest/evidence/)
with dated supersession notes. None of these outputs should be used as a base.

## Code state at handoff

- `development-whole-tile-reconstruct` verb exists in
  [`DevelopmentWholeTileReconstructSupport.cs`](../tools/inspect/WowViewer.Tool.Inspect/DevelopmentWholeTileReconstructSupport.cs)
  and is registered in `Program.cs`. It currently defaults to the two 3.0.1 revisions, preserves
  base tiles with terrain span ≥ 1 yd, fills blanks from whole donor tiles with a constant Z offset
  and minimap MCCV. **This is the wrong abstraction — do not extend it.**
- [`AlphaDonorTransferSupport.cs`](../tools/inspect/WowViewer.Tool.Inspect/AlphaDonorTransferSupport.cs)
  builds an LK ADT from alpha signals via `AlphaToLkConverter`. Correct MCAL conversion, but the
  surrounding copy pipeline was rejected.
- `DonorArchiveTransferSupport.TransferTile` is `internal` with an optional `zOffset`; three
  parsers are `internal`. These are harmless reuse seams.
- Tool build 0 errors; focused C# 8/8; `pytest tests/v316` 149/149. Structural validity is not
  visual correctness — every rejected output passed `adt validate`.

## Existing tooling that matches the real target

- Spec 314 prior/residual/anchor math:
  [`wdl_mesh_refiner.py`](../data-harvester/src/harvester/v60/wdl_mesh_refiner.py) (`donor_residual`,
  `transfer`, `verify_transfer`), [`wdl_refiner.py`](../data-harvester/src/harvester/v60/wdl_refiner.py)
  (`refine_heightmap`), CLI [`scripts/wdl_mesh_refiner.py`](../data-harvester/scripts/wdl_mesh_refiner.py).
  The default mesh catalog path `output/zarr/wdl-mesh-catalog` does **not** exist yet — it must be
  built from the Zarr archive first.
- v60 minimap→height models: `trestle_elevation_model.py`, `zarr_elevation_dataset.py`,
  `clean_signal_model.py`, `residual_elevation_model.py` under `data-harvester/src/harvester/v60/`.
- Zarr archive `output/zarr/donor-archive` has 5 complete revisions. Alpha `0_5_3_3368`
  (`01M9Q6PN7KG4SZ52Q2EQY2XEXE`, 1,872 tiles) carries `minimap_rgb`, `height_257`, `alpha_256`,
  `mcly_texture_ids`, MDDF/MODF. 3.0.1 `8303`/`8334` carry `mcvt`, `mccv_rgb`, `alpha_256`,
  `minimap_rgb` (where authored), MDDF/MODF. These are the paired supervision for a converter.

## Constraints that still bind

- Operator owns training, GPU jobs, harvests and real-client proof. Prepare exact commands; do not
  run training.
- No alpha→LK conversion as a blanket map conversion; alpha stays native unless a specific,
  correct signal conversion is being used.
- No `WorldScene`/`ViewerApp` members; no source file above ~2,000 lines.
- All generated files under `wow-viewer/output/` or spec evidence dirs.
- Preserve unrelated dirty changes; stage named files only; no broad resets.
- Preferred delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` could not be pinned in
  this harness (`new_task` was interrupted); primary-agent fallback was used for every attempt.

## Recommended next bounded step

Write a design spec for the universal converter before more code: define inputs (minimap RGB,
WDL outer/inner, optional donor residual), outputs (257×257 height, MCCV, MCAL, placements),
losses (anchor fidelity, gradient consistency, residual MAE), and gates (WDL anchor error,
`adt validate`, no non-finite heights). Then build the paired Zarr corpus and prepare the exact
training command for the operator. Do not produce another copy/paste map.
