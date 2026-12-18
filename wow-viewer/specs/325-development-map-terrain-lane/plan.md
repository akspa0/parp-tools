# Implementation Plan — Development-Map Terrain Lane

**Spec**: [`spec.md`](spec.md) · **Tasks**: [`tasks.md`](tasks.md) · **Created** 2026-12-18

## 1. Scope

The development-map terrain lane. Development-map data only; no new datastores; client data read
from the MPQs directly. The first deliverable is a **read-only target-domain measurement**; the
training is gated on it.

## 2. Data path (no datastore)

| Input | Where it is read from | Notes |
|---|---|---|
| Development root ADT height (257×257) | `test_data/original_development/World/Maps/development/development_<x>_<y>.adt` | 352 WDT-indexed root ADTs; `DevelopmentGroundTruthExtractor.extract_height_257` |
| Development minimap (256×256 RGB) | `test_data/original_development/World/Textures/Minimap/development_<x>_<y>.png` | 2,132 PNGs |
| Development `_tex0.adt` alpha (256×256) | `.../development_<x>_<y>_tex0.adt` | 333 tiles; `extract_alpha_splats` |
| Development `_obj0.adt` placements | `.../development_<x>_<y>_obj0.adt` | 426 tiles; building mask |
| Development WDL | `.../development.wdl` | 17×17 + 16×16 |
| Museum base | `WoWMuseum/335-dev/World/Maps/development/` | all 1,496 slots |
| Spec 317 rebuild | `output/exports/development-rebuild/v317-lk-museum-smooth-merged/` | 1,337 tiles |
| Synthesized WDL | `output/development_synthesized_wdl.npz` | 2,035 tiles |
| Client minimaps (any build) | client MPQ via `MpqArchiveCatalog` + `Md5TranslateResolver` | `md5translate.trs` / `minimap.trs`; verified 3.0.1.8303 Northrend 736/736 |

**No zarr, no v60 store, no recompression.** The measurement reads the loose files directly.

## 3. Measurement design (US1 + US2)

For each of the 352 development root ADTs that have a minimap:

1. Load the 257×257 height and the 256×256 RGB minimap (`DevelopmentGroundTruthExtractor.load_tile`).
2. Skip flat tiles (`height.std() < 1e-3`).
3. Compute the raw luma `0.299R + 0.587G + 0.114B`.
4. Compute the alpha-decoupled shadow signal with `MinimapShadowStripper.strip_and_inpaint(rgb,
   building_mask, normalize_albedo=True, alpha_mask=alpha_mask)`.
5. Compute the true hillshade `render_hillshade_torch(height, sun_vector_torch(az, el))` over a
   coarse light grid; pick the best direction on the raw luma.
6. Correlate (Pearson) the raw luma and the shadow signal against the hillshade and the height,
   raw and high-pass (box k=9, replicate padding).
7. Controls: shuffled tile pairs and wrong-tile pairs.
8. Report per-tile and aggregate (mean, median, fraction above the gate) and the gate decision.

**Gate**: held-out r ≥ 0.7 on the shadow signal vs the hillshade (or the height) → proceed to
training; below → record the fail, no training.

## 4. Training design (US3, only if the gate passes)

- Target: the 352 development tiles, cross-validated (e.g. 5-fold by tile hash).
- Input: the alpha-decoupled shadow signal (and optionally the raw luma, the WDL, the normals).
- Output: the 257×257 height in yards.
- Loss: the decomposed `height_loss_terms` (L1 + shape + relative gradient + relative Laplacian).
- Model: the existing `MinimapHeightUNet` (base 64, 4 levels, GroupNorm) or the 6-channel
  `TrestleElevationUNet` contract if the WDL/normals are added.
- Evaluation: held-out MAE (yards), shape MAE, gradient correlation, high-pass correlation.
- No datastore: the dataset is loaded from the loose files into RAM (352 tiles ≈ 160 MB).

## 5. Out of scope

- 0.5.3 / 2.0.0 / 3.0.1 / 3.3.5 / 4.0.1 builds (pre-alpha restoration lane).
- Whole-tile donor copy, chunk/paste donation (rejected by the operator).
- New datastores (zarr, v60, recompression).
- Training below the gate.

## 6. Verification

- `pytest` for the measurement helpers; `ruff` clean.
- The measurement receipt with per-tile and aggregate correlations, controls, and the gate.
- If the gate passes: the training receipt with held-out MAE and r.
- No datastore created; the loose files are read directly.
