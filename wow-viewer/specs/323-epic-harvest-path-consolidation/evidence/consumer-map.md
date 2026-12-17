# T007 — v50/v60 Consumer Signal Map (Epic 323)

**Date**: 2026-12-17
**Input**: [spec.md](../spec.md), [research.md](../research.md) R2, [harvest-inventory.md](harvest-inventory.md)
**Scope**: the v50/v60 consumers of the legacy `harvest` NPZ/stream paths and their signal needs
mapped to the zarr archive (or a named gap).

## 1. The consumers

| Consumer | Legacy input | Code |
|---|---|---|
| v50 store builder (NPZ) | `<map>_<x>_<y>_harvest.npz` | `data-harvester/scripts/build_v50_store_from_npz.py` |
| v50 dataset builder | `harvest-stream` (v22 profile) | `data-harvester/scripts/v50_build_dataset.py`, `v50_pipeline_runner.py` |
| v50 stream reader | `ARRY`/`ENDS` stream | `harvester/v50/build.py` (`read_harvest_stream`), `harvester/raw_reader.py` (`read_tile_blob`) |
| v60 unified store builder | `harvest-stream` (v22 profile) | `data-harvester/scripts/v60_build_dataset.py` |
| v61 harvest | `harvest-stream` (v22 profile) | `data-harvester/scripts/v61_harvest.py` |
| v60 real-synthetic pairs | `*_harvest.npz` | `harvester/v60/real_synthetic_pairs.py`, `real_terrain_synthetic.py` |
| v60 real object-mask model | `*_harvest.npz` | `harvester/v60/real_object_mask_model.py` |

The v50 frozen signal catalog is
[`docs/architecture/v50-clean-room-dataset-repo-audit-2026-07-15.md`](../../../docs/architecture/v50-clean-room-dataset-repo-audit-2026-07-15.md)
§"Frozen Signal Catalog" (parsed by `harvester/v50/signal_catalog.py`).

## 2. Signal map (v50/v60 catalog → zarr archive)

| v50/v60 signal | zarr kind | Status | Notes |
|---|---|---|---|
| `height_257` | `height_257` | **present** (0.5.3) | 257×257 float32; 3.0.1 carries `mcvt`/`normal_xyz` |
| `normal_xyz` | `normal_xyz` | **present** | 257×257×3 float32 |
| `normal_mask` | `normal_mask` | **present** (derived-optional) | 257×257 bool |
| `mcnr_mask_257` | `mcnr_mask_257` | **present** (derived-optional) | 257×257 bool |
| `alpha_256` | `alpha_256` | **present** (16×16 per chunk) | lossy vs native 64×64 MCAL; native paint is PAINT1 |
| `mccv_rgb` | `mccv_rgb` | **present** (era-gated LK/Cata) | absent pre-3.0 with `era_unavailable` |
| `mcly_texture_ids` | `mcly_texture_ids` | **present** | 16×16×4 int32 |
| `mcly_layer_mask` | `mcly_layer_mask` | **present** | 16×16×4 float32 |
| `mcly_tileset_ids` | `mcly_tileset_ids` | **present** (derived-optional) | derived from texture IDs |
| `mcnk_flags_16` | `mcnk_flags_16` | **present** | 16×16 int32 |
| `holes_16` (blacklisted in v50) | `hole_mask_16` | **present** | 16×16 uint16 |
| `minimap_rgb` (synthesized in v50) | `minimap_rgb` | **present** (0.5.3) | zarr stores the authored client minimap; v50's synthesized minimap is a compositor output, not a harvest signal |
| `minimap_rgb_authored` | `minimap_rgb` | **present** (0.5.3) | same array; authored client minimap |
| `minimap_rgb_1024` | `minimap_rgb_1024` | **deferred** | registered, not harvested |
| `wdl_outer_17` | `wdl_outer_17` | **present** | 17×17 float32 |
| `wdl_inner_16` | `wdl_inner_16` | **present** | 16×16 float32 |
| `wdl_outer_present` / `wdl_inner_present` | same names | **deferred** | registered, not harvested |
| `liquid_type_256` | `liquid_type_256` | **present** (per-chunk 81 cells) | zarr stores per-chunk liquid, not a 256×256 tile grid |
| `liquid_mask` / `liquid_height` (256×256, fresh-only) | `liquid_present` / `liquid_height` | **present** (per-chunk 81 cells) | **shape gap**: v50's 256×256 WL liquid grid is fresh-only |
| `shadow_mask` | `terrain_shadow_256` | **deferred** | registered, not harvested |
| `ground_intent_height_257` | `ground_intent_height_257` | **deferred** | registered, not harvested |
| `object_mask` / `object_precise_mask` / `object_instance_mask` | same names | **deferred** | derived from placements; blocked by the `mddf`/`modf` gap |
| `object_geometry_visible_mask_257` / `_source_257` / `_instance_257` | same names | **deferred** | strict visible-object lane; blocked by the `mddf`/`modf` gap |
| object placements (MDDF/MODF) | `mddf` / `modf` | **named gap** | ragged writer landed (A8), but real donor exports read 0 (T063 finding); placements live only in the ADT bytes |
| texture artwork | `texture_png` | **deferred** | ML-only lane |
| raw custody | `raw_adt` / `raw_wdl` / `raw_wdt` | **present** (opt-in) | per-tile plain files under `raw/<map>/<kind>/` |

## 3. Named gaps

1. **`mddf`/`modf` gap (the named blocker)** — the zarr `mddf`/`modf` signals read 0 for all donors
   (T063 finding). The ragged writer exists (`_ragged_supported`), but the real donor exports do not
   carry placements. Every object-derived v50/v60 signal (`object_mask`, `object_precise_mask`,
   `object_instance_mask`, `object_geometry_visible_*`) depends on placements and is therefore
   blocked by this gap.
2. **Native 64×64 paint** — the zarr `alpha_256` is 16×16 per chunk; the native 64×64 MCAL is only in
   the PAINT1 dump (`inspect adt native-paint-dump`).
3. **v50 256×256 liquid grid** — the zarr stores per-chunk 81-cell liquid, not the v50 fresh-only
   256×256 `liquid_mask`/`liquid_height`.
4. **Deferred ML-only kinds** — `minimap_rgb_1024`, `shadow_mask`/`terrain_shadow_256`,
   `ground_intent_height_257`, `wdl_*_present`, `object_*` masks, `texture_png` are registered in
   `DEFERRED_KINDS` (26 kinds) and not harvested.
5. **Original tile detail must be kept** — the original tile's chunks predate the 3.0.1 tile by
   about 10 years (the 0.5.3 alpha chunks are the older source). The zarr `alpha_256` is a 16×16
   downsample and does not preserve that original detail; the native 64×64 MCAL/MCLY (PAINT1) and
   the original chunk bytes must be kept, not replaced by the downsampled zarr view.

## 4. Consumer guidance (operator note)

When a consumer combines the zarr archive with the legacy/native signals, compare all chunks and
blend between them using the higher-resolution data available, and keep each tile true to what the
minimap depicts. The zarr `alpha_256` (16×16) is the coarse view; the native 64×64 PAINT1 and the
original chunk bytes are the higher-resolution data.

## 5. Consequence for the legacy paths

The legacy `harvest` NPZ/stream paths are **deprecated, not deleted**: the v50/v60 consumers still
read them, and the `mddf`/`modf` gap (plus the deferred kinds above) means the zarr archive does not
yet cover the same signals. The removal condition is recorded in [deprecation.md](deprecation.md).
