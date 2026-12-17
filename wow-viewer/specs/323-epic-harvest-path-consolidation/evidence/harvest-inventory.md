# T001 — Harvest Path Inventory (Epic 323)

**Date**: 2026-12-17
**Input**: [spec.md](../spec.md), [research.md](../research.md), [audit report](../../../docs/audits/data-harvesting-baseline-2026-12-17.md) §4.2/§4.4
**Scope**: every path that reads client data and writes a harvest artifact, plus the legacy consumers'
signal needs mapped to the zarr archive (or a named gap).

## 1. The five harvest paths

| # | Path | Command | Output | Consumer | Status |
|---|---|---|---|---|---|
| 1 | NPZ per tile | `harvest harvest-tile` / `harvest-map` / `harvest-map-mpq` / `extract-unified` | `<map>_<x>_<y>_harvest.npz` | v50/v60 models (`build_v50_store_from_npz.py`, `v60/real_synthetic_pairs.py`) | **legacy — deprecated** (T004/T005) |
| 2 | Binary stream | `harvest harvest-stream` | `ARRY`/`ENDS` binary stream on stdout | v50/v60 models (`harvester/v50/build.py`, `raw_reader.read_tile_blob`, `v60_build_dataset.py`, `v61_harvest.py`) | **legacy — deprecated** (T004/T005) |
| 3 | D316 frames | `inspect donor-archive-export` → `v316_dataset.py build` | `.d316` frames → zarr archive (`output/zarr/donor-archive/`) | `v316` store/readers, `v317`/`v318`/`v319` | **the single harvest path** |
| 4 | PAINT1 | `inspect adt native-paint-dump` | `*_paint.bin` (native 64×64 MCAL/MCLY) | v319 paint-region matcher | **diagnostic / native-paint path — stays** (Epic 321) |
| 5 | Chunk/alpha/mcvt/mccv dumps | `inspect adt chunk-dump` / `alpha-dump` / `mcvt-dump` / `mccv-dump` | `*_chunkdump.bin` / `*_alpha.bin` / … | v317/v318/v319 diagnostics | **diagnostic dumps — stay** |

**Decision**: path 3 (`inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr) is
the single harvest path. Paths 1 and 2 are deprecated with a named replacement and a removal
condition ([deprecation.md](deprecation.md)). Paths 4 and 5 are not harvest paths: they are
diagnostic/native-resolution dumps that the zarr archive does not replace (the zarr `alpha_256` is
16×16 per chunk, not the native 64×64 MCAL).

## 2. Legacy consumers' signal needs → zarr archive (or named gap)

The v50/v60 models read the legacy NPZ/stream paths. Their signal needs map to the zarr archive as
follows (zarr kinds from `harvester/v316/contracts.py` `SIGNAL_SPECS`):

| Legacy signal (v50/v60) | zarr kind | zarr status | Notes |
|---|---|---|---|
| `height_257` | `height_257` | present (0.5.3) | 257×257 float32; 3.0.1 has `mcvt`/`normal_xyz` instead |
| `normal_xyz` | `normal_xyz` | present | 257×257×3 float32 |
| `normal_mask` | `normal_mask` | present (derived-optional) | 257×257 bool |
| `mcnr_mask_257` | `mcnr_mask_257` | present (derived-optional) | 257×257 bool |
| `alpha_256` | `alpha_256` | present (16×16 per chunk) | **lossy vs native 64×64 MCAL** — native paint is PAINT1 |
| `mccv_rgb` | `mccv_rgb` | present (era-gated LK/Cata) | absent pre-3.0 with `era_unavailable` |
| `mcly_texture_ids` | `mcly_texture_ids` | present | 16×16×4 int32 |
| `mcly_layer_mask` | `mcly_layer_mask` | present | 16×16×4 float32 |
| `mcly_tileset_ids` | `mcly_tileset_ids` | present (derived-optional) | derived from texture IDs |
| `mcnk_flags_16` | `mcnk_flags_16` | present | 16×16 int32 |
| `holes_16` (blacklisted in v50) | `hole_mask_16` | present | 16×16 uint16 |
| `minimap_rgb` (synthesized in v50) | `minimap_rgb` | present (0.5.3) | zarr stores the authored client minimap; v50's synthesized minimap is a compositor output, not a harvest signal |
| `minimap_rgb_authored` | `minimap_rgb` | present (0.5.3) | same array; authored client minimap |
| `minimap_rgb_1024` | `minimap_rgb_1024` | **deferred** (registered, not harvested) | ML-only lane |
| `wdl_outer_17` | `wdl_outer_17` | present | 17×17 float32 |
| `wdl_inner_16` | `wdl_inner_16` | present | 16×16 float32 |
| `wdl_outer_present` / `wdl_inner_present` | `wdl_outer_present` / `wdl_inner_present` | **deferred** | registered, not harvested |
| `liquid_type_256` | `liquid_type_256` | present (per-chunk 81 cells) | zarr stores per-chunk liquid, not a 256×256 tile grid |
| `liquid_mask` / `liquid_height` (256×256, fresh-only) | `liquid_present` / `liquid_height` | present (per-chunk 81 cells) | **shape gap**: v50's 256×256 WL liquid grid is fresh-only; zarr has per-chunk 81-cell liquid |
| `shadow_mask` | `terrain_shadow_256` | **deferred** | registered, not harvested |
| `ground_intent_height_257` | `ground_intent_height_257` | **deferred** | registered, not harvested |
| `object_mask` / `object_precise_mask` / `object_instance_mask` | `object_mask` / `object_precise_mask` / `object_instance_mask` | **deferred** | derived from placements; blocked by the `mddf`/`modf` gap |
| `object_geometry_visible_mask_257` / `_source_257` / `_instance_257` | same names | **deferred** | strict visible-object lane; blocked by the `mddf`/`modf` gap |
| object placements (MDDF/MODF) | `mddf` / `modf` | **named gap** | ragged writer landed (A8), but real donor exports read 0 (T063 finding); placements live only in the ADT bytes |
| texture artwork | `texture_png` | **deferred** | ML-only lane |
| raw custody | `raw_adt` / `raw_wdl` / `raw_wdt` | present (opt-in) | per-tile plain files under `raw/<map>/<kind>/` |

## 3. Named gaps (not silently dropped)

1. **`mddf`/`modf` gap** — the zarr `mddf`/`modf` signals read 0 for all donors (T063 finding). The
   ragged writer exists (`_ragged_supported`), but the real donor exports do not carry placements.
   Object placements are only in the ADT bytes. This is the named blocker for removing the legacy
   paths.
2. **Native 64×64 paint** — the zarr `alpha_256` is 16×16 per chunk (downsampled from the native
   64×64 MCAL). The native paint is preserved only by the PAINT1 dump (`inspect adt native-paint-dump`).
3. **v50 256×256 liquid grid** — the zarr stores per-chunk 81-cell liquid (`liquid_present`,
   `liquid_height`, `liquid_type_256`), not the v50 fresh-only 256×256 `liquid_mask`/`liquid_height`.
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

## 5. Duplicated contracts

| Python | C# | Contract |
|---|---|---|
| `harvester/v316/plainfile.py` (`PlainZarrArray`) | `DonorZarrArray` (`DonorArchiveReader.cs`) | zarr v3 layout |
| `harvester/v316/contracts.py` (address grammar) | `DonorArchiveAddress` (`DonorArchiveAddress.cs`) | address grammar |

Both implementations now reference
[`contracts/zarr-address.md`](../contracts/zarr-address.md) (T010) and the contract test asserts
they agree (T011).
