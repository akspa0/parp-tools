# Data Model — Spec 318 WDL-to-ADT Height Refiner

## TrainingSample

One tile's clean inputs and target, bound to a source identity.

| Field | Type | Validation |
|---|---|---|
| `tile_id` | string | `build/map/x_y` |
| `source_digest` | string | SHA-256 of the source signals |
| `wdl_outer_17` | float[17,17] | finite, world bounds |
| `wdl_inner_16` | float[16,16] | finite, world bounds |
| `minimap_rgb` | uint8[256,256,3] | authored minimap |
| `normal_xyz` | float[257,257,3] | finite, unit length |
| `depth_prior` | float[257,257] or null | null recorded as `absent`, never fabricated |
| `object_mask` | float[256,256] | 0..1 |
| `liquid_mask` | float[256,256] | 0..1 |
| `target_height_257` | float[257,257] | finite, world bounds, from `height_257` |
| `rejection_reason` | string or null | named reason when a sample is dropped |

Relationships: one TrainingSample → one WdlLattice, one optional DepthPrior, one HeightField target, zero or more TextureLayers.

## WdlLattice

The 17×17 outer and 16×16 inner WDL samples for a tile. Anchors are at dense coordinates `(y*16, x*16)` and `(y*16+8, x*16+8)`.

## DepthPrior

Optional DepthAnything depth map for a tile, calibrated to yards. Attached by content hash when the operator recovers the ComfyUI output copies. Absence is a recorded state, not an error.

## HeightField

257×257 float32 terrain height in world yards. Validation: finite, world bounds, WDL anchors preserved exactly, Laplacian below the agreed spike threshold.

## DonorPatch

A ≥4×4-chunk region assigned to a donor tile. Fields: `tile_id`, `chunk_rect`, `donor_tile_id`, `height_source`, `texture_source`, `transform`, `z_fit`.

## TextureLayer

Donor MCLY/MCAL/MTEX data for a chunk. Fields: `texture_paths`, `layer_flags`, `alpha_map`, `source_digest`. Missing layers are recorded with a named reason.

## ModelIdentity

`model@revision#finetune_run` plus input-channel list, resolution, loss weights and checkpoint digest. Written with every inference output.

## EvaluationReport

Per-tile rows with `height_mae_yd`, `height_rms_yd`, `roughness_ratio`, `seam_mean_yd`, `detail_agreement`, `anchor_max_error_yd`, `spike_max_laplacian`, `visual_gate`. Group summaries for rebuilt/preserved.
