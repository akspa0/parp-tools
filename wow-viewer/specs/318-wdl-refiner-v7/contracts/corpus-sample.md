# Contract — Corpus Sample (v318)

One JSON manifest row plus NPZ payload per tile.

```json
{
  "tile_id": "0_5_3_3368/Azeroth/0_0",
  "source_digest": "sha256:...",
  "wdl_outer_17": [[...], ...],
  "wdl_inner_16": [[...], ...],
  "minimap_rgb": "minimap/<tile_id>.npy",
  "normal_xyz": "normal/<tile_id>.npy",
  "depth_prior": "depth/<tile_id>.npy | null",
  "depth_status": "attached | absent",
  "clean_light_variant": "clean_light/<tile_id>.npy | null",
  "clean_light_status": "attached | absent",
  "lighting_azimuth_deg": 225.0,
  "lighting_elevation_deg": 24.25,
  "lighting_source": "azimuth_sweep | shading_match | absent",
  "object_mask": "objects/<tile_id>.npy",
  "liquid_mask": "liquid/<tile_id>.npy",
  "target_height_257": "height/<tile_id>.npz",
  "rejection_reason": null
}
```

Validation: all arrays finite; `height_257` shape `(257,257)`; `depth_status` is `absent` when no depth file is found; `clean_light_status` is `absent` when the tile has no MCCV albedo; `lighting_source` is `absent` when no usable `lighting-match` JSON is supplied; no silent drops.

**Amendment A1 (2026-12-16):** `clean_light_variant` is the albedo-divided hillshade
`divide_albedo(clean_minimap_luma(minimap_rgb), mccv_luma)` at `(256,256)`; the lighting
parameters come from the C# `inspect adt lighting-match` JSON (`--lighting-dir`). Both are
optional and recorded with a named status, never fabricated.
