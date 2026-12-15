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
  "object_mask": "objects/<tile_id>.npy",
  "liquid_mask": "liquid/<tile_id>.npy",
  "target_height_257": "height/<tile_id>.npz",
  "rejection_reason": null
}
```

Validation: all arrays finite; `height_257` shape `(257,257)`; `depth_status` is `absent` when no depth file is found; no silent drops.
