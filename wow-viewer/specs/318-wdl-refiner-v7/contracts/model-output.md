# Contract — Model Output (v318)

NPZ written by `v318_infer.py` per development tile:

| Array | Shape | Dtype | Meaning |
|---|---|---|---|
| `height_257` | (257,257) | `<f4` | predicted terrain height in world yards |
| `confidence_257` | (257,257) | `<f4` | 0..1 model confidence |
| `residual_257` | (257,257) | `<f4` | residual on the WDL fan |
| `spike_laplacian` | () | `<f4` | max absolute Laplacian, gate metric |

Metadata JSON: `model_identity`, `input_channels`, `depth_status`, `source_digest`, `sha256` of `height_257`.

Validation: finite, world bounds, WDL anchors exact, `spike_laplacian` below the agreed threshold.
