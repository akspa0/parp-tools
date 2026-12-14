# Contract — Height estimate (FR-002, FR-007, Amendment A1)

**Owner**: `harvester.v317.depth_model`, `calibration`, `prior`, `objects` (Python).
**Consumers**: `regions.py`, the C# `ContiguousRegionWriter`.

## 1. Inputs

| Input | CLI argument | Rule |
|---|---|---|
| Pairing ledger | `--pairing` | `pairing.parquet` from the pairing contract |
| Minimap directory | `--minimap-dir` | PNG source |
| Object masks | `--object-masks` | optional directory of `object_mask_<x>_<y>.npz` (A1) |
| Model root | `--model-root` | operator path; never a source constant |
| Checkpoint | `--checkpoint` | one of the DepthAnything-v2 metric/relative files |
| Output | `--out` | `height/<x>_<y>.npz` + `height-index.parquet` |

## 2. Output artifact (`height/<x>_<y>.npz`)

| Array | Shape | dtype | Rule |
|---|---|---|---|
| `height_257` | (257, 257) | float32 | finite, yards |
| `confidence_257` | (257, 257) | float32 | `[0,1]` |
| `mask_256` | (256, 256) | float32 | `[0,1]`; all zeros when no mask |
| `calibration` | scalar record | — | `kind`, `a`, `b`, `anchor_max_error` |

`height-index.parquet` columns: `tile_x`, `tile_y`, `model_key`, `calibration_kind`, `a`, `b`,
`anchor_max_error`, `masked_fraction`, `confidence_mean`, `sha256`.

## 3. Estimation rules

1. **Observation is the minimap only.** The depth model reads `minimap_rgb`; it never reads the real
   ADT height (that is the evaluation target).
2. **Masked pixels are excluded** from the depth→height fit and inpainted from the surrounding terrain
   (`multiscale_laplacian_inpaint`). `masked_fraction > 0.5` → `mask_implausible`, estimate rejected.
3. **Calibration is per tile** against the 545 WDL anchors (`kind: "anchors"`). When the anchors are
   flat (span < 1 yd), a per-build profile is used (`kind: "profile"`) and the tile is flagged.
4. **Prior fusion order** (research R3): `refine_heightmap` → optional `donor_residual` +
   `compose_transfer` → `restore_anchors`. After `restore_anchors`, `anchor_max_error` must be `0.0`.
5. **No fabrication.** A missing mask, WDL or donor is recorded `unavailable`/`absent`; the estimate
   falls back to the next available source and records which one was used.

## 4. Mask consumption (A1)

| Mask state | Behaviour |
|---|---|
| `present` | masked cells excluded from the fit, inpainted, `masked_fraction` recorded |
| `unavailable` | estimate runs unmasked; manifest records `object_mask: "unavailable"` |
| `mask_implausible` | estimate rejected with that reason; tile not written |

## 5. Gates

| Gate | Threshold | Evidence |
|---|---|---|
| Height MAE on real tiles | ≤ 8 yd (SC-003) | `evaluate.py` report |
| Anchor max error | `0.0` | per-tile `calibration.anchor_max_error` |
| Finiteness | 0 NaN/Inf/denormal | `evaluate.py` |
| Mask benefit | masked-tile MAE ≤ unmasked-tile MAE | `evaluate.py` report |

## 6. Exit codes

| Code | Meaning |
|---|---|
| 0 | all estimates written and valid |
| 1 | at least one tile rejected (named in the index) |
| 2 | bad arguments, missing model root, or unreadable checkpoint |
