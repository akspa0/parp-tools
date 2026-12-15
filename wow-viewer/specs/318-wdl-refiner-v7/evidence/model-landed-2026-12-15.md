# Receipt — Spec 318 v7-lineage refiner model (T006, T012–T016)

**Date**: 2026-12-15
**Status**: pass at source/evidence level. No GPU training was run; the smoke run was 1 epoch on 4 CPU samples.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v318/model.py` | `RefinerConfig`, `RefinerUNet` (4-level U-Net, 11 input channels, 2 output channels), `build_input`, `predict_residual`, `restore_anchors`, `validate_height_field`, `model_identity` |
| `data-harvester/src/harvester/v318/loss.py` | `refiner_loss` (height L1 + gradient L1 + Laplacian spike gate), `numpy_anchor_error` |
| `data-harvester/src/harvester/v318/dataset.py` | `CorpusDataset` (accepted rows only, rejected rows recorded) |
| `data-harvester/scripts/v318_train.py` | training CLI (`--corpus`, `--out`, `--epochs`, `--batch-size`, `--lr`) |
| `data-harvester/tests/v318/test_model.py` | 3 tests (input shape, residual shapes + anchors, spike rejection) |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v318 -q` | 0 | `8 passed` |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_*` | 0 | `All checks passed!` |
| `uv run python scripts/v318_train.py --corpus ../output/tmp/v318/corpus-smoke --out ../output/tmp/v318/model-smoke --epochs 1 --batch-size 2` | 0 | `{"epoch": 1, "loss": 20.451647, "best": 20.451647}` |

## Design notes

- The model predicts a residual on the WDL fan (`refine_heightmap` from Spec 314) at 256×256, padded to 257×257; the 545 WDL anchors are restored exactly.
- Input channels: WDL outer/inner, minimap RGB, normal XYZ, optional depth prior (zeros when absent), object mask (zeros until segmentation lands), liquid mask.
- The loss includes a Laplacian spike gate (`clamp(max_lap - 8, 0)`) so the model is penalised for the pointy bits the operator rejected.
- `validate_height_field` rejects non-finite, out-of-bounds, anchor drift and spike fields.

## Honest limits

- The smoke run is 1 epoch on 4 samples on CPU; it proves the plumbing, not model quality.
- No real training was run; the operator owns training and GPU jobs.
- The depth prior is absent in the smoke corpus; no depth maps were regenerated.
- The object mask is zeros until the segmentation lane lands; the model trains without it.
- No viewer proof; the operator owns the visual verdict.
