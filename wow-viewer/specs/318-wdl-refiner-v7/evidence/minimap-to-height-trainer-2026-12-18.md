# Minimap → height trainer: GPU-optimised, resumable, plateau fix (2026-12-18)

**Purpose**: the first trainer was a minimal loop (batch 8, Adam, no AMP, no resume, no
scheduler, no metrics). On the operator's RTX 4070 Ti SUPER (16 GB) it used 4.9 GB VRAM and
plateaued at val ≈ 1.5 by epoch 19/200. This pass rebuilds the trainer on the v16.1/v19
conventions and fixes the two reasons the loss stalled.

## Why the old run plateaued

1. **The loss was dominated by an unobservable quantity.** The minimap is `albedo × hillshade`:
   it carries the terrain *shape* (the gradient along the sun direction), not the absolute
   elevation. The old loss was `L1 + grad + 0.5·lap` on `height / 100`. Measured on 0.5.3
   tiles: `L1 ≈ 3.2` (320 yd, the unobservable offset), target gradient magnitude `≈ 0.003–0.006`,
   target Laplacian magnitude `≈ 0.005`. The gradient/Laplacian terms were ~0.01 — 2 % of the
   loss — so the model was trained almost entirely on the offset it cannot see.
2. **BatchNorm train/eval mismatch.** In train mode the untrained model's output gradient
   magnitude was `0.42`; in eval mode `0.0023` (180×). The train loss was ~100× the val loss
   and the first steps were dominated by the BN transient.

## What changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v318/minimap_to_height.py` | `height_loss_terms` decomposes the loss into `l1_abs` (0.25), `l1_shape` (1.0, per-tile mean-removed), `grad_rel` (1.0, gradient error ÷ batch target gradient magnitude), `lap_rel` (0.5, Laplacian error ÷ batch target Laplacian magnitude); floors `1e-4`. `MinimapHeightConfig.norm` (`"batch"` legacy, `"group"` new default) with `_norm_layer`. `lr_at` (warmup + cosine, pure function of epoch) and `d4_augment` (D4 symmetry on input+target). |
| `data-harvester/scripts/v318_minimap_to_height_train.py` | Rewritten: in-RAM `PairStore` (1,758 tiles ≈ 0.8 GB), `_BatchPrefetcher` thread + pinned memory, GPU D4 augmentation, AMP (bf16 on Ada+, fp16 + `GradScaler` otherwise), `channels_last`, `torch.compile` with eager fallback, startup batch-size autotune against a VRAM target, AdamW + weight decay, warmup + cosine LR, gradient clipping, gradient accumulation, EMA with decay warmup, full/weights-only resume, `best.pt`/`model.pt`/`last.pt`/`final.pt`, `config.json`, `training_log.json`, `train-summary.json`, `batch_autotune.json`, validation previews, early stopping, ONNX export. |
| `data-harvester/scripts/minimap_to_adt.py` | `load_model` strips the `_orig_mod.` prefix from compiled checkpoints. |
| `data-harvester/tests/v318/test_minimap_to_height.py` | 9 tests (was 4): loss decomposition, offset invariance of the shape terms, `lr_at`, `d4_augment`, GroupNorm forward. |

### Trainer feature map (v16.1/v19 conventions)

- **GPU**: AMP bf16 (no scaler needed on Ada), `channels_last`, `torch.compile`, batch-size
  autotune ladder `(8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 128)` against
  `--target-vram-gb` (default 0.9 × total VRAM) with safety 0.80.
- **Resume**: `--resume-checkpoint PATH` or auto from `<out>/last.pt` (`--auto-resume`,
  default on). Full resume restores model, optimizer, scaler, EMA (shadow + step), RNG
  (torch/cuda/numpy/python/generator), `best_val`, `best_epoch`, `non_best_val_epochs`.
  Weights-only checkpoints (the old `model.pt`) load the weights, keep the checkpoint's
  config, continue the epoch counter, and reset best tracking (the old val loss used the old
  loss). Batch size defaults to the checkpoint's value when `--batch-size` is omitted.
- **Training support**: AdamW (`--weight-decay 1e-4`), linear warmup (`--warmup-epochs 3`) +
  cosine to `--min-lr-ratio 0.02`, `--grad-clip 1.0`, `--grad-accum-steps`, EMA
  (`--ema-decay 0.999`, decay ramps `min(decay, (1+step)/(10+step))`), early stopping
  (`--early-stop-patience`, default 0), validation previews (`val/best_epoch_XXXX.png`),
  per-epoch metrics (loss components, MAE in yards, shape MAE in yards, gradient correlation,
  CUDA peak alloc/reserved), `training_log.json` appended across resumes.
- **Model**: default `base=64, levels=4, norm=group` → 21,603,265 params (was base 48, 4
  levels, BatchNorm → 12,155,089). Old checkpoints still load: the checkpoint config wins on
  resume (`norm='batch'`).

## Verification (agent-run, RTX 4070 Ti SUPER 16 GB, torch 2.12.0+cu130)

| Check | Command | Result |
|---|---|---|
| Unit tests | `uv run pytest tests/v318 -q` | 31 passed |
| Lint | `uv run ruff check src/harvester/v318 scripts/v318_minimap_to_height_train.py scripts/minimap_to_adt.py tests/v318` | All checks passed |
| Autotune + compile + AMP + EMA + ONNX (64 tiles, 2 epochs) | `v318_minimap_to_height_train.py --max-tiles 64 --epochs 2 --onnx-out …` | ladder 8→64: 1.77, 2.58, 3.37, 5.01, 6.65, 8.24, 9.84, 11.46, 13.07 GB; **selected batch 56**; `amp=torch.bfloat16`; `torch.compile: enabled`; training peak `alloc=8.91 GB reserved=9.85 GB`; ONNX exported |
| Full resume | same out dir, `--epochs 4 --no-autotune-batch-size` | `Resume: mode=full start_epoch=3 best_val=2.5900 best_epoch=2`; continued to epoch 4 |
| Weights-only resume (old checkpoint) | `--resume-checkpoint ../models/v318-minimap-to-height/model.pt --device cpu` | `checkpoint config … base=48 … norm='batch' overrides CLI`; `mode=weights-only start_epoch=3`; ran |
| Loss trend (256 tiles, 10 epochs, batch 24, eager) | `v318_minimap_to_height_train.py --max-tiles 256 --epochs 10 --no-compile --no-autotune-batch-size --batch-size 24` | val total 14.04 → 2.74; train 24.48 → 2.71; `shape_mae` 58.8 → 54.8 yd; `grad_corr` −0.014 → 0.047; `l1_abs` 2.35 → 2.31 (the unobservable offset floor) |
| One-shot with the new checkpoint | `minimap_to_adt.py --minimap development_13_50.png --model …/model.pt --tile-x 13 --tile-y 50` | `{"verb":"minimap-to-adt","tile":"13_50","bytes":465091,"mccv":true,"valid":true,"issues":[],"warnings":[]}` |
| ONNX parity | `onnxruntime` vs `predict_height` on `development_13_50.png` | max abs diff 0.0137 yd, mean 0.0014 yd |

**VRAM**: the old trainer used 4.9 GB at batch 8. The new autotune selects batch 56 at
11.46 GB reserved (target 14.39 GB = 0.9 × 16 GB, effective 11.51 GB at safety 0.80); the
training loop peaks at 9.85 GB reserved / 8.91 GB allocated.

## Operator training command

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_minimap_to_height_train.py `
  --archive ../output/zarr/donor-archive `
  --out ../models/v318-minimap-to-height `
  --epochs 200 --device auto `
  --onnx-out ../models/v318-minimap-to-height/model.onnx
```

Resume after an interruption: re-run the same command (auto-resumes from `last.pt`), or pass
`--resume-checkpoint ../models/v318-minimap-to-height/last.pt`. To continue the old base-48
BatchNorm run instead: `--resume-checkpoint ../models/v318-minimap-to-height/model.pt`.

## Honest limits

- The smoke runs are 64–256 tiles and 2–10 epochs. They prove the training stack, the resume
  paths, the VRAM utilisation and the one-shot pipeline; they are **not** an accuracy claim.
- The full 1,758-tile / 200-epoch run is operator-owned and has not been run by the agent.
- `l1_abs` stays at ~2.3 (230 yd) because the absolute elevation is not observable from the
  minimap; the learnable signal is `l1_shape` / `grad_rel` / `lap_rel` and `grad_corr`.
- The first epoch includes `torch.compile` time (~70–100 s on the 4070 Ti SUPER).
