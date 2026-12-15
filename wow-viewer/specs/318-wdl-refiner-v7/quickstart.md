# Quickstart — Spec 318

All commands are PowerShell 7 compatible. Training and GPU jobs are operator-owned; the agent prepares commands and does not run them.

## 0. Depth prior — no regeneration

The depth cache is missing. **Do not regenerate depth maps.** The operator will look for the ComfyUI output copies. If recovered, place them under `output/tmp/v318/depth/` and the corpus builder attaches them by content hash. If not, the corpus records `depth_status: absent` and the model trains without the depth prior. Batch contact-sheet depth (4–8 tiles per sheet) is a future operator-owned lane, not part of this quickstart.

## 1. Build the clean corpus

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus --depth-dir ../output/tmp/v318/depth --apply
```

## 2. Train (operator-owned)

The default model is ~30.5M parameters (`RefinerConfig.base=76`). Training runs on CUDA when
available (`--device auto|cpu|cuda`) and exports the best checkpoint to ONNX at the end.

```powershell
uv run python scripts/v318_train.py --corpus ../output/tmp/v318/corpus --out ../models/v318 --epochs 500 --batch-size 4 --device auto --onnx-out ../models/v318/model.onnx
```

ONNX Runtime inference uses Microsoft's `onnxruntime-gpu` with CUDAExecutionProvider and
CPUExecutionProvider fallback. `onnxruntime-training` has no Python 3.14 wheel, so training stays in
PyTorch (torch 2.12+cu130 already uses CUDA/cuDNN); ONNX is the deployment/interchange format.

## 3. Inference

```powershell
uv run python scripts/v318_infer.py --model ../models/v318/model.onnx --height-index ../output/tmp/v317-real/height-fixed/height-index.parquet --minimap-dir ../output/tmp/v317-real/minimaps-fixed --wdl-estimate ../output/tmp/v317-real/height-fixed/wdl-estimate.parquet --out ../output/tmp/v318/height --apply
```

## 4. Rebuild with donor tiles and textures

```powershell
dotnet exec ../tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  development-refiner-apply `
  --plan-json ../output/tmp/v317-real/regions-fixed/region-plan.json `
  --base-dir ../test_data/original_development/World/Maps/development `
  --height-dir ../output/tmp/v318/height `
  --donor-textures ../output/tmp/v318/donor-textures.json `
  --out ../output/exports/development-rebuild/v318/World/Maps/development --apply
```

## 5. Evaluate

```powershell
uv run python scripts/v318_evaluate.py --height-dir ../output/tmp/v318/height --rebuilt-dir ../output/exports/development-rebuild/v318/World/Maps/development --museum-dir ../test_data/WoWMuseum/335-dev/World/Maps/development --out ../output/tmp/v318/evaluation --apply
```

## Gates

`adt validate` on the output, two-run determinism, MAE < 8 yd, roughness ratio < 2.0, anchor error 0, spike Laplacian below threshold, donor tiles/textures present, visual gate recorded.
