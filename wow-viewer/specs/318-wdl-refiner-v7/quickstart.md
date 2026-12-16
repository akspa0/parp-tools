# Quickstart — Spec 318

All commands are PowerShell 7 compatible. Training and GPU jobs are operator-owned; the agent prepares commands and does not run them.

## 0. Depth prior — no regeneration

The depth cache is missing. **Do not regenerate depth maps.** The operator will look for the ComfyUI output copies. If recovered, place them under `output/tmp/v318/depth/` and the corpus builder attaches them by content hash. If not, the corpus records `depth_status: absent` and the model trains without the depth prior. Batch contact-sheet depth (4–8 tiles per sheet) is a future operator-owned lane, not part of this quickstart.

## 1. Build the clean corpus

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus --depth-dir ../output/tmp/v318/depth --lighting-dir ../output/tmp/v318/lighting --apply
```

`--lighting-dir` is optional: it holds per-tile `lighting_<x>_<y>.json` files from the C#
`inspect adt lighting-match` verb (see §1a). Tiles without a usable record get
`lighting_source: absent`; tiles without MCCV get `clean_light_status: absent`. Neither is
fabricated.

## 1a. Lighting provenance (C#, per tile)

```powershell
dotnet exec ../tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  adt lighting-match `
  --input ../test_data/original_development/World/Maps/development/development_1_1.adt `
  --minimap ../output/tmp/v317-real/minimaps-fixed/development_1_1.png `
  --out ../output/tmp/v318/lighting/lighting_1_1.json
```

`Evaluate` is 0.5.3.3368-only (Spec 111 FR-006), so a 3.3.5 tile reports `status: not_evaluated`
and the angles come from the non-build-gated `SweepSolarAzimuth`.

## 2. Train (operator-owned)

The default model is ~30.5M parameters (`RefinerConfig.base=76`). Training runs on CUDA when
available (`--device auto|cpu|cuda`) and exports the best checkpoint to ONNX at the end.

**Phase C (Amendment A1, 2026-12-16):** retrain the 30M ONNX model on the clean signals
(`clean_light_variant` + lighting params + WDL lattice) as a bounded residual refiner. The
deterministic inversion failed the roughness gate (mean Laplacian 2.57 vs Museum 0.20; receipt
`evidence/deterministic-bounded-2026-12-16.md`). The agent does not run this command.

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
uv run python scripts/v318_evaluate.py --height-dir ../output/tmp/v318/height --rebuilt-dir ../output/exports/development-rebuild/v318/World/Maps/development --museum-dir ../test_data/original_development/World/Maps/development --out ../output/tmp/v318/evaluation --apply
```

## Gates

`adt validate` on the output, two-run determinism, MAE < 8 yd, roughness ratio < 2.0, anchor error 0, spike Laplacian below threshold, donor tiles/textures present, visual gate recorded.
