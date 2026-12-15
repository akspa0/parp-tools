# Quickstart — Spec 317 Development Map Rebuild

**PowerShell 7.** Run Python from `wow-viewer/data-harvester/` under `uv`; never from the repo root.
Every command below is dry-run unless `--apply` is present. The operator owns the full run, the GPU
jobs and the viewer proof.

## 0. Prerequisites

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv sync
```

Inputs (all explicit; none is a source default):

| Input | Example |
|---|---|
| Development minimaps | `--minimap-dir <path>\development\minimaps` (`development_<x>_<y>.png`) |
| Development base ADTs | `--base-dir <path>\development` |
| Development WDL | `--wdl <path>\development.wdl` |
| ComfyUI endpoint | `--comfyui-url http://localhost:8199` |
| Depth workflow | `--workflow workflows/depthanything_v2.json` |
| SAM workflow | `--workflow workflows/sam31_objects.json` (A1) |
| Donor archive | `--archive I:\parp\parp-tools\wow-viewer\output\zarr\donor-archive` |

### ComfyUI health check (verified 2026-12-14)

```powershell
Invoke-RestMethod http://localhost:8199/system_stats | ConvertTo-Json -Depth 3
# comfyui_version 0.48.0, cuda:0 RTX 4070 Ti SUPER, models root J:\fresh\models

Invoke-RestMethod http://localhost:8090/v1/models | ConvertTo-Json -Depth 3
# model qwen4-35b-a3b-deckard-q4-k-m (OpenAI-compatible VLM)
```

The depth node is `DepthAnythingV2Preprocessor` (`ckpt_name` default `depth_anything_v2_vitl.pth`,
`resolution` default 512). The segmentation nodes are `SAMLoader` (choose
`sam3.1\sam3.1_multiplex_fp16.safetensors`) and `SAMDetectorCombined`; the primary segmentation path is
Python-side SAM 3.1 with its **text encoder**, driven by the VLM's concept prompts.

## 1. Pair minimaps to tiles (FR-001)

The ADT/WDL facts come from the C# `development-tile-inventory` verb (no format parsing in Python):

```powershell
dotnet run --project I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect `
  -- development-tile-inventory `
  --base-dir <development> `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\tile-inventory.json

uv run python scripts/v317_rebuild.py pair `
  --minimap-dir <minimaps> `
  --inventory I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\tile-inventory.json `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing `
  --apply
```

Expect `paired` = tiles with both a minimap and an ADT, `minimap_only` = the rest, and
`real_terrain` ≈ 976.

## 2. Object masks (A1, operator-owned GPU)

```powershell
uv run python scripts/v317_rebuild.py objects `
  --minimap-dir <minimaps> `
  --vlm-url http://localhost:8090/v1 `
  --vlm-model qwen4-35b-a3b-deckard-q4-k-m `
  --sam-checkpoint J:\fresh\models\sam3.1\sam3.1_multiplex_fp16.safetensors `
  --comfyui-url http://localhost:8199 `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\objects `
  --apply
```

The VLM runs two-stage: it first returns the optimal system prompt for the task (cached in
`prompts.json` and hashed), then answers with structured JSON. The concept prompts it produces drive
SAM 3.1's text encoder; if the Python SAM3 path is unavailable the lane falls back to ComfyUI
`SAMDetectorCombined` and records `sam_path: "comfyui-fallback"`.

Skip this step to run unmasked; the manifest then records `object_mask: "unavailable"`.

## 2a. Minimap→WDL helper (Amendment A2, run this first)

```powershell
uv run python scripts/v317_rebuild.py estimate `
  --pairing I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing\pairing.parquet `
  --minimap-dir <minimaps> `
  --comfyui-url http://localhost:8199 `
  --workflow workflows/depthanything_v2.json `
  --stage wdl `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\wdl-estimate `
  --apply
```

This writes `wdl-estimate.parquet` (per-tile 17×17 estimate + MAE against the real WDL + relief
bucket). **Do not run 2b until this report exists.** A bad coarse MAE means the estimator is wrong, not
the writer.

## 3. Estimate heights (FR-002)

```powershell
uv run python scripts/v317_rebuild.py estimate `
  --pairing I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing\pairing.parquet `
  --minimap-dir <minimaps> `
  --object-masks I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\objects `
  --comfyui-url http://localhost:8199 `
  --workflow workflows/depthanything_v2.json `
  --ckpt-name depth_anything_v2_vitl.pth `
  --resolution 512 `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height `
  --apply
```

Bounded smoke path: add `--limit 4`. Higher-detail retry: `--ckpt-name depth_anything_v2_vitg.pth
--resolution 1024`.

## 4. Curate (FR-005)

```powershell
uv run python scripts/v317_rebuild.py curate `
  --height-index I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height\height-index.parquet `
  --height-dir I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\curation `
  --apply
```

Donor-side curation (before a donor can supply a residual):

```powershell
uv run python scripts/v317_rebuild.py curate-donors `
  --donors <donors.json> `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\curation `
  --apply
```

## 5. Detail classes + chunk assignment (FR-003, A3)

```powershell
uv run python scripts/v317_rebuild.py detail `
  --minimap-dir <minimaps> `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\detail `
  --apply

uv run python scripts/v317_rebuild.py plan-regions `
  --height-index I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height\height-index.parquet `
  --height-dir I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height `
  --curation I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\curation\curation.parquet `
  --base-dir <development> `
  --detail I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\detail\detail.parquet `
  --pairing I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing\pairing.parquet `
  --donors <donors.json> `
  --run-id run-001 `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\regions `
  --apply
```

Writes `assignments.parquet` (256 rows/tile), `patches.parquet` (≥4×4 donor patches) and
`region-plan.json` (the C# mirror). Expect `missing_chunks == 0` on every tile and every `donor` row
citing a patch with `min_extent_chunks >= 4` and a matching `detail_class`.

## 6. Write the map (C#)

```powershell
dotnet run --project I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect `
  -- development-rebuild `
  --plan-json I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\regions\region-plan.json `
  --base-dir <development> `
  --minimap-dir <minimaps> `
  --height-dir I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height `
  --donors <donors.json> `
  --out I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001 `
  --manifest I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001\manifest.parquet `
  --apply
```

Bounded first: add `--tiles 0_3,2_3,3_3,3_4,22_14,23_14,38_14,39_14`.

## 7. Evaluate (SC-001…SC-005)

```powershell
uv run python scripts/v317_rebuild.py evaluate `
  --manifest I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001\manifest.parquet `
  --assignments I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\regions\assignments.parquet `
  --patches I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\regions\patches.parquet `
  --curation I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\curation\curation.parquet `
  --pairing I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing\pairing.parquet `
  --out I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001\evaluation `
  --apply
```

The report must show: `missing_chunks == 0`, every donor chunk ≥4×4 with a matching `detail_class`,
100% MCCV, preserved tiles hash-equal to base, 0 silent drops.

## 8. Determinism gate (FR-009)

```powershell
# second run into run-002, then compare
Get-ChildItem I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001\*.adt |
  ForEach-Object {
    $b = Join-Path 'I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-002' $_.Name
    if ((Get-FileHash $_.FullName).Hash -ne (Get-FileHash $b).Hash) { $_.Name }
  }
```

No output means byte-identical.

## 9. Operator-owned training (optional, GPU)

The paired corpus from `corpus` is the fine-tune input. Prepare the command; do not run it from the
agent:

```powershell
uv run python scripts/v317_rebuild.py corpus `
  --pairing I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\pairing\pairing.parquet `
  --height-dir I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\height `
  --out I:\parp\parp-tools\wow-viewer\output\datasets\development-rebuild\corpus `
  --apply
```

A fine-tune must record base model id + revision, dataset digest, hyperparameters and adapter digest,
and produce a new `model_key` (data-model §10).

## 10. Viewer proof (SC-006, operator-owned)

Open `I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\run-001` in the viewer. The
acceptance is visual: smooth, contiguous, textured/MCCV-coloured terrain with no patchwork and no
damage to the real landscape. Structural validity (`adt validate`) is not visual correctness.
