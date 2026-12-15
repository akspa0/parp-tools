# Receipt — Spec 317 T016 (mask IO/gate) + T017 (mask consumption + qwen-image-2.1 inpaint)

**Date**: 2026-12-14
**Tasks**: T016 (partial — `objects.py` mask IO + plausibility gate), T017 (mask consumption + qwen-image-2.1 inpaint)
**Status**: source + unit tests landed. The VLM two-stage client (`vlm.py`) and SAM 3.1 text-prompted
segmentation remain operator-owned. No real-tile run, no ADT written, no runtime/visual claim.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v317/objects.py` | **new** — `ObjectMask`, `masked_fraction` (fraction of cells `> 0.5`), `is_implausible` (`> 0.5`), `load_object_mask` (missing → `None`, never fabricated), `write_object_mask` (`objects/<x>_<y>.npz` with `mask_256`/`status`/`sam_path`/`concept_prompts`/`system_prompt_sha256`) |
| `data-harvester/workflows/qwen_image_2_1_inpaint.json` | **new** — API-format **qwen-image-2.1** inpaint graph: `UNETLoader` (`qwen_image_2.1_int8_convrot`) + `CLIPLoader` (`qwen3vl_8b_int8_convrot`) + `VAELoader` (`qwen_image_2.1_vae_bf16`) + `TextEncodeQwenImage21` (source image in `images.image_1`, `vae`, prompt) + `QwenImage21Cache` + `KSampler` + `VAEDecode` + `ImageCompositeMasked` (mask-feathered composite) + `SaveImage`. **No qwen-image-edit node or model.** |
| `data-harvester/src/harvester/v317/comfy.py` | `ComfyClient.inpaint(image_path, mask_path, workflow, prompt=...)` — uploads image + mask, runs the edit workflow, returns the composited RGB image |
| `data-harvester/src/harvester/v317/inpaint.py` | **new** — `inpaint_image` (2-D depth or 3-D RGB; ComfyUI callable → `multiscale_laplacian_inpaint` fallback; `path` = `none`/`comfyui`/`laplacian`), `inpaint_depth` wrapper, `make_comfy_inpaint` (saves image + mask PNGs, calls `ComfyClient.inpaint`), `DEFAULT_INPAINT_PROMPT` |
| `data-harvester/src/harvester/v317/estimate.py` | `run_height_stage(..., object_masks_dir=..., inpaint_workflow=..., inpaint_prompt=...)` — rejects `mask_implausible`, inpaints the **minimap** before the depth estimate, writes the real `mask_256` into the npz, records `masked_fraction` |
| `data-harvester/src/harvester/v317/depth_model.py` | `estimate_tile` stays mask-free; inpainting happens upstream so depth is estimated from the cleaned minimap |
| `data-harvester/src/harvester/v317/cli.py` | `estimate --stage height` passes `--object-masks`, `--inpaint-workflow` (default `workflows/qwen_image_2_1_inpaint.json`), `--inpaint-prompt` |
| `data-harvester/tests/v317/test_objects.py` | **new** — 5 tests |
| `data-harvester/tests/v317/test_inpaint.py` | **new** — 8 tests (depth + RGB + comfy callable + fallback) |
| `data-harvester/tests/v317/test_estimate.py` | +2 mask tests (implausible rejected, mask consumed + recorded) |
| `data-harvester/tests/v317/test_comfy.py` | +1 test: the qwen-image-2.1 workflow loads, uses `TextEncodeQwenImage21`/`QwenImage21Cache`, and contains no `qwen_image_edit` |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `cd wow-viewer\data-harvester && uv run pytest tests/v317 -q` | 0 | `87 passed in 10.89s` (was 84; +3 net after the workflow swap) |
| `cd wow-viewer\data-harvester && uv run ruff check src/harvester/v317 tests/v317` | 0 | `All checks passed!` |
| `uv run python -c "...parse_args(['estimate',...])"` | 0 | `workflows/qwen_image_2_1_inpaint.json ''` |
| `Invoke-RestMethod http://localhost:8199/object_info/TextEncodeQwenImage21` | 0 | confirms `images` is `COMFY_AUTOGROW_V3` with names `image_1..image_16` (the workflow uses `images.image_1`) |
| `uv run python scripts/v317_inpaint_smoke.py --image ..\output\casc_minimap_smoke\tiles\development_00_00_synthesized.png --out ..\output\tmp\v317-inpaint-smoke` | 0 | **live qwen-image-2.1 run**: `{'path': 'comfyui', 'shape': [256, 256, 3], 'min': 0.0, 'max': 170.0, 'masked_fraction': 0.25}` |
| `uv run python scripts/v317_height_smoke.py --image ..\output\casc_minimap_smoke\tiles\development_00_00_synthesized.png --out ..\output\tmp\v317-height-smoke` | 0 | **end-to-end height stage**: `{'tiles': 1, 'ok': 1, 'failed': 0, 'anchor_max_error_max': 0.0}`, `height_shape [257, 257]`, `height_min -26.32`, `height_max 171.59`, `calibration_kind anchors`, `anchor_max_error 0.0`, `masked_fraction 0.25` |

## Live smoke (real minimap, real GPU)

- Source: `wow-viewer/output/casc_minimap_smoke/tiles/development_00_00_synthesized.png` (256×256).
- Mask: centered 128×128 (25% of the tile), feathered by `ImageBlur` + `GrowMask`.
- Result: `wow-viewer/output/tmp/v317-inpaint-smoke/inpainted.png` (256×256×3).
- Composite check: mean absolute difference **inside the mask 8.276**, **outside 0.652** (feather
  bleed), max 49.333 — the edit model changed the masked region and the composite left the rest
  essentially untouched.
- This is a single bounded inference, not a full-tile rebuild; no ADT was written.

### End-to-end height stage (real minimap, real GPU)

- `scripts/v317_height_smoke.py` built a one-tile pairing ledger, ran the Phase 2a WDL stage, wrote a
  centered 50%-side object mask, then ran the Phase 2b height stage with the qwen-image-2.1 inpaint
  workflow.
- Result: `{'tiles': 1, 'ok': 1, 'failed': 0, 'anchor_max_error_max': 0.0}`; `height_257` is
  `(257, 257)`, range `-26.32 … 171.59` yd, `calibration_kind: anchors`, `anchor_max_error: 0.0`,
  `masked_fraction: 0.25`.
- Artifacts: `wow-viewer/output/tmp/v317-height-smoke/` (`pairing.parquet`, `wdl-estimate.parquet`,
  `height/0_0.npz`, `height-index.parquet`, `inpaint/0_0.png`).
- This proves the full chain (pairing → WDL → mask → qwen-image-2.1 inpaint → depth → calibration →
  prior → npz) executes and restores the anchors exactly. It is not a quality/MAE verdict and no ADT
  was written.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| `masked_fraction` is the fraction of cells `> 0.5` | `test_masked_fraction_counts_cells_above_half` |
| `masked_fraction > 0.5` → `mask_implausible` | `test_is_implausible_above_half`, `test_height_stage_rejects_an_implausible_mask` |
| Mask artifact round-trips with provenance | `test_write_and_load_round_trip` |
| Missing mask is `None`, never fabricated | `test_missing_mask_is_none` |
| No masked cells → image unchanged, `path == "none"` | `test_no_mask_returns_unchanged` |
| Masked cells inpainted, boundary preserved | `test_laplacian_fills_the_masked_region` |
| ComfyUI path used when available | `test_comfy_path_is_used_when_available` |
| ComfyUI unavailable → laplacian fallback | `test_comfy_unavailable_falls_back_to_laplacian` |
| RGB minimap inpaint | `test_inpaint_image_handles_rgb` |
| `make_comfy_inpaint` saves image + mask and calls the client | `test_make_comfy_inpaint_uses_the_client` |
| Height stage writes the real `mask_256` + `masked_fraction` | `test_height_stage_consumes_a_mask` |
| Workflow is qwen-image-2.1, not qwen-image-edit | `test_qwen_image_2_1_inpaint_workflow_loads` |

## Honest limits

- **T016 is partial.** `vlm.py` (two-stage meta-prompt → cached hashed system prompt → structured
  JSON) and SAM 3.1 text-prompted segmentation are **not** implemented; they need the live VLM
  (`localhost:8090`) and the SAM checkpoint, both operator-owned. `objects.py` only consumes/produces
  the mask artifact and enforces the gate.
- **One live qwen-image-2.1 run only.** The bounded smoke above proves the graph executes and the
  mask composite applies; it is not a full-tile rebuild and not a quality verdict. The full-corpus
  inpaint is operator-owned (GPU).
- No real-tile mask/MAE, no ADT written. No runtime/visual/FPS/client-load claim.
