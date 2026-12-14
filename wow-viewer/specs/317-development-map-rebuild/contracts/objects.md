# Contract — VLM analysis and SAM 3.1 text-prompted segmentation (Amendment A4)

**Owner**: `harvester.v317.vlm` (two-stage prompting) and `harvester.v317.objects` (SAM 3.1 text
encoder). **Consumers**: `depth_model.py` (mask consumption), `detail.py` (detail class),
`evaluate.py` (visual gate).

## 1. Inputs

| Input | CLI argument | Rule |
|---|---|---|
| VLM endpoint | `--vlm-url` | default `http://localhost:8090/v1`; OpenAI-compatible |
| VLM model | `--vlm-model` | default `qwen4-35b-a3b-deckard-q4-k-m` |
| SAM checkpoint | `--sam-checkpoint` | operator path to `sam3.1_multiplex_fp16.safetensors` |
| ComfyUI endpoint | `--comfyui-url` | fallback path only |
| Minimap directory | `--minimap-dir` | PNG source |
| Output | `--out` | `objects/<x>_<y>.npz`, `objects-index.parquet`, `prompts.json` |

## 2. Two-stage prompting (normative)

1. **Meta-prompt.** Ask the VLM for the optimal system prompt for the task. The task is one of
   `terrain_description`, `object_detection`, `detail_classification`, `visual_qa`.
2. **Cache.** Store the generated system prompt in `prompts.json` keyed by task; hash it
   (`system_prompt_sha256`).
3. **Task call.** Send the system prompt + the image; require a JSON answer matching the task schema.
4. **No silent drift.** A changed system prompt is a new hash recorded in the manifest.

## 3. Task schemas

`object_detection`:

```json
{
  "objects": [
    {"label": "building", "bbox": [x0, y0, x1, y1], "confidence": 0.0}
  ],
  "concept_prompts": ["building", "tree", "rock", "doodad"]
}
```

`detail_classification`:

```json
{"detail_class": 0, "reason": "flat ocean", "confidence": 0.0}
```

`visual_qa` (the visual gate):

```json
{"contiguous": true, "patchwork": false, "cliff": false, "gray": false, "confidence": 0.0, "notes": ""}
```

## 4. SAM 3.1 segmentation

1. **Primary path (`sam3-text`).** Load SAM 3.1 with its text encoder; segment using the VLM's
   `concept_prompts`. Emit `mask_256` (soft) and the instance list.
2. **Fallback (`comfyui-fallback`).** ComfyUI `SAMLoader` + `SAMDetectorCombined` with a center/point
   hint. Record the path.
3. **Unavailable.** No SAM path → `status: "unavailable"`, `sam_path: "unavailable"`; the tile is still
   rebuilt from the unmasked estimate. Never fabricate a mask.
4. **Plausibility.** `masked_fraction > 0.5` → `mask_implausible`; the estimate is rejected.

## 5. Visual gate

| Component | Rule |
|---|---|
| Numeric | `inspect adt render` hillshade vs the minimap; SSIM and gradient correlation recorded |
| VLM | `visual_qa` verdict recorded per tile |
| Acceptance | both recorded; the operator owns SC-006 |

## 6. Gates

| Gate | Threshold | Evidence |
|---|---|---|
| Prompt provenance | every VLM task has a `system_prompt_sha256` | `prompts.json` |
| Mask provenance | every tile records `sam_path` | `objects-index.parquet` |
| Mask plausibility | `masked_fraction <= 0.5` | index |
| Visual gate | numeric score + VLM verdict recorded for every written tile | `evaluation.json` |

## 7. Exit codes

| Code | Meaning |
|---|---|
| 0 | all tasks completed, all gates pass |
| 1 | completed with named failures (tile/task listed) |
| 2 | bad arguments, unreachable VLM, or unreadable checkpoint |
