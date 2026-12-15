# Implementation Plan: 317 — Development Map Rebuild from Minimaps

**Branch**: `314-development-map-rebuild` (feature dir `317-development-map-rebuild`) | **Date**: 2026-12-14 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from `specs/317-development-map-rebuild/spec.md` (unmodified by this
pass). Planning artifacts: [`research.md`](research.md), [`data-model.md`](data-model.md),
[`contracts/pairing.md`](contracts/pairing.md), [`contracts/height-estimate.md`](contracts/height-estimate.md),
[`contracts/region-plan.md`](contracts/region-plan.md), [`contracts/rebuild-manifest.md`](contracts/rebuild-manifest.md),
[`contracts/cli.md`](contracts/cli.md), [`quickstart.md`](quickstart.md).

## Summary

Rebuild the development map from its own minimaps instead of pasting donor chunks. Every development
minimap tile is paired with its real ADT tile where one exists; a **fused estimator** — analytic
shape-from-shading normals as the primary signal plus a DepthAnything-v2 low-frequency prior served by
the operator's local **ComfyUI** instance — estimates a 257×257 height field per tile; the field is
fused with the WDL lattice as a hard
geometric prior (545 anchors restored exactly) and, where a curated donor exists, with a donor
residual; the v50/v60 curation gates reject bad donors and bad reconstructions with named reasons;
and a new C# **chunk writer** writes **every chunk of every tile** (no empty chunks, no 3×3 pastes),
pasting one chunk at a time from donor patches identified by MCAL/MCLY mask imagery, the albedo minimap
and MPRR, blends the perimeter band toward the neighbouring chunk, bakes MCCV from the minimap so every
tile is coloured, and preserves real base terrain byte-for-byte. Every run emits a per-tile manifest
(source, model, confidence, curation result, chunk counts, hashes) and is byte-deterministic across two
runs.

The rejected copy/paste lanes (`brush-fill --same-tile`, `brush-apply --from-datastore`,
`development-whole-tile-reconstruct`, `development-swath-reconstruct`) are **not** extended. Their
receipts stay as failure evidence; the swath verb's donor index and the region-paste verb's
bounding-box expansion are the only pieces reused, and only as inputs to the new region planner.

## Operator Intent Check

**Binding directives, each mapped to where this plan honours it:**

| Directive (operator's words) | Where honoured |
|---|---|
| "The minimaps are the only real hint for how things need to be read, decoded or segmented." | Minimap is the primary observation for every rebuilt tile: `MinimapTile` is the root entity ([`data-model.md`](data-model.md) §2); the depth model consumes it directly (research R1); MCCV is baked from it (R8). |
| "Pair every minimap to its real tile." | Phase 1 pairing ledger, FR-001, [`contracts/pairing.md`](contracts/pairing.md). |
| "Use the v50/v60 dataset curation tooling to filter bad data." | Phase 3 wraps the existing gates (`mismatch_detector`, `v16_curation`, `v50/verify_v18`, `v25` buckets) behind one `curation.py` with named reasons (research R7, FR-005). |
| "Rebuild the map from a minimap image tile with a depth model (DepthAnything, models under `j:\fresh\models\`)." | Phase 2 `depth_model.py` calls the ComfyUI `DepthAnythingV2Preprocessor` node through `ComfyUIOrchestrator`; the endpoint (`--comfyui-url`) and checkpoint name are runtime arguments, never source constants (research R1, R10). |
| "It's obvious that we need this minimap to wdl helper first, or minimap to heightmap with accurate segmentation to remove objects and inpaint the regions omitted by that operation." | **Amendment A2 (2026-12-14):** Phase 2a is the minimap→17×17 WDL helper; Phase 2b is the segmented, inpainted 257×257 field. Segmentation is SAM 3.1; inpainting and mask feathering run as ComfyUI workflows (research R14). |
| "Why not use lots of comfyui tooling to help us along the way?" | Amendment A2 §3: every image operation with a verified ComfyUI node (mask grow, blur, composite, inpaint, scale) runs as a workflow; Python keeps only the numeric height math and artifact IO. |
| "You can use comfyui directly on this machine to run depthanything, and a proper workflow." | Verified 2026-12-14: ComfyUI `0.48.0` on `localhost:8199`, `DepthAnythingV2Preprocessor` with `vitg/vitl/vitb/vits` (default `vitl`, `resolution` 512), and `SAMLoader`/`SAMDetectorCombined` with `sam3.1_multiplex_fp16.safetensors`. Workflow JSONs are versioned in the repo and hashed into the model identity (research R1, R13). |
| "Fix the writer so it stops producing isolated 3x3 chunk pastes with empty surroundings." | **Amendment A3 (2026-12-14):** Phase 4 writes all 256 chunks per tile (`missing_chunks == 0`) and pastes per chunk; the 3×3 block paste is gone (FR-003, SC-001; ADR 317 D12–D13). |
| "The output must be contiguous, smooth, textured and MCCV-coloured." | Phase 4 seam feathering (FR-007) + Phase 5 MCCV bake and texture carry (FR-006, SC-002). |
| "Must not mar the real landscape we already have." | Phase 5 preservation rule: a base tile with terrain span ≥ 1 yd is byte-copied, never rewritten (FR-004). |
| "Build a prior ADT mesh and then patch it with donor data and then smooth that data out so it sorta links back to the original WDL data." | Phase 3 prior fusion: WDL lattice → `refine_heightmap` → optional `donor_residual` → `restore_anchors` (research R3). |
| "Contiguous meshes, not fruitcake 9-chunk pastes." | Full chunk coverage (D12) + per-chunk paste (D13) + perimeter blend (F4 option B); the 4×4 rule is a donor-identification rule, not an output rule. |
| "I expect one chunk for every chunk, no missing chunks… we need to identify patches of 4x4 or more… guided by MCAL/MCLY mask image data… use minimap processed via albedo… or use the MPRR to guide us to these detail areas." | **Amendment A3 (2026-12-14):** `ChunkAssignment` (256 rows/tile) + `DonorPatch` (≥4×4, detail-class matched); `detail.py` derives `detail_class` from MCAL/MCLY masks, albedo variance and MPRR (research R15; ADR 317 D12–D14). |
| "We need to compare our outputs with existing Museum terrain, and find some way to enhance the Museum terrain with our results, without introducing the horrific chunk-only patchwork… not smooth, not evenly adjusted to fit together like jigsaw pieces." | **Amendment A5 (2026-12-15):** Museum terrain is the base surface; our height field is a smooth residual with cross-tile continuity, not per-chunk pastes (research R17; ADR 317 D17–D19). |
| "Use the 3.0.1 builds we have in the zarr archive." | Donor residual source order: `original_development` self-donor, then 0.5.3, then 3.0.1 revisions (research R3, R6). |
| "Use SAM31 to segment things based on if it thinks they are objects obscuring the ground beneath, and then we will have something that resembles a basic detector for objects?" | **Amendment A1 (2026-12-14):** Phase 2b object-occlusion lane — SAM 3.1 masks objects out of the depth fit, inpaints the ground beneath, and emits an instance list as the first-pass detector (research R13). |

**Post-design re-check (Phase 1 done).** The minimap is the only observation the model reads; WDL is a
prior/anchor set, not an observation; donor data enters only as a residual and only after curation.
The writer is a new file, not an extension of the rejected verb. No `spec.md` is modified by this
pass. One recorded tension (DepthAnything vs the v50 guard) is in Complexity Tracking and research
R10; the operator owns any spec amendment.

## Technical Context

**Language/Version**: Python 3.14.x (uv-managed env in `wow-viewer/data-harvester/`) for pairing,
depth inference, prior fusion, curation, corpus build and evaluation; C# / .NET 10 for the ADT writer,
MCCV bake and the thin CLI verb.

**Primary Dependencies**:

- **ComfyUI HTTP API** (no new Python dependency) — the depth and image-op lanes call the operator's
  local server through the existing
  [`ComfyUIOrchestrator`](../../data-harvester/src/harvester/v60/comfyui_orchestrator.py)
  (`check_health`, `get_object_info`, `upload_image`, prompt/history). Verified nodes:
  `DepthAnythingV2Preprocessor` (comfyui_controlnet_aux), `SAMLoader` + `SAMDetectorCombined` (Impact
  Pack, SAM 3.1 checkpoint), and the mask/inpaint set. GPU inference is operator-owned (research R1,
  R13, R14).
- **Local VLM** (OpenAI-compatible HTTP, no new dependency) — `http://localhost:8090/v1`, model
  `qwen4-35b-a3b-deckard-q4-k-m`, used two-stage (meta-prompt → system prompt → task answer) for
  terrain description, object concept prompts, detail classification and the visual gate (research R16,
  ADR 317 D15).
- **SAM 3.1 text encoder** — Python-side SAM 3.1 with the operator's checkpoint, driven by the VLM's
  concept prompts; ComfyUI `SAMDetectorCombined` is the fallback (research R16, ADR 317 D16).
- `torch`, `transformers` — offline/test fallback only (`DepthAnythingForDepthEstimation`); already
  present in the data-harvester environment (Spec 089/v23 lane).
- `numpy` ≥2.0, `pyarrow` ≥24, `Pillow` — arrays, Parquet ledgers, minimap PNG decode.
- `tensorstore` — read-only access to the Spec 316 donor archive (`output/zarr/donor-archive`).
- C# side: existing `WowViewer.Core.IO` readers/writers (`LkAdtReader`, `LkAdtWriter`,
  `MccvMinimapBaker`, `DonorArchiveReader`, `DonorBrushTransfer` feather math). **No new NuGet
  package.**

**Storage**: rebuild outputs under `wow-viewer/output/exports/development-rebuild/<run-id>/` (ADTs,
WDT, WDL) plus `manifest.parquet` + `run.json`; intermediate height fields and curation records under
`wow-viewer/output/datasets/development-rebuild/<run-id>/` (NPZ/Parquet). Write containment per
AGENTS §5.

**Testing**: `pytest` under `data-harvester/tests/v317/` (synthetic minimap/height fixtures; real
client checks are receipts); `dotnet test` for the writer (`ContiguousRegionWriterTests`,
`RegionPlannerTests`). Every runtime, MAE, determinism and visual claim gets a §9.2 receipt under
`specs/317-development-map-rebuild/evidence/`.

**Target Platform**: Windows 11 Pro workstation, local SSD, single operator; CUDA optional (CPU smoke
path must work with the `vitb` checkpoint).

**Project Type**: library + thin CLIs (no service, no HTTP). Python package `harvester.v317`; C#
writer in `WowViewer.Core.IO/Maps/`; CLI verb in `tools/inspect/`.

**Performance Goals** (measured, recorded in receipts):

- Depth inference: bounded per tile; throughput recorded as tiles/min on the operator's GPU and on
  CPU for the `vitb` smoke path.
- Region write: bounded per tile; recorded as tiles/s and MB/s.
- Full-map rebuild (1,496 tiles): wall-clock recorded; two-run SHA-256 identical.

**Constraints**:

- Write containment: all writes under `wow-viewer/output/` or an operator-supplied root; receipts
  under `specs/317-development-map-rebuild/evidence/`.
- Client roots and the model root (`j:\fresh\models\`) are runtime configuration; no machine-local
  path in source, tests or docs (AGENTS §5).
- Frozen: every existing reader/writer, `AlphaWdtWriter.cs`, the Spec 315 gates, the Spec 316 archive
  layout. The rebuild is a new layer above them.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines. `Program.cs` gains at
  most a one-line dispatch for the new verb.
- Operator-owned (prepared commands only, never executed by the agent): model training/fine-tuning,
  GPU jobs, the full-map rebuild, real-client viewer acceptance.
- Python work stays in `wow-viewer/data-harvester/` under `uv`; never launched from the repo root.
- The rejected verbs are not extended; `DevelopmentSwathReconstructSupport` and
  `DevelopmentWholeTileReconstructSupport` stay as-is (failure evidence).

**Scale/Scope**: 1,496 development tiles; 2,252 minimap tiles on hand; 976 tiles with real terrain
(span ≥ 1 yd) preserved; 256 MCNKs per tile; 257×257 height lattice per tile; 545 WDL anchors per
tile; 5 Python CLI verbs (`pair`, `estimate`, `curate`, `plan-regions`, `evaluate`) plus one C# verb
(`development-rebuild`).

## Constitution Check (Gates)

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design — see Operator Intent Check
above.*

| Gate | Verdict | Notes |
|---|---|---|
| I. Repo Independence | PASS | All code under `wow-viewer/` (`data-harvester/src/harvester/v317/`, `src/core/WowViewer.Core.IO/Maps/`, `tools/inspect/`). No path outside `wow-viewer/` referenced by source. |
| II. Library-First | PASS | `harvester.v317` is a library; CLIs are thin argparse wrappers; the writer lives in `WowViewer.Core.IO` (format I/O home); the verb is a bounded `tools/inspect` entry. Frozen readers are consumed, never duplicated. |
| III. Real-Data Validation | PASS | Pairing and evaluation read the real development minimaps and real ADTs; every gate records commands, exit codes and measured MAE; structural validity is never claimed as visual correctness. |
| IV. Model Architecture / Evidence | PASS (operator-owned training) | DepthAnything-v2 is used as a frozen pretrained encoder; any fine-tune produces a new `model_key` with base id + revision, dataset digest, hyperparameters and adapter digest. Training runs are operator-owned. |
| V. Streaming-First Dataset Pipeline | PASS | Height fields are written per tile as NPZ/Parquet; the writer consumes them tile-by-tile. No monolithic in-memory map. |
| VI. No Game Client Path Assumptions | PASS | Client root, minimap dir and model root are explicit CLI arguments; the run manifest records fingerprints, never raw machine paths. |
| VII. Blizzard Containers Read-Only / Own Storage | PASS | Client MPQ/CASC and loose ADTs are opened read-only; every write goes to the rebuild output root. |
| Safety: read-only reference, frozen files | PASS | `gillijimproject_refactor/` untouched; `AlphaWdtWriter.cs` untouched; frozen readers consumed read-only; no `spec.md` modified by this pass. |
| One phase at a time / bite-sized plans | PASS | The delivery phases below are bounded; the later `tasks.md` pass keeps each phase ≤10 independently validatable steps with a named receipt. |
| God-class freeze & UI standard | PASS (N/A) | No viewer UI work; no `WorldScene`/`ViewerApp` members; no file above ~2,000 lines. |

One deliberate deviation is recorded in Complexity Tracking (DepthAnything-family use, which the v50
direct-geometry lane forbids). No gate is violated.

## Project Structure

### Documentation (this feature)

```text
specs/317-development-map-rebuild/
├── spec.md                 # Binding specification (unmodified by this pass)
├── plan.md                 # This file
├── research.md             # Phase 0: R1–R13 decisions + open items
├── data-model.md           # Phase 1: entities, keys, validation
├── contracts/
│   ├── pairing.md          # pairing ledger schema + CLI
│   ├── height-estimate.md  # height field artifact + model identity
│   ├── region-plan.md      # region plan schema + writer input contract
│   ├── rebuild-manifest.md # run manifest schema
│   └── cli.md              # verbs, arguments, exit codes
├── quickstart.md           # Operator runnable path (PowerShell 7, uv, dry-run first)
├── checklists/requirements.md
├── tasks.md                # LATER pass (speckit-tasks) — not produced here
└── evidence/               # §9.2 receipts (created by implementation tasks)
```

### Source Code (repository layout for this feature)

```text
wow-viewer/data-harvester/
├── workflows/
│   ├── depthanything_v2.json   # DepthAnythingV2Preprocessor workflow (R1)
│   └── sam31_objects.json      # SAMLoader + SAMDetectorCombined workflow (R13)
├── src/harvester/v317/
│   ├── __init__.py
│   ├── pairing.py          # minimap ↔ ADT pairing ledger (FR-001)
│   ├── comfy.py            # ComfyUI client wrapper + workflow loading (R1, R13)
│   ├── wdl_helper.py       # minimap → 17×17 WDL estimate + score (A2, Phase 2a)
│   ├── depth_model.py      # fused estimator: analytic normals + depth prior (FR-002, R14)
│   ├── inpaint.py          # ComfyUI inpaint/mask-feather workflows (A2, R14)
│   ├── vlm.py              # two-stage VLM client (meta-prompt → system prompt) (A4, R16)
│   ├── objects.py          # SAM 3.1 text-prompted masks + instance list (A1/A4, R16)
│   ├── calibration.py      # per-tile affine depth→yards fit against WDL anchors
│   ├── prior.py            # WDL prior + donor residual + anchor restore (FR-002/FR-007)
│   ├── curation.py         # v50/v60 gate wrapper, named reasons (FR-005)
│   ├── detail.py           # detail_class from MCAL/MCLY/albedo/MPRR (A3, R15)
│   ├── regions.py          # chunk assignment + ≥4×4 donor patches (A3, FR-003)
│   ├── corpus.py           # paired minimap→height corpus for training/eval
│   ├── evaluate.py         # MAE / seam / colour gates (SC-001…SC-005)
│   └── cli.py              # argparse: pair, estimate, curate, plan-regions, evaluate
└── tests/v317/             # pytest (synthetic fixtures; real-client = receipts)

wow-viewer/src/core/WowViewer.Core.IO/Maps/
├── ContiguousRegionWriter.cs   # whole-region write + seam feather + MCCV (FR-003/006/007)
└── RegionPlan.cs               # region plan model shared with the CLI

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── DevelopmentRebuildSupport.cs  # development-rebuild verb (one-line dispatch in Program.cs)
```

**Structure Decision**: Python owns the learned/structured estimation (pairing, depth inference,
calibration, prior fusion, curation, region planning, evaluation) inside the data-harvester uv project
per AGENTS §5. C# owns ADT I/O (the writer, MCCV bake, seam feathering) because the frozen readers and
`MccvMinimapBaker` live there and the writer must be byte-deterministic. The interchange surface is
the per-tile height field + region plan on disk — no HTTP, no shared process. `Program.cs` gains at
most a one-line dispatch; the verb logic lives in
[`DevelopmentRebuildSupport.cs`](../../tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs).

## Delivery Phases

Each phase is independently validatable with a named receipt. The later `tasks.md` pass expands these
into ≤10-step task groups.

1. **Pairing and corpus.** `pairing.py` enumerates `development_{x}_{y}.png` minimaps, pairs each with
   its real ADT where present, records `has_real_terrain` (span ≥ 1 yd), minimap SHA-256 and ADT
   SHA-256 in `pairing.parquet`. `corpus.py` emits paired `(minimap_rgb, height_257, wdl_outer_17,
   wdl_inner_16)` rows for tiles with real terrain. Gate: 100% of minimaps have a pairing row; every
   row's `has_real_terrain` matches an independent span measurement.
2. **Height estimation (two sub-phases, Amendment A2).**
   **2a — minimap→WDL helper.** `wdl_helper.py` estimates the 17×17 WDL lattice from the minimap and
   scores it against the real WDL on the 976 real tiles. Gate: coarse MAE recorded per tile and per
   relief bucket; a bad 2a result stops 2b.
   **2b — full height field.** `depth_model.py` fuses analytic shape-from-shading normals
   (`minimap_lighting_solver`) with the ComfyUI depth prior, integrates to 257×257 with the WDL anchors
   (`wdl_normal_refiner.solve_native_height`), and `calibration.py` fits `z = a·d + b` per tile against
   the 545 anchors (per-build profile when anchors are flat). Gate: on tiles with real terrain,
   estimated height MAE ≤ 8 yd after calibration; low-confidence tiles are flagged, not guessed.
3. **Prior fusion, detail classification and curation.** `prior.py` builds the WDL prior lattice
   (`refine_heightmap`), adds an optional curated donor residual (`donor_residual` →
   `compose_transfer`), and hard-restores the 545 anchors (`restore_anchors`). `detail.py` derives a
   per-chunk `detail_class` from MCAL/MCLY mask imagery, the albedo minimap and MPRR. `curation.py`
   runs the v50/v60 gates on every donor and every rebuilt tile and records a named reason on
   rejection. Gate: a known-bad donor is rejected with a named reason; a known-good donor passes;
   anchor max error is 0; every chunk has a `detail_class`.
4. **Chunk assignment and writer.** `regions.py` discovers ≥4×4-chunk donor patches whose
   `detail_class` matches the target, then assigns **every chunk** of every tile a source
   (`donor`/`estimate`/`prior`/`preserved`). `ContiguousRegionWriter` writes all 256 chunks per tile,
   pastes per chunk, blends the last 8 cells of each chunk edge toward its neighbour, and preserves
   real tiles byte-for-byte. Gate: `missing_chunks == 0`; every donor chunk cites a ≥4×4 patch with a
   matching detail class; chunk-edge heights and normals agree; `adt validate` passes.
5. **Colour and preservation.** `ContiguousRegionWriter` bakes MCCV from the minimap
   (`MccvMinimapBaker.BakeTileFile`, `MccvBrightnessMode.Full`) on every written and preserved tile,
   and carries donor MCLY/MCAL/MTEX where a curated donor supplied them. Real base tiles (span ≥ 1 yd)
   are byte-copied. Gate: 100% of output tiles carry MCCV; 0 gray tiles; preserved tiles are
   byte-identical to the base.
6. **Manifest, determinism and gates.** `rebuild-manifest.md` schema is emitted per run; the
   determinism gate re-runs the writer and compares SHA-256 per file. Gate: two runs byte-identical;
   100% of rejected donors carry a named reason; manifest rows == output tiles.
7. **Brush database and visual minimap model (P3, deferred).** Reuse `v316/pastes.py`,
   `v316/minimap_atlas.py` and `v60/fractal_brush_extractor.py` to build a brush/paste library and a
   minimap→brush classifier. Not required for P1/P2; scoped only after phases 1–6 are accepted.
8. **Operator proof and runbook.** Bounded proof on a mixed tile set (blank + real), then the full
   1,496-tile rebuild; the operator opens the output in the viewer. Gate: SC-006 operator visual
   acceptance; runbook commands in [`quickstart.md`](quickstart.md).

## Amendment A1 — SAM 3.1 object-occlusion lane (2026-12-14, operator directive)

**Why.** The operator asked for SAM 3.1 to segment "objects obscuring the ground beneath", which both
improves the height estimate (a roof is not terrain) and yields a basic object detector as a
by-product. This is an additive amendment; it does not change FR-001…FR-009.

**Inputs.** Research R13; [`data-model.md`](data-model.md) §6 (`ObjectMask`, `ObjectInstance`);
[`contracts/height-estimate.md`](contracts/height-estimate.md) §4 (mask consumption).

**Technical approach.**

1. `objects.py` runs SAM 3.1 over each minimap tile through the existing
   [`ComfyUIOrchestrator`](../../data-harvester/src/harvester/v60/comfyui_orchestrator.py) or the local
   `sam3.1` model, reusing `SamMinimapSieve` and `refine_mask_morphology`.
2. It writes `object_mask_256` (soft mask) and an instance list (`bbox`, `area_px`, `confidence`,
   `label`) per tile; a mask covering more than the plausibility fraction is rejected as
   `mask_implausible`.
3. `depth_model.py` excludes masked pixels from the depth→height fit and inpaints them from the
   surrounding terrain (`multiscale_laplacian_inpaint`), so object height never enters the terrain
   field.
4. `curation.py` cross-checks the mask against placement rows (has-flag truthfulness pattern) and
   records disagreements.
5. The instance list is the first-pass detector; it feeds the P3 visual model and later placement
   synthesis.

**Gates.**

- Mask precision measured on a labelled sample; the threshold is recorded in the receipt.
- A tile with no mask fails closed (`object_mask: "unavailable"`) and is still rebuilt from the
  unmasked depth estimate — never fabricated.
- Rebuilt-tile MAE on masked tiles is not worse than on unmasked tiles (the mask must help, not hurt).

**Out of scope.** Training a learned object-mask model (`real_object_mask_model`) and synthesising
MDDF/MODF placements from the detector; both are P3.

## Amendment A2 — Fused estimator, minimap→WDL helper, ComfyUI-first image ops (2026-12-14)

**Why.** The operator confirmed the minimaps are the only full record of the map (so the MAE gate is
honest) and chose a **fused** estimator: analytic shape-from-shading normals as the primary signal,
DepthAnything as the low-frequency prior. The operator also asked for the minimap→WDL helper first, and
for ComfyUI tooling to be used wherever it helps.

**Inputs.** Research R14; [`data-model.md`](data-model.md) §4 (`HeightEstimate`),
[`contracts/height-estimate.md`](contracts/height-estimate.md); ADR 317 D9–D11.

**Technical approach.**

1. **Phase 2a — minimap→WDL helper.** `wdl_helper.py` estimates the 17×17 outer lattice from the
   minimap (analytic normals integrated at coarse resolution, depth prior as the low-frequency term)
   and scores it against the real WDL on the 976 real tiles. Output: `wdl-estimate.parquet` with
   per-tile MAE and a relief bucket. Gate: the coarse MAE is recorded and a bad result stops 2b.
2. **Phase 2b — full height field.** `depth_model.py` fuses the analytic normals with the ComfyUI depth
   prior, integrates to 257×257 with the WDL anchors (`wdl_normal_refiner.solve_native_height`), and
   calibrates per tile. The light direction is solved per build and stored as a calibration profile.
3. **ComfyUI-first image ops.** `inpaint.py` runs mask growth (`GrowMask`), feathering (`ImageBlur`),
   compositing (`ImageCompositeMasked`) and inpainting (`VAEEncodeForInpaint` /
   `InpaintModelConditioning` / `SetLatentNoiseMask` / `KSampler`) as versioned workflows. Python keeps
   the numeric height math and the artifact IO.
4. **Segmentation.** SAM 3.1 (`SAMLoader` + `SAMDetectorCombined`) supplies the object mask; the
   inpainted region is filled from the surrounding terrain so the height stays consistent with
   adjacent tiles.

**Gates.**

- 2a: coarse WDL MAE recorded per tile and per relief bucket; no 2b run without a 2a report.
- 2b: height MAE ≤ 8 yd on real tiles; anchor max error 0; 0 non-finite.
- Inpaint: the masked region's height is within the surrounding terrain's local range (no fabricated
  hill or pit); the mask is never fabricated when SAM is unavailable.

**Out of scope.** Training a learned estimator; the donor residual stays optional (ADR 317 F7).

## Amendment A3 — Full chunk coverage, per-chunk paste, detail-guided donor patches (2026-12-14)

**Why.** The operator corrected the contiguity model: "I expect one chunk for every chunk, no missing
chunks… we currently lose a ton of data because you copy and paste not a single chunk at a time, but
9… I don't think I said 4x4, I meant that we need to identify patches of 4x4 or more, since we seem
unable to do terrain-cell-level mesh matching so we can find proper donors guided by MCAL/MCLY mask
image data… use minimap processed via albedo… or use the MPRR to guide us to these detail areas."

So the 4×4 rule is a **donor-identification** rule, not an output rule. The output rule is **full chunk
coverage**: every chunk of every tile is written.

**Inputs.** Research R15; [`data-model.md`](data-model.md) §7 (`ChunkAssignment`, `DonorPatch`), §8
(`WrittenTile`); [`contracts/region-plan.md`](contracts/region-plan.md); ADR 317 D12–D14.

**Technical approach.**

1. **`detail.py`** derives a per-chunk `detail_class` (0 flat/void, 1 low, 2 medium, 3 high) from
   MCAL/MCLY mask imagery (layer count, alpha variance, distinct texture ids), the albedo-processed
   minimap (shadow-stripped luminance variance) and MPRR regions.
2. **`regions.py`** discovers donor patches of ≥4×4 chunks whose `detail_class` matches the target's,
   then assigns **every chunk** of every tile a source: `donor` (with per-chunk D4 transform and Z
   fit), `estimate`, `prior`, or `preserved`.
3. **`ContiguousRegionWriter`** writes all 256 chunks per tile, pastes one chunk at a time, and blends
   the last 8 cells of each chunk edge toward the neighbouring chunk (F4 option B).
4. **Manifest** records `chunks_written`, `missing_chunks`, `donor_chunks`, `estimate_chunks`,
   `prior_chunks` per tile.

**Gates.**

- `missing_chunks == 0` on every rebuilt tile; `donor_chunks + estimate_chunks + prior_chunks == 256`.
- Every `donor` chunk cites a `DonorPatch` with `min_extent_chunks >= 4` and a matching `detail_class`.
- Chunk-edge max error 0 after the perimeter blend; `adt validate` passes; MCCV present.

**Out of scope.** Cell-level mesh matching (the reason the patch rule exists); a learned detail
classifier (the signals are analytic for P1).

## Amendment A4 — Local VLM two-stage prompting, SAM 3.1 text encoder, VLM visual gate (2026-12-14)

**Why.** The operator asked for the local VLM to do the visual analysis, with a two-stage prompt
(interrogate the model for the optimal system prompt, then use it), and for SAM 3.1's **text encoder**
to be targeted so the segmentation is clean.

**Inputs.** Research R16; [`data-model.md`](data-model.md) §6 (`ObjectMask`), §10 (`ModelIdentity`);
[`contracts/objects.md`](contracts/objects.md); ADR 317 D15–D16, F5/F8.

**Technical approach.**

1. **`vlm.py`** — OpenAI-compatible client for `--vlm-url` (default `http://localhost:8090/v1`, model
   `qwen4-35b-a3b-deckard-q4-k-m`). Every task runs two-stage: a meta-prompt returns the optimal system
   prompt, which is cached and hashed; the task call then returns structured JSON.
2. **`objects.py`** — SAM 3.1 with its **text encoder** in Python, using the VLM's concept prompts
   ("building", "tree", "rock", "doodad", …). Fallback: ComfyUI `SAMDetectorCombined` with a
   center/point hint, recorded as `sam_path: "comfyui-fallback"`.
3. **Detail classification** — the VLM's structured answer feeds `detail_class` alongside the analytic
   MCAL/MCLY/albedo/MPRR signals (A3).
4. **Visual gate** — `inspect adt render` hillshade vs the minimap: numeric SSIM/gradient correlation
   plus a VLM verdict (`contiguous`, `patchwork`, `cliff`, `gray`, `confidence`).

**Gates.**

- The generated system prompt is recorded and hashed; a prompt change is a new hash.
- `sam_path` is recorded per tile; a missing SAM3 path is `object_mask: "unavailable"`, never fabricated.
- The visual gate records both the numeric score and the VLM verdict; the operator owns SC-006.

**Out of scope.** Fine-tuning the VLM or SAM 3.1; a learned detail classifier.

## Amendment A5 — Museum-anchored smooth enhancement, no per-chunk pastes (2026-12-15)

**Why.** The operator rejected the rebuilt output as a single-chunk paste patchwork: "it's around 70%
right, maybe, but it's all janky looking, still, not smooth, not evenly adjusted to fit together like
jigsaw pieces… We are not doing multi-chunk pastes, only single chunk, which means that everything gets
pasted in the horrible 1-chunk way, causing minecraft to be built out of 3d terrain." The operator's
direction: "compare our outputs with existing Museum terrain, and find some way to enhance the Museum
terrain with our results, without introducing the horrific chunk-only patchwork."

**Root cause (measured in code).** `ContiguousRegionWriter.BuildChunkLattice` pastes each donor
chunk's 17×17 window one at a time in chunk order (the later chunk wins the shared edge);
`ApplyPerimeterBlend` only blends the last 8 cells *inside* each chunk toward that chunk's own edge, so
the shared edge itself is unchanged and every chunk remains a plate with a soft rim. The target height
field is estimated and calibrated per tile with no cross-tile continuity constraint, and the Museum
terrain is not used at all. The patchwork is therefore structural, not a tuning defect.

**Inputs.** Research R17; ADR 317 D17–D19; the Museum ADTs at
`wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/`; the existing v317 height fields and
depth cache (`output/tmp/v317-real/height-fixed/`); `MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`
and `PatchTileTerrainFromHeight257`.

**Technical approach.**

1. **A/B harness first.** Compare the current rebuilt tiles against the Museum ADTs on the same tile:
   height MAE/RMS, neighbour seam continuity (edge delta between adjacent tiles), roughness/curvature
   statistics, per-chunk detail-class agreement, and coverage. This is the baseline the enhancement
   must beat.
2. **Museum is the base.** For every tile with a Museum ADT, the output starts from the Museum's
   MCVT/MCNR/BaseHeight (the authored, coherent reference). Tiles without a Museum ADT keep the
   existing base path.
3. **Our result is a smooth residual, not a paste.** Compute `R = H_v317 − H_museum` (or a
   low-frequency correction), smooth it with a global continuous operator (Gaussian/Laplacian or a
   low-order spline), and apply it as one continuous 257×257 field per tile. No per-chunk donor
   pastes; D13's per-chunk paste is superseded for the output path. Donor data, if used, enters only
   as a smooth residual field.
4. **Cross-tile continuity.** Solve the residual on the tile-neighbourhood graph with shared-edge
   constraints so adjacent tiles agree on their common edge (jigsaw fit), then restore the WDL
   anchors exactly.
5. **Writer.** Write all 256 chunks through the proven `PatchTileTerrainFromHeight257`; keep the MCCV
   bake. `BuildChunkLattice`'s donor paste and the 8-cell perimeter blend are removed from the
   output path.

**Gates.**

- No chunk-boundary discontinuity: the second difference across every chunk boundary is at or below
  the Museum's own boundary statistics.
- Tile-to-tile seam continuity: shared-edge delta between adjacent tiles ≤ threshold.
- WDL anchor max error 0; `adt validate` passes; determinism; MCCV present.
- A/B metrics improve against the current per-chunk output and against the Museum baseline.

**Out of scope.** Per-chunk donor pastes (D13 superseded for output); the rejected copy/paste lanes;
new GPU runs (the depth cache covers every minimap).

**A5b (2026-12-15, operator rejection).** The operator opened the A5 output in the viewer and
rejected it as "too excited, bumpy, not at all sane" — the `highpass(8)+blur(2)` filter removed the
broad WDL error but kept the 1–2 chunk-scale depth noise (roughness ratio 3.49× the Museum). The
residual is now `highpass(SigmaLowCells=8)` → `DetrendPlane` → `GaussianBlur(SigmaCells=12)` with
`HaloCells=48` (passband ~3–4 chunks). Whole-corpus re-run: rebuilt MAE **0.55 yd**, roughness ratio
**1.15**, seams 2.26 yd (Museum 2.20), detail agreement **0.921**, anchor 0.0000; `adt validate`
1,337/1,337, determinism 1,337/1,337, all 14 evaluate checks pass. Deliverable:
`output/exports/development-rebuild/v317-lk-museum-smooth-merged/`.

## Amendment A6 — Minimap + PM4 + WL* + objects merge (2026-12-15)

**Why.** The operator asked: "did we not merge the minimap method with the other methods of
reconstruction we were doing? we expect all the objects, and a copy of the pm4's and WL* data to come
along, to verify that things actually were properly transposed/merged and turned into appropriate
resolution data that matches the expected low-res data we have, and remains smooth like the real
terrain is, not blockly like minecraft."

The A5 output carries the base's objects/textures (via `CataclysmSplitToLkConverter`) and the
Museum-anchored terrain, but it does **not** merge the PM4 data (MPRR/MPRL/liquid) or the WL* liquid
data (`.wlw`/`.wlm`/`.wll`), and it does not verify the transposition/resolution against the low-res
data. The minimap method was built as a standalone terrain rebuild instead of being merged with the
existing PM4/WL*/objects reconstruction pipeline.

**Inputs.** Research R18; ADR 317 D20–D22; the existing `MuseumPm4MapMerger.Merge`,
`UnifiedMergeService` (28-field precedence), `MixedSignalBaseBuilder`, `Pm4OnlyAdtCoverageExporter`,
`LiquidHarvestLane`, `WlTerrainPrior`; the `original_development` map's 616 `.pm4` files and
`.wlw`/`.wlm`/`.wll` liquid files; the Museum ADTs; the v317 height fields.

**Technical approach.**

1. **Terrain** stays the A5 Museum-anchored smooth residual (the minimap method).
2. **Objects**: merge the base's `_obj0` placements, the Museum's placements and the PM4's MPRL
   placements (deduplicated by position/model), with the model names (MMDX/MWMO). Reuse the
   `UnifiedMergeService` 28-field precedence; no silent drop.
3. **PM4**: merge the MPRR terrain leaves (as a verification/overlay), the MPRL placements and the
   liquid (MH2O from PM4); copy the PM4 data (or a provenance/sidecar) into the output.
4. **WL***: merge the `.wlw`/`.wlm`/`.wll` liquid data into the output (MH2O/MCLQ) or copy the WL*
   files alongside; record the source per tile.
5. **Verification**: the transposition/merge is correct — the low-res data matches (WDL 17×17
   anchors, PM4 MPRR resolution, minimap 256×256) — and the terrain stays smooth (the A5 A/B gates).

**Gates.**

- Object counts match the sources (no silent drop); PM4/WL* provenance recorded per tile.
- Low-res data matches: WDL anchor error, MPRR resolution, minimap resolution.
- The A5 terrain A/B gates still pass (MAE, seam, boundary ratio, anchor, baseline comparison).
- `adt validate` passes; determinism; MCCV present.

**Out of scope.** New GPU runs; the rejected copy/paste lanes; a learned converter.

## FR Traceability

| FR | Requirement (abbreviated) | Plan / design home | Acceptance |
|---|---|---|---|
| **FR-001** | Pair every development minimap with its real ADT and record the pairing | Phase 1; [`contracts/pairing.md`](contracts/pairing.md); [`data-model.md`](data-model.md) §2–§3 | `pairing.parquet` covers 100% of minimaps; span check matches |
| **FR-002** | Estimate a 257×257 height field from a minimap with a depth model | Phase 2; research R1, R2; [`contracts/height-estimate.md`](contracts/height-estimate.md) | MAE ≤ 8 yd on real tiles; low-confidence flagged |
| **FR-003** | Write contiguous regions ≥4×4 chunks; never isolated 3×3 pastes | Phase 4; research R4, R5, R15; [`contracts/region-plan.md`](contracts/region-plan.md); ADR 317 D12–D14 | `missing_chunks == 0` on every rebuilt tile; every donor chunk cites a ≥4×4 patch; `adt validate` |
| **FR-004** | Preserve real base terrain byte-for-byte; only fill missing data | Phase 5; research R6 | Preserved tiles SHA-256 identical to base |
| **FR-005** | Apply v50/v60 curation gates; reject bad data with a named reason | Phase 3; research R7 | Known-bad donor rejected with reason; 0 silent drops |
| **FR-006** | Bake MCCV from the minimap so every output tile is coloured | Phase 5; research R8 | 100% of output tiles carry MCCV; 0 gray tiles |
| **FR-007** | Feather the seam so shared heights and normals agree | Phase 4; research R5 | Shared-edge max error 0; no cliff/spike |
| **FR-008** | Record per-tile provenance in a run manifest | Phase 6; [`contracts/rebuild-manifest.md`](contracts/rebuild-manifest.md) | Manifest rows == output tiles; every row has source/model/confidence/curation |
| **FR-009** | Deterministic: two runs produce byte-identical outputs | Phase 6; research R9 | Two-run SHA-256 identical |
| **A1** (amendment) | SAM 3.1 masks objects obscuring the ground; emits a basic object detector | Phase 2b; research R13; [`data-model.md`](data-model.md) §6 | Mask precision recorded; masked pixels excluded from the height fit; instance list emitted |
| **A5** (amendment) | Museum terrain is the base; our result is a smooth residual with cross-tile continuity, not per-chunk pastes | Phase 4; research R17; ADR 317 D17–D19 | A/B vs Museum: seam continuity and roughness improve; no chunk-boundary discontinuity; anchor error 0 |

## Complexity Tracking

| Deviation | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| **DepthAnything-family model** (the v50 `direct_geometry_model.py` lane refuses DepthAnything-family sources) | Spec 317 FR-002 names DepthAnything explicitly and the operator runs it in ComfyUI on this machine. | A from-scratch U-Net (the v50 lane's choice) needs a training run before any output exists; the operator asked for the depth model now. The v50 guard is **not** relaxed — the exception is scoped to `harvester.v317` and recorded in research R10. |
| **Python estimation + C# writer split** | The frozen ADT readers/writers and `MccvMinimapBaker` are C#; the depth model is Python. | A Python ADT writer would duplicate frozen format code; a C# depth model would need a new inference stack. The on-disk height field is the seam. |
| **New writer file instead of extending `DevelopmentSwathReconstructSupport`** | The handoff marks that verb as the wrong abstraction (whole-tile copy, not a converter). | Extending it would carry the copy/paste semantics into the new lane and re-create the rejected output. |

## Notes

- **No `tasks.md` in this pass.** The delivery phases above are the input to the later `speckit-tasks`
  pass.
- **No `spec.md` edits.** The DepthAnything/v50 tension is recorded here and in research R10; spec
  amendments are operator-owned.
- **Rejected lanes stay as evidence.** `development-whole-tile-reconstruct` and
  `development-swath-reconstruct` are not extended; their receipts remain under
  `specs/316-multi-era-donor-harvest/evidence/` and `specs/315-donor-brush-matcher/evidence/`.
- **Spec 314 relationship.** The prior/residual/anchor math (`wdl_mesh_refiner.py`,
  `wdl_refiner.py`) is reused, not reimplemented. The mesh catalog at
  `output/zarr/wdl-mesh-catalog` is not required for P1/P2.
- **Spec 316 relationship.** The donor archive supplies `minimap_rgb`, `height_257`, `mccv_rgb`,
  `alpha_256`, `mcly_*` and placements for the donor-residual lane; the C# `DonorArchiveReader` is the
  read path.
- **Spec 315 relationship.** The seam feathering (`FeatherNeighbourRing`) and the texture transfer
  (`DonorBrushTextureTransfer`) are reused by the writer; the Spec 315 gates (validate / mcvt /
  determinism) are the writer's acceptance gates.
