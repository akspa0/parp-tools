# Implementation Plan: WDL-to-ADT Height Refiner (v7 successor)

**Branch**: `318-wdl-refiner-v7` | **Date**: 2026-12-15 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/318-wdl-refiner-v7/spec.md`

## Summary

Build a v7-lineage WDL→ADT height refiner trained on clean donor-archive signals, with the depth-map prior as an **optional** input. The generated height field becomes the terrain in the development rebuild (not the Museum base); donor tiles and their textures are applied where the plan says donor. The evaluation reference is the 271 real-terrain `original_development` tiles and the WDL anchors; the Museum and `335-dev` are **not** sources (source-policy correction 2026-12-16). Training, GPU jobs and real-client proof are operator-owned; the agent prepares exact commands and implements the data/inference/writer plumbing.

## Technical Context

**Language/Version**: Python 3.14 (uv env under `wow-viewer/data-harvester/`) for ML; C# .NET 10 for data tooling and the ADT writer.

**Primary Dependencies**: PyTorch + torchvision + numpy + scipy (ML); `harvester.v316` Zarr reader; `harvester.v317` heightio/evaluate; `WowViewer.Core.IO` (`HeightNpzReader`, `ContiguousRegionWriter`, `MuseumPm4MapMerger`).

**Storage**: Spec 316 donor archive (`output/zarr/donor-archive`) for clean signals; NPZ height fields under `output/tmp/`; model checkpoints under `wow-viewer/models/` (gitignored).

**Testing**: `uv run pytest tests/v317` + focused `dotnet test` + `adt validate` + `evaluate --ab`.

**Target Platform**: Windows 11 local (RTX 4070 Ti SUPER, ComfyUI at `localhost:8199`); operator GPU jobs.

**Project Type**: ML pipeline + C# tooling library/CLI.

**Performance Goals**: corpus build over ~1,500 tiles; inference over 1,337 development tiles; no per-tile GPU run in this plan.

**Constraints**:
- **No depth-map regeneration. No consent given.** The depth cache is missing; the operator will look for the ComfyUI output copies. If recovered, attach by content hash. If not, the model trains without the depth prior. Batch contact-sheet depth (4–8 tiles per 256×256 sheet) is a **future operator-owned lane**, not part of this plan.
- Operator owns training, GPU jobs, harvests and real-client proof.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.
- Data operations in C#; Python only for ML under `data-harvester/`.
- All generated files under `wow-viewer/output/` or spec evidence dirs.

**Scale/Scope**: ≥1,000 clean training samples; 1,337 development tiles; 257×257 height fields.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "build a model between the WDL and ADT mesh we expect and then refine the WDL to the appropriate ADT meshes" | US2: v7-lineage model predicts the 257×257 height field (or a residual on the WDL fan) from the WDL lattice + clean signals. |
| "we did it once before with very dirty input data, and it actually worked" | US1: clean corpus from the donor archive replaces the dirty upscaled heightmap images of the original v7 training. |
| "not v8, v7 only!" | v7 architecture is the starting point; the v8 planning doc is explicitly out of scope. |
| "using clean data signals and maybe the existing depth map data since that's a prior we did not have at all before" | Depth prior is an optional input channel; the corpus attaches it when the operator recovers the files. |
| "you threw out all the data we generated in favor of the museum's terrain entirely" | US3: the predicted height field is the terrain; the evaluation reference is the 271 real-terrain `original_development` tiles + WDL anchors (the Museum is not a source). |
| "texturing is missing entirely, no donor tiles appear where we expect donor tiles" | US4: donor height + MCLY/MCAL/MTEX applied to donor chunks. |
| "I do not consent to you regenerating the depth maps at all" | Constraint above; no depth GPU run in this plan. |
| "batch a ton of them into a single contact sheet at a time, 4-8" | Recorded as a future operator-owned lane in research.md R8; not executed here. |

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- No new `WorldScene`/`ViewerApp` members: **pass** (ML + C# tooling only).
- No source file above ~2,000 lines: **pass** (new modules are bounded).
- Data operations in C#, Python only for ML: **pass** (corpus builder is ML data prep under `data-harvester/`; ADT writes stay in C#).
- Operator owns training/GPU/real-client proof: **pass** (plan prepares commands only).
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen readers/writers untouched: **pass** (new adapters only).

## Project Structure

### Documentation (this feature)

```text
wow-viewer/specs/318-wdl-refiner-v7/
├── spec.md
├── plan.md                 # this file
├── research.md             # Phase 0
├── data-model.md           # Phase 1
├── contracts/              # Phase 1
├── quickstart.md           # Phase 1
├── checklists/requirements.md
└── tasks.md                # Phase 2 (speckit-tasks, not created here)
```

### Source Code (repository root)

```text
wow-viewer/data-harvester/src/harvester/v318/
├── __init__.py
├── corpus.py               # clean paired corpus from donor archive + optional depth prior
├── model.py                # v7-lineage U-Net, native-resolution height/residual output
├── dataset.py              # training/validation dataset + named rejection reasons
├── loss.py                 # height L1 + gradient + edge + anchor + Laplacian gates
├── infer.py                # batch inference -> 257x257 NPZ + model identity
└── evaluate.py             # MAE/roughness/seam/detail/anchor/visual report
wow-viewer/data-harvester/tests/v318/
├── test_corpus.py
├── test_model.py
└── test_infer.py
wow-viewer/data-harvester/scripts/
├── v318_build_corpus.py
├── v318_train.py           # operator-owned execution
├── v318_infer.py
└── v318_evaluate.py
wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── DevelopmentRefinerApplySupport.cs   # writes predicted height + donor textures
wow-viewer/tests/WowViewer.Core.Tests/
└── DevelopmentRefinerApplyTests.cs
```

**Structure Decision**: ML code under `data-harvester/src/harvester/v318/` (Python only for ML); ADT writing stays in `WowViewer.Tool.Inspect` (C#). No changes to frozen readers/writers.

## Phases

### Phase 0 — Research (research.md)

Resolve: depth-prior handling without regeneration; native resolution; clean target source; v7 vs v8; residual vs absolute output; donor texture source; Museum role; future batching lane.

### Phase 1 — Design (data-model.md, contracts/, quickstart.md)

Define the training-sample, model-output and rebuild-integration contracts; the exact commands for corpus build, training (operator-owned), inference, rebuild and evaluation.

### Phase 2 — Tasks (deferred to speckit-tasks)

Dependency-ordered tasks from the five user stories.

## Complexity Tracking

No constitution violations; no complexity table needed.
