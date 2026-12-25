# Implementation Plan: Core-Set Curation, Leak-Free Splits, and 5.333-yd Waterway Priors

**Branch**: `development-branch` | **Date**: 2026-12-24 | **Spec**: [spec.md](spec.md)

## Summary

Implement three cleanly decoupled, independently testable slices extending `WowViewer.Tool.MinimapLab` (C#) and `data-harvester/src/minimap_lab` (Python):
1. **C# Curation & 144-Brush Core-Set Curator (US1 + US2 C#):** Upgrade `TileCurationEvaluator` with step-cliff rejection (`< 64` distinct quantized heights) and compressed-rich `±2.778 yd` / `3.33×`-scaled terrain rescue; add cohesive `CoreSetCuratorService.cs` + `curate-coreset` CLI command performing cross-build deduplication, D4-invariant terrain brush clustering (`K = 144`), stratified object-rich (`144`) + biome-edge (`144`) farthest-point selection, and connected spatial-block + paste-group train/val partitioning into `coreset-manifest.json`.
2. **Python Manifest & Leak-Free Spatial-Block Splits (US2 Python):** Add `--manifest <coreset-manifest.json>` loading to `minimap_lab/dataset.py`, Stage 1 (`stage1/dataset.py`, `stage1/trainer.py`, `minimap_lab_stage1_train.py`), and Stage 3C (`stage3c/dataset.py`, `stage3c/trainer.py`, `minimap_lab_stage3c_train.py`), and upgrade default `split_tiles` to `4×4` spatial-block grouping per map so cross-build duplicates and edge-adjacent tiles never leak between train and val.
3. **C# Canonical 5.333-yd (`±2.667 yd`) `WL*` Waterway Channel Reconstruction (US3):** Add cohesive `GuidedWaterwayPriorService.cs` and wire it into `GuidedTerrainFusionService.cs` to compute exact signed distance to `WL*` footprints and smoothly carve canonical `±2.667 yd` (`5.333 yd` bank-to-bed) waterway channels on both WDL-less and WDL-backed reconstructed tiles without altering `RealAdt`, verbatim donor, or dry WDL terrain.

## Technical Context

- **Languages / Runtimes:** C# (.NET 10, `WowViewer.Tool.MinimapLab`), Python 3.14 (`wow-viewer/data-harvester/.venv`, PyTorch + NumPy + Pillow)
- **Primary Dependencies:** `WowViewer.Core`, `WowViewer.Core.IO`, `SixLabors.ImageSharp`, `System.Text.Json`, `xUnit`, `pytest`, `ruff`
- **Storage:** Zero-copy JSON manifest (`coreset-manifest.json`) referencing existing factor-pack directories (no new datastores / no zarr)
- **Testing:** `dotnet build`/`dotnet test` (`Debug` + `Release`) on `WowViewer.Tool.MinimapLab.Tests`, `ruff check` + `pytest tests/minimap_lab`
- **Constraints:** No file > ~2,000 lines; no modifications to frozen files (`WorldScene.cs`, `ViewerApp.cs`, `MpqArchiveCatalog.cs`, `LkAdtWriter.cs`, `LkWdtWriter.cs`, `WdlWriter.cs`, `LkAdtReader.cs`, `AlphaWdtWriter.cs`); all data operations in C#, Python strictly for ML.

## Constitution / Governance Check

- **Library-first / C# data tooling:** PASS — all deduplication, brush clustering, curation, and waterway geometry live in C# `WowViewer.Tool.MinimapLab`.
- **File size budget (< ~2,000 lines):** PASS — new logic lives in dedicated `CoreSetCuratorService.cs` and `GuidedWaterwayPriorService.cs`; `GuidedTerrainFusionService.cs` stays ~1,860 lines.
- **Frozen files untouched:** PASS.
- **Operator-owned boundary respected:** PASS — operator executes real-corpus `curate-coreset`, GPU training, and live viewer verification.

## Project Structure

### Documentation (`wow-viewer/specs/327-coreset-curation-and-waterway-priors/`)

```text
wow-viewer/specs/327-coreset-curation-and-waterway-priors/
├── spec.md
├── plan.md
├── tasks.md
└── checklists/
    └── requirements.md
```

### Source Code Touched (Disjoint Parallel Slices)

- **Slice A (C# Curation + `curate-coreset`):**
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileCurationEvaluator.cs`
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/CoreSetCuratorService.cs` (new)
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs` (wire `curate-coreset` verb)
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/CoreSetCuratorTests.cs` (new)
- **Slice B (C# Canonical 5.333-yd `WL*` Waterway Prior):**
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/GuidedWaterwayPriorService.cs` (new)
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/GuidedTerrainFusionService.cs`
  - `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/GuidedTerrainFusionTests.cs`
- **Slice C (Python `--manifest` + Spatial-Block Default Splits):**
  - `wow-viewer/data-harvester/src/minimap_lab/dataset.py`
  - `wow-viewer/data-harvester/src/minimap_lab/stage1/dataset.py`
  - `wow-viewer/data-harvester/src/minimap_lab/stage1/trainer.py`
  - `wow-viewer/data-harvester/scripts/minimap_lab_stage1_train.py`
  - `wow-viewer/data-harvester/src/minimap_lab/stage3c/dataset.py`
  - `wow-viewer/data-harvester/src/minimap_lab/stage3c/trainer.py`
  - `wow-viewer/data-harvester/scripts/minimap_lab_stage3c_train.py`
  - `wow-viewer/data-harvester/tests/minimap_lab/test_dataset_and_losses.py`
  - `wow-viewer/data-harvester/tests/minimap_lab/test_stage1.py`
  - `wow-viewer/data-harvester/tests/minimap_lab/test_stage3c.py`

## Parallel Execution Strategy

Slices A, B, and C have **strictly disjoint file write scopes** and can run concurrently in three fresh subagents, followed by a single unified C# (`Debug` + `Release`) + Python (`ruff` + `pytest`) integration verification pass and clean git commit.
