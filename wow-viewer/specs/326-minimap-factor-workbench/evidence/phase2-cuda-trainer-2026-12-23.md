# Spec 326 Phase 2 Receipt — Greenfield CUDA Trainer & Stage 2 Intrinsic Decomposer (2026-12-23)

## Scope

Phase 2 (`T009`–`T010`): clean, standalone PyTorch CUDA training package under `wow-viewer/data-harvester/src/minimap_lab/` with zero imports from legacy `harvester.*` (`v50`/`v60`/`v318`/`v316`), matching the exact C# `FactorExportWriter` PNG + NumPy v1.0 `.npy` + `meta.json` contract.

## Files Created

- `wow-viewer/data-harvester/src/minimap_lab/__init__.py`
- `wow-viewer/data-harvester/src/minimap_lab/dataset.py`
- `wow-viewer/data-harvester/src/minimap_lab/model.py`
- `wow-viewer/data-harvester/src/minimap_lab/losses.py`
- `wow-viewer/data-harvester/src/minimap_lab/metrics.py`
- `wow-viewer/data-harvester/src/minimap_lab/visuals.py`
- `wow-viewer/data-harvester/src/minimap_lab/checkpoint.py`
- `wow-viewer/data-harvester/src/minimap_lab/trainer.py`
- `wow-viewer/data-harvester/scripts/minimap_lab_train.py`
- `wow-viewer/data-harvester/tests/minimap_lab/test_dataset_and_losses.py`
- `wow-viewer/data-harvester/tests/minimap_lab/test_trainer_checkpoint_resume.py`

## Exact Commands & Exit Status

Working directory: `I:/parp/parp-tools/wow-viewer/data-harvester`

| Command | Exit Code | Result |
|---|---:|---|
| `.venv/Scripts/pytest.exe tests/minimap_lab -v` | `0` | `5 passed in 10.71s` (0 warnings) |
| `.venv/Scripts/ruff.exe check src/minimap_lab scripts/minimap_lab_train.py tests/minimap_lab` | `0` | `All checks passed!` |
| `.venv/Scripts/python.exe scripts/minimap_lab_train.py --help` | `0` | Prints all training/resume/eval/overfit CLI flags cleanly |

## Criterion → Evidence Table

| Criterion | Evidence |
|---|---|
| Zero imports from legacy `harvester.*` | Verified 0 occurrences of `harvester` across `src/minimap_lab/`, `scripts/minimap_lab_train.py`, and `tests/minimap_lab/`. |
| Exact C# `FactorExportWriter` contract + no directional-shading D4 bug | `test_dataset_discovery_shapes_and_deterministic_split` passes; `FactorTileDataset` uses zero D4 flips/rotations and pixel-center bilinear downsample for `(257, 257, 3)` `n_mcnr.npy` → `(256, 256, 3)`. |
| Intrinsic multi-head U-Net (`albedo`, `shade`, upper-hemisphere unit `normal`) + physics consistency losses | `test_model_forward_output_ranges` and `test_losses_near_zero_on_exact_ground_truth` pass. |
| Atomic checkpointing (`last.pt`, `best.pt`, `epoch_NNNN.pt`), full `--resume` with extended `--epochs`, `--eval-only`, and 8-panel validation contact sheets | `test_train_resume_and_eval_only_end_to_end` passes (trains 2 epochs, resumes to epoch 4 with continuous `global_step` and deduplicated `metrics.jsonl`, runs `--eval-only` writing `eval_metrics.json` + `eval_contact_sheet.png`). |
| Built-in `--overfit-n` sanity gate | `test_overfit_sanity_converges` passes (monotonic loss drop on 2 synthetic tiles). |

## Open / Operator-Owned Proof

- **T011 (Operator-owned GPU/CUDA run)**: Real CUDA execution (`--device cuda`), `--overfit-n 4` sanity run, and bounded Stage 2 training + visual contact sheet review on real exported 3.3.5 / 0.5.3 / 3.0.1 factor packs. CPU unit tests do not prove real CUDA throughput or real-terrain generalization.

---

## Amendment A4 Receipt (`T010b` — CUDA Resume RNG Fix, EMA Warmup, and Ocean/Whiteplate/Flat Tile Curation, 2026-12-23)

### Files Created / Modified
- Created: `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileCurationEvaluator.cs`
- Modified: `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/FactorExportWriter.cs`, `Program.cs`, `WowViewer.Tool.MinimapLab.Tests/FactorExportTests.cs`
- Modified: `wow-viewer/data-harvester/src/minimap_lab/checkpoint.py`, `dataset.py`, `trainer.py`, `scripts/minimap_lab_train.py`, `tests/minimap_lab/test_dataset_and_losses.py`, `tests/minimap_lab/test_trainer_checkpoint_resume.py`

### Exact Commands & Exit Status
| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --logger "console;verbosity=detailed"` | `0` | `Total tests: 37, Passed: 37` (2.51 s) |
| `.\.venv\Scripts\ruff.exe check src/minimap_lab scripts/minimap_lab_train.py tests/minimap_lab` | `0` | `All checks passed!` |
| `.\.venv\Scripts\pytest.exe tests/minimap_lab -v` | `0` | `7 passed in 19.05s` |
| Read-only `discover_tiles` curation dry-run on `output/minimap-lab/factors-301` | `0` | `{'total': 64, 'kept': 12, 'dropped': 52, 'ocean': 52, 'whiteplate': 0, 'flat': 27}` |
