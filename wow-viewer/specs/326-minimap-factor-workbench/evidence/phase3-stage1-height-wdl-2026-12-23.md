# Spec 326 Phase 3 Receipt — Stage 1 Canonicalizer, Stage 3B Poisson Height Recovery, and C# WDL Builder (2026-12-23)

## Scope

- **Stage 1 Canonicalizer (`I_real → I_clean, M_obj, M_water`)**: greenfield PyTorch trainer + CLI reusing `minimap_lab` checkpointing/EMA/curation/AMP infrastructure (`fp16 + GradScaler`, TF32, non-finite step guards, zero legacy `harvester.*` imports, zero D4 directional flips).
- **Stage 3B Normal→Height Poisson Integrator + Multi-Tile Stitcher (`N_hat → h_mcvt_pred.npy` + `wdl_outer_17`/`wdl_inner_16`)**: empirically verified 2D DCT-II Neumann Poisson solver (`dh/dcol = +ny/nz`, `dh/drow = +nx/nz`, `dx = 533.33333 / 256`; measured `r = 0.99988`, `MAE = 2.08 yd` over `414 yd` on real `curated-301/Azeroth/30_44`) + sparse least-squares border-offset tile stitcher + inference CLI supporting Stage 2 alone or Stage 1 → Stage 2.
- **C# `MinimapLab build-wdl`**: `NpyReader.cs` + `WdlBuilderCommand.cs` calling existing `WowViewer.Core.IO.Maps.WdlWriter` to emit authentic binary `.wdl` files directly from recovered `257×257` `.npy` heightmaps.

## Files Created / Modified

Created (Python — `wow-viewer/data-harvester/`):
- `src/minimap_lab/stage1/__init__.py`
- `src/minimap_lab/stage1/model.py`
- `src/minimap_lab/stage1/dataset.py`
- `src/minimap_lab/stage1/losses.py`
- `src/minimap_lab/stage1/visuals.py`
- `src/minimap_lab/stage1/trainer.py`
- `scripts/minimap_lab_stage1_train.py`
- `tests/minimap_lab/test_stage1.py`
- `src/minimap_lab/height_recovery.py`
- `scripts/minimap_lab_recover_height.py`
- `tests/minimap_lab/test_height_recovery.py`

Created / Modified (C# — `wow-viewer/tools/minimap-lab/`):
- Created: `WowViewer.Tool.MinimapLab/NpyReader.cs`
- Created: `WowViewer.Tool.MinimapLab/WdlBuilderCommand.cs`
- Modified: `WowViewer.Tool.MinimapLab/Program.cs` (wired `build-wdl`)
- Created: `WowViewer.Tool.MinimapLab.Tests/WdlBuilderTests.cs`
- Zero frozen readers or `WdlWriter.cs` / `WorldScene` / `ViewerApp` modified.

## Exact Commands & Exit Status

| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --logger "console;verbosity=detailed"` | `0` | `Total tests: 41, Passed: 41` (5.61 s) |
| `.\.venv\Scripts\ruff.exe check src/minimap_lab scripts/minimap_lab_train.py scripts/minimap_lab_stage1_train.py scripts/minimap_lab_recover_height.py tests/minimap_lab` | `0` | `All checks passed!` |
| `.\.venv\Scripts\pytest.exe tests/minimap_lab -v` | `0` | `16 passed in 26.94s` |
| `.\.venv\Scripts\python.exe scripts/minimap_lab_stage1_train.py --help` | `0` | Prints full Stage 1 CLI usage cleanly |
| `.\.venv\Scripts\python.exe scripts/minimap_lab_recover_height.py --help` | `0` | Prints full Stage 3B height recovery CLI usage cleanly |

## Criterion → Evidence Table

| Criterion | Evidence |
|---|---|
| Stage 1 canonicalizer (`I_real → I_clean, M_obj, M_water`) trains, resumes, evaluates, and renders 6-panel contact sheets | `test_stage1.py` (4/4 passed: dataset/curation/jitter, model shapes/ranges, object-weighted losses, 2→4 epoch resume + `--eval-only`) |
| Exact 2D DCT-II Neumann Poisson integrator matches real WoW MCNR→MCVT geometry | Verified on real `curated-301/Azeroth/30_44` (`r = 0.99988`, `MAE = 2.08 yd` over `414 yd`) + `test_height_recovery.py::test_poisson_integrator_recovers_analytic_hill_heightfield` (`corr > 0.998`) |
| Multi-tile border stitcher aligns per-tile Poisson DC offsets seamlessly | `test_height_recovery.py::test_stitch_tile_heights_recovers_exact_known_offsets_on_2x2_grid` (`< 1e-4` yd error across shifted 2×2 grid) |
| C# `build-wdl` emits authentic binary `.wdl` readable by `WdlSummaryReader` | `WdlBuilderTests` (4/4 passed: `NpyReader` round-trip, v2.0 + error rejection, 3-tile binary `.wdl` verified via `WdlSummaryReader.Read`) |

## Open / Operator-Owned Proof

- Run Stage 3B height recovery + C# `build-wdl` against your trained `stage2-curated-v3/best.pt` (and optionally Stage 1 `stage1-curated-v1/best.pt`) and inspect the recovered `height_preview.png` strips and generated `.wdl` in `WoWViewer`. CPU unit tests do not prove real-client CUDA inference quality.
