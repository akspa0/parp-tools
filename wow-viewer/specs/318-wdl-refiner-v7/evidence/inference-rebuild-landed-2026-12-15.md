# Receipt — Spec 318 inference + rebuild integration (T017–T022)

**Date**: 2026-12-15
**Status**: pass at source/evidence level. No GPU training, no depth regeneration, no viewer proof.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v318/infer.py` | `build_dev_sample`, `infer_tile`, `infer_batch` — NPZ contract with `height_257`, `confidence_257`, `residual_257` + metadata |
| `data-harvester/scripts/v318_infer.py` | inference CLI (`--model`, `--height-index`, `--minimap-dir`, `--wdl-estimate`, `--out`, `--depth-dir`, `--apply`) |
| `data-harvester/tests/v318/test_infer.py` | 2 tests (sample shapes, NPZ contract write) |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` | new — `development-refiner-apply`: predicted height is the terrain, all 256 chunks, MCCV bake, named failures |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | dispatch case |
| `tests/WowViewer.Core.Tests/DevelopmentRefinerApplyTests.cs` | 3 tests (arg parsing, missing/unknown args) |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v318 -q` | 0 | `10 passed` |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_*` | 0 | `All checks passed!` |
| `dotnet build WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `0 Error(s)` |
| `dotnet test WowViewer.Core.Tests --filter FullyQualifiedName~DevelopmentRefinerApply` | 0 | `3 passed` |

## Design notes

- The predicted height field is the terrain; the Museum is never used as the base (research R6).
- `infer_tile` runs `validate_height_field` before writing; a failed gate raises a named error.
- The C# writer reads the predicted NPZ via `HeightNpzReader`, patches all 256 chunks via `MuseumPm4MapMerger.PatchTileTerrainFromHeight257`, bakes MCCV, and records `height_missing` / `base_missing` failures per tile.
- Depth prior is attached only when the operator supplies files; no regeneration.

## Honest limits

- The C# writer does not yet apply donor height/textures (US4, T023–T025).
- No real inference was run: the smoke model is 1 epoch on 4 samples and is not a usable model.
- No `adt validate` or determinism proof yet (T030).
- No viewer proof; the operator owns the visual verdict.
