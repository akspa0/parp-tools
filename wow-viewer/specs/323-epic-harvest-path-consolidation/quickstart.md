# Quickstart — Epic 323 Harvest Path Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [plan.md](plan.md)
**Verified against**: `DonorArchiveExportSupport.Run` (`--client-root`, `--build-id`, `--maps`,
`--tiles`, `--kinds`, `--source`, `--workers`, `--out-frames`, `--out-summary`) and
`scripts/v316_dataset.py` (`build`, `finalize`, `verify` subcommands).

## The single harvest path

```powershell
# 1. C# export: client MPQ -> D316 frames
#    --out-frames is the frame file (default '-' = stdout); --maps/--tiles bound the run.
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect -- donor-archive-export --client-root <client-root> --build-id 3_0_1_8303 --out-frames I:/parp/parp-tools/wow-viewer/output/tmp/donor316/export-3_0_1_8303.d316

# 2. Python build: D316 frames -> zarr (dry-run by default; --apply writes)
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v316_dataset.py build --archive ../output/zarr/donor-archive --build-id 3_0_1_8303 --frames ../output/tmp/donor316/export-3_0_1_8303.d316 --apply

# 3. Finalize + verify (both need --build-id / --rev-id)
uv run python scripts/v316_dataset.py finalize --archive ../output/zarr/donor-archive --build-id 3_0_1_8303 --rev-id <rev> --apply
uv run python scripts/v316_dataset.py verify --archive ../output/zarr/donor-archive --rev-id <rev>
```

## Tests

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run pytest tests/v316 -q
```

## Notes

- The client root is a runtime input; never hardcode a machine-local path.
- `donor-archive-export` writes D316 frames to `--out-frames` (default `-` = stdout); `--maps all|<csv>`
  and `--tiles x_y,...` bound the run; `--kinds required|all|<csv>` selects the signal set.
- `v316_dataset.py build` is dry-run by default; pass `--apply` to write. `finalize` requires
  `--build-id` and `--rev-id`; `verify` requires `--rev-id`.
- The legacy `harvest` NPZ/stream paths are deprecated; the deprecation notice names the
  replacement (`inspect donor-archive-export` → `v316_dataset.py build`) and the removal condition.
- The `mddf`/`modf` zarr gap is named, not silently dropped.
- The original tile's chunks predate the 3.0.1 tile by about 10 years; the native 64×64 paint
  (PAINT1) and the original chunk bytes are kept, not replaced by the downsampled zarr `alpha_256`.
- The viewer is unchanged.
