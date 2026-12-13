# Receipt — Spec 316 Phase 8 US5 (T037) and open T035/T036

**Date**: 2026-12-13 · **Scope**: complete-tile audit (T037) and the C# plain-file Zarr v3
reader that unblocks T035. **T035/T036 transfer wiring is not implemented** and is recorded
open below.

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/completeness.py` | A2 complete-tile audit: terrain / MCCV / textures / placements groups, named missing fields |
| `data-harvester/scripts/v316_dataset.py` | `completeness` verb |
| `data-harvester/tests/v316/test_completeness.py` | 2 tests: terrain-only tile is incomplete; map counts |
| `src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs` | C# plain-file Zarr v3 reader (`DonorZarrArray`, `DonorArchiveReader`), no TensorStore binding |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveCompleteTileSupport.cs` | `donor-archive-complete-tile` command |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | 3 tests: chunk values, missing chunk zeros, absent kind |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `97 passed in 32.07s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py completeness --archive ... --rev-id ... --map MapA --tile 12_28` | 0 | `{"complete":false,"missing_groups":["mccv","textures","placements"],"fields":{"terrain":{"mcvt":"present","height_257":"missing"},...}}` |
| `dotnet test ... --filter "FullyQualifiedName~DonorArchiveReader"` | 0 | `Passed! - Failed: 0, Passed: 3, Skipped: 0, Total: 3` |
| `dotnet ... donor-archive-complete-tile --archive ... --rev-id ... --map MapA --tile 12_28` | 0 | `{"complete":false,"missing_groups":["mccv","textures","placements"],"fields":{"terrain":{"mcvt":"present",...}}}` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T037 complete-tile audit | `test_terrain_only_tile_is_incomplete`: terrain present, MCCV/textures/placements missing, `complete=false`; `test_audit_map_counts`: 1 tile, 0 complete, 1 incomplete |
| A2 no terrain-only "complete" | the audit requires all four groups; a terrain-only tile is explicitly incomplete |
| Named missing fields | `fields` names every kind as `present`/`missing`; `missing_groups` names the groups |
| C# archive reader (T035 prerequisite) | `DonorArchiveReaderTests` 3/3: chunk values, missing chunk zeros, absent kind; `donor-archive-complete-tile` reads the real archive and reports the same groups |

## 4. Open tasks (not marked complete)

- **T035 — whole-tile transfer carries MCCV + MCLY/MCAL + MDDF/MODF.** The C# plain-file
  Zarr v3 reader is now landed (`DonorArchiveReader.cs`, 3/3 tests) and the completeness
  command consumes it. The transfer command that feeds the Spec 311 T042 donor-conversion /
  unified-merge pipeline from the archive is still not implemented.
- **T036 — PM4/MPRR terrain-recovery lane as donor source.** The C# `Pm4TerrainRecoverySupport`
  exists; wiring it to the archive and recording per-tile PM4 provenance is not implemented.
- **T037 gate for a real tile.** The audit is implemented and tested on synthetic data; a
  real reconstructed tile that byte-matches a donor reference is operator-owned.

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), T035/T036 (C# transfer + PM4 wiring),
the real-client ADT parity and Spec 315 gates, and every real-client G5 proof remain
operator-owned.
