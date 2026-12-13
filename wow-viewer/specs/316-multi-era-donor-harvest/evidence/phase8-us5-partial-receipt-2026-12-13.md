# Receipt — Spec 316 Phase 8 US5 (T037) and partial T035

**Date**: 2026-12-13 · **Scope**: complete-tile audit (T037), the C# plain-file Zarr v3
reader, and the archive→ADT transfer command (terrain + MCCV + MCLY). **MCAL alpha and
placements remain open**, as does T036.

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/completeness.py` | A2 complete-tile audit: terrain / MCCV / textures / placements groups, named missing fields |
| `data-harvester/scripts/v316_dataset.py` | `completeness` verb |
| `data-harvester/tests/v316/test_completeness.py` | 2 tests: terrain-only tile is incomplete; map counts |
| `src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs` | C# plain-file Zarr v3 reader (`DonorZarrArray`, `DonorArchiveReader`), no TensorStore binding |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveCompleteTileSupport.cs` | `donor-archive-complete-tile` command |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | `donor-archive-transfer` command: archive signals → `LkAdtWriter` ADT (terrain + MCCV + MCLY) |
| `data-harvester/src/harvester/v316/provenance.py` | PM4/MPRR provenance table (`pm4/<build>/provenance.parquet`) |
| `data-harvester/tests/v316/test_provenance.py` | 2 tests: upsert + missing table |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | 3 tests: chunk values, missing chunk zeros, absent kind |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `97 passed in 32.07s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py completeness --archive ... --rev-id ... --map MapA --tile 12_28` | 0 | `{"complete":false,"missing_groups":["mccv","textures","placements"],"fields":{"terrain":{"mcvt":"present","height_257":"missing"},...}}` |
| `dotnet test ... --filter "FullyQualifiedName~DonorArchiveReader"` | 0 | `Passed! - Failed: 0, Passed: 3, Skipped: 0, Total: 3` |
| `dotnet ... donor-archive-complete-tile --archive ... --rev-id ... --map MapA --tile 12_28` | 0 | `{"complete":false,"missing_groups":["mccv","textures","placements"],"fields":{"terrain":{"mcvt":"present",...}}}` |
| `dotnet ... donor-archive-transfer --archive ... --map MapA --tile 12_28 --out ...` | 0 | `{"bytes":308372,"chunks":256,"mccv":false,"mcly_layers":false,"validation":{"valid":true,"issues":[]}}` |
| `dotnet ... donor-archive-transfer` on an archive with `mccv_rgb` + `mcly_texture_ids` | 0 | `{"bytes":465044,"chunks":256,"mccv":true,"mcly_layers":true,"validation":{"valid":true,"issues":[]}}` |
| `uv run python scripts/v316_dataset.py pm4-provenance ...` | 0 | `{"map":"MapA","tile_x":12,"tile_y":28,"mprr_rows":12,"mprl_rows":4,"decode_status":"decoded"}` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T037 complete-tile audit | `test_terrain_only_tile_is_incomplete`: terrain present, MCCV/textures/placements missing, `complete=false`; `test_audit_map_counts`: 1 tile, 0 complete, 1 incomplete |
| A2 no terrain-only "complete" | the audit requires all four groups; a terrain-only tile is explicitly incomplete |
| Named missing fields | `fields` names every kind as `present`/`missing`; `missing_groups` names the groups |
| C# archive reader (T035 prerequisite) | `DonorArchiveReaderTests` 3/3: chunk values, missing chunk zeros, absent kind; `donor-archive-complete-tile` reads the real archive and reports the same groups |

## 4. Open tasks (not marked complete)

- **T035 — whole-tile transfer carries MCCV + MCLY/MCAL + MDDF/MODF.** The C# plain-file
  Zarr v3 reader is landed (`DonorArchiveReader.cs`, 3/3 tests), and `donor-archive-transfer`
  now builds a structurally valid ADT from archive signals carrying terrain + MCCV + MCLY
  (465,044 bytes, 256 chunks, `validation.valid=true`). **MCAL alpha encoding and
  MDDF/MODF placements remain open** because the ragged lanes are not stored yet.
- **T036 — PM4/MPRR terrain-recovery lane as donor source.** The provenance table is landed
  (`provenance.py`, `pm4-provenance` CLI, 2 tests). Wiring `Pm4TerrainRecoverySupport` to the
  archive and consuming the provenance rows is not implemented.
- **T037 gate for a real tile.** The audit is implemented and tested on synthetic data; a
  real reconstructed tile that byte-matches a donor reference is operator-owned.

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), T035/T036 (C# transfer + PM4 wiring),
the real-client ADT parity and Spec 315 gates, and every real-client G5 proof remain
operator-owned.
