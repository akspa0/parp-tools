# Receipt — Spec 316 Phase 3 US1 (T011–T014)

**Date**: 2026-12-12 · **Scope**: exporter inventory, C# `donor-archive-export` wiring,
resume/publication ledgers, per-harvest verification report. **T015/T016 remain
operator-owned runs and were not executed.**

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/inventory.py` | loose-root inventory: maps, WDT, root/split ADT, WDL, minimap, PM4; absent-with-reason rows; Parquet ledger |
| `data-harvester/src/harvester/v316/verify.py` | `summarize_verification` (per-kind verified/rejected/absent with named reasons) |
| `data-harvester/src/harvester/v316/store.py` | `manifest/sources.parquet`, `tiles.parquet`, `chunks.parquet`, `verification-report.json/.parquet`; resume reconstructs rows/counters |
| `data-harvester/tests/v316/test_inventory.py` | inventory tests (5) |
| `data-harvester/tests/v316/test_store.py` | resume, second-pass-zero, manifest-ledger tests |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs` | `donor-archive-export` command: LK/Cata via `LkAdtReader`, alpha via `AlphaWdtReader`, WDL via `WdlSummaryReader`, D316 frame writer |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | registers `donor-archive-export` |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `65 passed in 5.40s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded.` |
| `dotnet .../WowViewer.Tool.Inspect.dll adt validate --input .../TestMap_12_28.adt` | 0 | `passed=1 FAILED=0`, `chunks=259` |
| `dotnet .../WowViewer.Tool.Inspect.dll donor-archive-export ...` | 0 | `frames=771`, `by_kind={mcvt:256,mcnr:256,mcsh:256,mcnk_flags_16:1,hole_mask_16:1,mcly_texture_ids:1}`, `absent=512` |
| `uv run python scripts/v316_dataset.py build ... --apply` | 0 | `frames_read=771`, `objects_written=259`, `absent_recorded=512`, `chunk_count=256` |
| `uv run python scripts/v316_dataset.py finalize ... --apply` | 0 | `state=complete`, `objects_written=259`, `unavailable_signals=[mcnr:mcnr_size_0, mcsh:mcsh_missing]` |
| `uv run python scripts/v316_dataset.py verify ... --no-source-reads` | 0 | `{"checked":259,"failures":[],"ok":true,"source_reads":0}` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T011 inventory enumerates every map/WDT/ADT/WDL/minimap and records absent-with-reason | `test_inventory.py` 5/5: present `wdt/wdl/adt_root/adt_tex0/minimap`, absent `adt_root:root_missing`, map-level `wdt_missing/wdl_missing/minimap_missing`; Parquet round-trip |
| T012 C# exporter wires the frozen readers to D316 for three era families | `DonorArchiveExportSupport.cs`; LK run above emitted 256 `mcvt` + 3 tile-level frames from a real `LkAdtReader` decode; alpha path uses `AlphaWdtReader.TryReadTile`; Cata path uses `LkAdtReader` with `_tex0`/`_obj0` companions |
| T013 resume/publication | `test_resume_preserves_counts_and_rows` (reopen staging → 1 row/1 count, re-write skipped, finalize 1/1); `test_second_pass_rewrites_zero` (1 written, 1 skipped); atomic temp+replace writes in `store.py` |
| T014 per-harvest verification report | `test_manifest_ledgers_and_verification_report`: `sources/tiles/chunks.parquet` + `verification-report.json/.parquet`; report `mcvt.verified=1`, `height_257.verified=1`, `totals.rejected=0`; CLI finalize wrote `unavailable_signals` with named reasons |
| FR03 accounting | exporter `frames=771` = 256 mcvt + 256 mcnr + 256 mcsh + 3 tile-level; store `objects_written=259` + `absent_recorded=512` = 771 |
| FR09 seam | C# process wrote frames only; Python process read frames only; `verify --no-source-reads` reports `source_reads=0` |

## 4. Deviations and dated notes

- **Alpha tiles are read from the WDT container.** `AlphaWdtReader.TryReadTile(wdtBytes, x, y, …)`
  is the frozen alpha path; the exporter passes the map WDT bytes. A missing alpha tile records
  `alpha_tile_missing`.
- **`mcnr`/`mcsh` absent on the synthetic fixture.** The fixture carries MCVT only, so the
  exporter emitted 256 `mcnr` absent frames (`mcnr_size_0`) and 256 `mcsh` absent frames
  (`mcsh_missing`). This is the intended fail-closed behaviour, not a decode failure.
- **`alpha_256` and `minimap_rgb` are not wired yet.** Alpha `alpha_256` is available from
  `AlphaTileData.McalAlphaPack` and is emitted; `minimap_rgb` needs the BLP decode lane and is
  deferred to the texture/minimap phase. No minimap frame is emitted, so the store records no
  minimap signal rather than a zero-filled one.
- **Raw custody frames are emitted but not stored yet.** `raw_adt`/`raw_wdl`/`raw_wdt` are
  `blob` kinds; the Phase 1/2 store marks them `structural.kind` absent. They are emitted only
  with `--kinds all` and land in Phase 3/4 when blob storage is enabled.
- **`--workers` is accepted and recorded but the exporter is single-threaded.** The frame writer
  is one mutex-equivalent stream; parallel decode is a later optimization (research R5).

## 5. Operator-owned work still open

T015 (bounded real 0.5.3 run), T016 (full seven-revision harvest), T024 (GPU fine-tune), and
every real-client G5 proof remain operator-owned. This receipt proves the Phase 3 machinery on a
synthetic loose root and the C#→Python seam only.
