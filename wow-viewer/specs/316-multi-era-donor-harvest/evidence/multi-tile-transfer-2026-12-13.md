# Receipt — Spec 316 multi-tile datastore-backed transfer, 2026-12-13

**Scope:** extend `donor-archive-transfer` from one `--tile`/`--out` pair to a
multi-tile `--tiles`/`--out-dir` batch, then prove it end to end on a **fresh
bounded real 3.3.5 archive** with two Kalimdor tiles. This is a structural,
real-data test only. It makes **no** viewer, visual, FPS, audio or client-load
claim. No alpha 0.5.3 data was converted to LK (binding directive in
[`handoff-2026-12-13-spec316-harvest.md`](../../../memory-bank/handoff-2026-12-13-spec316-harvest.md) §2);
the alpha archive `donor-archive-t054-alpha` was not touched.

**Client root (runtime configuration, not a source default):**
`H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`,
`--source mpq`.

**Fresh archive:** `wow-viewer/output/zarr/donor-archive-multitile-2026-12-13`,
rev `01M9Q1T2X2Z618MXHT8K6KT0GF` (build `3_3_5`, 2 tiles, 512 chunks).

**Output:** `wow-viewer/output/multitile-transfer-2026-12-13/` —
`Kalimdor_0_0.adt` and `Kalimdor_1_0.adt`, 421,324 bytes each (842,648 total).

## Files changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | Added `--tiles x_y,x_y,...` and `--out-dir <dir>`; pure `ParseArguments` with documented mutual exclusivity; extracted the per-tile body into reusable `TransferTile` returning `TileTransferResult`; `BuildBatchSummary` projects counts, bytes, elapsed, tiles/s and MB/s; single-tile summary shape/property order and exit codes preserved. 703 lines (limit ~2,000) |
| `tests/WowViewer.Core.Tests/DonorArchiveTransferBatchTests.cs` | New file, 7 tests: single/batch parse, mutual exclusion, malformed tokens, missing `--out-dir`, batch counts/bytes/throughput JSON, zero-elapsed divide guard. 149 lines |
| `specs/316-multi-era-donor-harvest/tasks.md` | Registered this bounded follow-on as T057 (dated amendment) |
| `memory-bank/progress.md` | Newest-first entry for this slice |

No `WorldScene` or `ViewerApp` member was added. `DonorArchiveReader` and the
archive format were not changed. No unrelated dirty file was staged or reset.

## Commands and exit status

All commands run from `I:/parp/parp-tools` unless a `cwd` is stated.

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)`, 390 pre-existing warnings |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorArchive"` | 0 | `Failed: 0, Passed: 31, Skipped: 0` (24 prior + 7 new) |
| `uv run python -m pytest tests/v316 -q` (cwd `wow-viewer/data-harvester`) | 0 | `142 passed in 57.01s` |
| `dotnet <tool.dll> donor-archive-transfer --archive wow-viewer/output/zarr/donor-archive-t054 --rev-id 01M9Q0N8TQ0VB67P45KDVG22P0 --map Kalimdor --tile 0_0 --out wow-viewer/output/tmp/multitile-backcompat/Kalimdor_0_0.adt` | 0 | Backward-compat check: `bytes 421324`, `chunks 256`, `mcly_layers true`, `liquid true`, `validation.valid true` — identical to the T054 receipt |
| `dotnet <tool.dll> donor-archive-export --client-root <real> --build-id 3_3_5 --maps Kalimdor --tiles 0_0,1_0 --kinds required --source mpq --out-frames wow-viewer/output/tmp/multitile-2026-12-13/export-3_3_5.d316 --out-summary wow-viewer/output/tmp/multitile-2026-12-13/export-summary.json` | 0 | `frames 3126`, `absent 20`, `kind_set required`, `wall_clock_s 1.132` |
| `uv run python scripts/v316_dataset.py build --archive ../output/zarr/donor-archive-multitile-2026-12-13 --build-id 3_3_5 --frames ../output/tmp/multitile-2026-12-13/export-3_3_5.d316 --apply` (cwd `wow-viewer/data-harvester`) | 0 | `rev_id 01M9Q1T2X2Z618MXHT8K6KT0GF`, `objects_written 3106`, `objects_failed 0`, `absent_recorded 20`, `tile_count 2` |
| `uv run python scripts/v316_dataset.py finalize --archive ../output/zarr/donor-archive-multitile-2026-12-13 --build-id 3_3_5 --rev-id 01M9Q1T2X2Z618MXHT8K6KT0GF --apply` | 0 | `state complete`, `objects_written 3106`, `objects_failed 0` |
| `uv run python scripts/v316_dataset.py verify --archive ../output/zarr/donor-archive-multitile-2026-12-13 --rev-id 01M9Q1T2X2Z618MXHT8K6KT0GF --no-source-reads` | 0 | `checked 3106`, `failures []`, `source_reads 0`, `ok true` |
| `dotnet <tool.dll> donor-archive-transfer --archive wow-viewer/output/zarr/donor-archive-multitile-2026-12-13 --rev-id 01M9Q1T2X2Z618MXHT8K6KT0GF --map Kalimdor --tiles 0_0,1_0 --out-dir wow-viewer/output/multitile-transfer-2026-12-13` | 0 | Batch summary below |
| `dotnet <tool.dll> adt validate --input wow-viewer/output/multitile-transfer-2026-12-13/Kalimdor_0_0.adt --verbose` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256` |
| `dotnet <tool.dll> adt validate --input wow-viewer/output/multitile-transfer-2026-12-13/Kalimdor_1_0.adt --verbose` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256` |
| `dotnet <tool.dll> donor-archive-transfer --archive a --rev-id r --map Kalimdor --tile 0_0 --out x.adt --tiles 1_0 --out-dir y` | 2 | Mutual-exclusion error names both forms and prints the documented usage |
| `dotnet <tool.dll> donor-archive-transfer --archive <fresh> --rev-id <rev> --map Kalimdor --tiles 0_0,9_9 --out-dir wow-viewer/output/tmp/multitile-failure-probe` | 0 | Both tiles structurally valid (9_9 is a valid blank ADT from the reader's zero-fill fallback); exit 0 is correct because every attempted tile was valid |

`<tool.dll>` = `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll`.

## Measured batch summary (real output)

```json
{"rev_id":"01M9Q1T2X2Z618MXHT8K6KT0GF","map":"Kalimdor","mode":"batch","tiles_attempted":2,"tiles_succeeded":2,"tiles_failed":0,"total_bytes":842648,"elapsed_ms":1172,"tiles_per_second":1.7064846416382253,"mb_per_second":0.6856755591903531,"tiles":[{"tile":"0_0","output":"wow-viewer/output/multitile-transfer-2026-12-13\\Kalimdor_0_0.adt","ok":true,"error":null,"bytes":421324,"chunks":256,"terrain_source":"archive","mccv":false,"mcly_layers":true,"mcal":false,"liquid":true,"placements":false,"texture_names":true,"model_names":0,"world_model_names":0,"mddf":0,"modf":0,"pm4":null,"validation":{"valid":true,"issues":[]},"elapsed_ms":602},{"tile":"1_0","output":"wow-viewer/output/multitile-transfer-2026-12-13\\Kalimdor_1_0.adt","ok":true,"error":null,"bytes":421324,"chunks":256,"terrain_source":"archive","mccv":false,"mcly_layers":true,"mcal":false,"liquid":true,"placements":false,"texture_names":true,"model_names":0,"world_model_names":0,"mddf":0,"modf":0,"pm4":null,"validation":{"valid":true,"issues":[]},"elapsed_ms":565}]}
```

Throughput is measured wall-clock for the two-tile batch, including archive
reads, ADT build, file writes and structural validation: **1.706 tiles/s** and
**0.686 MB/s** (842,648 bytes / 1,172 ms). Per-tile build times were 602 ms and
565 ms. These are single-run numbers on this machine, not a benchmark claim.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| `--tiles` + `--out-dir` added; interaction documented | `ParseArguments` returns a mutual-exclusion error (exit 2) naming both forms; usage text lists both forms and states "mutually exclusive"; unit test `SingleAndBatchFormsAreMutuallyExclusive` |
| Single `--tile`/`--out` path byte-for-byte backward compatible | Backward-compat run on `donor-archive-t054` produced the same summary property order and values as the T054 receipt (`bytes 421324`, `chunks 256`, `validation.valid true`); exit 0; `RunSingle` keeps the original anonymous-object literal |
| Per-tile body refactored into a reusable method | `TransferTile` is the single build/write/validate path for both forms; returns `TileTransferResult` with bytes, chunks, validation, signal flags and elapsed ms |
| Per-tile structural validation | Both batch tiles report `validation.valid true`, `issues []`; independent `adt validate` on each file reports `FAILED=0`, `chunks=268 odd=0 mcnk=256` |
| Batch summary fields | Real JSON has `tiles_attempted 2`, `tiles_succeeded 2`, `tiles_failed 0`, `total_bytes 842648`, `elapsed_ms 1172`, `tiles_per_second 1.706…`, `mb_per_second 0.685…` and a 2-element `tiles` array |
| Exit 0 only when every attempted tile is valid | `RunBatch` returns 0 only when `results.All(r => r.Ok && r.Valid)`; unit test `BatchSummaryReportsCountsBytesAndThroughput` covers a failed tile counted in `tiles_failed` with its error surfaced |
| Fresh real archive, ≥2 3.3.5 tiles | Export `tiles 2`, `frames 3126`; build `tile_count 2`, `objects_written 3106 / failed 0`; finalize `state complete`; verify `checked 3106`, `source_reads 0`, `ok true` |
| Focused unit tests | `dotnet test … --filter "FullyQualifiedName~DonorArchive"` → `Failed: 0, Passed: 31` (7 new) |
| Python regression suite | `uv run python -m pytest tests/v316 -q` → `142 passed` |
| Build clean | `dotnet build wow-viewer/WowViewer.slnx -c Debug` → `0 Error(s)` |
| No god-class / file-size regression | No `WorldScene`/`ViewerApp` member added; transfer support 703 lines, tests 149 lines |
| Alpha stays native | Only build `3_3_5` was exported/transferred; no alpha revision was read or converted |

## Independent verification (primary agent)

Re-ran the checks outside the implementing context:

| Command | Exit | Result |
|---|---|---|
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorArchive"` | 0 | `Failed: 0, Passed: 31, Skipped: 0` |
| `uv run python -m pytest tests/v316 -q` (cwd `wow-viewer/data-harvester`) | 0 | `142 passed in 57.39s` |
| `dotnet <tool.dll> adt validate wow-viewer/output/multitile-transfer-2026-12-13/Kalimdor_0_0.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256` |
| `dotnet <tool.dll> adt validate wow-viewer/output/multitile-transfer-2026-12-13/Kalimdor_1_0.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256` |
| `dotnet <tool.dll> donor-archive-transfer --archive .../donor-archive-multitile-2026-12-13 --rev-id 01M9Q1T2X2Z618MXHT8K6KT0GF --map Kalimdor --tiles 0_0,1_0 --out-dir .../output/tmp/multitile-verify` | 0 | `tiles_attempted 2`, `tiles_succeeded 2`, `tiles_failed 0`, `total_bytes 842648`, `elapsed_ms 1191`, `tiles_per_second 1.679`, `mb_per_second 0.675`; both tiles `validation.valid true` |

The second batch run reproduces the counts and bytes; throughput differs slightly
(1.679 vs 1.706 tiles/s), consistent with the single-run caveat above.

## Delegation note

AGENTS.md §2 prefers `openrouter/deepseek/deepseek-v4.1-flash-1017` at high
reasoning for long-horizon work. This harness exposes no sub-agent tool with
model pinning, so the preferred delegate was **unavailable**; the fallback was
the primary agent in `code` mode (`tencent/hy4-flash`). The work was decomposed
into bounded steps (parse/CLI refactor, tests, real harvest, validation,
receipt) with file-based verification after each, as §2 requires.

## Open / operator-owned

- T016 full seven-revision harvest, GPU jobs, long artwork runs and real-client
  viewer load / visual proof remain operator-owned.
- `mccv`, `mcal`, placements and authored `minimap_rgb` are recorded absent on
  these two Kalimdor tiles (fail-closed, not fabricated); no claim is made about
  them.
- No runtime, visual, FPS, audio or client-load claim is made by this receipt.
