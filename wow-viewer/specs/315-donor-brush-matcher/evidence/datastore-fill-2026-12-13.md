# Receipt — 2026-12-13 · Spec 315 T022/T023/T027 `brush-fill --from-datastore`

**Scope:** close the last agent-implementable datastore-backed map-regeneration gap. Fill only
`absent` ledger cells from the working Spec 316 archive through `DonorArchiveReader` (gzip Zarr v3
plain-file reader). The obsolete Blosc+Zstd `ZarrTileDatasetLoader.LoadTile` is **not** used.

**Delegation note (AGENTS.md §2):** the preferred delegate model
`openrouter/deepseek/deepseek-v4.1-flash-1017` was not available in this harness; the work ran in
the primary `tencent/hy4-flash` code context in bounded slices (reader → CLI → tests → bounded real
run → receipt). No operator-owned run was attempted.

## Files changed

- `tools/inspect/WowViewer.Tool.Inspect/DonorBrushFillSupport.cs` (new, 662 lines) — `brush-fill`
  CLI, archive index/resolve, fail-closed absent-with-reason guard, provenance and report.
- `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs` — the three existing gates
  (`RunValidateGate`, `RunMcvtGate`, `RunDeterminismGate`) made `internal` for reuse; determinism
  now compares exactly the map files the current run produced (stale output files no longer fail it).
- `tools/inspect/WowViewer.Tool.Inspect/Program.cs` — registered `brush-fill`.
- `tests/WowViewer.Core.Tests/DonorBrushFillTests.cs` (new) — 7 focused tests.

## Inputs

| Item | Value |
|---|---|
| Archive | `wow-viewer/output/zarr/donor-archive-multitile-2026-12-13` |
| Revision | `01M9Q1T2X2Z618MXHT8K6KT0GF` (`COMPLETE.json`: state `complete`, 2 tiles, 3,106 objects written, 20 absent-with-reason records, `source_reads 0`) |
| Donor map | `Kalimdor` (3.3.5), tiles `0_0`, `1_0` |
| Ledger | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json` (382,976 rows) |
| Base ADTs | `wow-viewer/output/exports/world/maps/development` (`development.wdl` + `development_0_0.adt`, `development_1_0.adt`) |
| Selected target tiles | `0_0`, `1_0` (512 ledger rows, 126 `absent`) |

## Commands and exit codes

All commands run from `i:/parp/parp-tools`; PowerShell 7 compatible equivalents use backtick
continuations. Logs are under `wow-viewer/output/tmp/`.

| # | Command | Exit |
|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 — `Build succeeded. 0 Error(s)` |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorBrushFill"` | 0 — `Passed! Failed: 0, Passed: 7, Skipped: 0, Total: 7` |
| 3 | `cd wow-viewer/data-harvester && uv run python -m pytest tests/v316 -q` | 0 — `142 passed in 59.03s` |
| 4 | `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- donor-archive-transfer --archive <archive> --rev-id <rev> --map Kalimdor --tiles 0_0,1_0 --out-dir wow-viewer/output/tmp/brush-fill-file-donors` | 0 — 2/2 tiles, 842,648 bytes, validation 2/2 |
| 5 | `dotnet run --project ... -- brush-fill --ledger <ledger> --base <base> --out wow-viewer/output/exports/donor-brush-matcher/datastore-fill-2026-12-13-final --from-datastore <archive> --rev-id <rev> --map Kalimdor --tiles 0_0,1_0 --same-tile` | 0 — gates pass |
| 6 | `dotnet run --project ... -- brush-fill --ledger <ledger> --base <base> --out wow-viewer/output/exports/donor-brush-matcher/datastore-fill-2026-12-13-file-final --file-fallback wow-viewer/output/tmp/brush-fill-file-donors --map Kalimdor --tiles 0_0,1_0` | 0 — gates pass |

## Real run — datastore path (command 5)

```
brush-fill: source=datastore rows=512 absent=126 filled=126 unresolved=0 written=126 skipped=0 conflicts=0 provenance=corpus-fill
  validate: files=2 passed=2 failed=0 ok=True
  mcvt: files=2 nonFinite=0 innerZero=40 newInnerZero=16 wildSpans=165 spikeTiles=0 ok=True
  determinism: files=4 identical=4 ok=True
  elapsedMs=600 chunksPerSecond=210.00
```

Per-tile counts from `fill-provenance.csv`:

| Target tile | Filled rows | Donor tile | Provenance |
|---|---|---|---|
| `0_0` | 96 | `Kalimdor_0_0` | `corpus-fill` (126/126 rows) |
| `1_0` | 30 | `Kalimdor_1_0` | `corpus-fill` |

Every provenance row carries `provenance=corpus-fill`; sample:
`0_0,3,0,corpus-fill,Kalimdor,0_0,3,0,Identity,1,0,0`.

`newInnerZero=16` is reported by the existing brush-apply MCVT gate but is not a gate failure:
the gate fails on non-finite heights or the >50%-wild spike signature, and a flat donor bowl is a
legitimate cross-era result. This matches the pre-existing gate semantics; no gate rule was changed.

## Throughput vs the file path (T027)

Both runs filled the same 126 cells from the same two donor tiles; the file path used loose ADTs
exported from the archive by command 4 (no MPQ reads).

| Path | Elapsed | Filled chunks | Chunks/s | Relative |
|---|---|---|---|---|
| `--from-datastore` (gzip Zarr v3, `DonorArchiveReader`) | 600 ms | 126 | 210.00 | 1.00× |
| `--file-fallback` (loose ADT, `LkAdtReader`) | 316 ms | 126 | 398.73 | 1.90× |

The file path is faster on this two-tile slice because it reads each whole donor ADT once and
caches it, while the datastore path opens/decompresses per-chunk gzip frames. This is a bounded
measurement, not a full-corpus benchmark; no extrapolation is claimed.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| T022 `brush-fill` CLI resolves `absent` cells through `DonorArchiveReader` | Command 5; `brush-fill-report.json` `source=datastore`, `revId=01M9Q1T2X2Z618MXHT8K6KT0GF`, `filled=126` |
| Only `absent` cells filled | `rows=512 absent=126 filled=126`; test `ExecuteLeavesNonAbsentRowsUnfilled` (resolver called once for 3 rows, 1 absent) |
| Every filled row labelled `corpus-fill` | `fill-provenance.csv` 126 data rows, all `corpus-fill`; report `provenanceLevel=corpus-fill`; test `ExecuteLabelsEveryFilledRowWithCorpusFill` |
| Never fabricate where archive records absent-with-reason | `AssertNoAbsentReason` checks `COMPLETE.json.unavailable_signals` and `manifest/verification-report.json.kinds` for `mcvt`/`base_height`/`wdl_*`; tests `AssertNoAbsentReasonFailsClosedOnRecordedReason` and `AssertNoAbsentReasonAcceptsACompleteRevision`. The real revision has 0 absent frames for all four required kinds. |
| Reuse brush-apply gates | `validate 2/2`, `mcvt ok=True nonFinite=0`, `determinism 4/4`; test `ExecuteReportsBrushApplyGates` |
| T023 focused tests green | Command 2: 7/7 passed |
| T027 end-to-end + throughput | Commands 5–6; table above |
| Spec 316 regression suite green | Command 3: 142/142 passed |
| No alpha→LK conversion | No conversion code touched; archive revision is native 3.3.5 LK signals only |

## Boundaries

- Bounded real-data test only. No visual, FPS, audio, GPU or real-client/viewer claim is made.
- No `DonorArchiveReader` semantics or archive format change; no new `WorldScene`/`ViewerApp`
  members; no source file above ~2,000 lines (`DonorBrushFillSupport.cs` is 666 lines).
- All generated files are under `wow-viewer/output/`; the receipt is under the spec evidence dir.
- Operator-owned work (full harvest, GPU jobs, long captures, G5 viewer proof) was not run.
