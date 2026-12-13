# Quickstart: 316 — Multi-era donor harvest

**Date**: 2026-12-12 · **Audience**: operator · **Shell**: PowerShell 7 · **Cwd discipline**: Python
commands run from `wow-viewer/data-harvester/` under `uv` (AGENTS §5); C# commands run from the
repository root. Paths are workspace-relative (`i:/parp/parp-tools`).

**Write containment**: everything lands under `wow-viewer/output/` and
`specs/316-multi-era-donor-harvest/evidence/`. Nothing is written to a desktop, a drive root or OS
temp.

**Dry-run by default**: every mutating verb accepts `--dry-run` and every command below is shown in
its dry-run form first. Agent-side validation always uses `--dry-run` or `--limit-tiles`; full runs
are operator-owned.

Prerequisites: the implementation tasks of the later `tasks.md` pass are complete (the
`harvester.donor_archive` package, the `donor-archive-export` C# verb, and the plain-file Zarr reader
exist).

---

## 0. Environment pre-flight (measured, recorded)

```powershell
cd i:/parp/parp-tools/wow-viewer/data-harvester
uv run python -c "import importlib.metadata as m, tensorstore, zarr, numpy, pyarrow; print('tensorstore', m.version('tensorstore'), '| zarr', m.version('zarr'), '| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__)"
uv run python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
```

Record the printed versions in the receipt. `tensorstore` must import — it is the only write path
(FR09). If it does not, the harvest is **BLOCKED**; no substitute store is used.

```powershell
cd i:/parp/parp-tools
dotnet build wow-viewer/WowViewer.slnx -c Debug
```

## 1. Declare the client roots (runtime configuration, never source defaults)

```powershell
$clients = @{
  '0_5_3_3368' = '<configured-client-root>/0.5.3'
  '2_0_1_xxxxx' = '<configured-client-root>/2.0.1'
  '3_0_1_8303' = '<configured-client-root>/3.0.1.8303'
  '3_0_1_8334' = '<configured-client-root>/3.0.1.8334'
  '3_0_1_8391' = '<configured-client-root>/3.0.1.8391'
  '3_3_5_12340' = '<configured-client-root>/3.3.5'
  '4_0_1_xxxxx' = '<configured-client-root>/4.0.1'
}
```

Seven revisions, because the three 3.0.1 beta builds differ in map content (FR01). The exact patch
identity of each root is recorded per harvest in the revision metadata — it is never hardcoded.

## 2. Dry-run one build (agent-safe, writes nothing)

```powershell
cd i:/parp/parp-tools
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  donor-archive-export `
  --client-root $clients['3_0_1_8303'] `
  --build-id 3_0_1_8303 `
  --maps all --kinds all --workers 8 --out-frames - `
  --out-summary wow-viewer/output/tmp/donor316/export-3_0_1_8303.json `
| (cd wow-viewer/data-harvester; uv run python -m harvester.donor_archive ingest `
    --from-stdin `
    --archive ../output/zarr/donor-archive `
    --build-id 3_0_1_8303 `
    --dry-run `
    --out-summary ../output/tmp/donor316/ingest-dryrun-3_0_1_8303.json)
```

Expected: `objects_written` reported as *would-write*, `objects_skipped_unchanged` as *would-skip*,
zero bytes on disk. Record both summary JSONs.

## 3. Harvest one build (operator-owned run)

```powershell
cd i:/parp/parp-tools
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  donor-archive-export `
  --client-root $clients['3_0_1_8303'] `
  --build-id 3_0_1_8303 `
  --maps all --kinds all --workers 8 --out-frames - `
  --out-summary wow-viewer/output/tmp/donor316/export-3_0_1_8303.json `
| (cd wow-viewer/data-harvester; uv run python -m harvester.donor_archive ingest `
    --from-stdin `
    --archive ../output/zarr/donor-archive `
    --build-id 3_0_1_8303 `
    --out-summary ../output/tmp/donor316/ingest-3_0_1_8303.json)
```

The revision stays `state=staging` until step 5. Record `wall_clock_s` from both summaries.

## 4. Resume after an interruption

Re-run the same command. The writer reuses the staging revision and skips every chunk already
recorded `complete` in `manifest/chunks.parquet`:

```powershell
# verify the resume is a no-op for completed work
cd i:/parp/parp-tools/wow-viewer/data-harvester
uv run python -m harvester.donor_archive ingest `
  --from-stdin `
  --archive ../output/zarr/donor-archive `
  --build-id 3_0_1_8303 `
  --dry-run `
  --out-summary ../output/tmp/donor316/ingest-resume-3_0_1_8303.json
```

Expected: `objects_written ≈ 0` for the tiles completed before the kill. A non-zero count is a resume
defect and must be reported, not explained away.

## 5. Finalize the revision (publish)

```powershell
uv run python -m harvester.donor_archive finalize `
  --archive ../output/zarr/donor-archive `
  --build-id 3_0_1_8303 `
  --out-summary ../output/tmp/donor316/finalize-3_0_1_8303.json
```

Writes `COMPLETE.json` and the `catalog.parquet` row, flipping `state=complete`. Consumers refuse a
`staging` revision (exit 1). Repeat steps 2–5 for each of the seven builds.

## 6. Re-harvest an unchanged client (skip gate)

```powershell
uv run python -m harvester.donor_archive ingest `
  --from-stdin `
  --archive ../output/zarr/donor-archive `
  --build-id 3_0_1_8303 `
  --out-summary ../output/tmp/donor316/ingest-run2-3_0_1_8303.json
uv run python -m harvester.donor_archive verify `
  --archive ../output/zarr/donor-archive --skip-rate `
  --json ../output/tmp/donor316/verify-skip-rate.json
```

Expected: `objects_written` = 0 signal bytes rewritten (success criterion 1); `verify` skip ratio
≤ 0.01.

## 7. Cross-map correlation sweep (operator-owned run)

```powershell
uv run python -m harvester.donor_archive correlate `
  --archive ../output/zarr/donor-archive `
  --rev-ids 0_5_3_3368,2_0_1_xxxxx,3_0_1_8303,3_0_1_8334,3_0_1_8391,3_3_5_12340,4_0_1_xxxxx `
  --maps all `
  --candidate-sources wdl-hash,minimap-hash `
  --min-chunk-matches 4 `
  --dry-run `
  --out-dir ../output/zarr/donor-archive/correlations
```

Dry-run first (candidate counts, estimated work). Then drop `--dry-run` for the operator-owned sweep.
Record `run.json` verbatim.

Query the result — this is what Spec 315 A4 consumes:

```powershell
uv run python -m harvester.donor_archive correlate-query `
  --archive ../output/zarr/donor-archive `
  --corr-run <corr_run_id> `
  --dst-map development `
  --min-coverage 0.5 `
  --provenance exact,strong `
  --out ../output/tmp/donor316/pastes-development.json
```

## 8. Embeddings (bounded sample agent-side; full run operator-owned)

```powershell
# bounded sample
uv run python -m harvester.donor_archive embed `
  --archive ../output/zarr/donor-archive `
  --units cell-shape,tile-shape `
  --limit 500 `
  --out-summary ../output/tmp/donor316/embed-sample.json

# OPERATOR-OWNED full run (GPU job; never executed by the agent)
uv run python -m harvester.donor_archive embed `
  --archive ../output/zarr/donor-archive `
  --units cell-shape,tile-shape,texture-descriptor,minimap-descriptor `
  --out-summary ../output/tmp/donor316/embed-full.json
```

The base model is resolved from the operator's on-disk library (the operator named
`J:\fresh\models\LLM\`; recorded as an operator note, never a source default). Fine-tuning follows the
unsloth guide and produces a new `model_key`; training runs are operator-owned.

```powershell
# determinism + latency gate
uv run python -m harvester.donor_archive verify `
  --archive ../output/zarr/donor-archive --self-retrieval --sample 100 `
  --json ../output/tmp/donor316/verify-self-retrieval.json
```

Expected: identical results across a cold restart; p95 query < 1 s (success criterion 2). If the gate
is missed, an ANN structure may be added with a pinned `ann_build_id` — never silently.

## 9. Direct addressing spot checks

```powershell
# MCNK (3,5) of Expansion01_34_35 on 2.0.1 — the spec's own example
uv run python -m harvester.donor_archive fetch `
  --archive ../output/zarr/donor-archive `
  --build-id 2_0_1_xxxxx --map Expansion01 --tile 34_35 --chunk 3,5 `
  --kinds wdl_outer_17,wdl_inner_16,mcvt,mcnr,mcnk_flags_16 `
  --out ../output/tmp/donor316/fetch-Expansion01-34_35-3_5.json

# object request: placement -> mask -> terrain cell
uv run python -m harvester.donor_archive query `
  --archive ../output/zarr/donor-archive `
  --request ../output/tmp/donor316/request-object.json `
  --out ../output/tmp/donor316/query-result.json
```

Record `query_meta.wall_clock_s` for the direct-address latency target (< 50 ms warm).

## 10. Zero-source-read proof (FR05)

```powershell
uv run python -m harvester.donor_archive verify `
  --archive ../output/zarr/donor-archive `
  --no-source-reads `
  --replay-tiles 12_28,13_28,14_51 `
  --json ../output/tmp/donor316/verify-no-source-reads.json
```

Runs the replay path with source roots replaced by a guard that raises on any open. Any source access
fails the gate. A cache miss or a non-`complete` revision is an exit-1 failure naming the address.

## 11. Full verification sweep (receipt set)

```powershell
uv run python -m harvester.donor_archive verify `
  --archive ../output/zarr/donor-archive --full `
  --json ../output/tmp/donor316/verify-full.json
```

Checks: schema version, per-revision completeness, `present_<kind>` ↔ Parquet row equality, sampled
`payload_sha256` recomputation, FR07 baseline coverage (every §13 kind present or recorded-absent),
DBC resolution coverage, and the correlation/embedding row alignment.

Copy every summary/verify JSON quoted above into
`i:/parp/parp-tools/wow-viewer/specs/316-multi-era-donor-harvest/evidence/` with the command lines and
exit codes (§9.2 receipt format: files changed, commands + exit status, criterion→evidence with real
output).

---

## 12. Right-sized harvest (Amendment A12)

The current restoration work needs 33 required kinds, not the full v50/v60 catalog.
The exporter default is now `--kinds required`; `--kinds all` keeps the old full-set
behaviour. Full table: [`contracts/signal-requirements.md`](contracts/signal-requirements.md).
Normals are required for every era: `mcnr` raw plus the decoded `normal_xyz` grid.

```powershell
# Required set only (the default for restoration work)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  donor-archive-export `
  --client-root $ClientRoot `
  --build-id 3_3_5 `
  --maps all `
  --kinds required `
  --source auto `
  --out-frames wow-viewer/output/tmp/donor316/export-3_3_5.d316 `
  --out-summary wow-viewer/output/tmp/donor316/export-3_3_5.json
```

Coverage now reports four states:

```powershell
uv run python scripts/v316_dataset.py coverage `
  --archive ../output/zarr/donor-archive --rev-id $RevId
```

- `present` / `recorded-absent` — as before.
- `deferred` — a registered kind outside the required set; **not a gap**.
- `not-harvested` — a **required** kind with no rows; this is the only gap state.

`raw_adt` is default-on for ADTs (A2 ground truth). `raw_wdt`/`raw_wdl` stay opt-in
because a whole WDT can exceed the 512 MiB frame cap.

### T054 real-tile proof (executed 2026-12-13)

[Receipt](evidence/t054-real-tile-2026-12-13.md) — real `Kalimdor_0_0`, 1553 written /
0 failed / 10 absent, verify 1553/1553 zero source reads, coverage 26 deferred /
0 required gaps. The chain below is retained for re-proof.

Run this chain on one real tile to close T054. It must end with 26 `deferred`
kinds and **0** required `not-harvested` kinds in the coverage report.

```powershell
$ClientRoot = 'H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'
$Archive = 'I:/parp/parp-tools/wow-viewer/output/zarr/donor-archive'
$Out = 'I:/parp/parp-tools/wow-viewer/output/tmp/donor316'

# 1. Required-set export (raw_adt on; whole-WDT custody opt-in)
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  donor-archive-export `
  --client-root $ClientRoot --build-id 3_3_5 --maps Kalimdor --tiles 0_0 `
  --kinds required --source mpq `
  --out-frames $Out/export-3_3_5-0_0.d316 `
  --out-summary $Out/export-3_3_5-0_0.json

# 2. Ingest + publish
uv run python scripts/v316_dataset.py build `
  --archive $Archive --build-id 3_3_5 `
  --frames $Out/export-3_3_5-0_0.d316 --apply
$RevId = (uv run python scripts/v316_dataset.py finalize `
  --archive $Archive --rev-id <staging-rev> --apply | ConvertFrom-Json).rev_id

# 3. Archive-only verification + coverage
uv run python scripts/v316_dataset.py verify --archive $Archive --rev-id $RevId
uv run python scripts/v316_dataset.py coverage --archive $Archive --rev-id $RevId `
  --out $Out/coverage-3_3_5-0_0.json
```

The summary's `kind_set` must read `required` and its `kinds` array must include
`minimap_rgb`, `normal_xyz`, `raw_adt` and exclude `raw_wdl`/`raw_wdt`. The coverage
report's `totals.deferred` must be 26 and `totals.required_gaps` must be 0 (or each
required gap must carry a named `absent_reason`).

## Operator-owned runs (prepared, never executed by the agent)

| Run | Why operator-owned |
|---|---|
| Full harvest of all seven builds | long job, client-library access |
| Full correlation sweep | long job, CPU-bound |
| Full embedding generation | GPU job |
| Any fine-tuning run | GPU job, model library |
| Reconstruction acceptance against a real client | real-client proof |

## What this quickstart does not prove

Compilation and unit tests never prove runtime, visual, FPS, audio or client behaviour. Every claim
above needs its own receipt with real output (AGENTS §9).
