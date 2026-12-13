# Quickstart: 313 — Zarr v3 Donor-Signal Datastore

**Date**: 2026-12-11 · **Audience**: operator · **Shell**: PowerShell 7 · **Cwd discipline**: every
command runs from `wow-viewer/data-harvester/` under `uv` (AGENTS §5). Paths are workspace-relative
(`i:/parp/parp-tools`). Write containment: everything lands under `wow-viewer/output/` and
`specs/313-zarr-donor-datastore/evidence/`.

Prerequisites: the implementation tasks of [`tasks.md`](tasks.md) are complete (the
`harvester.zarr_donor` package, the C# exporter, and the `--from-datastore` flag exist).

## 0. Environment pre-flight (measured, recorded)

```powershell
cd i:/parp/parp-tools/wow-viewer/data-harvester
uv run python -c "import importlib.metadata as m, tensorstore, zarr, numpy, pyarrow; print('tensorstore', m.version('tensorstore'), '| zarr', m.version('zarr'), '| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__)"
uv run python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
```

Expected: `tensorstore` prints a version (added by task T001; measured absent before it),
`zarr 3.1.6+`, torch/transformers as measured 2026-12-11 (`2.12.0+cu130` / `5.9.0`).

## 1. Ingest the 6-donor corpus (first run — decode + write)

```powershell
cd i:/parp/parp-tools/wow-viewer/data-harvester
uv run python -m harvester.zarr_donor ingest `
  --sources configs/zarr-donor/donor-corpus-sources.json `
  --store ../output/zarr/donor-signals `
  --out-summary ../output/tmp/zarr313/ingest-run1.json
```

- Sources manifest (created by task T003) lists: the Epic 311 donor ledger
  (`../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json`), original-development ADTs
  (`../test_data/original_development/World/Maps/development`), Museum ADTs
  (`../test_data/WoWMuseum/335-dev/World/Maps/development`), the staged donor ADT roots, donor
  WDLs, and the 616 PM4 files (`../test_data/development/World/Maps/development`). No MPQ reads.
- Record `wall_clock_s` from the summary JSON into the receipt (US-1 gate).

## 2. Re-ingest unchanged sources (skip-rate gate ≤1%)

```powershell
uv run python -m harvester.zarr_donor ingest `
  --sources configs/zarr-donor/donor-corpus-sources.json `
  --store ../output/zarr/donor-signals `
  --out-summary ../output/tmp/zarr313/ingest-run2.json
uv run python -m harvester.zarr_donor verify --store ../output/zarr/donor-signals --skip-rate
```

Expected: `objects_written` ≈ 0, `objects_skipped_unchanged` ≈ all; `verify` skip-ratio ≤ 0.01.

## 3. Full-corpus candidate query (minutes, not hours)

```powershell
# export the 1,496 dev tiles once
uv run python -c "import json; tiles=[t['developmentTile'] for t in json.load(open('../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json'))['tiles']]; open('../output/tmp/zarr313/tiles-1496.txt','w').write('\n'.join(tiles))"

uv run python -m harvester.zarr_donor query-candidates `
  --store ../output/zarr/donor-signals `
  --tiles-file ../output/tmp/zarr313/tiles-1496.txt `
  --top-k 20 `
  --out ../output/tmp/zarr313/query-fullcorpus.jsonl
```

Record total wall-clock (US-2 gate: minutes). Single-tile spot check:

```powershell
uv run python -m harvester.zarr_donor query-candidates `
  --store ../output/zarr/donor-signals --dev-tile 13_28 --top-k 20 `
  --out ../output/tmp/zarr313/query-13_28.json
```

## 4. Sampled agreement vs the scan-based matcher (≥50 tiles)

```powershell
uv run python -m harvester.zarr_donor verify `
  --store ../output/zarr/donor-signals `
  --agreement --agreement-ledger ../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json `
  --sample 50 `
  --json ../output/tmp/zarr313/verify-agreement.json
```

Expected: same best donor tile/chunk as the scan-based ledger (or a documented, justified
difference per tile) — the no-regression gate.

## 5. `build-mixed-base --from-datastore` (C# consumer switch)

```powershell
cd i:/parp/parp-tools
dotnet build wow-viewer/WowViewer.slnx -c Debug
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  build-mixed-base `
  wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json `
  wow-viewer/test_data/original_development `
  wow-viewer/test_data/WoWMuseum/335-dev `
  wow-viewer/output/tmp/fullcorpus-mixed-base-from-datastore `
  development `
  --from-datastore wow-viewer/output/zarr/donor-signals
```

Acceptance (US-4): manifest counts agree with T047's scan-based comparator —
**original=347, museum-terrain=817, blank=332** — and sampled tiles are byte-identical in terrain
to `wow-viewer/output/tmp/fullcorpus-mixed-base-1496/`. Record the datastore-backed wall-clock
next to the scan-based run's. (The scan-based path remains available by omitting
`--from-datastore`.)

## 6. Embeddings (US-3 — full-corpus run is operator-owned)

```powershell
# agent-validated bounded sample first
uv run python -m harvester.zarr_donor embed `
  --store ../output/zarr/donor-signals --patterns all --limit 500 `
  --out-summary ../output/tmp/zarr313/embed-sample.json

# OPERATOR-OWNED full-corpus run (long job; run when ready)
uv run python -m harvester.zarr_donor embed `
  --store ../output/zarr/donor-signals --patterns all `
  --out-summary ../output/tmp/zarr313/embed-full.json

# self-retrieval gate (≥100 patterns, <1 s/query)
uv run python -m harvester.zarr_donor verify `
  --store ../output/zarr/donor-signals --self-retrieval --sample 100 `
  --json ../output/tmp/zarr313/verify-self-retrieval.json
```

If `embed` exits 1 (model load failure): the receipt records **BLOCKED** with the exact error —
operator guidance decides next steps; no substitute model is ever used.

## 7. Final verification sweep (receipt set)

```powershell
uv run python -m harvester.zarr_donor verify `
  --store ../output/zarr/donor-signals --full `
  --json ../output/tmp/zarr313/verify-full.json
```

Copy every summary/verify JSON quoted above into
`i:/parp/parp-tools/wow-viewer/specs/313-zarr-donor-datastore/evidence/` with the command lines
and exit codes (§9.2 receipt format: files changed, commands + exit status, criterion→evidence
with real output).
