# Contract: `ingest` CLI

**Feature**: 313 Zarr v3 Donor-Signal Datastore · **Date**: 2026-12-11 ·
**Consumers**: operator quickstart, harvest lane, receipts · **Transport**: CLI + file-based
length-prefixed stdout stream (constitution V) — no HTTP.

## Invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.zarr_donor ingest `
  --sources configs/zarr-donor/donor-corpus-sources.json `
  --store ../output/zarr/donor-signals `
  [--map <name> ...] `
  [--from-stdin] `
  [--dry-run] `
  [--limit-tiles <n>] `
  [--out-summary <path>]
```

- `--sources` — JSON sources manifest (path, kind, role). Kinds: `donor-ledger` (the 1,496-tile
  Epic 311 ledger), `adt-dir` (loose ADT corpus: original-development, Museum, harvested donor
  staged ADTs), `wdl` (loose donor WDL files / extracted lattices), `pm4-dir` (616 PM4 files),
  `v60-store` (existing v60 zarr store to import from instead of re-decoding). All paths are
  explicit; none hardcoded (constitution VI). Example manifest:
  `configs/zarr-donor/donor-corpus-sources.json` (created by task T003).
- `--store` — datastore root; default `../output/zarr/donor-signals` relative to the harvester
  cwd; must resolve under `wow-viewer/output/` or an operator-supplied path (write containment;
  refusal to write elsewhere is exit 2).
- `--from-stdin` — consume the C# exporter's length-prefixed signal stream on stdin instead of
  invoking decode internally (the normal path: `zarr-donor-export … | uv run python -m
  harvester.zarr_donor ingest --from-stdin --store …`).
- `--dry-run` — hash sources, report would-write/would-skip counts, write nothing.
- `--limit-tiles` — bounded sample for agent-side validation (full-corpus runs are operator-owned).

## Behaviour

1. Hash every source file (SHA-256 of bytes); compare against `manifest/sources.parquet`
   (content-addressed skip, research §4). Unchanged → skip decode+write.
2. For changed/new sources: decode via the C# stream (or import from a `v60-store` source) and
   write SignalObjects per [`data-model.md`](../data-model.md) §1 — arrays + Parquet index rows +
   attributes, all inside one run id.
3. Append the run row to `manifest/ingest-runs.parquet` and update `manifest/latest.json`
   (IngestManifest, data-model §4). Failures recorded with reasons; never silent.
4. Idempotent: re-running with unchanged sources performs only hashing + manifest append
   (≤1% work gate, measured by `verify --skip-rate`).

## stdout (machine summary, single JSON line at end)

```json
{
  "run_id": "01JD…",
  "store": "../output/zarr/donor-signals",
  "sources_read": 1496,
  "objects_written": 383000,
  "objects_skipped_unchanged": 0,
  "objects_failed": 0,
  "wall_clock_s": 0.0,
  "schema_version": "donor-signals-v1"
}
```

`wall_clock_s` is measured and must be quoted verbatim in the §9.2 receipt (performance #1).

## Exit codes

| code | meaning |
|---|---|
| 0 | success (including all-skipped re-run) |
| 1 | one or more sources failed (recorded in manifest; run completes accounting) |
| 2 | usage/containment error (bad args, store root outside allowed roots, missing sources file) |

## Acceptance hooks (spec §3/§5)

- US-1: bounded measured ingest wall-clock; re-ingest no-op; sampled object byte-identical to
  source signal (`verify`).
- Receipts: command + exit code + stdout JSON → `specs/313-zarr-donor-datastore/evidence/`.
