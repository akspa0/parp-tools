# Contract: `verify` CLI

**Feature**: 313 Zarr v3 Donor-Signal Datastore · **Date**: 2026-12-11 ·
**Consumers**: §9.2 receipts, `build-mixed-base` acceptance, operator sign-off ·
**Transport**: CLI — no HTTP.

## Invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.zarr_donor verify `
  --store ../output/zarr/donor-signals `
  [--sample 100] `
  [--full] `
  [--skip-rate] `
  [--self-retrieval] `
  [--query-latency] `
  [--no-source-open] `
  [--agreement --agreement-ledger <cell-ledger.json>] `
  [--json <out-path>]
```

Flags select checks; no flags = the default receipt set (`--sample 100 --skip-rate
--no-source-open`). `--full` runs everything including store-wide row/shape equality.

## Checks

| check | flag | criterion (spec §5) | method |
|---|---|---|---|
| Byte-identity | `--sample N` / `--full` | sampled object read-back is byte-identical to the source signal | recompute SHA-256 of stored payload vs `content_hash` in index + attributes; `--full` walks every array |
| Skip-rate | `--skip-rate` | re-ingest of unchanged sources does ≤1% of the work | run `ingest --dry-run` against the recorded manifest; report `written/(written+skipped)` |
| Query latency | `--query-latency` | full-corpus candidate query in minutes; per-query ANN <1 s | timed sampled queries + (when a timing run exists) the recorded full-corpus wall-clock |
| Self-retrieval | `--self-retrieval` | top-1 NN of ≥100 sampled patterns is the pattern itself; <1 s/query | brute-force over `embeddings/vectors`; requires the embedding phase to have run (else check reports `not-run`, exit 0 with note) |
| No-source-open | `--no-source-open` | query path never opens donor ADT/WDL files | instrument `open()`/file probes during a sampled query; assert no `sources.parquet` path is touched |
| Agreement | `--agreement --agreement-ledger <path>` | datastore-backed candidate set agrees with the scan-based matcher on ≥50 sampled dev tiles (same best donor tile/chunk, or a documented justified difference) | compare per-tile top-1 against the Epic 311 cell ledger (`cell-ledger-301-8303-allmaps.json`); per-tile diffs listed with reasons |
| Structural | always | data-model validation rules V1–V5, R1–R2, E1–E4, M1–M4 | row-count equality, shape/dtype/profile checks, manifest accounting |

## Output

Human-readable check lines + final verdict; `--json` writes the machine record for receipts:

```json
{
  "store": "../output/zarr/donor-signals",
  "schema_version": "donor-signals-v1",
  "checks": [
    { "name": "byte-identity", "sampled": 100, "passed": 100, "failed": 0, "status": "PASS" },
    { "name": "skip-rate", "written": 0, "skipped": 1496, "ratio": 0.0, "status": "PASS" },
    { "name": "self-retrieval", "sampled": 100, "top1_self": 100, "p50_latency_s": 0.31, "status": "PASS" }
  ],
  "verdict": "PASS"
}
```

## Exit codes

| code | meaning |
|---|---|
| 0 | all selected checks PASS (checks that are legitimately not-run are reported, not failed) |
| 1 | one or more selected checks FAIL (verdict FAIL; details in output) |
| 2 | usage/containment error (store missing, bad args) |

## Acceptance hooks (spec §5)

Every success criterion maps to a check above; receipts quote the JSON verbatim under
`specs/313-zarr-donor-datastore/evidence/`. A `[x]` task in [`tasks.md`](../tasks.md) is only
complete when its `verify` check has a recorded PASS (or an honestly recorded BLOCKED/not-run with
reason).
