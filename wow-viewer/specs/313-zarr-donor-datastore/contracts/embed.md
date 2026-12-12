# Contract: `embed` CLI

**Feature**: 313 Zarr v3 Donor-Signal Datastore · **Date**: 2026-12-11 ·
**Model**: `google/embeddinggemma-2` (operator-bound; measured available — research §5) ·
**Transport**: CLI — no HTTP.

## Invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.zarr_donor embed `
  --store ../output/zarr/donor-signals `
  [--patterns chunk-height|chunk-normal|chunk-liquid|wdl-window|all] `
  [--limit <n>] `
  [--batch-size 64] `
  [--device cpu|cuda] `
  [--out-summary <path>]
```

- `--patterns` — which stored pattern families to embed (default `all`).
- `--limit` — bounded sample for agent-side validation; **the full-corpus embedding run is
  operator-owned** (long GPU/CPU job — exact command prepared, never executed by the agent).
- `--device` — inference device; CPU is valid (744M BF16 model); CUDA measured where available.

## Behaviour

1. **Gate (BLOCKED protocol)**: load `google/embeddinggemma-2` via `transformers`; pin the HF
   revision hash. If the model cannot be loaded, write a BLOCKED receipt to
   `specs/313-zarr-donor-datastore/evidence/` with the exact error and **stop** — no substitute
   model is ever selected (spec §7).
2. Materialize each stored pattern into the model's input text/float representation (pattern
   serialization fixed in `embed.py`; `pattern_content_hash` = SHA-256 of the exact bytes fed to
   the model — content-addressed, data-model §3).
3. Encode in batches; L2-normalize; append rows to `embeddings/vectors` `[N,D]` and aligned rows
   to `index/embeddings.parquet` (`model_id`, `model_revision`, `dim`, hashes).
4. **Resumable**: patterns with an existing row whose `pattern_content_hash` is unchanged are
   skipped; re-runs after interruption continue from the Parquet ledger.
5. Record measured throughput (patterns/s) and total wall-clock in the run summary.

## stdout (machine summary, single JSON line at end)

```json
{
  "run_id": "01JD…",
  "model_id": "google/embeddinggemma-2",
  "model_revision": "<hf-commit-hash>",
  "dim": 768,
  "patterns_total": 383000,
  "patterns_embedded": 383000,
  "patterns_skipped_unchanged": 0,
  "wall_clock_s": 0.0,
  "throughput_patterns_per_s": 0.0,
  "device": "cuda"
}
```

`dim` is read from the model config at load time (never hardcoded). All numbers measured.

## Exit codes

| code | meaning |
|---|---|
| 0 | embedding run completed (including all-skipped resume) |
| 1 | model load failure → **BLOCKED receipt written; operator guidance required** (no substitution) |
| 2 | usage/containment error |

## Acceptance hooks (spec §3/§5)

- US-3: bounded measured generation time; self-retrieval top-1 on ≥100 sampled patterns; <1 s per
  nearest-neighbour query (`verify --self-retrieval`).
- Receipts: command + exit code + summary JSON → `specs/313-zarr-donor-datastore/evidence/`.
