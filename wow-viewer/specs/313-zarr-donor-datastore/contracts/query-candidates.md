# Contract: `query-candidates` CLI

**Feature**: 313 Zarr v3 Donor-Signal Datastore · **Date**: 2026-12-11 ·
**Consumers**: `build-mixed-base --from-datastore` (via the C# reader's precomputed query files or
direct store reads), operator receipts · **Transport**: CLI; JSON file out — no HTTP.

## Invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.zarr_donor query-candidates `
  --store ../output/zarr/donor-signals `
  --dev-tile 13_28 `
  [--dev-map development] `
  [--top-k 20] `
  [--region <areaid|wdl-region>] `
  [--use-embeddings] `
  [--tiles-file <path>] `
  [--out ../output/tmp/zarr313/query-13_28.json]
```

- `--dev-tile` — one development tile (`x_y`), or `--tiles-file` with one tile per line (the
  1,496-tile ledger export) for full-corpus timing runs.
- `--region` — optional AreaID / WDL-region restriction (metadata-first stage).
- `--use-embeddings` — optional stage-3 ANN re-rank over `embeddings/vectors` (US-3; ignored with
  a note if the embedding phase has not run).
- `--out` — JSON output path; must be under `wow-viewer/output/` (write containment).

## Behaviour (three stages, research §6)

1. **Metadata stage**: pyarrow filter over `index/signals.parquet` + `index/wdl_windows.parquet`
   (+ `index/regions.parquet` when `--region`) → candidate donor chunk keys. **No donor
   ADT/WDL source file is opened** (FR-5; probed by `verify`).
2. **Signal stage**: batched TensorStore reads of the candidates' `mcvt`/`mcnr`/liquid arrays;
   rank by signal agreement vs the dev tile's stored signals (SSD on MCVT + MCNR agreement +
   liquid consistency; formula fixed in `query.py` and documented in the output's `query_meta`).
3. **Embedding stage** (optional): normalized dot-product over stored vectors for the candidate
   set (brute-force measured <1 s; ANN structure only if the gate is missed).

Returns top-k candidates **with payloads and metadata in the same response** (US-2 "one read").

## Output JSON (per query; `--tiles-file` emits one JSON lines file)

```json
{
  "dev_map": "development",
  "dev_tile": "13_28",
  "query_meta": {
    "wall_clock_s": 0.42,
    "candidates_considered": 1832,
    "stages_used": ["metadata", "signal"],
    "store_schema_version": "donor-signals-v1"
  },
  "candidates": [
    {
      "rank": 1,
      "donor_map": "Expansion01",
      "donor_tile": "48_15",
      "chunk": 137,
      "score": 1234.5,
      "signal_ref": "Expansion01/48_15/137/0/mcvt",
      "payloads": { "mcvt": [/* 145 floats */], "mcnr": [/* 448 bytes */], "liquid_present": [/* 81 */] },
      "metadata": { "area_id": 12, "mcnk_flags": 0, "liquid_type": 0, "wdl_region_id": 3, "source_build": "3_0_1_8303" }
    }
  ]
}
```

`query_meta.wall_clock_s` is measured per query and quoted in receipts.

## Exit codes

| code | meaning |
|---|---|
| 0 | query completed (even with 0 candidates — reported honestly) |
| 1 | datastore/index missing or unreadable for the requested tile |
| 2 | usage/containment error |

## Acceptance hooks (spec §3/§5)

- US-2: full-corpus query (1,496 tiles) in **minutes, not hours** (measured; operator-owned run
  with the prepared command); sampled candidate set agrees with the scan-based matcher (≥50
  tiles; comparator: Epic 311 `cell-ledger-301-8303-allmaps.json`).
- Receipts: command + exit code + timing JSON → `specs/313-zarr-donor-datastore/evidence/`.
