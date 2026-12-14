# Contract — Rebuild manifest (FR-008, FR-009)

**Owner**: the `development-rebuild` verb (C#) writes it; `harvester.v317.evaluate` reads it.
**Consumers**: the operator, `evaluate.py`, the determinism gate.

## 1. Files

| File | Content |
|---|---|
| `run.json` | run header (identity, fingerprints, counts) |
| `manifest.parquet` | one row per output tile |
| `regions.parquet` | copy of the region plan used by this run |
| `curation.parquet` | copy of the curation records used by this run |

## 2. `run.json` header

| Field | Type | Rule |
|---|---|---|
| `run_id` | string | ULID |
| `started_utc`, `finished_utc` | ISO-8601 | UTC |
| `minimap_dir_fingerprint` | string | hash of the sorted file list + sizes; **not** an absolute path |
| `base_dir_fingerprint` | string | same |
| `model_root_fingerprint` | string | same |
| `model_key` | string | depth model identity |
| `sam_model_key` | string? | SAM 3.1 identity; null when the mask lane did not run |
| `code_version` | string | git commit + dirty flag |
| `arguments` | object | the resolved CLI arguments |
| `counts` | object | `paired`, `estimated`, `curated`, `regions`, `written`, `preserved`, `skipped`, `rejected` |

## 3. `manifest.parquet` columns

| Column | Type | Rule |
|---|---|---|
| `tile_x`, `tile_y` | int32 | unique |
| `action` | string | `preserved` \| `rebuilt` \| `skipped` |
| `region_id` | string | null when preserved/skipped |
| `source` | string | `depth` \| `prior` \| `donor:...` \| `base` |
| `model_key` | string | non-null |
| `confidence` | float32 | `[0,1]` |
| `curation_verdict` | string | `accepted` \| `rejected` \| `unavailable` |
| `curation_reason` | string | non-empty when verdict != accepted |
| `object_mask` | string | `present` \| `unavailable` \| `mask_implausible` |
| `chunks_written` | int32 | `0` when preserved |
| `seam_max_error_yd` | float32 | `0.0` when no seam |
| `mccv` | bool | true iff MCCV present |
| `textures` | bool | true iff donor textures carried |
| `adt_sha256` | string | output hash |
| `base_sha256` | string | null when no base |

## 4. Rules

1. **Row completeness.** `manifest.parquet` has exactly one row per output tile; the row count equals
   `counts.written + counts.preserved + counts.skipped`.
2. **No silent drop.** Every `skipped` row carries a `curation_reason` or a pairing reason.
3. **Preservation proof.** `action == preserved` implies `adt_sha256 == base_sha256`.
4. **No machine paths.** Absolute paths appear only in `run.json.arguments`; fingerprints are hashes.
5. **Determinism.** Two runs on identical inputs produce identical `adt_sha256` per tile and identical
   `manifest.parquet` bytes except the header timestamps and `run_id`.

## 5. Determinism gate

```text
run A → output-a/ + manifest-a.parquet
run B → output-b/ + manifest-b.parquet
compare: every development_*.adt SHA-256 equal; manifest rows equal on all columns except run_id
```

A single mismatch fails the gate and names the tile.

## 6. Exit codes

| Code | Meaning |
|---|---|
| 0 | manifest written, all gates pass |
| 1 | manifest written, at least one gate failed |
| 2 | bad arguments or unreadable input |
