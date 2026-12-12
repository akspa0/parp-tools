# Data Model: 313 — Zarr v3 Donor-Signal Datastore

**Date**: 2026-12-11 · **Spec**: [`spec.md`](spec.md) §6 · **Plan**: [`plan.md`](plan.md) ·
**Layout authority**: [`research.md`](research.md) §1

Entities from spec §6, with fields, keys, validation rules and state transitions. Shapes and
column names are the single contract between the Python writer, the Parquet index and the C#
reader; `harvester/zarr_donor/schema.py` is the code-level authority that mirrors this file.

Store schema version: **`donor-signals-v1`** (written into the root group `zarr.json` attributes;
bumped on any breaking layout change, both readers updated in lockstep).

---

## 1. SignalObject

One stored signal payload at one addressable coordinate. Spec: "one stored array — key
`map/tile/chunk/cell/signal`".

**Logical key**: `{map}/{tile_x}_{tile_y}/{chunk}/{cell}/{signal}`
- `map` — donor or development map name (e.g. `development`, `Expansion01`, `Northrend`).
- `tile_x_y` — zero-padded ADT coordinates (`13_28`).
- `chunk` — MCNK index 0..255 (row-major within the tile).
- `cell` — 0 for chunk-level signals; 0..80 for per-cell liquid signals.
- `signal` — one of `mcvt | mcnr | liquid_present | liquid_height | liquid_type | wdl_outer | wdl_inner`.

**Physical resolution**: `(zarr3 array path, index)` per [`research.md`](research.md) §1 —
e.g. `development/13_28/5/3/mcvt` → `signals/development/13_28/mcvt[5, :]`;
`development/13_28/5/3/liquid_height` → `signals/development/13_28/liquid_height[5, 3]`.
Tile-level WDL lattices (`wdl_outer` [17,17], `wdl_inner` [16,16]) address with `chunk=0, cell=0`.

**Payload shapes** (little-endian, single chunk, uncompressed — interchange profile):

| signal | dtype | shape (per tile array) | source |
|---|---|---|---|
| `mcvt` | float32 | [256, 145] | MCVT, 145 floats/chunk (spec-bound) |
| `mcnr` | uint8 | [256, 448] | MCNR, 448 bytes/chunk (spec-bound) |
| `liquid_present` | uint8 | [256, 81] | MH2O/MCLQ decoded per-cell presence (0/1); grid arity verified vs `LkAdtReader` (research §8) |
| `liquid_height` | float32 | [256, 81] | per-cell liquid height; NaN where absent |
| `liquid_type` | uint8 | [256] | decoded liquid type id per chunk (0 = none) |
| `wdl_outer` | float32 | [17, 17] | tile's WDL outer lattice samples |
| `wdl_inner` | float32 | [16, 16] | tile's WDL inner lattice samples |

**Fields (array `attributes` + Parquet columns)**:

| field | where | type | notes |
|---|---|---|---|
| `map`, `tile_x`, `tile_y` | both | str/int | identity |
| `source_build` | both | str | canonical underscore build id (`3_0_1_8303`, `3_3_5_12340`, …) |
| `source_map` | both | str | donor map the signal was decoded from |
| `source_path` | Parquet | str (forward slashes, lowercase) | loose source file; never opened at query time |
| `content_hash` | both | str | SHA-256 hex of canonical payload bytes (research §4) |
| `area_id` | Parquet | int | AreaID decoded per chunk (metadata marker) |
| `mcnk_flags` | Parquet | int | MCNK flags decoded per chunk |
| `liquid_type` | Parquet | int | mirrors the array; queryable |
| `wdl_region_id` | Parquet | int/str | WDL region identity for the tile/window |
| `ingest_run_id` | both | str | run that last wrote the object |
| `schema_version` | array attrs | str | `donor-signals-v1` |

**Validation rules**:
- V1: array dtype/shape match the table exactly; profile = rank ≤2, single chunk, `bytes`-LE codec.
- V2: `content_hash` recomputed from stored bytes equals the recorded hash (`verify --sample`).
- V3: every array row has a `signals.parquet` row and vice versa (row-count equality per tile).
- V4: `area_id`, `mcnk_flags`, `liquid_type` present for every chunk row (no null metadata for an
  ingested chunk; absent chunks simply have no row).
- V5: no NaN in `mcvt`/`wdl_*` payloads (flat terrain is 0-valued, not NaN); NaN legal only in
  `liquid_height` where `liquid_present == 0`.

**State transitions**: `absent → ingested` (written by ingest run) `→ verified` (hash check
passed) `→ embedded` (a row in `embeddings.parquet` references it). Re-ingest of an unchanged
source leaves the object untouched (skip); a changed source rewrites the object and bumps
`ingest_run_id` + `content_hash`.

---

## 2. RegionMacro

AreaID-guided macro view of a donor region: which tiles/chunks belong to the artist's intended
region (spec §6). Derived from AreaID + WDL region identity — computed at index build time, never
guessed at query time.

**Key**: `(map, region_id)` where `region_id` = AreaID value (WDL region identity recorded
alongside).

**Fields** (`index/regions.parquet`):

| field | type | notes |
|---|---|---|
| `map` | str | donor map |
| `region_id` | int | AreaID |
| `wdl_region_id` | int/str | WDL region identity overlapping the AreaID set |
| `tile_count` | int | derived |
| `chunk_count` | int | derived |
| `tiles` | list[str] | member tile keys (e.g. `["13_28", …]`) |
| `derived_from_run` | str | ingest run that produced the row |

**Validation rules**:
- R1: every `region_id` referenced by a `signals.parquet` row resolves to a RegionMacro row (or is
  explicitly listed in `unmapped_regions` with a reason — no silent drops).
- R2: `tile_count`/`chunk_count` equal the actual member counts (recomputed by `verify`).

**State transitions**: `absent → derived` (after index build) `→ stale` (source re-ingest changed
member chunks; rebuild scheduled) `→ derived`.

---

## 3. Embedding

Vector for a SignalObject pattern, produced by **embeddinggemma-2** (measured available —
research §5), stored for nearest-neighbour search (spec §6).

**Key**: `pattern_key` = the SignalObject logical key of the embedded pattern (chunk-level
patterns: height/normal/liquid vectors; WDL window patterns use
`{map}/{tile}/0/0/wdl_window_{wx}_{wy}`).

**Storage**: rows of the rank-2 zarr3 array `embeddings/vectors` `[N, D]` float32-le, row `i`
described by `index/embeddings.parquet` row `i` (row alignment is the contract).

**Fields** (`index/embeddings.parquet`):

| field | type | notes |
|---|---|---|
| `row` | int | index into `embeddings/vectors` |
| `pattern_key` | str | SignalObject key (or WDL window key) |
| `model_id` | str | `google/embeddinggemma-2` (exact hub id; never a nickname) |
| `model_revision` | str | HF commit hash pinned at generation time |
| `dim` | int | D, read from model config (never hardcoded) |
| `pattern_content_hash` | str | SHA-256 of the *pattern vector bytes* fed to the model |
| `embed_run_id` | str | generation run |

**Validation rules**:
- E1: `embeddings/vectors.shape == [len(embeddings.parquet), D]` (checked by `verify`).
- E2: one embedding per `(pattern_key, model_id, model_revision)` — resumable generation skips
  existing rows whose `pattern_content_hash` is unchanged (content-addressed like ingest).
- E3: vectors are L2-normalized at write time (dot-product = cosine at query time).
- E4: `model_id` must equal the operator-bound id; any other value fails `verify` (no silent
  substitution — spec §7).

**State transitions**: `absent → embedded` (row appended) `→ superseded` (pattern re-ingested,
`pattern_content_hash` changed → row re-generated on next `embed` run; old row dropped on
compaction).

---

## 4. IngestManifest

Per-run record of sources read, objects written, skipped (unchanged), failures; content-addressed
(spec §6, FR-4).

**Key**: `run_id` (ULID/time-ordered id).

**Fields**:

| table | fields | notes |
|---|---|---|
| `manifest/ingest-runs.parquet` | `run_id`, `started_utc`, `finished_utc`, `wall_clock_s`, `sources_read`, `objects_written`, `objects_skipped_unchanged`, `objects_failed`, `store_root`, `schema_version`, `argv` | one row per run; `argv` records the exact command for receipts |
| `manifest/sources.parquet` | `source_path`, `size`, `sha256`, `first_ingest_run`, `last_seen_run`, `status` (`ingested\|skipped\|failed`) | the content-address ledger — the skip decision reads this |
| `manifest/latest.json` | `run_id`, `finished_utc`, `counts` | pointer for humans and `verify` |

**Validation rules**:
- M1: every source file seen in a run appears in `sources.parquet` exactly once with its sha256
  (failures get `status=failed` + reason — never silently dropped).
- M2: `objects_written + objects_skipped_unchanged + objects_failed == sources_read` accounting at
  file granularity (per-file object counts sum in `ingest-runs`).
- M3: re-run with unchanged sources reports `objects_written / (objects_written +
  objects_skipped_unchanged) ≤ 1%` — the spec §5 skip gate, measured by `verify --skip-rate`.
- M4: all manifest writes stay under the store root (write containment).

**State transitions**: run `started → completed` or `started → failed` (partial runs are recorded
as failed with counts; the next run resumes from `sources.parquet`).

---

## 5. CandidateQuery

The base builder's/merge's request (development tile signals + metadata) and the ranked donor
candidates returned (spec §6). Not stored in the datastore — it is the CLI contract object
([`contracts/query-candidates.md`](contracts/query-candidates.md)); a query *log* may be written
under `output/tmp/` for receipts.

**Request fields**:

| field | type | notes |
|---|---|---|
| `dev_map`, `dev_tile` | str | e.g. `development`, `13_28` |
| `dev_signals` | object | the dev tile's stored signals (mcvt/mcnr/liquid/wdl) read from the same datastore schema |
| `region_hint` | int/str | optional AreaID/WDL region to restrict candidates |
| `top_k` | int | default 20 |
| `use_embeddings` | bool | optional stage 3 (research §6) |
| `weights` | object | optional signal weights (mcvt/mcnr/liquid); defaults fixed in code |

**Response fields** (ranked list):

| field | type | notes |
|---|---|---|
| `donor_map`, `donor_tile`, `chunk` | str/str/int | candidate identity |
| `score` | float | signal-agreement score (lower SSD = better; documented formula) |
| `signal_ref` | str | logical key of the candidate's SignalObject |
| `payloads` | object | the candidate's stored signals (one read) |
| `metadata` | object | area_id, flags, liquid_type, wdl_region_id, source_build |
| `query_meta` | object | `wall_clock_s`, `candidates_considered`, `stages_used`, `store_schema_version` |

**Validation rules**:
- Q1: response candidates carry complete payloads + metadata (no lazy refs — "one read", US-2).
- Q2: `query_meta.wall_clock_s` recorded on every query (performance #1).
- Q3: no donor source file opened during the query (enforced + probed by `verify`).

**State transitions**: n/a (request/response object). Agreement with the scan-based matcher is the
US-2 gate: ≥50 sampled dev tiles, same best donor tile/chunk or a documented justified difference.

---

## Entity relationship summary

```text
IngestManifest 1──* source file ──(sha256 skip)──▶ writes SignalObjects
SignalObject *──1 (map,tile) ──▶ tile arrays; *──1 RegionMacro (via area_id)
SignalObject 1──0..1 Embedding (pattern_key; content-addressed, resumable)
CandidateQuery ──reads──▶ signals.parquet + regions.parquet + wdl_windows.parquet
                ──reads──▶ SignalObject payloads (batched TensorStore)
                ──optionally──▶ embeddings/vectors (ANN re-rank)
```
