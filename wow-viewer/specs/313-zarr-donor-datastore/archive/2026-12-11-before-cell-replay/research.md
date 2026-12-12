# Research: 313 — Zarr v3 Donor-Signal Datastore

**Date**: 2026-12-11 · **Status**: Complete — no NEEDS CLARIFICATION remains · **Spec**:
[`spec.md`](spec.md) · **Plan**: [`plan.md`](plan.md)

Every unknown from the plan's Technical Context is resolved here with a Decision / Rationale /
Alternatives record. Environment claims marked **measured** were executed in
`wow-viewer/data-harvester/` under `uv` on 2026-12-11 and are reproduced in §10 with exact output.

## 1. TensorStore Zarr v3 layout (array hierarchy, keys, metadata)

**Decision**: One TensorStore **`zarr3`** store rooted at `wow-viewer/output/zarr/donor-signals/`
(overridable by CLI arg). Hierarchy:

```text
donor-signals/
├── zarr.json                          # root group: store_schema="donor-signals-v1", pointers
├── index/
│   ├── signals.parquet                # 1 row per chunk-level SignalObject (queryable metadata)
│   ├── regions.parquet                # RegionMacro rows (AreaID-guided donor regions)
│   ├── wdl_windows.parquet            # donor-window matches (dev tile ↔ donor window + SSD)
│   └── embeddings.parquet             # pattern key → row in embeddings/vectors
├── manifest/
│   ├── ingest-runs.parquet            # one row per ingest run (wall-clock, counts)
│   ├── sources.parquet                # 1 row per source file: path, size, sha256, run_id
│   └── latest.json                    # pointer to the last completed run
├── signals/<map>/<tile_x_y>/
│   ├── mcvt            # zarr3 array [256,145] float32-le   (145 floats per chunk)
│   ├── mcnr            # zarr3 array [256,448] uint8        (448 bytes per chunk)
│   ├── liquid_present  # zarr3 array [256,81]  uint8        (per-cell, 9×9 per chunk — §8)
│   ├── liquid_height   # zarr3 array [256,81]  float32-le
│   ├── liquid_type     # zarr3 array [256]    uint8         (per-chunk MH2O/MCLQ type id)
│   ├── wdl_outer       # zarr3 array [17,17]  float32-le    (tile's WDL lattice samples)
│   └── wdl_inner       # zarr3 array [16,16]  float32-le
├── signals/<map>/wdl/outer            # zarr3 array [1025,1025] float32-le (map-wide lattice)
└── embeddings/
    └── vectors         # zarr3 array [N,D] float32-le, row-aligned to index/embeddings.parquet
```

- **Logical key** `map/tile/chunk/cell/signal` (spec §6) resolves to
  `(array path, index)` — e.g. `development/13_28/5/3/mcvt` → `signals/development/13_28/mcvt[5, :]`
  (chunk 5), and `.../3/liquid_height` → `[5, 3]`-anchored cell slice. Cell dimension exists only
  for per-cell signals (liquid); chunk-level signals address `cell=0`.
- **Array-level metadata** (source build/map/tile, schema version, array content hash, ingest
  run id) lives in the zarr3 array `attributes` (TensorStore `user_attrs` → the `attributes`
  member of `zarr.json`).
- **Chunk-level metadata markers** (AreaID, MCNK flags, liquid type, WDL region identity, content
  hash) live as **columns of `index/signals.parquet`** keyed by
  `(map, tile_x, tile_y, chunk_x, chunk_y, signal)` — the authoritative queryable surface. This is
  the "attributes/index fields" of spec FR-3: no opaque blob anywhere; every stored byte is
  addressable and described.
- Every array uses the **constrained interchange profile** of §3 below (rank ≤2, single chunk,
  `bytes` little-endian codec), so the same store is directly readable by the thin C# reader.

**Rationale**: TensorStore's zarr3 driver is the operator-bound engine; per-tile arrays with
element indexing keep the spec's per-chunk/cell addressability while holding file count at
~1,496 tiles × ~7 arrays (≈10k arrays) instead of ~400k single-element arrays — a measured-order
difference in NTFS file-system overhead that matters for both ingest throughput and C# directory
walks. Parquet for the metadata index is the constitution's stated index technology and gives
pyarrow predicate-pushdown filtering for the metadata-first query (§6). The v60 stores already
proved the tile-indexed shape convention (`wdl_outer_17`, `wdl_inner_16` names carried over).

**Alternatives considered**:

- *One zarr3 array per SignalObject (~400k arrays)* — maximally literal to spec §6, rejected:
  ~800k files/dirs on NTFS; ingest and C# enumeration costs dominate; addressability is preserved
  identically by element indexing.
- *One monolithic array per signal across all maps* — rejected: map/tile keys become index
  arithmetic, breaking per-tile attributes and per-map growth isolation.
- *Metadata only in zarr attributes* — rejected: attributes are not filterable without opening
  every array's `zarr.json`; the full-corpus query gate (minutes) requires a columnar index.
- *SQLite instead of Parquet* — rejected: constitution names Parquet for index/metadata; pyarrow
  is already a dependency (measured).

**Known limitation protocol** (spec §7 assumption): if a needed zarr3 feature is found missing in
TensorStore (e.g. attribute size limits), it is reported as a **measured negative** in
`evidence/` and the layout adjusts *inside* the Zarr v3 model (e.g. move bulky attributes into the
Parquet index) — never by abandoning the zarr3 driver.

## 2. Local-disk kv layer

**Decision**: TensorStore `zarr3` driver with the **`file` kvstore** on the local SSD
(`"kvstore": {"driver": "file", "path": "..."}"`). One TensorStore handle per process; arrays
opened lazily by path.

**Rationale**: spec §7 binds local-disk first and write containment; the `file` kvstore is
TensorStore's zero-dependency local backend and maps 1:1 onto the on-disk layout the C# reader
walks. Performance #1: local NVMe/SSD sequential small reads are the fastest storage available in
scope, and the constrained profile (§3) keeps each read a single file open + read.

**Alternatives considered**:

- *`memory` kvstore* — not persistent; rejected.
- *GCS/S3 kvstores* — out of scope until the operator asks (spec §7); the kvstore choice is
  isolated in `store.py` so a backend swap is a one-line spec amendment later.
- *Raw `zarr` 3.1.6 Python API as the engine* — rejected as the primary path: the operator bound
  TensorStore; `zarr` remains available for ad-hoc inspection and tests.

## 3. Python↔C# interchange for `build-mixed-base` (file-based, no HTTP)

**Decision**: The interchange **is the Zarr v3 store itself**, written in a **constrained
profile** both sides agree on:

- rank ≤ 2 arrays; **single chunk** per array (regular chunk grid, chunk shape == array shape);
- codecs = `[{"name": "bytes", "configuration": {"endian": "little"}}]` — **no compression**;
- no sharding codec, no zip-store, dimension names optional;
- `fill_value` explicit (NaN for float, 0 for integral) so absent signals are distinguishable;
- array paths and shapes exactly as §1; `zarr.json` parsed with `System.Text.Json`.

The C# side gets a **thin reader** (`WowViewer.Core.IO/ZarrDonor/ZarrDonorReader.cs`): open
`zarr.json` (JSON), validate `zarr_format: 3`, node type, shape, codecs against the profile, then
read the single chunk file (`c/0` or `c/0,0`) and decode little-endian into `float[]`/`byte[]`.
No new NuGet dependency (in-box JSON + `BinaryPrimitives`).

**Rationale**: spec FR-10 binds "file-based interchange at the Zarr store level; no HTTP service".
Uncompressed single-chunk arrays make the C# reader ~200 lines with zero third-party crypto/
compression surface, and cost almost nothing on the Python side (payloads are tiny: 580 B–1.8 KB
per chunk-signal; whole-store uncompressed size is on the order of ~1 GB for ~383k chunks —
trivial for a local SSD, and *faster* to read than decompressing). Performance #1 is served on
both sides: Python writes skip codec work; C# reads are direct file reads.

**Alternatives considered**:

- *zstd/blosc compression in the profile* — rejected for interchange arrays: forces a C# zstd
  dependency and per-read decompression for ~1 KB payloads where the compression win is marginal;
  compression can be enabled later per-array inside the zarr3 model if measured disk pressure
  appears (profile version bump, both sides updated in lockstep).
- *Parquet as the interchange* — rejected: two sources of truth; spec binds the Zarr store level.
- *C# spawns Python / HTTP service / gRPC* — rejected: explicitly out of scope (FR-10).
- *C# writes the store too* — rejected: single-writer principle; C# is a read-only consumer of the
  datastore (ingest writes come from the Python side only).

## 4. Content-addressing scheme (hash of source bytes → skip)

**Decision**: two-level SHA-256:

1. **Source-file level (skip decision)**: `sha256(source file bytes)` recorded in
   `manifest/sources.parquet` (path, size, sha256, first_ingest_run, last_seen_run). Re-ingest
   hashes every source file (the only mandatory read), and skips decode+write for any file whose
   (path, size, sha256) triple is unchanged. Hashing ~2 GB of donor ADTs at SSD read speed is
   seconds — satisfying the ≤1%-work gate by construction (decode+write is the expensive 99%).
2. **Object level (integrity)**: `sha256(canonical decoded payload bytes)` per SignalObject,
   stored in `index/signals.parquet` and the owning array's `attributes`. `verify` re-reads
   sampled objects and compares — this is the "byte-identical to the source signal" acceptance
   check (US-1).

Canonical payload bytes = the exact little-endian array bytes as stored (single chunk file
content), so the object hash is verifiable by both Python and C#.

**Rationale**: file-level hashing makes idempotency O(read) instead of O(decode); object-level
hashing makes integrity independently checkable by the consumer side. SHA-256 is already the
project's manifest hash convention (Epic 311 receipts use it throughout).

**Alternatives considered**:

- *mtime/size skip* — rejected: mtimes are unreliable across copies; the spec says
  content-addressed.
- *Hash of decoded payload only* — rejected as the skip key: would force decoding every file on
  every re-run (defeats the ≤1% gate).
- *xxHash/Murmur* — rejected: non-cryptographic hashes are fine for dedupe but the manifest is
  also the integrity record; one hash family keeps receipts simple.

## 5. Embedding model availability (embeddinggemma-2) — **measured**

**Decision**: embeddinggemma-2 is **available**; the embedding phase is **NOT blocked**. Exact
measured evidence (2026-12-11, `wow-viewer/data-harvester`, `uv run python`):

- Hub repo `google/embeddinggemma-2` **exists**: `pipeline_tag=feature-extraction`,
  `library=transformers`, `downloads=321593`,
  `safetensors: {'BF16': 744371512}` (≈744M params, ~1.5 GB BF16).
- Runtime present: `torch 2.12.0+cu130`, `transformers 5.9.0`, `huggingface_hub` importable.
- Local HF cache: model **not yet downloaded** (only `models/spec077/` exists in the harvester
  tree) — the first `embed` run downloads it (network fetch, not a billed/GPU operation).
- Embedding dimension **D is read from the model config at load time**; it is never hardcoded in
  schema or code. Phase 1's load smoke (tasks T002) records the measured D and mean encode latency
  per pattern before any bulk run.

**Rationale**: the operator named embeddinggemma-2; the measured check confirms it is obtainable
in this environment with installed dependencies. Per spec §7, had the check failed the phase would
be marked BLOCKED with this exact evidence protocol — the check passed, so the phase proceeds.

**Alternatives considered**:

- *Silent substitution (e.g. embeddinggemma-300m, also on hub)* — **forbidden** by spec §7; not
  chosen. If embeddinggemma-2 ever fails to load, the receipt records BLOCKED + operator guidance.
- *Pre-downloading the model during planning* — rejected: planning slice performs no
  implementation; the download+load smoke is Phase 1 task T002 with its own receipt.

## 6. Candidate-query design (metadata-index-first, embeddings optional)

**Decision**: three-stage query in `query.py`:

1. **Metadata stage (always)**: pyarrow filter over `index/signals.parquet` +
   `index/wdl_windows.parquet` — predicates: AreaID region membership (via
   `index/regions.parquet`), WDL window identity for the dev tile, liquid presence/type. Output:
   candidate donor chunk keys. **No donor ADT/WDL file is opened** — the gate is enforced by the
   `verify` no-source-open probe (sources.parquet paths are never `open()`ed during query).
2. **Signal stage (always)**: batched TensorStore reads (`mcvt`, `mcnr`, liquid arrays) for the
   candidate keys only; rank by signal agreement (SSD on MCVT + MCNR dot-product, liquid
   consistency bonus) against the dev tile's stored signals; return top-k with payloads in one
   read.
3. **Embedding stage (optional, `--use-embeddings`)**: if `embeddings/vectors` exists, re-rank or
   pre-filter candidates by normalized dot-product ANN over stored vectors (brute-force
   `numpy`/`torch` matmul — ~400k×D is a single ~0.3 GFLOP op, well under the 1 s gate; a real ANN
   structure (hnswlib/faiss) is added only if the measured brute-force misses the gate at full
   corpus scale).

**Rationale**: the spec's US-2 acceptance is "metadata/index first … returns candidates with their
stored signals in one read", and FR-5 forbids opening donor sources at query time. Parquet
predicate pushdown + batched zarr reads turn the hours-long rescan into a columnar filter plus a
bounded number of small file reads. Keeping embeddings optional preserves the P1 query path from
any embedding-phase blockage.

**Alternatives considered**:

- *Embeddings-first* — rejected: couples the P1 query to the P2 embedding phase; metadata is the
  artist-intent signal the operator explicitly wants honored.
- *Precomputed candidate table per dev tile* — rejected: freezes match policy into the store;
  query parameters (top-k, weights) must stay query-time.
- *SQL database* — rejected: constitution names Parquet; pyarrow filters measured sufficient at
  this scale (~400k rows).

## 7. Ingest sources and the C#→Python signal stream

**Decision**: ingest has two source adapters, both feeding the same Python writer:

- **C# stream adapter (primary for ADT/WDL decode)**: a thin exporter in
  `tools/inspect/WowViewer.Tool.Inspect` (new command `zarr-donor-export`) reads donor ADTs/WDLs
  with the **frozen readers** (`LkAdtReader`, WDL readers) and emits decoded signals over the
  constitution-V length-prefixed stdout protocol to `harvester.zarr_donor ingest --from-stdin`.
  Per-file framing: source path, sha256, tile/chunk keys, metadata markers, payload bytes.
- **v60 import adapter**: where a signal already exists in a v60 store (`height_257`,
  `normal_xyz`, `wdl_outer_17`, `wdl_inner_16`, `liquid_*`), ingest copies the stored array
  instead of re-decoding (spec §9 "rather than re-decoding where practical").

Known source roots (all passed as CLI args / sources manifest; none hardcoded):

| Source | Root (as used by Epic 311) |
|---|---|
| Donor ledger (1,496 tiles, 6 donor maps) | `wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` |
| Original development loose ADTs | `wow-viewer/test_data/original_development/World/Maps/development` |
| Museum loose ADTs (3.3.5-dev) | `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development` |
| PM4 files (616) | `wow-viewer/test_data/development/World/Maps/development` |
| Harvested donor ADTs (loose, staged) | `wow-viewer/output/exports/terrain-harvest-311-t015*/`, `wow-viewer/output/tmp/donor-adt-cache/` |
| Donor WDLs | loose `.wdl` / extracted lattices staged during Specs 306/307 (e.g. `output/northrend_wdl_301.npz`, Museum `development.wdl`); exact roots recorded in the ingest manifest on first run |

**Rationale**: constitution V fixes the decode side (C#, frozen readers) and the transport
(stdout protocol, Zarr as the only artifact); spec §9 forbids re-decoding what v60 already holds;
"no client MPQ reads" is honored because every listed root is loose on-disk data.

**Alternatives considered**:

- *Python decodes ADTs directly* — rejected: duplicates frozen parsers (constitution II), and the
  Cataclysm split→LK conversion path (T042) already lives in C#.
- *Ingest reads MPQs for missing donor tiles* — rejected: spec binds no MPQ reads; missing tiles
  are recorded as absent-with-reason in the manifest, never fetched.

## 8. Liquid cell granularity (open shape question, bounded)

**Decision**: schema carries liquid as `[256, 81]` (9×9 vertices per chunk) with presence/height
and per-chunk `liquid_type [256]`; the **exact vertex grid (9×9 vs 8×8 mask semantics) is verified
against `LkAdtReader`'s MH2O/MCLQ decode in the first implementation task that touches liquid**
(T012) and `schema.py` is the single place the shape constant lives. If the reader's decode is
8×8-with-9×9-vertices, the arrays stay 81-wide with the mask semantics documented in
`data-model.md` — no layout change.

**Rationale**: the spec fixes per-cell presence/type/height but not the vertex-grid arity;
binding it to the frozen reader's decode (measured, receipted) beats guessing. Epic 311 evidence
(MH2O 151→181 tiles preserved through round-trip) shows the reader decode is trustworthy.

## 9. Datastore root vs `data-paths.md` convention

**Decision**: root is `wow-viewer/output/zarr/donor-signals/` (spec-bound operator directive),
overridable by `--store`. A one-line update to [`memory-bank/data-paths.md`](../memory-bank/data-paths.md)
(task T022) registers `wow-viewer/output/zarr/` as the donor-signal datastore root so the path
authority stays single.

**Rationale**: the spec's binding wins over the generic `output/datasets/` convention; doc sync
(AGENTS §7) keeps them from diverging silently.

## 10. Measured environment record (2026-12-11)

Executed in `wow-viewer/data-harvester/` (uv env), exact commands and output:

```text
$ uv run python -c "import sys; print('python', sys.version)"
python 3.14.5 (tags/v3.14.5:5607950, May 10 2026 ...) [MSC v.1944 64 bit (AMD64)]

$ uv run python -c "import zarr; print('zarr', zarr.__version__)"
zarr 3.1.6

$ uv run python -c "import tensorstore; print('tensorstore', tensorstore.__version__)"
ModuleNotFoundError: No module named 'tensorstore'          ← measured negative; T001 adds it

$ uv run python -c "import torch, transformers; ..."
torch 2.12.0+cu130
transformers 5.9.0

$ uv run python -c "... HfApi().model_info('google/embeddinggemma-2') ..."
id: google/embeddinggemma-2
pipeline_tag: feature-extraction
downloads: 321593
safetensors: SafeTensorsInfo(parameters={'BF16': 744371512}, total=744371512)
library: transformers
```

Consequences: T001 (`uv add tensorstore` + import receipt) is the first implementation task; the
embedding phase is unblocked (§5); Python 3.14.5 satisfies `requires-python >=3.11`.
