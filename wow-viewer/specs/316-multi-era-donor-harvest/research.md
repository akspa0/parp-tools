# Research: 316 — Multi-era donor harvest

**2026-12-12**. Repository source inspection, prior-spec evidence and the frozen v50/v60 signal
catalogs only. No harvest, no client scan, no Python job, no GPU run, no build. Every decision below
is a planning decision; each one names the measurement that will confirm or refute it during
implementation.

Inputs read for this pass: [`spec.md`](spec.md) (the contract, unmodified),
[`../313-zarr-donor-datastore/plan.md`](../313-zarr-donor-datastore/plan.md),
[`../313-zarr-donor-datastore/research.md`](../313-zarr-donor-datastore/research.md),
[`../313-zarr-donor-datastore/contracts/ingest.md`](../313-zarr-donor-datastore/contracts/ingest.md),
[`../314-wdl-heightmap-refiner/plan.md`](../314-wdl-heightmap-refiner/plan.md),
[`../314-wdl-heightmap-refiner/data-model.md`](../314-wdl-heightmap-refiner/data-model.md),
[`../285-v65-terrain-interchange/research.md`](../285-v65-terrain-interchange/research.md),
[`../306-pm4-mprr-signal-completeness/spec.md`](../306-pm4-mprr-signal-completeness/spec.md),
[`../309-map-lineage-forensics/spec.md`](../309-map-lineage-forensics/spec.md),
[`../315-donor-brush-matcher/spec.md`](../315-donor-brush-matcher/spec.md) (Amendments A1–A4),
[`../../data-harvester/v50_configs/v50-signals-0_5_3_3368.json`](../../data-harvester/v50_configs/v50-signals-0_5_3_3368.json),
[`../../data-harvester/v50_configs/v50-manifest-template-0_5_3_3368.json`](../../data-harvester/v50_configs/v50-manifest-template-0_5_3_3368.json),
[`../../data-harvester/src/harvester/v60/store.py`](../../data-harvester/src/harvester/v60/store.py),
[`../../data-harvester/src/harvester/v22_zarr_io.py`](../../data-harvester/src/harvester/v22_zarr_io.py),
[`../../memory-bank/data-paths.md`](../../memory-bank/data-paths.md).

---

## R1 — Archive root and revision model

**Decision.** One archive root, `wow-viewer/output/zarr/donor-archive/` (CLI-overridable; any path
outside `wow-viewer/output/` or an operator-supplied root is refused with exit 2). Layout:

```text
donor-archive/
├── zarr.json                       # root attrs: schema_version=donor-archive-v1, archive_id
├── catalog.parquet                 # one row per revision (build, state, counts, digests)
├── revisions/<rev_id>/             # immutable; exactly one build per revision
│   ├── zarr.json                   # attrs: build_id, patch_identity, harvest_run_id, state
│   ├── signals/<map>/<kind>        # dense tile-grid arrays (R2)
│   ├── raw/<map>/<kind>            # raw source bytes, offset-addressed (R3)
│   ├── index/<map>.parquet         # tile/chunk metadata rows
│   └── manifest/                   # sources / tiles / chunks / runs ledgers (R6)
├── correlations/<corr_run_id>/     # derived, archive-level (R7)
├── embeddings/<model_key>/         # derived, archive-level (R9)
├── dbc/<build_id>/<table>.parquet  # DBC name tables (R11)
└── textures/<build_id>/            # PNG payloads, content-addressed (R12)
```

A revision covers **one build**. The five clients yield **seven** revisions: `0_5_3_3368`,
`2_0_1_*`, `3_0_1_8303`, `3_0_1_8334`, `3_0_1_8391`, `3_3_5_*`, `4_0_1_*` (spec FR01: the three
3.0.1 beta builds are separate revisions because their map content differs).

**Rationale.** FR06 requires additive revisions with consumer pinning; FR01 requires per-build
publication. Derived layers (correlations, embeddings) are archive-level because they span builds —
putting them inside a revision would duplicate every cross-build pair and make a rebuild of one
build invalidate unrelated data.

**Alternatives considered.** Single mutable store (rejected: no pinning, no rollback, violates
FR06). Per-map revisions (rejected: 100+ revisions per build, catalog churn, no consumer value).
Correlations stored inside revisions (rejected: cross-build pairs have no single owning revision).

---

## R2 — Direct addressing: dense tile grid with per-tile chunking

**Decision.** Every fixed-shape per-tile signal is one array per `(map, kind)` with leading
dimensions `[64, 64]` (the ADT tile grid) and Zarr chunk shape `[1, 1, …]`. Per-chunk signals add a
`256` dimension (MCNK index, row-major) with chunk shape `[1, 1, 256, …]`. Presence is explicit:
`present/<map>/<kind>` is `uint8 [64,64]` for tile-level kinds and `uint8 [64,64,256]` for
chunk-level kinds. An address resolves to array index arithmetic — no index lookup on the payload
path:

```text
(build, map, tile_x, tile_y, chunk_row, chunk_col, kind)
  → revisions/<rev>/signals/<map>/<kind>[tile_y, tile_x, chunk_row*16 + chunk_col, ...]
```

**Rationale.** Spec 313's research recorded that allocating one array per MCNK produced excessive
metadata; a dense grid with tile-aligned chunks gives O(1) addressing, exactly one chunk read per
tile, and costs nothing on disk for unwritten tiles (Zarr chunks are absent until written). It also
makes FR01a's "retrievable by (build, map, tile, chunk, kind) alone" literally true — the address is
the index.

**Alternatives considered.** One array per chunk (rejected: ~1M objects per map, metadata
explosion, slow open). Ragged flat arrays plus offsets for fixed-shape signals (rejected: loses O(1)
addressing; retained only for genuinely variable-length data, R3). Parquet-only storage (rejected:
payloads are arrays, not rows; row-group reads are the wrong granularity).

---

## R3 — Variable-length data: typed ragged flat arrays plus offsets

**Decision.** Placements (MDDF/MODF), liquid instances, texture layers, MTEX path lists and raw
chunk bytes are stored as a flat array plus a per-tile offset array:
`<kind>_offset` `int64 [64,64]` and `<kind>_data` `[N, …]` with the exact per-tile count derived
from consecutive offsets. Integer identifiers (uniqueId, nameId, modelId) are stored as `int32`/
`int64`, never as `float32`.

**Rationale.** [`../285-v65-terrain-interchange/research.md`](../285-v65-terrain-interchange/research.md)
R3 found the v60 builder stacks first shapes, zero-substitutes differing shapes and omits
missing-signal rows — a silent-corruption defect. R4 found float-cast placement IDs lose precision
above float32's exact integer range. The v22 pattern
([`v22_zarr_io.py`](../../data-harvester/src/harvester/v22_zarr_io.py)) already uses
`mddf_placement_offset` / `mddf_placement_data` / `mddf_unique_ids`; 316 adopts it as the ragged
contract.

**Alternatives considered.** Per-tile ragged Zarr groups (rejected: metadata explosion, slow open).
NPZ side-cars (rejected: not addressable, not revisioned, opaque to the index). First-shape stacking
(rejected: the exact v60 defect 285 documents).

---

## R4 — Stream protocol between the C# decoder and the Python writer

**Decision.** Extend the established length-prefixed stdout transport to `donor-stream-v1`:

```text
frame  := magic "D316" (4 bytes) | body_len (uint32 LE) | body
body   := header_len (uint32 LE) | header (UTF-8 JSON) | payload (raw bytes)
stream := frame* | "ENDS" sentinel
```

The JSON header carries `stream_version`, `build_id`, `map`, `tile_x`, `tile_y`, `chunk_row`,
`chunk_col`, `kind`, `dtype`, `shape`, `payload_sha256`, `source_path`, `source_sha256`,
`source_bytes_sha256`, `era_profile`, `raw` (bool), and the metadata markers `area_id`,
`mcnk_flags`, `liquid_type`, `wdl_region_id`. Diagnostics go to stderr only.

**Rationale.** The transport already exists and is constitution-V sanctioned
([`../313-zarr-donor-datastore/contracts/ingest.md`](../313-zarr-donor-datastore/contracts/ingest.md);
`harvest-stream`'s `NPZB` precedent in
[`../../docs/dataset-preparation-userguide.md`](../../docs/dataset-preparation-userguide.md)). A
self-describing JSON header keeps the frame versionable without a schema registry, and a per-frame
`payload_sha256` lets the Python writer make its skip decision per signal rather than per file —
which is what makes a killed harvest resumable mid-tile (R6).

**Alternatives considered.** Protobuf/flatbuffers (rejected: new dependency, no measured need, and
the header is small). One frame per source file carrying all signals (rejected: a 4.0.1 tile is
three files and a 0.5.3 tile is one; per-signal frames let the writer commit partial tiles and
resume). NPZ blobs (rejected: 285 R3/R5 — opaque, dtype-lossy, no per-signal addressing).

---

## R5 — Multi-threaded harvest

**Decision.** The C# exporter takes `--workers N` (default `min(8, logical cores)`). Each worker
owns its own archive-reader instance (MPQ/CASC readers are not thread-safe). Frames are serialized
through one mutex-guarded stdout writer so a frame is never interleaved. The Python writer is a
single consumer with a bounded queue and per-tile batch commits.

**Rationale.** Spec US2 states MPQ reading is the bottleneck; decode parallelizes cleanly while
store writes must serialize on TensorStore transaction boundaries. A bounded queue caps memory when
decode outruns the writer. One writer also keeps chunk write order deterministic, which the
determinism gate needs.

**Alternatives considered.** Multiple pipes or child processes (rejected: lifecycle and ordering
complexity with no measured gain). Parallel Python writers (rejected: TensorStore write contention,
non-deterministic chunk ordering, harder resume accounting).

---

## R6 — Resumability and revision publication

**Decision.** Three ledgers under `revisions/<rev>/manifest/`:

| ledger | key | purpose |
|---|---|---|
| `sources.parquet` | `source_path` | file-level SHA-256, size, first/last run, status |
| `tiles.parquet` | `(map, tile_x, tile_y)` | per-tile source digests, chunk counts, status |
| `chunks.parquet` | `(map, tile_x, tile_y, chunk)` | per-chunk status and payload digests |

A revision is written in `state=staging`. `finalize` writes `revisions/<rev>/COMPLETE.json` (counts,
digests, wall-clock) and the `catalog.parquet` row, flipping `state=complete`. Consumers refuse a
non-`complete` revision with exit 1 and the revision id in the message.

**Rationale.** FR06 and US1 require that an interrupted harvest leaves the last complete revision
usable and never publishes a partial revision as complete. Per-chunk status is what lets a resumed
run skip completed chunks inside a partially harvested tile instead of re-reading the whole tile.

**Alternatives considered.** File-level skip only (rejected: a kill mid-tile re-reads the tile).
Atomic directory rename (rejected: Zarr writes are incremental; a rename proves nothing about
completeness). Trusting a run counter (rejected: not evidence).

---

## R7 — Cross-map correlation design (FR01b)

**Decision.** Three persisted stages, one run id:

1. **Candidate generation** — per-tile WDL signature (17×17 outer + 16×16 inner, D4-canonicalized,
   quantized to 8-bit codes) joined on exact/near-exact buckets; plus a minimap descriptor (32×32
   luma, D4-canonicalized) bucket join; plus optional embedding ANN. Every candidate row records
   `candidate_source` ∈ {`wdl-hash`, `minimap-hash`, `embedding`}.
2. **Chunk verification** — for each candidate tile pair, per-chunk MCVT match under all 8 D4
   transforms with a Z-scale fit (R8), joined with AreaID equality, MCNK flag agreement and minimap
   similarity.
3. **Block aggregation** — contiguous chunk/tile matches sharing one (source region, transform,
   z_scale) collapse into `PasteBlock` rows: the coherent macro paste of Spec 315 A1/A4.

Outputs: `correlations/<run>/pairs.parquet`, `chunk-matches.parquet`, `blocks.parquet`, `run.json`.

**Rationale.** All-pairs chunk matching is O(tiles² × 256 × 8) and infeasible. WDL and minimap
signatures are the cheap whole-tile signals the operator named (A4 is explicitly minimap-first), and
chunk verification keeps exact shape authority. Persisting blocks makes A1's "coherent region" the
queryable unit rather than a post-processing step each consumer re-implements.

**Alternatives considered.** Brute-force all-pairs MCVT (rejected: cost). Cell-level matches only
(rejected: A1 says cells are evidence, not the output unit). On-demand sweep at query time
(rejected: FR01b says pre-computed).

---

## R8 — Z-scale fit and transform semantics

**Decision.** For a candidate chunk pair, fit `h_target ≈ s · T(h_donor)` where `T` is one of the 8
D4 transforms and `s` is a least-squares slope through the origin over finite anchors. Accept when
`|s − 1| ≤ 0.5` **or** residual RMSE ≤ 0.5 yd. Store `transform_id` (0..7), `transform_matrix`
(2×2 `int8` plus offset), `z_scale`, `z_scale_residual_yd`, `n_anchors`.

**Rationale.** Spec 315 R3 requires a single per-match scalar Z scale; storing the matrix makes the
transform reproducible without re-deriving D4 ordering at every consumer. The dual acceptance rule
keeps genuinely rescaled pastes while rejecting coincidental fits.

**Alternatives considered.** Per-anchor scale (rejected: 315 R3 says one scalar). Free affine fit
(rejected: overfits, no operator basis). Transform-only, no scale (rejected: 315 R3 exists because
scaled copies are real).

---

## R9 — Embedding index

**Decision.** `embeddings/<model_key>/vectors` is a rank-2 `float32 [N, D]` array, L2-normalized at
write time, with `index.parquet` row-aligned to it. `model_key = <model_id>@<model_revision>#<finetune_run_id>`.
Queries are **exact brute-force dot product** over the stored vectors. An ANN structure is added
only if the measured p95 misses the <1 s gate, and then with a pinned `ann_build_id` recorded in the
index. Retrieval units are explicit: `cell-shape` (primary), `tile-shape` (secondary),
`texture-descriptor`, `minimap-descriptor`; a query names its units and never mixes spaces silently.

**Rationale.** FR04 and US2b require identical results after a cold restart and require that
embedding similarity never authorizes a write or suppresses an exact match. Exact ranking is the
only way to guarantee both. Separate `model_key` directories keep base and fine-tuned spaces from
contaminating each other.

**Alternatives considered.** HNSW from the start (rejected: approximate, non-deterministic
tie-breaking, unnecessary at this scale). One mixed vector per tile (rejected: destroys unit
semantics and the exact-match authority rule).

---

## R10 — Fine-tuning boundary (unsloth, operator-owned)

**Decision.** Fine-tuning code lives under `data-harvester/` and follows the unsloth guide. The base
model is resolved from the operator's on-disk library — the operator named `J:\fresh\models\LLM\`,
recorded here as an operator note and never as a source default. Every fine-tune run writes
`finetune/<run_id>/run.json` (base model id + revision, dataset digest, hyperparameters, adapter
digest) and produces a new `model_key`. Training and inference GPU runs are operator-owned and are
never executed by the agent.

**Rationale.** FR09 plus AGENTS §5 (operator owns GPU jobs). A new `model_key` per run keeps the
base space intact and makes every embedding row auditable back to the exact weights that produced
it.

**Alternatives considered.** Fine-tune in place over the base model (rejected: destroys the base
space, breaks reproducibility). Auto-download from the hub at run time (rejected: the operator owns
the model library and network policy).

---

## R11 — DBC metadata resolution (FR08)

**Decision.** C# resolves DBC names at ingest using the existing tooling —
[`DbcTableLoader.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcTableLoader.cs) (WDB2+ / Cataclysm),
[`DbcReader.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcReader.cs) (WDBC),
[`AreaIdMapper.cs`](../../src/core/WowViewer.Core.IO/Dbc/AreaIdMapper.cs),
[`DbcLiquidTypeTable.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcLiquidTypeTable.cs),
[`LightDbcCatalog.cs`](../../src/core/WowViewer.Core.IO/Lighting/LightDbcCatalog.cs),
[`MapDirectoryLookup.cs`](../../src/core/WowViewer.Core.IO/Dbc/MapDirectoryLookup.cs),
[`GroundEffectLookup.cs`](../../src/core/WowViewer.Core.IO/Dbc/GroundEffectLookup.cs). Per-build
name tables are written once to `dbc/<build_id>/<table>.parquet`; Python joins by id and never
parses DBC.

**Rationale.** AGENTS §"the data tooling is C#" and FR10 (decode stays in C#). A Parquet name table
is the cheapest join surface, is revision-independent, and keeps query time free of client-file
access (FR05).

**Alternatives considered.** Python DBC parsing (rejected: duplicates frozen readers, violates
FR10). Resolve names at query time (rejected: repeated cost, and the query path must not touch
client files).

---

## R12 — Texture image interoperability (operator directive, 2026-12-12)

**Operator directive received during this planning pass:** *"include tileset images decoded to png
for interoperability downstream in the dataset, please, that goes for object textures, too, so we
can build segmentation models specifically for WoW data."*

**Decision.** Decode tileset textures (MTEX → BLP) and object textures (MDDF/MODF model textures) to
PNG, content-addressed under `textures/<build_id>/`, with `textures/index.parquet` carrying
`texture_id`, `dbc_name`, `source_blp_path`, `sha256`, `width`, `height`, `has_alpha`,
`decode_profile`. PNG is an **additional** payload: the raw BLP bytes and the decoded RGBA array
remain addressable, so FR02's lossless round-trip is untouched.

**Rationale.** Downstream segmentation models need interoperable images, not BLP. Content
addressing dedupes the shared texture pool (the same tileset appears across many tiles and maps) and
keeps re-harvest cheap.

**Recorded caveat.** [`../285-v65-terrain-interchange/research.md`](../285-v65-terrain-interchange/research.md)
R7 records that `BlpRgbReader` strips alpha and that `BlpSummaryReader` exposes format/mip/header
metadata. The PNG lane therefore needs an alpha-preserving decode path, or an explicit
`has_alpha=false` record per texture. This plan does **not** claim alpha fidelity until it is
measured; the receipt must state which decode path produced each PNG.

**Alternatives considered.** Store BLP only (rejected: not interoperable). Store PNG only
(rejected: lossy, breaks FR02). Decode PNG at query time (rejected: repeated cost, and the query
path must not touch client files).

---

## R13 — C# consumer read path (FR09 versus Spec 315 R7)

**Decision.** Python owns TensorStore and every write. C# consumers read through the constrained
**plain-file Zarr v3 reader** already specified by Spec 313
([`../313-zarr-donor-datastore/plan.md`](../313-zarr-donor-datastore/plan.md) — `ZarrDonorReader.cs`,
`zarr.json` + chunk files, no TensorStore binding). No C# TensorStore plugin is built.

**Rationale.** FR09 is explicit and overrides the workspace's C# data-tooling default for this spec.
The plain-file reader keeps Spec 315's matcher in C# without a TensorStore binding and without a
process hop on a sub-second path.

**Recorded tension (operator action, not a spec edit).** Spec 315 R7 says "C# TensorStore donor
datastore". That wording is superseded for the storage engine by 316 FR09; the accurate statement is
"C# reads the Zarr v3 archive through the plain-file reader". This pass does not modify any
`spec.md`; the operator should amend 315 R7 when convenient.

**Alternatives considered.** C# TensorStore plugin (rejected: FR09). A Python query service for
every C# read (rejected: adds a process hop to a <1 s path, and FR05 wants explicit failures, not a
service dependency).

---

## R14 — Era normalization (FR02)

**Decision.** One normalized record shape per `(tile, chunk)` with `era_profile` ∈
{`alpha-0.5.3`, `lk-monolithic`, `cata-split`}. MCNK header fields are read at the measured offsets
for **every** era — `posX` 0x68, `posY` 0x6C, `posZ` 0x70 — with the 2026-12-12 ground-truth
evidence as the authority (Spec 315 A3, commit `8ca39743`). Alpha reversed tags and headerless MCNK
are handled by the frozen alpha readers. Split companions (`_obj0`/`_obj1`/`_tex0`/`_tex1`) merge
into the same tile record with per-companion provenance. Raw source bytes are retained per chunk.

**Rationale.** FR02 plus A3: the historical PM4/MPRR failure was our ADT writer's MCNK header tail,
not the data. Normalizing at ingest is what lets every consumer ignore era differences; retaining
raw bytes is what makes US3's byte-parity replay possible.

**Alternatives considered.** Per-era schemas (rejected: every consumer would branch on era).
Normalize without raw bytes (rejected: breaks byte-parity replay). Trust per-era header offsets
(rejected: the measured layout is the authority, and the 2026-12-12 evidence covers all eras).

---

## R15 — Replay and the zero-source-read proof (FR05)

**Decision.** `verify --no-source-reads` runs a reconstruction with the source roots replaced by a
guard that raises on any open. Any source access fails the gate. A cache miss or a non-`complete`
revision is an exit-1 failure that names the missing address.

**Rationale.** FR05 demands explicit failure and never a silent fallback. A guard is stronger
evidence than a code review, and it is cheap to run on every receipt.

**Alternatives considered.** Filesystem auditing (rejected: platform-specific, weaker). Trusting the
code path (rejected: not evidence).

---

## R16 — Performance targets and measurement

**Decision.** Record measured numbers (never promises) for: direct-address read latency (cold and
warm), per-build ingest throughput (tiles/min and MB/s), correlation sweep wall-clock, embedding
query p95, and replay wall-clock versus the direct-MPQ path. Planning targets: direct address
< 50 ms warm; embedding query < 1 s p95 (spec success criterion 2); ingest bounded per build with the
number measured.

**Rationale.** Spec 313's "performance is #1" intent carries into the archive that replaces it, and
success criterion 2 names the < 1 s p95 gate explicitly.

**Alternatives considered.** No targets (rejected: unmeasurable acceptance). Promised numbers
(rejected: AGENTS §9 — receipts carry real output, not estimates).

---

## R17 — Consumer-driven signal requirements (A12)

**Decision.** The required signal set is derived from the current consumers, not from
the v50/v60 catalogs. Required = 33 kinds (terrain, textures/layers, liquid, WDL,
`minimap_rgb`, placements, PM4, raw custody); derived-optional = 6 (`mcly_tileset_ids`,
`mddf_mask`, `modf_mask`, `object_mask`, `normal_mask`, `mcnr_mask_257`); deferred = 26
(loss/weight masks, object occlusion chain, object-sieve rows, minimap extras,
`texture_png`, WDL presence grids, `mcsh`, `raw_chunk`, `shadow_mask`). Full table and
per-consumer evidence: [`contracts/signal-requirements.md`](contracts/signal-requirements.md).

**Normals.** `mcnr` (raw) and `normal_xyz` (decoded 257×257×3) are both required for
every era. The exporter currently emits `normal_xyz` only for alpha; LK/Cata tiles
carry raw `mcnr` but no decoded grid. Normals carry the shading detail that keeps
flat-looking terrain readable, so the LK path must decode MCNR into `normal_xyz` too.
The validity masks (`normal_mask`, `mcnr_mask_257`) are derived-optional: they mark
real normals versus the transfer's neutral up-normal fallback.

**Rationale.** The v50/v60 catalogs were built for large-corpus ML training. The
current work is donor-tile restoration: the transfer reads 17 kinds, correlation reads
6, the atlas reads 2, and the PM4 fallback reads 3. Harvesting the other 31 kinds
costs storage and run time for data no current consumer reads. The operator's
directive is explicit: "we are doing different work than last time; we have less need
for lots of data."

**Alternatives considered.** Keep the full catalog as required (rejected: it makes
every deferred kind a permanent coverage gap and inflates the harvest). Drop the
deferred kinds from the registry (rejected: a future ML lane may want them; keeping
them registered with `deferred` status preserves the option at no harvest cost).

**Consequence.** `coverage.py` gains a `deferred` state; only a required kind with no
rows is `not-harvested`. `--kinds required` becomes the exporter default.

---

## Open items carried into `tasks.md` (not resolved here)

| Item | Why it stays open | Who closes it |
|---|---|---|
| Alpha-preserving BLP decode path for the PNG lane | R12 caveat; needs a measured decode comparison | implementation task + receipt |
| Exact patch identity per client root | Spec assumption: recorded per harvest, not hardcoded | operator supplies roots; harvest records fingerprints |
| Object-sieve library availability (5,841 assets) for `object_*` masks | Depends on the Spec 134/139 lane's on-disk state | implementation task records present/absent per row |
| Correlation sweep cost at full scale | Candidate generation is bounded but unmeasured | operator-owned sweep run + receipt |
| Spec 315 R7 wording ("C# TensorStore") | Superseded by FR09; spec edits are operator-owned | operator amendment |
