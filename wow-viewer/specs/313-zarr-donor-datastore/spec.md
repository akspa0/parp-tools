# Spec 313 — Zarr v3 Donor-Signal Datastore with Embedding Search

**Created**: 2026-12-11 · **Status**: Draft (speckit-specify) · **Binding**: operator directive of
2026-12-11 ("we need TensorStore's Zarr v3 driver as the center of our tooling for this task …
performance is #1 … embeddinggemma-2 embedding for instantaneous access to the data patterns …
use speckit").

## 1. Problem statement

The Epic 311 donor pipeline matches donor terrain to development tiles by **re-scanning raw
sources at run time**: donor ADTs are read chunk-by-chunk, WDL files are scanned and matched
window-by-window, and every full-corpus run repeats the same reads. A whole-corpus harvest/apply
cycle takes hours, and the matching quality is capped by what the scan happens to find
("hap-hazard WDL scans and matching of low-res terrain" — operator). The operator's T047 verdict
is that this approach is structurally wrong: the signals exist on disk, but they are not stored in
a form that supports fast, indexed, embedding-assisted retrieval.

## 2. Goal

Make a **TensorStore-backed Zarr v3 datastore the center of the donor tooling**: every donor
terrain signal, at every granularity the pipeline uses (tile → MCNK chunk → terrain cell), stored
once as individually addressable arrays with indexed metadata, so that:

- the mixed-signal base builder (`build-mixed-base`) and the merge read **one fast datastore**
  instead of re-scanning donor ADTs and WDLs;
- donor matching becomes a metadata/index query (with optional embedding search) measured in
  seconds-to-minutes for the full corpus, not hours;
- the stored signals carry the **metadata markers already hidden in the datastream** (AreaID,
  liquid type, flags, WDL region identity) decoded alongside the raw mesh data, so matching can be
  guided by the artist/level-designer's intended region, not just by geometry.

## 3. User scenarios & testing

### US-1: Ingest donor signals into the datastore (P1)

An operator (or the harvest lane) runs one ingest command over the donor corpora already on hand
(6 donor maps' ADTs, the development/Museum loose corpora, donor WDLs, 616 PM4 files). The ingest
writes, per donor map → tile → chunk → cell:

- MCVT heights (145 floats per chunk), MCNR normals (448 bytes per chunk), per-cell liquid
  presence/type/height (MH2O/MCLQ decoded), WDL sample values for the tile's 17×17 lattice and
  its donor-window matches, and the decoded metadata markers (AreaID per chunk, MCNK flags,
  liquid type, WDL region identity).
- Each stored object is individually addressable by a stable key
  (`map/tile/chunk/cell/signal`) and carries the metadata as array attributes.

**Acceptance**: ingesting the 6-donor corpus completes in a bounded, measured time (recorded);
re-ingesting an unchanged corpus is a no-op (content-addressed skip); a sampled object read back
from the datastore is byte-identical to the source signal.

### US-2: Query the datastore for donor candidates (P1)

The base builder / merge asks the datastore for candidates: "given development tile T (its WDL
lattice, its AreaID macro region, its per-chunk signals), return the best-matching donor
tile/chunk candidates ranked by signal agreement". The query uses the indexed metadata first
(AreaID region, WDL window identity, liquid presence) and returns candidates with their stored
signals in one read.

**Acceptance**: a full-corpus candidate query (1,496 tiles) completes in minutes, not hours
(measured, recorded); the candidate set for a sampled tile agrees with what the current
scan-based matcher finds for that tile (no regression in match quality on the sample).

### US-3: Embedding-assisted search over signal patterns (P2)

Signal patterns (per-chunk height/normal/liquid vectors, WDL windows) are embedded with
embeddinggemma-2 and the embeddings are stored in the datastore for approximate nearest-neighbour
search. A user can ask "which donor chunks look like this pattern?" and get ranked results fast.

**Acceptance**: embedding generation over the full corpus completes in a bounded, measured time;
a nearest-neighbour query on a sampled pattern returns its own source chunk as the top hit
(self-retrieval check) and completes in under a second per query.

### US-4: Consumers switch to the datastore (P2)

`build-mixed-base` (and, where the operator approves, the merge's donor resolution) reads donor
signals from the datastore. The scan-based path remains available behind a flag for cross-checks.

**Acceptance**: `build-mixed-base --from-datastore` produces a base whose per-tile terrain-source
manifest matches the scan-based build on a sampled tile set; the datastore-backed run's wall-clock
is recorded and compared against the scan-based run.

## 4. Functional requirements

1. The datastore uses the Zarr v3 data model through TensorStore (operator-binding: "TensorStore
   use its Zarr v3 driver as the center of our tooling").
2. Every donor signal is stored per tile/chunk/cell as an individually addressable object; no
   signal is stored only as an opaque blob.
3. Metadata markers decoded from the datastream (AreaID, MCNK flags, liquid type, WDL region
   identity, source build/map/tile) are stored alongside the raw signals as attributes/index
   fields.
4. Ingest is idempotent and content-addressed: unchanged sources are skipped, changed sources are
   re-ingested, and the ingest manifest records what was written.
5. Reads for a full-corpus candidate query must not open every donor ADT/WDL file; the datastore
   is the read path.
6. Embeddings are generated with embeddinggemma-2 over stored signal patterns and stored for
   nearest-neighbour search; embedding generation is resumable and content-addressed like ingest.
7. All writes stay under `wow-viewer/output/` (datastore root under `wow-viewer/output/zarr/` or
   an operator-supplied path); no desktops, drive roots or OS temp.
8. Python work lives in `wow-viewer/data-harvester/` under its `uv` environment; performance
   (throughput and query latency) is the #1 requirement and every phase records measured numbers.
9. The existing scan-based matcher stays available for cross-validation; the datastore must not
   regress match quality (sampled tile agreement is the gate).
10. The C# side (`build-mixed-base`) consumes the datastore through a thin reader (file-based
    interchange at the Zarr store level; no HTTP service in scope).

## 5. Success criteria

- Full-corpus ingest of the 6-donor corpus completes with a measured wall-clock recorded in the
  receipt, and a re-run with unchanged sources does ≤1% of the work (content-addressed skip).
- A full-corpus candidate query (1,496 tiles) completes in minutes (measured), vs the current
  hours-long scan; the measured speedup is recorded.
- Sampled candidate agreement: for ≥50 sampled development tiles, the datastore-backed candidate
  set agrees with the scan-based matcher's set (same best donor tile/chunk or a documented,
  justified difference).
- Embedding self-retrieval: for ≥100 sampled stored patterns, the top-1 nearest neighbour is the
  pattern itself; per-query latency < 1 s.
- `build-mixed-base --from-datastore` produces a base whose sampled tiles are byte-identical in
  terrain to the scan-based build; the mixed-base manifest counts (original / museum-terrain /
  blank) agree.
- All gates' evidence (commands, exit codes, measured numbers) lands in
  `specs/313-zarr-donor-datastore/evidence/` per AGENTS §9.2.

## 6. Key entities

- **SignalObject**: one stored array — key `map/tile/chunk/cell/signal`, payload (MCVT floats,
  MCNR bytes, liquid cell mask/heights, WDL samples), attributes (AreaID, flags, liquid type,
  source build/map/tile, content hash).
- **RegionMacro**: AreaID-guided macro view of a donor region (which tiles/chunks belong to the
  artist's intended region), derived from AreaID + WDL region identity.
- **Embedding**: vector for a SignalObject pattern (embeddinggemma-2), stored for ANN search,
  keyed to the SignalObject.
- **IngestManifest**: per-run record of sources read, objects written, skipped (unchanged),
  failures; content-addressed.
- **CandidateQuery**: the base builder's/merge's request (development tile signals + metadata) and
  the ranked donor candidates returned.

## 7. Assumptions

- The donor corpora on hand (6 donor maps' ADTs, development/Museum loose corpora, donor WDLs,
  616 PM4 files) are the ingest sources; no client MPQ is read or indexed (consistent with Epic
  311's binding).
- embeddinggemma-2 is the operator-named embedding model; if it is unavailable in the environment,
  the spec's embedding phase is blocked pending operator guidance (not silently substituted).
- TensorStore's Zarr v3 driver supports the array/attribute layout required; if a limitation is
  found, it is reported as a measured negative with the layout adjusted inside the Zarr v3 model.
- The datastore is local-disk first (write containment); sharding/object-store backends are out of
  scope until the operator asks.

## 8. Scope boundaries

- **In scope**: ingest, indexed metadata, candidate queries, embeddings + ANN search, the
  `build-mixed-base` consumer switch, measured performance gates.
- **Out of scope**: changing the byte-level ADT writer, the merge's 28-field precedence table, the
  G3/G4 gates, ML training/GPU jobs (operator-owned), any client MPQ indexing, viewer runtime
  changes.

## 9. Dependencies

- Epic 311's T047 mixed-signal base builder (the primary consumer; its per-tile terrain-source
  manifest is the acceptance comparator).
- The existing data-harvester zarr work (donor `v60` stores: `height_257`, `normal_xyz`, `mcly_*`,
  `alpha_256`) — this spec supersedes those stores' role as the donor read path and should ingest
  from the same decoded signals rather than re-decoding where practical.
