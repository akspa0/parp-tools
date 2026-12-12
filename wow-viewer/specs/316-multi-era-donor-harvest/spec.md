# Spec 316 — Multi-era donor harvest into a TensorStore/Zarr v3 archive with Gemma embeddings

**2026-12-12 · Planned · Implementation pending.** Supersedes the single-build scope of
[Spec 313](../313-zarr-donor-datastore/spec.md) (8303-only replay store) and feeds
[Spec 315](../315-donor-brush-matcher/spec.md)'s brush matcher and the donor-tile transfer
design. The old v50/v60 zarr datasets were deleted in the 2026-12-12 output cleanup; they did
not fit the donor-tile design and are not migration sources — this spec builds their replacement
from the clients directly.

**Harvest every usable map data bit from the 0.5.3, 2.0.1, 3.0.1, 3.3.5 and 4.0.1 clients into
one revisioned TensorStore-backed Zarr v3 archive, indexed by Gemma embeddings, so any map from
any era can be reconstructed — or queried — from a single source of truth.**

The 3.0.1 era means **all three pre-release builds in the operator's client library (8303,
8334, 8391)** — each harvested as its own revision (operator directive 2026-12-12), because the
beta builds differ in map content. Minimaps are a first-class harvest payload: whole-tile
minimap comparison across maps is how large copy-pasted tile blocks are discovered (Spec 315
Amendment A4 — e.g. Emerald Dream pasted onto Development, Development fragments inside
Drak'Theron Keep).

The archive is the donor side of the reconstruction pipeline: the brush matcher, the whole-tile
donor transfer and future refinement lanes all read from it instead of re-opening MPQs. Era
differences (alpha headerless/reversed-tag ADTs, LK monolithic, Cataclysm split) are normalized
at ingest, not at every consumer.

## User scenarios and testing

### US1 · P1 · Harvest every era once, completely, resumably

The operator points the harvester at the five client roots (0.5.3, 2.0.1, 3.0.1, 3.3.5, 4.0.1).
Every map directory, WDT, root/split ADT, WDL and map-attached asset in each client is accounted
for: harvested, or reported missing with the reason. Each record carries its source build, map,
tile, chunk, virtual path and SHA-256. Re-running against an unchanged client rewrites nothing.
An interrupted harvest leaves the last complete per-era revision usable and never publishes a
partial revision as complete.

**Test** a changed ADT, a removed tile, an empty map, a map without WDL, a split-format tile
(Cataclysm) and an alpha-format tile (0.5.3). Each discrepancy must be traceable to the source
digest. A killed harvest must resume without re-reading completed tiles.

### US2 · P1 · Address any chunk, tile or signal directly — and correlate every map pair

The archive is the consolidation layer: **entire ADTs, chunks and terrain cells stored as
separately identifiable, searchable, copyable data**, with all the data signals from the
original files. The operator can ask for MCNK (3,5) from `Expansion01_34_35` on the 2.0.1
build and get just that chunk's WDL data, or just that tile, or just that chunk, plus every
signal recorded from the source files. Beyond direct addressing, the store **pre-correlates
every map against every other map**: MCVT + WDL data pairs are matched across all maps and
builds (all 8 D4 transforms and Z-scale fits), so paste relationships are queryable without
re-running a sweep. Harvesting is multi-threaded and Zarr-first: MPQ reading is doggedly slow,
so everything lands in the store once, and every later pass (cell matching, minimap block
discovery, reconstruction) reads the store, not the archives.

**Test** direct chunk addressing returns the exact source bytes/signals for a known
(build, map, ADT, chunk); a cross-map MCVT+WDL correlation query returns the known Emerald
Dream → Development paste pairs with transform and Z-scale; every correlation result carries
provenance.

### US2b · P1 · Find donor terrain by meaning, not by scanning MPQs

An operator queries the archive for cells/tiles resembling a target shape (WDL anchors, a height
profile, a texture or minimap signature) with no client MPQ mounted. Gemma-embedding similarity
returns ranked candidates across all five eras in under a second warm; exact shape matches
remain authoritative and embedding suggestions never authorize a write or suppress an exact
match. Flat, absent, ambiguous and conflicting candidates stay distinguishable, as in Spec 315.

**Test** the same query returns identical results after a cold process restart; a symmetric cell
returns all orientations with multiplicity; an embedding-only "match" on a shared map name or
coordinate alone carries no copy authority.

### US3 · P1 · Reconstruct any era's map from the archive alone

Given a target map and era, the pipeline rebuilds terrain (and the map-attached bits requested)
purely from archive reads: zero donor MPQ, loose-ADT or raw-WDL access during replay. Output
must byte-match a direct-from-client reference harvest for the same revision, and the existing
gates (Spec 315 validate/mcvt/determinism) must pass unchanged.

**Test** reconstruct a development tile from a 3.3.5 donor and from a 0.5.3 donor via the
archive; all transferred heights match the direct-MPQ path within 0.0001 yd; the alpha-era and
Cata-split donor paths produce the same normalized lattice the direct readers produce today.

### US4 · P1 · Reconstruct complete tiles in every terrain-attached field

Reconstruction output is the **complete ADT tile**: terrain plus MCCV vertex colour,
MCLY/MCAL texture layers and MDDF/MODF placements — never terrain alone (operator directive
2026-12-12, Spec 315 Amendment A2). Tiles the ADT corpora cannot supply come from the PM4/MPRR
terrain-recovery lane (Spec 306), which the operator reinstated (Amendment A3). The archive
makes this possible by keeping every field addressable per (build, map, tile, chunk, kind).

**Test** a reconstructed complete tile carries terrain, MCCV, texture layers and placements
that byte-match the donor reference; a PM4-sourced tile records its PM4 provenance and passes
the same completeness check.

**Test** a placement record, a liquid instance and a minimap tile retrieved by address match
their source bytes; a texture-signature query returns the tiles containing that texture.

## Requirements

- **FR01** Publish one revisioned archive per harvest covering all builds (3.0.1 = three
  separate revisions: 8303, 8334, 8391); TensorStore's Zarr v3 driver is the read/write path
  for every consumer. Every record carries source build, map, tile/chunk address, virtual path
  and SHA-256; nothing is stored without provenance.
- **FR01a** Direct addressing is a first-class contract: any single chunk (MCNK by ADT + chunk
  index), tile (ADT), cell, cell-signal set (MCVT/MCNR/MCSH/MCAL/MCCV/MH2O), placement
  (MDDF/MODF), minimap tile or WDL grid is retrievable by (build, map, tile, chunk, kind)
  alone, with its raw source bytes and decoded fields. Harvesting is multi-threaded.
- **FR01b** The store pre-computes cross-map correlations: for every map pair, matched
  MCVT + WDL data pairs under all 8 D4 transforms with fitted Z scale, joined with AreaID and
  MCNK flag evidence and minimap-similarity scores, so macro-paste discovery (Spec 315 A4)
  queries the store instead of re-scanning archives.
- **FR02** Normalize era formats at ingest: alpha (0.5.3, reversed tags, headerless MCNK),
  LK monolithic (2.0.1/3.0.1/3.3.5) and Cataclysm split (4.0.1) all land as the same normalized
  cell/tile records, with the raw source bytes retained alongside for lossless round-trips.
  The measured MCNK header layout (posX 0x68, posY 0x6C, posZ 0x70) and the 2026-12-12
  ground-truth evidence govern every era's header interpretation.
- **FR03** Harvest completeness is per-build and explicit: every map, WDT, ADT (root and split
  companions), WDL and map-attached asset is present, or absent with a recorded reason. Missing
  coverage is never presented as complete. Client roots are runtime configuration; no
  machine-local paths in source or docs.
- **FR04** Gemma embeddings index the retrieval units — cell shape signatures (WDL anchors /
  height profiles) as the primary unit, tile-level signatures as the secondary — plus texture
  and minimap descriptors. Embedding search ranks candidates; it never authorizes writes,
  suppresses exact matches, or breaks ambiguity handling.
- **FR05** Replay from the archive performs zero donor MPQ/loose/raw reads. Cache misses and
  partial stores are explicit failures, never silent fallbacks. Ingest, index publication,
  matching, fetch and validation are reported separately.
- **FR06** The archive is additive across revisions: a new client or re-harvest adds a revision;
  consumers pin a revision and old revisions stay readable. Operator owns harvest runs, model
  work and long jobs; the harvester must be resumable and bounded per era.
- **FR07** Existing readers/writers stay frozen; the archive is a new layer above them
  (library-first: ingest/serve in `WowViewer.Core.IO`, harvest CLIs in `tools/`, embedding
  inference under `data-harvester/` with its uv environment).

## Success criteria

1. One harvest pass accounts for 100% of maps/ADTs/WDLs across all five builds with per-record
   provenance; a second pass on unchanged clients rewrites 0 signal bytes.
2. Warm embedding query over the full archive returns ranked candidates in under 1 second
   (p95), with results identical after a cold restart; exact-match authority is preserved in
   all cases.
3. A reconstruction run driven only by the archive reproduces the direct-from-client reference
   byte-for-byte for the pinned revision and passes the Spec 315 gates unchanged.
4. An interrupted harvest resumes without re-reading completed work, and the previous complete
   revision remains fully usable throughout.

## Assumptions and scope

- Builds are the operator's client-library copies of 0.5.3, 2.0.1, 3.0.1, 3.3.5 and 4.0.1;
  exact patch identities are recorded per harvest in the archive metadata, not hardcoded.
- "All the other data bits" means map-attached data (terrain, liquid, textures, placements,
  areas/flags, holes, normals, shadows, minimaps, WDT/WDL, era-extras such as 0.5.3 PM4/MPR
  companions) — not the entire MPQ contents (audio, models, UI art stay out of scope).
- Embeddings use the embedding-Gemma model family (as already assumed by Spec 313's US3);
  inference runs in the Python harvester environment, storage/serve in C#.
- The old v50/v60 zarr datasets are not migrated; the archive is built fresh from clients.
- Material/texture *transfer quality*, learned refinement (Spec 314) and live acceptance remain
  outside this spec; this spec delivers the source archive and its retrieval.
