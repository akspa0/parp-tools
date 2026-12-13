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

### US4 · P1 · The complete signal corpus — every mask, every loss, every name

The store gathers **all the signals from the ADTs and minimaps that can be gathered**, so any
future effort — ML models, minimap decompilation/segmentation, reconstruction — pulls from one
complete corpus. Beyond terrain this includes, guided by the old v50.1/v60 dataset plans:

- **Object masks at two levels**: individual objects (one mask per placed object) and whole
  ADT tiles with objects (composite object masks), plus the object-visibility/occlusion chain
  from the prior stores.
- **WL\* liquid masks** and every liquid signal (MCLQ/MH2O instances, heights, types).
- **All the loss/mask data from the previous v50/v60 stores** — the training-weight masks
  (terrain shadow, normal validity, liquid, object coverage) stored as data so nothing has to
  be rendered after the fact to rebuild a training loss.
- **DBC-enriched metadata everywhere possible**: texture IDs resolved through TileSet/Layer
  DBCs, alpha mask layer semantics, area IDs through AreaTable, liquid types through
  LiquidType.dbc, map/fog/light references — rich, identifiable metadata, not bare integers.
- Minimap tile bytes at every era, preparing the minimap decompiler/segmentation tooling.

All of it is addressable from a **single request object** into Zarr + embeddings: state what
'object' you want and it resolves down to the terrain cell it sits on.

**Test** every signal in the old v50.1/v60 signal catalogs has an addressed equivalent or a
recorded absence reason; an object request resolves to its mask, its placement row and the
terrain cell it covers; texture IDs resolve to DBC-identified names.

### US5 · P1 · Reconstruct complete tiles in every terrain-attached field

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
- **FR07** Signal completeness: the store contains every signal the old v50.1/v60 dataset plans
  defined — terrain heights (`height_257`, `ground_intent_height_257`), normals + validity,
  `wdl_outer_17`/`wdl_inner_16`, `minimap_rgb`, `terrain_shadow_256`, `mcly_texture_ids` /
  `mcly_layer_mask` / `alpha_256`, MCCV, `mcnk_flags_16` / `hole_mask_16`, `signal_class`,
  liquid instances and masks (WL\* lanes), MDDF/MODF placements with resolved names, object
  masks at object and tile level (occlusion chain: `object_filtered_mask` →
  `object_precise_mask` → `object_mask`), object-capture library rows, and the training loss /
  weight masks — each present or recorded-absent per row. This is the complete corpus future ML
  models and the minimap decompiler/segmentation lane pull from.
- **FR08** DBC-enriched metadata: texture IDs, alpha mask layers, area IDs, liquid types and
  map/light references resolved through the clients' own DBC data into named, identifiable
  metadata, not bare integers.
- **FR09** TensorStore and its Zarr v3 driver run in **Python** (the data-harvester uv
  environment). No C# TensorStore plugin (operator directive 2026-12-12 — this overrides the
  workspace's C# data-tooling default for this spec). C# frozen readers decode client data and
  hand records to the Python store writer over the established stream protocol; embedding-Gemma
  fine-tuning follows the unsloth training guide against the operator's on-disk model library
  (operator-owned runs).
- **FR10** Existing readers/writers stay frozen; the archive is a new layer above them. Embedding
  inference and training live under `data-harvester/`; harvest CLIs that decode client formats
  stay in `tools/` and stream to the store.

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

## Amendment A12 (2026-12-13, operator directive): right-size the signal set

The v50/v60 catalogs were built for a different job — training terrain-reconstruction
models from a large corpus of loss/weight masks, object-occlusion chains and
object-sieve library rows. The current work is **donor-tile restoration**: copy a
donor tile's complete terrain/texture/placement/liquid fields into a target ADT and
prove it. That work needs far less data.

Binding split (full table and consumer evidence in
[`contracts/signal-requirements.md`](contracts/signal-requirements.md)):

- **Required (33 kinds):** `mcvt`, `base_height`, `mcnr`, `height_257`,
  `normal_xyz`, `mcnk_flags_16`, `hole_mask_16`, `area_id_16`, `wdt_flags`,
  `mfbo_flight_bounds`, `mcrf`, `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`,
  `mccv_rgb`, `mtex_texture_paths`, `mmdx`, `mwmo`, `liquid_present`,
  `liquid_height`, `liquid_type_256`, `liquid_instances`, `wdl_outer_17`,
  `wdl_inner_16`, `minimap_rgb`, `mddf`, `modf`, `pm4_mprr`, `pm4_mprl`,
  `pm4_provenance`, `raw_adt`, `raw_wdl`, `raw_wdt`.
- **Derived-optional (6):** `mcly_tileset_ids`, `mddf_mask`, `modf_mask`,
  `object_mask`, `normal_mask`, `mcnr_mask_257`.
- **Deferred (26):** the derived terrain/loss masks, the object-occlusion chain and
  clean-signal lane, `minimap_rgb_1024`/`minimap_rgb_authored`/`minimap_raw`,
  `texture_png`, the WDL presence grids, `mcsh` (operator-dropped), `raw_chunk`
  (redundant with `raw_adt`) and `shadow_mask`.

**Normals are required for every era.** `mcnr` is the raw chunk signal the transfer
writes; `normal_xyz` is the decoded 257×257×3 grid. The exporter currently emits
`normal_xyz` only for alpha, so LK/Cata tiles carry raw `mcnr` but no decoded grid.
Normals carry the shading detail that keeps flat-looking terrain readable, so the LK
path must decode MCNR into `normal_xyz` too. `normal_mask`/`mcnr_mask_257` are
derived-optional validity masks that distinguish real normals from the transfer's
neutral up-normal fallback.

Consequences:

- FR07's "complete corpus" is re-scoped to the **required set** for this work. The
  old catalog stays as the historical baseline, not the required set.
- `coverage` reports `deferred` separately; a deferred kind is **not** a gap. Only a
  required kind with no rows is `not-harvested`.
- `donor-archive-export --kinds required` is the new default; `--kinds all` keeps the
  old full-set behaviour.
- `raw_adt` becomes default-on for ADTs (A2 ground truth); `raw_wdt`/`raw_wdl` stay
  opt-in because a whole WDT can exceed the 512 MiB frame cap.
- `minimap_rgb` is required by the correlation/atlas lanes but has no harvest lane
  yet; that lane is Phase 11 work, not a deferred item.

## Amendment A9 (2026-12-13): liquid lane — MH2O/MCLQ per-cell signals

`liquid_present`, `liquid_height` and `liquid_type_256` are now emitted per chunk (81 cells,
9×9 vertices) from the donor's MH2O/MCLQ layers. Absent cells are `present=0`, `height=NaN`,
`type=0`. `donor-archive-transfer` rebuilds an `AdtLiquidChunk` from the three signals, so a
rebuilt tile carries liquid as well as terrain, MCCV, textures and placements.

## Amendment A8 (2026-12-13): ragged lanes — placements, model names, texture names

`mddf`, `modf`, `mmdx`, `mwmo` and `mtex_texture_paths` are now written. The payload is
`uint32 row_count, uint32 row_bytes` followed by the rows (fixed-size when `row_bytes > 0`,
length-prefixed strings when `row_bytes == 0`). Storage is a per-tile plain file at
`signals/<map>/<kind>/tiles/<tile_y>_<tile_x>.bin` plus the `present_<kind>` grid; this keeps
addressing O(1) and resume safe without a global offset array. The C# reader
(`DonorArchiveReader.ReadRagged`) and `donor-archive-transfer` consume the lanes, so a rebuilt
tile now carries MTEX names, MMDX/MWMO model names and MDDF/MODF placements.

## Amendment A7 (2026-12-13, operator directive): minimap tiles as a 3D art atlas

Treat every map's minimap tiles as a literal 3D art atlas. Each tile carries its dominant
tileset id (from MCLY), its mean overhead colour and a stable signature; tiles sharing a
signature are grouped into a `tileset_id`, so a zone's texture set (Westfall/Westwood,
Elwynn, Stranglethorn Vale, …) can be recognised from overhead. Derived data only; every row
carries the canonical tile address. Implemented in `minimap_atlas.py` + CLI `minimap-atlas`.

## Amendment A6 (2026-12-13, operator directive): paste atlas — every repeated macro pattern

Level designers painted and sculpted with a single 3D brush, so the same macro block appears
many times. A **paste** is a rectangular block of chunks whose MCVT shape, MCNR normals and
MCLY texture-id tuple repeat elsewhere in the corpus. The archive builds a complete database
of every instance: per-chunk pattern keys (MCVT quantised to 0.01 yd + MCNR + MCLY), grouped
into patterns, with 4-connected rectangular blocks grown into paste instances. Every row
carries the canonical chunk address. Implemented in `pastes.py` + CLI `pastes`.

## Amendment A5 (2026-12-13, operator directive): loose `original_development` as a self-donor

The loose `original_development` corpus is a known-good reference and a data source in its
own right: many parts of the map are literally copies of other pasted bits on the same map.
It is registered as the synthetic build `development_3_3_5` (LK decode, root + split
companions) and harvested as its own revision, so restoration can refer to the map's own
past. Operator command: `donor-archive-export --client-root <original_development>
--build-id development_3_3_5 …`.

## Amendment A4 (2026-12-13, operator directive): every ADT metadata bit is addressable

Every bit of ADT metadata — MCNK flags, WDT flags, AreaID — is stored as addressable data
alongside the signal it describes, so the lineage of every sample is exact and no MPQ ever
needs to be opened again. New kinds: `area_id_16` (per-chunk AreaID grid) and `wdt_flags`
(per-tile MPHD flags). `mcnk_flags_16` and `hole_mask_16` already carry the chunk flags and
holes. The catalog row keeps `area_id`/`mcnk_flags` per chunk-level signal.

## Amendment A3 (2026-12-12, operator directive): synthesized minimaps for hidden tiles + control corpus

- **Synthesized minimaps for every map.** Stored minimaps often omit tiles that exist but are
  out of bounds or not listed in the WDT at all, despite existing unlinked in the MPQ archives.
  Those tiles are important — they often hide development-era data, hidden at the last minute
  via the WDT. The existing minimap-synthesis tooling (measured within ~2% similarity of real
  minimap tiles) generates minimaps for every such tile. Synthesized minimaps are a **labeled
  derived layer** (A2): never stored as source data, always marked synthesized with the
  generator identity and similarity evidence.
- **Control corpus.** Our own generated ADT/chunk/cell fixtures with their known synthesized
  minimaps are stored as a labeled control set — a known, controlled basis for all future
  downstream ML reconstruction models (the ~2% similarity is accepted as good enough).

## Amendment A2 (2026-12-12, operator directive): verified data only — no interpolation, no nonsense

Directive: "make sure that the actual real data is stored, not interpolated, erroneously decoded
or otherwise 'fucked with' data… Only store verifiably correct data — make sure every bit we
write is verified as correct and not interpreted nonsense."

- **Raw custody is the ground truth.** Every record keeps the raw source bytes; decoded signals
  are always accompanied by the bytes they came from, so any decode can be re-proven.
- **Decode verification at ingest, fail-closed.** A signal is written only after it passes:
  (a) structural checks — chunk sizes/offsets in bounds, declared counts match payloads;
  (b) round-trip checks where the format allows — decode → re-encode → byte-compare;
  (c) plausibility checks — heights within world bounds, positions matching the tile math
  (`posX = (32−tileY)·533.333`, `posY = (32−tileX)·533.333`), no denormal/garbage floats
  (the exact failure class of the 2026-12-12 MCNK header bug, where a wrong offset produced
  denormal ≈ 0 values that passed a mere finiteness check);
  (d) cross-signal checks — MCVT vs native WDL anchors (the exact-match test that proved
  base@0x70), MCNR unit-length normals, MCLY layer count vs `nLayers`, MCCV = 580 bytes,
  hole masks vs flags.
  A signal that fails is recorded **absent with the failing check named** — never written as
  garbage, never silently zero-filled.
- **No interpolation in the source layer.** Native samples are stored as-is. Any derived or
  interpolated value (mixed-parity lattice fills, synthesized minimaps, refined heights) lives
  in a separate, explicitly labeled derived layer and can never masquerade as source data.
- **Verification receipts.** Every harvest publishes a verification report: per-signal counts
  of verified / rejected / absent-with-reason, with named evidence per check.

## Amendment A1 (2026-12-12, operator directive): texture PNG lane

Tileset images (MTEX → BLP) and object textures (MDDF/MODF model textures) are decoded to PNG
and stored content-addressed alongside the raw BLP bytes and decoded RGBA arrays, so
segmentation models can be built for WoW data. PNG is an additional payload — the raw BLP
remains addressable, so lossless round-trip is unaffected. Alpha fidelity is measured per
texture (`has_alpha`), never assumed. Plan: research R12, `TextureAsset` entity, `texture_png`
kind, quickstart §8.

## Assumptions and scope

- Builds are the operator's client-library copies of 0.5.3, 2.0.1, 3.0.1, 3.3.5 and 4.0.1;
  exact patch identities are recorded per harvest in the archive metadata, not hardcoded.
- "All the other data bits" means map-attached data (terrain, liquid, textures, placements,
  areas/flags, holes, normals, shadows, minimaps, WDT/WDL, era-extras such as 0.5.3 PM4/MPR
  companions) — not the entire MPQ contents (audio, models, UI art stay out of scope).
- Embeddings use the embedding-Gemma model family (as already assumed by Spec 313's US3);
  TensorStore and its Zarr v3 driver run in Python under `data-harvester/` (operator directive
  2026-12-12 — no C# TensorStore plugin). Fine-tuning follows the unsloth guide against the
  operator's on-disk model library; training runs are operator-owned.
- The old v50/v60 zarr datasets are not migrated; the archive is built fresh from clients,
  with their signal catalogs (including loss masks) as the completeness baseline (FR07).
- Minimap decompiler/segmentation tooling is a follow-up lane the corpus must support; building
  it is not in this spec's scope.
- Old v50.1/v60 dataset plans (Spec 109 clean-room, v50 signal catalog, v60 unified stores,
  object-sieve library, clean-signal loss lanes) are the guidance references for signal naming
  and completeness.
- Material/texture *transfer quality*, learned refinement (Spec 314) and live acceptance remain
  outside this spec; this spec delivers the source archive and its retrieval.
