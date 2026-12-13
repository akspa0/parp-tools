# Data Model: 316 — Multi-era donor harvest

**Date**: 2026-12-12 · **Spec**: [`spec.md`](spec.md) · **Plan**: [`plan.md`](plan.md) ·
**Layout authority**: [`research.md`](research.md) R1–R3 · **Contracts**:
[`contracts/ingest.md`](contracts/ingest.md), [`contracts/addressing.md`](contracts/addressing.md),
[`contracts/correlation.md`](contracts/correlation.md)

Shapes, dtypes and column names here are the single contract between the C# decoder, the Python
TensorStore writer, the Parquet index and the C# plain-file reader. The code-level authority that
mirrors this file is `harvester/donor_archive/schema.py` (created by the implementation pass).

Archive schema version: **`donor-archive-v1`**, written into the root `zarr.json` attributes and
bumped on any breaking layout change with both readers updated in lockstep.

**Storage forms** used below:

| form | meaning |
|---|---|
| `grid` | dense `[64, 64, …]` tile-grid array, Zarr chunk `[1, 1, …]` |
| `chunkgrid` | dense `[64, 64, 256, …]` array, Zarr chunk `[1, 1, 256, …]` |
| `ragged` | `<kind>_offset` `int64 [64,64]` + `<kind>_data` `[N, …]` |
| `blob` | content-addressed bytes under `raw/` or `textures/`, addressed by SHA-256 |
| `table` | Parquet under `index/`, `manifest/`, `dbc/`, `correlations/`, `embeddings/` |

---

## 1. Revision

One immutable publication of one build's harvest. Spec FR01/FR06.

**Key**: `rev_id` (ULID, time-ordered). **Path**: `revisions/<rev_id>/`.

| field | where | type | notes |
|---|---|---|---|
| `rev_id` | catalog + root attrs | str | ULID |
| `build_id` | catalog + root attrs | str | canonical underscore form (`3_0_1_8303`) |
| `patch_identity` | catalog + root attrs | str | exact client patch string as recorded at harvest |
| `client_root_fingerprint` | catalog | str | hash of the configured root path + build fingerprint; never the raw machine path |
| `harvest_run_id` | catalog + root attrs | str | the run that produced it |
| `state` | catalog + root attrs | enum | `staging` \| `complete` \| `failed` |
| `started_utc`, `finished_utc`, `wall_clock_s` | catalog | str/float | measured |
| `map_count`, `tile_count`, `chunk_count` | catalog | int | accounting |
| `signal_kinds` | catalog | list[str] | kinds actually written |
| `unavailable_signals` | catalog | list[struct] | `{kind, reason}` — never silent |
| `schema_version` | root attrs | str | `donor-archive-v1` |

**Validation rules**
- RV1: `state=complete` requires `COMPLETE.json` present with counts matching the ledgers.
- RV2: a revision directory is never mutated after `state=complete`; a re-harvest creates a new
  `rev_id`.
- RV3: `unavailable_signals` covers every kind in the FR07 baseline (§13) that has zero rows.
- RV4: consumers refuse `state != complete` (exit 1, revision id named).

**State transitions**: `staging → complete` (finalize) · `staging → failed` (run aborted; directory
retained for diagnosis, never readable as a revision).

---

## 2. TileRecord

One ADT tile in one revision. Spec FR01a/FR02/FR03.

**Key**: `(rev_id, map, tile_x, tile_y)` → `index/<map>.parquet` row.

| field | type | notes |
|---|---|---|
| `map` | str | map directory name as it appears in the client |
| `tile_x`, `tile_y` | int | 0..63 |
| `era_profile` | enum | `alpha-0.5.3` \| `lk-monolithic` \| `cata-split` |
| `source_paths` | list[str] | forward slashes, lowercase; root ADT plus split companions |
| `source_sha256` | list[str] | one per source path, same order |
| `companions` | list[str] | `root` \| `obj0` \| `obj1` \| `tex0` \| `tex1` |
| `chunk_count` | int | MCNKs present (0..256) |
| `has_wdl` | bool | WDL present for this tile |
| `has_minimap` | bool | minimap bytes present |
| `has_pm4` | bool | PM4/MPR companion present (0.5.3 lane) |
| `status` | enum | `complete` \| `partial` \| `absent` |
| `absent_reason` | str | required when `status=absent` |

**Validation rules**
- T1: `len(source_paths) == len(source_sha256) == len(companions)`.
- T2: `status=absent` requires a non-empty `absent_reason` (FR03: missing coverage is never
  presented as complete).
- T3: `chunk_count` equals the number of `chunks.parquet` rows for the tile with `status=complete`.
- T4: `era_profile=cata-split` requires at least one `tex*` or `obj*` companion recorded.

---

## 3. ChunkRecord

One MCNK inside a tile. Spec FR01a/FR02.

**Key**: `(rev_id, map, tile_x, tile_y, chunk)` where `chunk = chunk_row*16 + chunk_col`, row-major.
Requests may address `(chunk_row, chunk_col)`; the writer converts.

| field | type | notes |
|---|---|---|
| `chunk` | int | 0..255 |
| `chunk_row`, `chunk_col` | int | 0..15, derived |
| `index_x`, `index_y` | int | MCNK header index fields as decoded |
| `pos_x`, `pos_y`, `pos_z` | float | read at 0x68 / 0x6C / 0x70 for **every** era (research R14) |
| `area_id` | int | raw AreaID |
| `area_name` | str | DBC-resolved (FR08); empty when unresolved, with `area_resolved=false` |
| `mcnk_flags` | int | raw flags |
| `holes_mask` | int | raw 16-bit hole mask |
| `liquid_type` | int | raw liquid type id |
| `liquid_name` | str | DBC-resolved (FR08) |
| `layer_count` | int | MCLY layer count |
| `raw_chunk_sha256` | str | SHA-256 of the raw MCNK bytes retained in `raw/` |
| `status` | enum | `complete` \| `partial` \| `absent` |
| `absent_reason` | str | required when absent |

**Validation rules**
- C1: `chunk == chunk_row*16 + chunk_col`.
- C2: `pos_z` is finite for every `status=complete` chunk (the 2026-12-12 ground-truth layout is the
  authority; a non-finite base height is a decode failure, not a value).
- C3: `area_resolved=false` is legal but must be counted in the revision's `unavailable_signals`
  summary as `dbc:area_id` with the unresolved id list.
- C4: `raw_chunk_sha256` recomputes from the stored raw bytes (`verify --sample`).

---

## 4. SignalObject

One stored signal payload at one addressable coordinate. Spec FR01a, FR07.

**Logical address**: `(build_id, map, tile_x, tile_y, chunk, kind)` — plus `cell` for cell-level
kinds. Canonical string form (used in receipts, logs and correlation rows):

```text
<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>
e.g. 2_0_1_xxxxx/Expansion01/34_35/53/mcvt          # chunk-level kind, MCNK (3,5)
e.g. 2_0_1_xxxxx/Expansion01/34_35/-/wdl_outer_17   # tile-level kind, chunk is "-"
```

**Physical resolution** (research R2): `revisions/<rev>/signals/<map>/<kind>[tile_y, tile_x, chunk, …]`
for `chunkgrid` kinds, `[tile_y, tile_x, …]` for `grid` kinds. Presence:
`revisions/<rev>/signals/<map>/present_<kind>` (`uint8`, same leading dims).

**Fields (array attributes + Parquet columns)**

| field | where | type | notes |
|---|---|---|---|
| `kind` | both | str | one of §13 |
| `map`, `tile_x`, `tile_y`, `chunk` | both | str/int | identity |
| `source_build` | both | str | canonical build id |
| `source_path` | Parquet | str | forward slashes, lowercase |
| `source_sha256` | Parquet | str | digest of the source file |
| `payload_sha256` | both | str | digest of the canonical payload bytes |
| `dtype`, `shape` | both | str/list[int] | must match §13 exactly |
| `era_profile` | Parquet | enum | as TileRecord |
| `ingest_run_id` | both | str | run that last wrote the object |
| `derivation` | Parquet | str | `harvested` \| `derived:<rule-id>` (e.g. `derived:shadow-from-mcsh`) |
| `schema_version` | array attrs | str | `donor-archive-v1` |

**Validation rules**
- S1: dtype and shape match §13 exactly; no implicit casts, no first-shape stacking (research R3).
- S2: `payload_sha256` recomputes from stored bytes (`verify --sample`).
- S3: every written array chunk has a `present_<kind>` entry of 1 and a Parquet row; every
  `present=1` has a row and a chunk. Row-count equality per tile.
- S4: no NaN in height/normal/WDL payloads (flat terrain is 0-valued). NaN is legal only in
  `liquid_height` where `liquid_present == 0`.
- S5: `derivation != harvested` requires a `derivation_rule` string naming the rule and its inputs.

**State transitions**: `absent → ingested → verified → embedded` (a row in `embeddings/index.parquet`
references it). Re-ingest of an unchanged source leaves the object untouched; a changed source
creates a **new revision**, never an in-place rewrite (RV2).

---

## 5. PlacementRecord

One MDDF or MODF placement. Spec FR07 (placements with resolved names), A2.

**Key**: `(rev_id, map, tile_x, tile_y, kind, ordinal)` where `kind` ∈ {`mddf`, `modf`}.
**Storage**: `ragged` — `mddf_offset`/`mddf_data` and `modf_offset`/`modf_data` per map.

| field | type | notes |
|---|---|---|
| `ordinal` | int | 0-based within the tile |
| `unique_id` | int64 | **integer**, never float (285 R4) |
| `name_id` | int32 | MDDF nameId / MODF nameId |
| `model_path` | str | resolved asset path |
| `dbc_name` | str | DBC-resolved display name where available (FR08) |
| `pos_x`, `pos_y`, `pos_z` | float | world position |
| `rot_x`, `rot_y`, `rot_z` | float | rotation |
| `scale` | float | uniform scale |
| `flags` | int | raw placement flags |
| `doodad_set` / `unique_set` | int | MODF-only fields, 0 for MDDF |
| `name_set` / `scale_set` | int | MODF-only fields, 0 for MDDF |
| `texture_png_sha256` | list[str] | object texture PNGs for this model (research R12) |

**Validation rules**
- P1: `unique_id` round-trips exactly through the store (integer dtype, no float projection).
- P2: `ordinal` is contiguous `0..n-1` per `(tile, kind)`; `n` equals the offset delta.
- P3: `model_path` is non-empty; an unresolvable model records `dbc_name=""` and
  `model_resolved=false` rather than dropping the row.

---

## 6. LiquidInstance

One MCLQ/MH2O liquid instance. Spec FR07 (WL\* lanes), US4.

**Key**: `(rev_id, map, tile_x, tile_y, chunk, instance)`.
**Storage**: `ragged` — `liquid_offset` `int64 [64,64]` + `liquid_data` `[N, …]`.

| field | type | notes |
|---|---|---|
| `instance` | int | 0-based within the chunk |
| `liquid_type` | int | raw id |
| `liquid_name` | str | DBC-resolved (FR08) |
| `vertex_format` | int | MH2O vertex format / MCLQ variant |
| `min_height`, `max_height` | float | instance bounds |
| `x_offset`, `y_offset`, `width`, `height` | int | instance rect within the chunk |
| `mask_bits` | int | per-cell presence bitfield |
| `height_map_sha256` | str | digest of the instance height array |
| `raw_sha256` | str | digest of the raw instance bytes |

**Validation rules**
- L1: `liquid_type` resolves to a `dbc/<build>/LiquidType.parquet` row or records
  `liquid_resolved=false`.
- L2: `min_height <= max_height`; both finite.
- L3: the per-cell `liquid_present` grid agrees with `mask_bits` for the instance rect.

---

## 7. TextureAsset

One decoded texture image plus its source bytes. Operator directive 2026-12-12 (research R12).

**Key**: `(build_id, texture_id)` for tilesets; `(build_id, model_path, texture_slot)` for object
textures. **Storage**: `blob` under `textures/<build_id>/`, content-addressed by SHA-256.

| field | where | type | notes |
|---|---|---|---|
| `texture_id` | index | int | MTEX / DBC texture id |
| `dbc_name` | index | str | DBC-resolved name (FR08) |
| `scope` | index | enum | `tileset` \| `object` |
| `model_path` | index | str | object scope only |
| `texture_slot` | index | int | object scope only |
| `source_blp_path` | index | str | forward slashes, lowercase |
| `source_blp_sha256` | index | str | digest of the raw BLP |
| `png_sha256` | index | str | digest of the PNG payload |
| `width`, `height` | index | int | decoded dimensions |
| `has_alpha` | index | bool | **measured**, not assumed (R12 caveat) |
| `decode_profile` | index | str | which decoder produced the PNG |
| `rgba_sha256` | index | str | digest of the decoded RGBA array retained alongside |

**Validation rules**
- X1: `png_sha256` recomputes from the stored PNG; the PNG decodes to `width × height`.
- X2: `has_alpha=false` is recorded explicitly when the decode path strips alpha; the receipt names
  the decoder. No alpha fidelity is claimed without a measured comparison.
- X3: the raw BLP bytes remain addressable (`source_blp_sha256` → `raw/`), so FR02's lossless
  round-trip is unaffected by the PNG lane.

---

## 8. DbcNameTable

Per-build resolved DBC names. Spec FR08.

**Key**: `(build_id, table, id)`. **Storage**: `table` — `dbc/<build_id>/<table>.parquet`.

| field | type | notes |
|---|---|---|
| `table` | str | `AreaTable` \| `Map` \| `LiquidType` \| `Light` \| `GroundEffectDoodad` \| `GroundEffectTexture` \| `TextureFileData` \| `ManifestInterfaceData` |
| `id` | int | primary key as the client uses it |
| `name` | str | resolved display name |
| `parent_id` | int | hierarchy where the table has one (AreaTable parent, Light parent) |
| `extra` | struct | table-specific resolved fields (map folder name, liquid category, light params) |
| `source_dbc_sha256` | str | digest of the DBC file the row came from |
| `resolver` | str | `DBCD` \| `DbcReader` (which path produced the row) |

**Validation rules**
- D1: every `area_id`, `liquid_type`, `texture_id` and `map` referenced by a `complete` chunk row
  either resolves here or is listed in the revision's unresolved-id report.
- D2: `resolver` is recorded per row — Cataclysm+ tables are WDB2 and must come from DBCD
  ([`DbcTableLoader.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcTableLoader.cs)).
- D3: name tables are revision-independent; a re-harvest reuses them when `source_dbc_sha256` is
  unchanged.

---

## 9. Correlation entities (FR01b)

Three tables under `correlations/<corr_run_id>/`. All rows carry provenance.

### 9.1 CorrelationPair — tile-pair candidate

| field | type | notes |
|---|---|---|
| `pair_id` | str | stable hash of the ordered pair + run |
| `src_build`, `src_map`, `src_tile` | str | source side |
| `dst_build`, `dst_map`, `dst_tile` | str | target side |
| `candidate_source` | enum | `wdl-hash` \| `minimap-hash` \| `embedding` |
| `wdl_signature_distance` | float | quantized-code distance |
| `minimap_similarity` | float | 0..1 |
| `chunk_matches` | int | count after verification |
| `best_transform_id` | int | 0..7 |
| `best_z_scale` | float | fitted |
| `status` | enum | `matched` \| `weak` \| `rejected` |

### 9.2 ChunkMatch — verified chunk-level match

| field | type | notes |
|---|---|---|
| `pair_id` | str | FK to CorrelationPair |
| `src_chunk`, `dst_chunk` | int | 0..255 |
| `transform_id` | int | 0..7 D4 |
| `transform_matrix` | list[int8] | 2×2 plus offset, so the transform is reproducible |
| `z_scale` | float | least-squares slope through origin |
| `z_scale_residual_yd` | float | RMSE of the fit |
| `n_anchors` | int | finite anchors used |
| `mcvt_rmse_yd` | float | post-transform residual |
| `area_id_match` | bool | AreaID equality |
| `mcnk_flags_agree` | bool | flag-band agreement |
| `minimap_similarity` | float | chunk-local minimap score |
| `status` | enum | `unique` \| `ambiguous` \| `flat` \| `absent` |

### 9.3 PasteBlock — coherent macro paste (Spec 315 A1/A4)

| field | type | notes |
|---|---|---|
| `block_id` | str | stable hash of member set + transform + z_scale |
| `src_build`, `src_map`, `src_tile_span` | str | source region (tile bbox) |
| `dst_build`, `dst_map`, `dst_tile_span` | str | target region (tile bbox) |
| `transform_id`, `z_scale` | int/float | one transform per block — never mixed (A1) |
| `member_chunks` | int | count of member ChunkMatch rows |
| `coverage_fraction` | float | member chunks / bbox chunks |
| `evidence` | struct | mean MCVT RMSE, AreaID agreement rate, flag agreement rate, minimap similarity |
| `provenance_level` | enum | `exact` \| `strong` \| `weak` |

**Validation rules**
- K1: every `ChunkMatch.pair_id` resolves to a `CorrelationPair` row.
- K2: every `PasteBlock` member shares exactly one `(transform_id, z_scale)` — a block that would
  mix transforms is split, not merged (A1).
- K3: `status=ambiguous` rows are retained, never dropped; `flat` and `absent` are distinguishable
  from `weak` (US2b).
- K4: `run.json` records the candidate-generation thresholds, the acceptance rule (research R8) and
  the input revision ids, so a correlation run is reproducible.

---

## 10. EmbeddingEntry

One vector for one retrieval unit. Spec FR04, US2b.

**Key**: `(model_key, unit, address)`. **Storage**: `embeddings/<model_key>/vectors` `float32 [N, D]`
L2-normalized, row-aligned to `embeddings/<model_key>/index.parquet`.

| field | type | notes |
|---|---|---|
| `row` | int | index into `vectors` |
| `unit` | enum | `cell-shape` \| `tile-shape` \| `texture-descriptor` \| `minimap-descriptor` |
| `address` | str | canonical SignalObject address (or tile address for `tile-shape`) |
| `model_id` | str | exact model id, never a nickname |
| `model_revision` | str | pinned revision/commit |
| `finetune_run_id` | str | empty for the base model |
| `dim` | int | D, read from the model config — never hardcoded |
| `pattern_sha256` | str | digest of the exact pattern bytes fed to the model |
| `embed_run_id` | str | generation run |

**Validation rules**
- E1: `vectors.shape == [len(index.parquet), D]`.
- E2: one row per `(model_key, unit, address)`; resumable generation skips rows whose
  `pattern_sha256` is unchanged.
- E3: vectors are L2-normalized at write time (dot product = cosine).
- E4: a query names its `units`; rows from different `model_key` directories are never mixed in one
  ranking.
- E5: embedding results never authorize a write and never suppress an exact match (FR04) — the
  response carries `authority: "suggestion"` and the exact-match stage runs first.

---

## 11. HarvestManifest

Per-run accounting. Spec FR03/FR06, research R6.

| table | key | fields |
|---|---|---|
| `manifest/runs.parquet` | `run_id` | `run_id`, `rev_id`, `build_id`, `started_utc`, `finished_utc`, `wall_clock_s`, `sources_read`, `tiles_written`, `chunks_written`, `objects_written`, `objects_skipped_unchanged`, `objects_failed`, `workers`, `argv` |
| `manifest/sources.parquet` | `source_path` | `source_path`, `size`, `sha256`, `first_run`, `last_run`, `status` (`ingested\|skipped\|failed`), `reason` |
| `manifest/tiles.parquet` | `(map, tile_x, tile_y)` | `source_sha256` list, `chunk_count`, `status`, `reason` |
| `manifest/chunks.parquet` | `(map, tile_x, tile_y, chunk)` | `status`, `payload_sha256` list, `reason` |
| `manifest/latest.json` | — | `rev_id`, `finished_utc`, `counts` |

**Validation rules**
- M1: every source file seen appears exactly once in `sources.parquet`; failures carry a reason.
- M2: `objects_written + objects_skipped_unchanged + objects_failed == objects_expected` at file
  granularity.
- M3: a re-run against unchanged clients reports `objects_written / objects_expected ≤ 0.01`
  (success criterion 1: a second pass rewrites 0 signal bytes).
- M4: all manifest writes stay under the archive root (write containment).

---

## 12. RequestObject

The single request object of spec US4: "state what 'object' you want and it resolves down to the
terrain cell it sits on". Not stored — it is the query contract
([`contracts/addressing.md`](contracts/addressing.md)).

| field | type | notes |
|---|---|---|
| `rev_id` or `build_id` | str | exactly one; `build_id` resolves to the newest `complete` revision |
| `map` | str | required |
| `tile` | str | `x_y` |
| `chunk` | int \| [row, col] | optional; both forms accepted |
| `cell` | int \| [row, col] | optional; 0..80 for cell-level kinds |
| `kinds` | list[str] | §13 names; `["*"]` means every present kind at that address |
| `object` | struct | optional object selector: `{kind: "mddf"\|"modf", unique_id}` or `{texture_id}` |
| `units` | list[str] | embedding units to query (US2b) |
| `top_k` | int | default 20 |
| `include_raw` | bool | include raw source bytes in the response |

**Resolution rule**: an `object` selector resolves to its placement row, its texture PNGs, its mask
rows and the terrain cell(s) it covers — the response always names the resolved terrain address.

**Validation rules**
- Q1: a response carries payloads and metadata together (one read), never lazy references.
- Q2: `query_meta.wall_clock_s` is recorded on every query.
- Q3: no client source file is opened during a query (probed by `verify --no-source-reads`).
- Q4: a missing address is an explicit failure naming the address, never an empty success.

---

## 13. FR07 signal-completeness baseline

Every signal the v50.1/v60 plans defined, mapped to a 316 kind. `presence` is the rule that decides
`present` vs `recorded-absent`; nothing is silently zero-filled.

### 13.1 Terrain and geometry

| v50/v60 name | 316 kind | form | dtype / shape (per tile) | presence rule |
|---|---|---|---|---|
| `mcvt` (raw) | `mcvt` | `chunkgrid` | f32 `[256,145]` | MCVT decoded per chunk — the source signal behind `height_257` |
| `mcnr` (raw) | `mcnr` | `chunkgrid` | u8 `[256,448]` | MCNR decoded per chunk — the source signal behind `normal_xyz` |
| `mcsh` (raw) | `mcsh` | `chunkgrid` | u8 `[256,512]` | MCSH decoded per chunk — the source signal behind `shadow_mask` |
| `height_257` | `height_257` | `grid` | f32 `[257,257]` | every complete chunk contributes its 145 MCVT samples |
| `ground_intent_height_257` | `ground_intent_height_257` | `grid` | f32 `[257,257]` | derived from MCVT + MCNK base; `derivation=derived:ground-intent` |
| `normal_xyz` | `normal_xyz` | `grid` | f32 `[257,257,3]` | MCNR decoded; absent when MCNR missing |
| `normal_mask` | `normal_mask` | `grid` | bool `[257,257]` | 1 where MCNR supplied a sample |
| `mcnr_mask_257` | `mcnr_mask_257` | `grid` | bool `[257,257]` | alias kept for v50 consumers; same payload as `normal_mask` |
| `mccv_rgb` | `mccv_rgb` | `grid` | u8 `[257,257,3]` | **era-gated**: absent pre-3.0 with `reason=era_unavailable` (v50 manifest precedent) |
| `holes_16` (blacklisted in v50) | `hole_mask_16` | `grid` | u16 `[16,16]` | raw mask stored; `hole_mask_corrected` bool records whether the FR-017 correction ran |
| `mcnk_flags_16` | `mcnk_flags_16` | `grid` | i32 `[16,16]` | every chunk |
| `signal_class` | `signal_class` | `grid` | u8 `[16,16]` | derived (Spec 132 three-tier); `derivation=derived:signal-class` |
| `surviving_height_levels` | `surviving_height_levels` | `grid` | u8 `[16,16]` | derived (Spec 132); recorded absent when the rule cannot run |

### 13.2 Textures and layers

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `mcly_texture_ids` | `mcly_texture_ids` | `grid` | i32 `[16,16,4]` | MCLY decoded; layers beyond 4 recorded in `mcly_layer_count` |
| `mcly_layer_mask` | `mcly_layer_mask` | `grid` | f32 `[16,16,4]` | 1 per present layer |
| `mcly_tileset_ids` | `mcly_tileset_ids` | `grid` | i32 `[16,16,4]` | DBC-resolved tileset id (FR08) |
| `alpha_256` | `alpha_256` | `grid` | f32 `[256,256,4]` | MCAL decoded per layer; absent when MCAL missing |
| `mtex_texture_paths` | `mtex_texture_paths` | `ragged` | str list | MTEX list per tile |
| — (new, operator directive) | `texture_png` | `blob` | PNG | §7; tileset and object textures |

### 13.3 Liquid

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `liquid_mask` | `liquid_present` | `chunkgrid` | u8 `[256,81]` | MH2O/MCLQ decoded per cell |
| `liquid_height` | `liquid_height` | `chunkgrid` | f32 `[256,81]` | NaN where `liquid_present == 0` |
| `liquid_type_256` | `liquid_type_256` | `chunkgrid` | u8 `[256,81]` | per-cell type id |
| — (new) | `liquid_instances` | `ragged` | §6 rows | one row per MCLQ/MH2O instance |

### 13.4 WDL

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `wdl_outer_17` | `wdl_outer_17` | `grid` | f32 `[17,17]` | WDL present for the tile |
| `wdl_inner_16` | `wdl_inner_16` | `grid` | f32 `[16,16]` | WDL present for the tile |
| `wdl_outer_present` | `wdl_outer_present` | `grid` | bool `[17,17]` | per-sample presence |
| `wdl_inner_present` | `wdl_inner_present` | `grid` | bool `[16,16]` | per-sample presence |

### 13.5 Minimap

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `minimap_rgb` | `minimap_rgb` | `grid` | u8 `[256,256,3]` | minimap bytes present at that era |
| `minimap_rgb_1024` | `minimap_rgb_1024` | `grid` | u8 `[1024,1024,3]` | only where the source supplies it; absent otherwise with reason |
| `minimap_rgb_authored` | `minimap_rgb_authored` | `grid` | u8 `[256,256,3]` | authored (non-synthetic) minimap only |
| — (new) | `minimap_raw` | `blob` | raw bytes | the undecoded minimap payload, for the future decompiler lane |

### 13.6 Shadow and training-loss masks

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `shadow_mask` | `shadow_mask` | `grid` | f32 `[256,256]` | MCSH decoded |
| `terrain_shadow_256` | `terrain_shadow_256` | `grid` | f32 `[256,256]` | derived from `shadow_mask`; `derivation=derived:shadow-from-mcsh` |
| `weight_257` | `weight_257` | `grid` | f32 `[257,257]` | training weight mask stored as data (no post-hoc re-render) |
| `terrain_valid_mask_257` | `terrain_valid_mask_257` | `grid` | bool `[257,257]` | validity mask stored as data |
| `object_presence_257` | `object_presence_257` | `grid` | f32 `[257,257]` | derived from `mddf_mask`/`modf_mask` |

### 13.7 Objects and placements

| v50/v60 name | 316 kind | form | dtype / shape | presence rule |
|---|---|---|---|---|
| `mddf_*` / `modf_*` | `mddf` / `modf` | `ragged` | §5 rows | placements decoded; integer ids preserved |
| `mddf_mask` / `modf_mask` | `mddf_mask` / `modf_mask` | `grid` | f32 `[257,257]` | derived from placements |
| `object_filtered_mask` | `object_filtered_mask` | `grid` | f32 `[257,257]` | occlusion chain stage 1 |
| `object_precise_mask` | `object_precise_mask` | `grid` | f32 `[257,257]` | occlusion chain stage 2 |
| `object_mask` | `object_mask` | `grid` | f32 `[257,257]` | occlusion chain stage 3 (composite) |
| `object_instance_mask` | `object_instance_mask` | `grid` | i32 `[257,257]` | per-object instance ids |
| `object_geometry_visible_mask_257` | `object_geometry_visible_mask_257` | `grid` | f32 `[257,257]` | object-sieve library row required |
| `object_geometry_visible_source_257` | `object_geometry_visible_source_257` | `grid` | u8 `[257,257]` | object-sieve library row required |
| `object_geometry_visible_instance_257` | `object_geometry_visible_instance_257` | `grid` | i32 `[257,257]` | object-sieve library row required |
| `object_contamination_mask_256` | `object_contamination_mask_256` | `grid` | f32 `[256,256]` | clean-signal lane (Spec 134/139) |
| `object_instance_id_256` | `object_instance_id_256` | `grid` | u16 `[256,256]` | clean-signal lane |
| `object_roof_mask` / `object_roof_confidence` | same names | `grid` | f32 `[256,256]` | recorded absent when the roof lane did not run |

### 13.8 Era extras and raw custody

| kind | form | notes |
|---|---|---|
| `raw_chunk` | `blob` | raw MCNK bytes per chunk — FR02 lossless round-trip |
| `raw_adt` | `blob` | raw ADT/companion file bytes per tile |
| `raw_wdl` | `blob` | raw WDL bytes per map |
| `raw_wdt` | `blob` | raw WDT bytes per map |
| `pm4_mprr` | `ragged` | MPRR leaf classification + liquid heights (Spec 306 lane, A3) |
| `pm4_mprl` | `ragged` | MPRL contact points |
| `pm4_provenance` | `table` | per-tile PM4 source digest and decode status |

### 13.9 Recorded gaps (explicit, with reasons)

| gap | reason | consequence |
|---|---|---|
| `mccv_rgb` on 0.5.3 / 2.0.1 | MCCV is a WotLK+ field; the v50 manifest already records `era_unavailable` for `0_5_3_3368` | recorded absent per revision; never zero-filled |
| `holes_16` as a *training* signal | v50 blacklisted it: "Uncorrected hole masks (FR-017)" | 316 stores the raw `hole_mask_16` plus a `hole_mask_corrected` flag; the corrected mask is a derived kind, not a harvest claim |
| `object_geometry_visible_*` | requires the object-sieve library (5,841 assets) to be present on disk | present-or-recorded-absent per row; the receipt names the library state |
| `signal_class`, `surviving_height_levels`, `terrain_shadow_256`, `ground_intent_height_257`, `object_presence_257`, `mddf_mask`, `modf_mask` | derived, not harvested | stored with `derivation=derived:<rule>` and the rule id; a rule change creates a new revision |
| `minimap_rgb_1024` | only some eras ship the 1024² authored minimap | recorded absent with reason per tile |
| Alpha-preserving PNG alpha | `BlpRgbReader` strips alpha (285 R7) | `has_alpha` measured per texture; no alpha fidelity claimed until measured (research R12) |

### 13.10 Required vs deferred signal set (Amendment A12, 2026-12-13)

The §13.1–§13.8 tables remain the historical v50/v60 mapping. For the current
donor-tile restoration work the **required** set is much smaller; the rest is
**deferred** (registered, not harvested, not a coverage gap). Full consumer evidence:
[`contracts/signal-requirements.md`](contracts/signal-requirements.md).

| Tier | Count | Kinds |
|---|---|---|
| Required | 33 | `mcvt`, `base_height`, `mcnr`, `height_257`, `normal_xyz`, `mcnk_flags_16`, `hole_mask_16`, `area_id_16`, `wdt_flags`, `mfbo_flight_bounds`, `mcrf`, `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`, `mccv_rgb`, `mtex_texture_paths`, `mmdx`, `mwmo`, `liquid_present`, `liquid_height`, `liquid_type_256`, `liquid_instances`, `wdl_outer_17`, `wdl_inner_16`, `minimap_rgb`, `mddf`, `modf`, `pm4_mprr`, `pm4_mprl`, `pm4_provenance`, `raw_adt`, `raw_wdl`, `raw_wdt` |
| Derived-optional | 6 | `mcly_tileset_ids`, `mddf_mask`, `modf_mask`, `object_mask`, `normal_mask`, `mcnr_mask_257` |
| Deferred | 26 | `ground_intent_height_257`, `signal_class`, `surviving_height_levels`, `terrain_shadow_256`, `weight_257`, `terrain_valid_mask_257`, `object_presence_257`, `object_filtered_mask`, `object_precise_mask`, `object_instance_mask`, `object_geometry_visible_mask_257`, `object_geometry_visible_source_257`, `object_geometry_visible_instance_257`, `object_contamination_mask_256`, `object_instance_id_256`, `object_roof_mask`, `object_roof_confidence`, `minimap_rgb_1024`, `minimap_rgb_authored`, `minimap_raw`, `texture_png`, `wdl_outer_present`, `wdl_inner_present`, `mcsh`, `raw_chunk`, `shadow_mask` |

**Normals.** `mcnr` (raw) and `normal_xyz` (decoded 257×257×3) are both required for
every era. The LK/Cata exporter must decode MCNR into `normal_xyz`; today only alpha
emits the grid. `normal_mask`/`mcnr_mask_257` are derived-optional validity masks
(real normal vs the transfer's neutral up-normal fallback).

**Coverage states.** `present` / `recorded-absent` / `deferred` / `not-harvested`.
Only a **required** kind with no rows is `not-harvested` (a gap). A deferred kind is
reported as `deferred` and is not a gap.

**Exporter default.** `--kinds required` emits the required set; `--kinds all` keeps
the full-set behaviour. `raw_adt` is default-on for ADTs; `raw_wdt`/`raw_wdl` stay
opt-in (whole-WDT size).

---

## Entity relationship summary

```text
Revision 1──* TileRecord 1──* ChunkRecord
TileRecord 1──* SignalObject (address = build/map/tile/chunk/kind)
ChunkRecord 1──* LiquidInstance ; TileRecord 1──* PlacementRecord
PlacementRecord *──* TextureAsset (object scope) ; ChunkRecord *──1 DbcNameTable rows
SignalObject 1──0..1 EmbeddingEntry (unit + address, content-addressed)
CorrelationPair 1──* ChunkMatch 1──* PasteBlock members
HarvestManifest 1──* source/tile/chunk ledger rows ──drives──▶ skip + resume
RequestObject ──resolves──▶ SignalObject payloads + PlacementRecord + TextureAsset + DbcNameTable
```
