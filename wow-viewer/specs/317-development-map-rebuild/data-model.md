# Data Model — Spec 317 Development Map Rebuild from Minimaps

**Date**: 2026-12-14. This file is the single authority for the entities, keys and validation rules of
the rebuild pipeline. Field names here are the names used by the Python package (`harvester.v317`),
the C# writer and the on-disk artifacts.

---

## 1. Pipeline state machine

```text
MinimapTile ──pair──▶ TilePairing ──estimate──▶ HeightEstimate
                          │                          │
                          │                          ├─ objects (A1) ─▶ ObjectMask / ObjectInstance
                          │                          ▼
                          └──────────────▶ CurationRecord ──plan──▶ RegionPlan
                                                                        │
                                                                        ▼
                                                              WrittenRegion / RebuildTileRecord
                                                                        │
                                                                        ▼
                                                                  RebuildManifest
```

A tile moves `paired → estimated → curated → planned → written` or stops at the first failing stage
with a named reason. No stage may skip a predecessor; a missing predecessor is a hard error, not a
default.

---

## 2. `MinimapTile`

The authoritative per-tile visual observation.

| Field | Type | Rule |
|---|---|---|
| `map` | string | `development` for this spec; validated as a safe path component |
| `tile_x`, `tile_y` | int | `0 ≤ v ≤ 63` |
| `png_path` | string | resolved from `--minimap-dir`; never stored as an absolute machine path in payloads |
| `width`, `height` | int | 256×256 expected; a different size is recorded and resampled, not rejected |
| `sha256` | hex string | content hash of the PNG bytes |
| `source` | enum | `development` (only value in P1) |

**Validation.** `sha256` must match the file at read time; a mismatch is `minimap_changed` and the
tile is re-paired, never silently used.

---

## 3. `TilePairing`

One row per minimap tile; the FR-001 record.

| Field | Type | Rule |
|---|---|---|
| `pairing_id` | string | `development/<tile_x>_<tile_y>` |
| `minimap` | `MinimapTile` ref | required |
| `adt_path` | string? | null when no real ADT exists |
| `adt_sha256` | hex string? | required when `adt_path` is set |
| `has_real_terrain` | bool | true iff the base ADT terrain span ≥ 1 yd |
| `terrain_span_yd` | float | measured from the base ADT; `0.0` when absent |
| `wdl_outer_17` | float32[17,17]? | from the base WDL; null when absent |
| `wdl_inner_16` | float32[16,16]? | from the base WDL; null when absent |
| `status` | enum | `paired` \| `minimap_only` \| `adt_only` |
| `reason` | string? | required when `status != paired` (e.g. `no_adt`, `no_minimap`, `out_of_grid`) |

**Validation.** `has_real_terrain` must equal `terrain_span_yd >= 1.0`. `status == paired` requires
both `minimap` and `adt_path`. Every minimap in the input directory has exactly one row (FR-001).

---

## 4. `HeightEstimate`

The FR-002 artifact, one per tile.

| Field | Type | Rule |
|---|---|---|
| `tile` | `(tile_x, tile_y)` | required |
| `height_257` | float32[257,257] | finite; yards; the dense lattice |
| `confidence_257` | float32[257,257] | `[0,1]`; low-confidence cells are flagged, not guessed |
| `model_key` | string | `model@revision#finetune_run` (see §10) |
| `calibration` | object | `{kind: "anchors"\|"profile", a: float, b: float, anchor_max_error: float}` |
| `masked_fraction` | float | fraction of cells excluded by the object mask (A1); `0.0` when no mask |
| `sha256` | hex string | hash of the canonical little-endian float32 bytes |

**Validation.** All heights finite (no NaN/Inf/denormal). `calibration.kind == "anchors"` requires
`anchor_max_error == 0.0` after `restore_anchors`. `masked_fraction > 0.5` is `mask_implausible` and
the estimate is rejected.

---

## 5. `CurationRecord`

The FR-005 record, one per donor and one per rebuilt tile.

| Field | Type | Rule |
|---|---|---|
| `subject` | string | `donor:<build>/<map>/<x>_<y>` or `tile:<x>_<y>` |
| `gates` | list | each `{name, verdict: pass\|fail\|unavailable, detail}` |
| `verdict` | enum | `accepted` \| `rejected` \| `unavailable` |
| `reason` | string? | **required** when `verdict != accepted`; a named reason, never empty |
| `difficulty_bucket` | string? | from `v25` buckets; recorded, not a rejection by itself |
| `relief_class` | string? | from `spec103` relief buckets; recorded |

**Validation.** `verdict == rejected` with an empty `reason` is a hard error (SC-004: 0 silent drops).
`verdict == unavailable` means a gate could not run; the subject is not written.

---

## 6. `ObjectMask` and `ObjectInstance` (Amendment A1)

The SAM 3.1 lane output, one per tile.

| Field | Type | Rule |
|---|---|---|
| `tile` | `(tile_x, tile_y)` | required |
| `mask_256` | float32[256,256] | soft mask in `[0,1]`; `1` = object obscuring ground |
| `instances` | list of `ObjectInstance` | may be empty |
| `model_key` | string | SAM 3.1 identity (§10) |
| `sam_path` | enum | `sam3-text` \| `comfyui-fallback` \| `unavailable` |
| `concept_prompts` | list<string> | the VLM-generated text prompts used by the SAM3 text encoder |
| `system_prompt_sha256` | hex string | hash of the VLM-generated system prompt (D15) |
| `masked_fraction` | float | `mean(mask_256)`; `> 0.5` → `mask_implausible` |
| `status` | enum | `present` \| `unavailable` |

`ObjectInstance`:

| Field | Type | Rule |
|---|---|---|
| `instance_id` | string | `tile/<x>_<y>/<n>` |
| `bbox` | int[4] | `x0, y0, x1, y1` in 256-px tile space; `x1 > x0`, `y1 > y0` |
| `area_px` | int | `> 0` |
| `confidence` | float | `[0,1]` |
| `label` | string | SAM 3.1 label or `object` when unlabelled |

**Validation.** `status == unavailable` means no mask was produced; the tile is still rebuilt from the
unmasked estimate and the manifest records `object_mask: "unavailable"`. A mask is never fabricated.

---

## 7. `ChunkAssignment` and `DonorPatch`

**Amendment A3 (2026-12-14).** The unit of output is the **chunk**, not a region. Every chunk of every
output tile is assigned a source; a donor is accepted only as a ≥4×4-chunk **patch** (identification),
and its chunks are pasted individually.

### 7.1 `ChunkAssignment` (one row per chunk, 256 per tile)

| Field | Type | Rule |
|---|---|---|
| `tile` | `(tile_x, tile_y)` | required |
| `chunk` | int | `0..255` |
| `source` | enum | `donor` \| `estimate` \| `prior` \| `preserved` |
| `donor_ref` | string? | required when `source == donor`: `<build>/<map>/<x>_<y>/<chunk>` |
| `transform` | enum? | one of the 8 D4 transforms; required when `source == donor` |
| `z_scale`, `z_offset` | float? | required when `source == donor` |
| `detail_class` | int | `0..3` (flat/void, low, medium, high) |
| `confidence` | float | `[0,1]` |
| `patch_id` | string? | the `DonorPatch` that authorised a donor chunk |

**Validation.** Every tile has exactly 256 rows; `missing_chunks == 0` (ADR 317 D12). A `donor` row
must carry `donor_ref`, `transform`, `z_scale`, `z_offset` and a `patch_id` whose patch is ≥4×4 chunks
and whose `detail_class` matches the target's (D13, D14).

### 7.2 `DonorPatch` (identification only)

| Field | Type | Rule |
|---|---|---|
| `patch_id` | string | `patch/<run>/<n>` |
| `tiles` | list of `(tile_x, tile_y)` | 1..N tiles |
| `chunk_mask` | 256-bit set per tile | the patch's chunks |
| `min_extent_chunks` | int | `≥ 4` in both axes of the bounding box |
| `detail_class` | int | `0..3`; must match the target chunks |
| `evidence` | object | `mcal_layers`, `mcly_ids`, `albedo_variance`, `mprr_regions` |
| `mae_yd` | float | patch-level fit error |

**Validation.** `min_extent_chunks ≥ 4`; `chunk_mask` 4-connected; `evidence` names at least one of
MCAL/MCLY/albedo/MPRR. A patch is never written as a block — it authorises per-chunk assignments.

---

## 8. `WrittenTile` / `RebuildTileRecord`

The writer's output record, one per tile.

| Field | Type | Rule |
|---|---|---|
| `tile` | `(tile_x, tile_y)` | required |
| `action` | enum | `preserved` \| `rebuilt` \| `skipped` |
| `chunks_written` | int | `256` for `rebuilt`; `0` for `preserved` |
| `missing_chunks` | int | must be `0` for `rebuilt` (ADR 317 D12) |
| `donor_chunks` | int | chunks sourced from a donor patch |
| `estimate_chunks` | int | chunks sourced from the fused estimate |
| `prior_chunks` | int | chunks filled from the WDL prior |
| `seam_max_error_yd` | float | max chunk-edge height difference after the perimeter blend |
| `mccv` | bool | true iff the output tile carries MCCV (SC-002) |
| `textures` | bool | true iff MCLY/MCAL/MTEX were carried |
| `adt_sha256` | hex string | hash of the output ADT |
| `base_sha256` | hex string? | hash of the base ADT; equal to `adt_sha256` when preserved (FR-004) |

**Validation.** `action == preserved` requires `adt_sha256 == base_sha256`. `action == rebuilt`
requires `chunks_written == 256` and `missing_chunks == 0`. `donor_chunks + estimate_chunks +
prior_chunks == 256`. `mccv == false` on a written tile is a gate failure (SC-002).

---

## 9. `RebuildManifest`

The FR-008 artifact, one per run.

**Header** (`run.json`): `run_id`, `started_utc`, `finished_utc`, `minimap_dir_fingerprint`,
`base_dir_fingerprint`, `model_root_fingerprint`, `model_key`, `sam_model_key`, `code_version`,
`arguments`, `counts` (`paired`, `estimated`, `curated`, `regions`, `written`, `preserved`, `skipped`,
`rejected`).

**Rows** (`manifest.parquet`): one row per output tile, joining `TilePairing`, `HeightEstimate`,
`CurationRecord`, `ChunkAssignment` and `WrittenTile` by tile. Every row carries `source`, `model_key`,
`confidence`, `curation_verdict`, `curation_reason`, `action`, `chunks_written`, `missing_chunks`,
`donor_chunks`, `estimate_chunks`, `prior_chunks`, `adt_sha256`.

**Validation.** Row count equals the output tile count. Every row has a non-null `model_key` and
`curation_verdict`. No absolute machine path appears in a row (only in the header fingerprint).

---

## 10. `ModelIdentity`

Used for both the depth model and SAM 3.1.

| Field | Type | Rule |
|---|---|---|
| `model_key` | string | `model@revision#finetune_run`; `#` part empty for a frozen checkpoint |
| `family` | enum | `depthanything-v2-comfyui` \| `depthanything-v2-inprocess` \| `sam-3.1-text` \| `sam-3.1-comfyui` \| `vlm-qwen4` |
| `checkpoint_sha256` | hex string | hash of the checkpoint file |
| `workflow_sha256` | hex string? | required for a ComfyUI family; hash of the workflow JSON |
| `node_class` | string? | required for a ComfyUI family (`DepthAnythingV2Preprocessor`, `SAMLoader`) |
| `dataset_digest` | hex string? | required for a fine-tune |
| `hyperparameters` | object? | required for a fine-tune |
| `adapter_sha256` | hex string? | required for a fine-tune |

**Validation.** A fine-tune without `dataset_digest`, `hyperparameters` and `adapter_sha256` is
rejected. A ComfyUI family without `workflow_sha256` and `node_class` is rejected. A frozen checkpoint
records `model_key`, `family`, `checkpoint_sha256` and, for ComfyUI, the workflow identity.

---

## 11. `BrushRecord` (P3, deferred)

| Field | Type | Rule |
|---|---|---|
| `brush_id` | string | stable hash of the cell pattern |
| `cells` | list | `(tile, chunk, cell)` members |
| `transform` | enum | one of the 8 D4 transforms |
| `z_scale`, `z_offset` | float | fitted |
| `members` | int | `≥ 2` chunks |

Not produced in P1/P2. Registered here so the P3 pass has one authority.

---

## 12. Cross-entity invariants

1. **No orphan output.** Every output ADT has exactly one `RebuildTileRecord` and one manifest row.
2. **No silent drop.** Every tile that is not written has a `CurationRecord` or a `TilePairing.reason`.
3. **No fabricated signal.** A missing mask, WDL or donor is recorded `unavailable`/`absent`, never
   zero-filled.
4. **Preservation is byte-exact.** `action == preserved` implies `adt_sha256 == base_sha256`.
5. **Determinism.** Two runs with identical inputs produce identical `adt_sha256` for every tile and
   identical `manifest.parquet` bytes (excluding the header timestamps).
6. **Full chunk coverage (A3).** Every rebuilt tile has 256 `ChunkAssignment` rows and
   `missing_chunks == 0`; `donor_chunks + estimate_chunks + prior_chunks == 256`.
7. **Patch authorises, chunk writes (A3).** A `donor` chunk always cites a `DonorPatch` with
   `min_extent_chunks >= 4` and a matching `detail_class`; no chunk is written from an unpatched donor.
