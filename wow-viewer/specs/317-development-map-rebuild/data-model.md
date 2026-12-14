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

## 7. `RegionPlan`

The FR-003 artifact, one per region.

| Field | Type | Rule |
|---|---|---|
| `region_id` | string | `region/<run>/<n>` |
| `tiles` | list of `(tile_x, tile_y)` | 1..N tiles; a multi-tile region is a swath |
| `chunk_mask` | 256-bit set per tile | chunks written by this region |
| `min_extent_chunks` | int | `≥ 4` in both axes of the bounding box (SC-001) |
| `seed` | `(tile, chunk)` | the confident chunk the region grew from |
| `source` | enum | `depth` \| `prior` \| `donor:<build>/<map>/<x>_<y>` |
| `confidence` | float | minimum cell confidence in the region |
| `seam_edges` | list | `{tile, side, neighbour_tile?, neighbour_region?}` |
| `action` | enum | `write` \| `merge` \| `drop` |

**Validation.** A region with `action == write` must have `min_extent_chunks ≥ 4`; a smaller grown
region is `merge`d into a neighbour or `drop`ped, never written alone. `chunk_mask` must be
4-connected. A region crossing a tile boundary must list the shared edge in `seam_edges`.

---

## 8. `WrittenRegion` / `RebuildTileRecord`

The writer's output record, one per tile.

| Field | Type | Rule |
|---|---|---|
| `tile` | `(tile_x, tile_y)` | required |
| `action` | enum | `preserved` \| `rebuilt` \| `skipped` |
| `region_id` | string? | required when `action == rebuilt` |
| `chunks_written` | int | `0` when preserved |
| `seam_max_error_yd` | float | max shared-edge height difference; `0.0` when no seam |
| `mccv` | bool | true iff the output tile carries MCCV (SC-002) |
| `textures` | bool | true iff MCLY/MCAL/MTEX were carried |
| `adt_sha256` | hex string | hash of the output ADT |
| `base_sha256` | hex string? | hash of the base ADT; equal to `adt_sha256` when preserved (FR-004) |

**Validation.** `action == preserved` requires `adt_sha256 == base_sha256`. `action == rebuilt`
requires `region_id` and `chunks_written > 0`. `mccv == false` on a written tile is a gate failure
(SC-002).

---

## 9. `RebuildManifest`

The FR-008 artifact, one per run.

**Header** (`run.json`): `run_id`, `started_utc`, `finished_utc`, `minimap_dir_fingerprint`,
`base_dir_fingerprint`, `model_root_fingerprint`, `model_key`, `sam_model_key`, `code_version`,
`arguments`, `counts` (`paired`, `estimated`, `curated`, `regions`, `written`, `preserved`, `skipped`,
`rejected`).

**Rows** (`manifest.parquet`): one row per output tile, joining `TilePairing`, `HeightEstimate`,
`CurationRecord`, `RegionPlan` and `WrittenRegion` by tile. Every row carries `source`, `model_key`,
`confidence`, `curation_verdict`, `curation_reason`, `region_id`, `action`, `adt_sha256`.

**Validation.** Row count equals the output tile count. Every row has a non-null `model_key` and
`curation_verdict`. No absolute machine path appears in a row (only in the header fingerprint).

---

## 10. `ModelIdentity`

Used for both the depth model and SAM 3.1.

| Field | Type | Rule |
|---|---|---|
| `model_key` | string | `model@revision#finetune_run`; `#` part empty for a frozen checkpoint |
| `family` | enum | `depthanything-v2-comfyui` \| `depthanything-v2-inprocess` \| `sam-3.1-comfyui` |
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
