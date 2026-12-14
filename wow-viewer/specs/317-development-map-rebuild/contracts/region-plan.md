# Contract — Chunk assignment, donor patches and the writer (FR-003, FR-004, FR-006, FR-007)

**Amendment A3 (2026-12-14).** The unit of output is the **chunk**. Every chunk of every output tile is
written; a donor is accepted only as a ≥4×4-chunk **patch** (identification), and its chunks are pasted
individually. The old "region plan" is replaced by a chunk assignment plus a donor-patch ledger.

**Owner**: `harvester.v317.regions` (assignment + patch discovery) and
`WowViewer.Core.IO.Maps.ContiguousRegionWriter` (writer). **Consumers**: the `development-rebuild` CLI
verb, `evaluate.py`.

## 1. Planner inputs

| Input | CLI argument | Rule |
|---|---|---|
| Height index | `--height-index` | `height-index.parquet` |
| Height fields | `--height-dir` | `height/<x>_<y>.npz` |
| Curation records | `--curation` | `curation.parquet` |
| Detail signals | `--detail` | MCAL/MCLY masks, albedo minimap, MPRR (R15) |
| Base ADT directory | `--base-dir` | for the preservation test |
| Output | `--out` | `assignments.parquet` + `patches.parquet` + `region-plan.json` (the C# mirror) |

## 2. `assignments.parquet` schema (one row per chunk)

| Column | Type | Rule |
|---|---|---|
| `tile_x`, `tile_y` | int32 | required |
| `chunk` | int32 | `0..255` |
| `source` | string | `donor` \| `estimate` \| `prior` \| `preserved` |
| `donor_ref` | string | null unless `source == donor` |
| `transform` | string | null unless `source == donor` |
| `z_scale`, `z_offset` | float32 | null unless `source == donor` |
| `detail_class` | int32 | `0..3` |
| `confidence` | float32 | `[0,1]` |
| `patch_id` | string | null unless `source == donor` |

## 3. `patches.parquet` schema (one row per donor patch)

| Column | Type | Rule |
|---|---|---|
| `patch_id` | string | `patch/<run>/<n>` |
| `tile_x`, `tile_y` | int32 | one row per (patch, tile) |
| `chunk_mask` | binary | 32 bytes; bit `(row*16+col)` set |
| `min_extent_chunks` | int32 | `>= 4` in both axes |
| `detail_class` | int32 | `0..3`; must match the target chunks |
| `mcal_layers` | int32 | max MCLY layer count in the patch |
| `mcly_ids` | list<int32> | distinct texture ids |
| `albedo_variance` | float32 | shadow-stripped luminance variance |
| `mprr_regions` | int32 | MPRR regions intersecting the patch |
| `mae_yd` | float32 | patch-level fit error |

## 3b. `region-plan.json` (C# mirror)

The C# writer reads a JSON mirror so it needs no Parquet schema coupling:

```json
{
  "assignments": [
    {"tile_x": 0, "tile_y": 0, "chunk": 0, "source": "donor",
     "donor_ref": "3_0_1_8303/Azeroth/1_1/0", "transform": "identity",
     "z_scale": 1.0, "z_offset": 0.0, "detail_class": 2, "confidence": 0.9,
     "patch_id": "patch/run/0"}
  ],
  "patches": [
    {"patch_id": "patch/run/0", "tile_x": 0, "tile_y": 0,
     "chunk_mask_base64": "<32 bytes>", "min_extent_chunks": 4,
     "detail_class": 2, "mae_yd": 1.5}
  ]
}
```

`ContiguousRegionWriter.ValidatePlan` enforces the same rules as §4 on this mirror.

## 4. Assignment rules

1. **Full coverage.** Every tile has exactly 256 assignment rows; `missing_chunks == 0`. A chunk with
   no donor and no confident estimate is `prior` (WDL lattice), never empty (ADR 317 D12).
2. **Patch authorises, chunk writes.** A `donor` row must cite a `patch_id` whose
   `min_extent_chunks >= 4` and whose `detail_class` equals the target chunk's (D13, D14).
3. **Detail-guided search.** `detail_class` comes from MCAL/MCLY mask imagery, the albedo minimap and
   MPRR (R15). High-detail chunks require the strictest patch match.
4. **Per-chunk Z fit.** `z_scale`/`z_offset` are fitted per chunk against the target's WDL anchors, not
   inherited from the patch.
5. **Preservation.** A tile with `has_real_terrain == true` is `preserved`; its chunks are not
   reassigned.
6. **Determinism.** Rows are sorted by `(tile_y, tile_x, chunk)`; patches by `patch_id`.

## 5. Writer behaviour (normative)

1. **Write all 256 chunks.** The writer never leaves a chunk unwritten (D12).
2. **Per-chunk paste.** Each chunk is written from its assigned source; no 3×3 block paste (D13).
3. **Perimeter blend.** The last 8 cells of each chunk edge are blended toward the neighbouring
   chunk's edge (F4 option B). Anchor exactness holds outside the perimeter band.
4. **Normals.** MCNR is recomputed from the written heights (`N = normalize(-dh/dx, -dh/dy, 1)`).
5. **Preservation.** A preserved tile is byte-identical to its base; a rebuilt tile's container is
   rebuilt (MCIN/MHDR offsets, MCNK sizes).
6. **MCCV.** `MccvMinimapBaker.BakeTileFile(..., MccvBrightnessMode.Full, ...)` runs on every written
   and preserved tile.
7. **Textures.** Donor MCLY/MCAL/MTEX are carried only from a curated patch; otherwise the base's
   texture bytes are preserved.
8. **Output.** `output/exports/development-rebuild/<run-id>/development_<x>_<y>.adt` plus WDT/WDL.

## 6. Gates

| Gate | Threshold | Evidence |
|---|---|---|
| Chunk coverage | `missing_chunks == 0` on every rebuilt tile (SC-001) | `assignments.parquet` |
| Patch extent | every `donor` chunk cites a patch with `min_extent_chunks >= 4` | `patches.parquet` |
| Detail agreement | patch `detail_class` == target `detail_class` | assignment join |
| Seam agreement | chunk-edge max error `0.0` after the perimeter blend | writer record |
| Preservation | preserved tile hash == base hash (FR-004) | manifest |
| Colour | 100% of output tiles carry MCCV (SC-002) | `MccvMinimapBaker` probe |
| Structural | `adt validate` passes for every output tile | `inspect adt validate` |

## 7. Exit codes

| Code | Meaning |
|---|---|
| 0 | all chunks assigned and written, all gates pass |
| 1 | written, at least one gate failed (named in the report) |
| 2 | bad arguments or unreadable input |
