# Contract — Region plan and writer input (FR-003, FR-004, FR-006, FR-007)

**Owner**: `harvester.v317.regions` (planner) and `WowViewer.Core.IO.Maps.ContiguousRegionWriter`
(writer). **Consumers**: the `development-rebuild` CLI verb, `evaluate.py`.

## 1. Planner inputs

| Input | CLI argument | Rule |
|---|---|---|
| Height index | `--height-index` | `height-index.parquet` |
| Height fields | `--height-dir` | `height/<x>_<y>.npz` |
| Curation records | `--curation` | `curation.parquet` |
| Base ADT directory | `--base-dir` | for the preservation test |
| Output | `--out` | `regions.parquet` + `region-plan.json` |

## 2. `regions.parquet` schema

| Column | Type | Rule |
|---|---|---|
| `region_id` | string | `region/<run>/<n>` |
| `tile_x`, `tile_y` | int32 | one row per (region, tile) |
| `chunk_mask` | binary | 32 bytes; bit `(row*16+col)` set = chunk written |
| `min_extent_chunks` | int32 | `>= 4` for `action == write` |
| `seed_chunk` | int32 | `0..255` |
| `source` | string | `depth` \| `prior` \| `donor:<build>/<map>/<x>_<y>` |
| `confidence` | float32 | minimum cell confidence in the region |
| `action` | string | `write` \| `merge` \| `drop` |
| `seam_edges` | list<string> | `north` \| `south` \| `east` \| `west` per tile |

## 3. Planner rules

1. **Minimum extent.** A region's chunk bounding box must be at least 4×4 chunks in both axes. A
   smaller grown region is `merge`d into an adjacent region or `drop`ped — never written alone
   (SC-001).
2. **4-connectivity.** `chunk_mask` must be 4-connected; diagonal-only contact is not a region.
3. **Seeds.** A seed is a chunk whose mean confidence is above the configured threshold and whose
   curation verdict is `accepted`.
4. **Swaths.** Tiles that resolve to the same donor translation are grouped into one multi-tile
   region; the shared edge is listed in `seam_edges` for both tiles.
5. **Preservation.** A tile with `has_real_terrain == true` is never planned for a full-tile write;
   only its missing chunks may be planned, and the region must still meet the 4×4 minimum.
6. **Determinism.** Regions are numbered in `(tile_y, tile_x, seed_chunk)` order.

## 4. Writer input contract

The writer consumes, per region:

| Input | Rule |
|---|---|
| `height_257` | the tile's estimate; finite |
| `chunk_mask` | the region's chunks |
| `base ADT` | read-only; non-written chunks preserved byte-for-byte |
| `minimap PNG` | for the MCCV bake |
| `donor textures` | optional MCLY/MCAL/MTEX payload |

## 5. Writer behaviour (normative)

1. **Whole-region write.** Every chunk in `chunk_mask` is written from `height_257`; the writer never
   writes only the matched members.
2. **Seam feather.** The region's outer ring is rebuilt as a Coons patch of its four edge deltas
   (shared edge = written field, far edge = preserved base). Written chunks stay fixed; no cascade.
3. **Normals.** MCNR is recomputed from the written heights (`N = normalize(-dh/dx, -dh/dy, 1)`).
4. **Preservation.** Non-written chunks are byte-identical to the base; a preserved tile's output hash
   equals its base hash.
5. **MCCV.** `MccvMinimapBaker.BakeTileFile(..., MccvBrightnessMode.Full, ...)` runs on every written
   and preserved tile.
6. **Textures.** Donor MCLY/MCAL/MTEX are carried only when the donor passed curation; otherwise the
   base's texture bytes are preserved.
7. **Output.** `output/exports/development-rebuild/<run-id>/development_<x>_<y>.adt` plus WDT/WDL.

## 6. Gates

| Gate | Threshold | Evidence |
|---|---|---|
| Isolated regions | 0 (SC-001) | `evaluate.py` region report |
| Minimum extent | every written region ≥ 4×4 chunks | `regions.parquet` |
| Seam agreement | shared-edge height/normal max error `0.0` | writer record |
| Preservation | preserved tile hash == base hash (FR-004) | manifest |
| Colour | 100% of output tiles carry MCCV (SC-002) | `MccvMinimapBaker` probe |
| Structural | `adt validate` passes for every output tile | `inspect adt validate` |

## 7. Exit codes

| Code | Meaning |
|---|---|
| 0 | all regions written, all gates pass |
| 1 | written, at least one gate failed (named in the report) |
| 2 | bad arguments or unreadable input |
