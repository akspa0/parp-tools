# Deep audit — deterministic donor-tile / paste tooling (2026-12-16)

**Purpose**: record the deep audit of the codebase for the deterministic donor-tile method the
operator said was "sitting in this codebase", and the grill decisions that followed. Companion:
[`docs/architecture/adr-318-deterministic-donor-2026-12-16.md`](../../../docs/architecture/adr-318-deterministic-donor-2026-12-16.md).

## What the audit found (deterministic tooling already in the codebase)

| Tool | What it does | Real-terrain number | Status |
|---|---|---|---|
| `harvester/v60/wdl_normal_refiner.py` | Solve height on the 33,025 native MCNK vertices from MCNR normals + 545 WDL anchors (CPU least squares) | **0.855 yd** (Alpha), **1.618 yd** (Wrath) | implemented, tested |
| `harvester/v60/wdl_mesh_refiner.py` | Donor residual transfer: `H_out = F_T + t·R_w`, taper perimeter, hard-restore 545 WDL anchors | **3.360 yd** MAE | implemented, tested |
| `harvester/v60/wdl_mesh_catalog.py` | WDL descriptor + chunk-mesh catalog (ingest/rank/read/verify) | — | implemented; **catalog missing** |
| `tools/inspect/.../DevelopmentSwathReconstructSupport.cs` | Whole-tile / multi-tile swath paste by WDL/minimap shape | 258 swath-pasted, 262 unmatched, median MAE 0 | implemented |
| `harvester/v316/pastes.py` | **Paste atlas**: group repeated MCVT+MCNR+MCLY chunk patterns, grow 4-connected paste blocks | — | implemented; **atlas missing** |
| `harvester/v316/correlate.py` | Chunk matching (`ChunkMatch`, `aggregate_paste_blocks`) | — | implemented |
| `src/core/.../MuseumResidualField.cs` | A5/A5b Museum-anchored residual (the "noon data") | A5 3.89 yd / A5b 0.55 yd | implemented; A5b over-smoothed |
| `src/core/.../ContiguousRegionWriter.cs` | Chunk writer (BuildChunkLattice, ApplyPerimeterBlend, WriteTile) | — | implemented |
| `src/core/.../MuseumPm4MapMerger.cs` | `PatchTileTerrainFromHeight257` byte-level MCVT/MCNR writer | — | implemented |

## The reframing (operator, 2026-12-16)

- **WDL is unreliable** — a low-res index into high-res map data, nothing more. Do not use WDL as
  the matching signal; weigh MCVT + normals over WDL.
- **The terrain is made of swaths / "pastes"** — literal digital paintings that are also sculpture
  in the terrain mesh, individual works of art copied everywhere. Blizzard artists call them
  "pastes".
- **We need a "rosetta" map of swaths/pastes**, not of objects. The codebase already has the paste
  atlas (`harvester/v316/pastes.py`); it is missing for the zarr archive.

## Grill decisions (recorded in ADR 318)

1. **Method combination**: donor residual transfer for the 1,144 blanks; normal refiner for the 271
   real-terrain tiles; swath paste as the donor matcher.
2. **Flat-WDL blanks**: use the donor's full height (not just the residual), anchored to the target
   WDL (flat, so no anchors to restore).
3. **Z fit for flat-WDL blanks**: use the target's flat WDL value as the Z anchor (e.g. ocean
   level) and shift the donor to it.
4. **Unmatched blanks**: leave flat-minimap blanks flat (ocean/void at the target's flat WDL
   value); for the no-donor-cleared-gate blanks, relax the gate and use the best donor regardless.
5. **271 real-terrain tiles**: fill only the missing chunks; keep the existing real terrain where
   present.
6. **Missing chunk** = no MCVT; fill with the normal refiner (MCNR normals where present, WDL fan
   fallback where absent).
7. **Normal refiner `stored_frame`** = `renderer` (the development map's MCNR is the renderer frame,
   same as Wrath).
8. **Paste atlas scope**: per-revision atlases first (0.5.3 and 3.0.1), then merge into a cross-era
   rosetta atlas.
9. **Query signal**: minimap + WDL combined — WDL as a coarse prefilter, minimap as the high-res
   match (render the paste's MCVT+MCNR to a hillshade and compare to the tile minimap).
10. **Paste block size**: default 2 chunks (the existing `build_paste_atlas` default).
11. **Signal-name gap**: adapt `pastes.py` to read `height_257`/`normal_xyz` and sample the 145
    chunk vertices (using `wdl_mesh_catalog.chunk_vertices`), then build the atlas.

## Signal-name gap and the adaptation

`v316/pastes.py` read `mcvt`/`mcnr`, but the zarr archive stores `height_257`/`normal_xyz` (dense
257×257). The adaptation:

- `_packed_local` / `_chunk_vertices` — the 9/8 alternating packed MCVT row walk (copied from
  `wdl_mesh_catalog.py` to avoid the `tensorstore` import).
- `_chunk_arrays_from_dense(height, normal)` — sample the 145 chunk vertices from the dense
  257×257 fields; quantise normals to signed MCNR bytes (scale 127, clipped).
- `build_paste_atlas` — if `mcvt` is absent, read `height_257`/`normal_xyz` and sample; added an
  `out` parameter (and `--out` CLI flag) so per-revision atlases can be written separately.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `uv run pytest tests/v316/test_pastes.py -q` | 0 | 4 passed |
| `uv run ruff check src/harvester/v316/pastes.py scripts/v316_dataset.py` | 0 | All checks passed |

## Paste atlas results (2026-12-16)

| Atlas | Tiles | Patterns | Instances | Blocks |
|---|---:|---:|---:|---:|
| 0.5.3 Azeroth (`01M9Q6PN7KG4SZ52Q2EQY2XEXE`) | 685 | 1,620 | 55,604 | 1,003 |
| 3.0.1 Northrend (`01M9QRGXMW9T126DWCSXC910ZB`) | 736 | 2,854 | 100,811 | 4,736 |
| **Cross-era rosetta merge** (`output/zarr/donor-archive/pastes/`) | — | **4,474** | **156,415** | **5,739** |

The merge is a concatenation for these two maps (Azeroth vs Northrend, no shared patterns). The
rosetta atlas is the queryable map of swaths/pastes: `patterns.parquet` (pattern_id, chunk_count,
tile_count, mcvt_sha256, mcnr_sha256, mcly_tuple, first_address) and `instances.parquet`
(pattern_id, block_id, build_id, map, tile_x, tile_y, chunk, block_width, block_height, address).

## Next bounded step

Query the rosetta paste atlas for the development map's blank tiles: WDL as a coarse prefilter,
minimap as the high-res match (render the paste's MCVT+MCNR to a hillshade and compare to the tile
minimap). Then apply the donor residual transfer (non-flat-WDL blanks) / donor full height
(flat-WDL blanks) and the normal refiner (271 real-terrain tiles, missing chunks only).
