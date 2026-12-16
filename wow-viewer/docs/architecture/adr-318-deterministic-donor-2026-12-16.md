# ADR 318 — Deterministic donor-tile terrain reconstruction (2026-12-16)

**Status**: proposed (operator selected the combination 2026-12-16; reframed to the paste/rosetta
model 2026-12-16).
**Context**: Spec 318 development-map regeneration. The learned minimap→height converter failed
repeatedly on real data (Spec 114/117/121/139/317). The A5 Museum-anchored residual was "kinda
functional" but had 1–2 chunk-scale noise; A5b over-smoothed and eliminated the generated data.
The operator asked for the deterministic donor-tile method already in the codebase.

## Reframing (operator, 2026-12-16)

- **WDL is unreliable.** It is a low-res index into high-res map data, nothing more. Do not use
  WDL as the matching signal; weigh the higher-resolution data (MCVT + normals) over WDL.
- **The terrain is made of swaths / "pastes"** — literal digital paintings that are also sculpture
  in the terrain mesh, individual works of art copied everywhere in the terrain mesh. Blizzard
  artists call them "pastes".
- **We need a "rosetta" map of swaths/pastes**, not of objects. The codebase already has the
  paste atlas: `harvester/v316/pastes.py` (`chunk_pattern_key` on MCVT+MCNR+MCLY, `grow_blocks`,
  `build_paste_atlas` → `patterns.parquet`, `instances.parquet`, `summary.json` under
  `<archive>/pastes/`). The atlas is **missing** for the zarr archive.
- The donor matcher should match on the high-res paste signature (MCVT + MCNR), not on WDL shape.
- **Paste atlas scope (2026-12-16):** per-revision atlases first (0.5.3 and 3.0.1), then merge
  into a cross-era rosetta atlas.
- **Query signal (2026-12-16):** minimap + WDL combined — WDL as a coarse prefilter, minimap as
  the high-res match (render the paste's MCVT+MCNR to a hillshade and compare to the tile minimap).
- **Paste block size (2026-12-16):** default 2 chunks (the existing `build_paste_atlas` default).
- **Signal-name gap (2026-12-16):** `v316/pastes.py` reads `mcvt`/`mcnr`, but the zarr archive
  stores `height_257`/`normal_xyz` (dense 257×257). **Decision (2026-12-16):** adapt `pastes.py`
  to read `height_257`/`normal_xyz` and sample the 145 chunk vertices (using
  `wdl_mesh_catalog.chunk_vertices`), then build the atlas. The atlas has never been built for the
  zarr archive.

## Decision

Use the deterministic donor-tile tooling already in the codebase, in three roles:

1. **Donor matcher** — Spec 315 `DevelopmentSwathReconstructSupport.cs` (whole-tile WDL/minimap
   shape match; `--signal wdl` or `--signal minimap`).
2. **Blank tiles (1,144)** — Spec 314 `wdl_mesh_refiner.py` donor residual transfer:
   `H_out = F_T + t·R_w`, taper the perimeter, hard-restore the 545 target WDL anchors.
   **Flat-WDL blanks** (ocean/void, ~519 tiles): use the donor's **full height** (not just the
   residual), anchored to the target WDL (which is flat, so no anchors to restore).
3. **Real-terrain tiles (271)** — Spec 314 `wdl_normal_refiner.py` normal integration on the
   33,025 native MCNK vertices from MCNR normals + 545 WDL anchors. **Scope (2026-12-16):** fill
   only the missing chunks; keep the existing real terrain where present. **Missing chunk** = no
   MCVT; fill with the normal refiner (MCNR normals where present, WDL fan fallback where absent).
   **`stored_frame` (2026-12-16):** `renderer` — the development map's MCNR is the renderer frame
   (same as Wrath).

The output is written with `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (all 256 chunks,
MCVT/MCNR) and MCCV baked from the development minimap.

## Why

- Deterministic: no training, no GPU, no learned model.
- Donor-tile based: whole-tile residual, not per-chunk brush patchwork.
- Real-terrain numbers already measured: normal refiner 0.855 yd (Alpha) / 1.618 yd (Wrath);
  donor residual transfer 3.36 yd; swath paste median MAE 0.
- Fixes the A5 chunk-encoding issue: the normal refiner solves on the native MCNK vertex graph
  (inter-chunk continuity via shared edges); the donor residual transfer tapers the perimeter and
  hard-restores the 545 WDL anchors (exact shared seam).
- Uses the data on hand: zarr archive donor meshes (0.5.3, 3.0.1) + `original_development` WDL.

## Consequences

- The Spec 314 mesh catalog (`output/zarr/wdl-mesh-catalog.ocdbt`) and its inputs
  (`wdl-refiner.ocdbt`, `donor-samples.json`) are missing; the donor residual transfer can read
  the zarr archive's `height_257` + `wdl_outer_17`/`wdl_inner_16` directly, or the catalog can be
  built from the zarr archive.
- Flat-WDL blank tiles: the donor residual transfer composes onto a flat target fan, so it yields
  the donor's detail above its own fan, not the donor's full terrain. **Decision (2026-12-16):**
  use the donor's full height for flat-WDL blanks, anchored to the target WDL (flat, so no anchors
  to restore). The donor matcher for these tiles is the minimap signal (the WDL shape is flat).
  **Z fit (2026-12-16):** use the target's flat WDL value as the Z anchor (e.g. ocean level) and
  shift the donor to it. **Unmatched blanks (2026-12-16):** leave flat-minimap blanks flat
  (ocean/void at the target's flat WDL value); for the no-donor-cleared-gate blanks, relax the gate
  and use the best donor regardless.
- The 1,144 blanks have no MCNR normals, so the normal refiner cannot fill them; the donor
  residual transfer is the fill.
- No depth regeneration; no training.
