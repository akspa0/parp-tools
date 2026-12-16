# Deterministic donor-tile breakdown — Spec 318 (2026-12-16)

**Purpose**: split the development-map regeneration problem into small ideas, problems and
solutions, and name the deterministic method that is already in the codebase. This is a working
grill document; each section is one idea we can accept, reject or sharpen.

## Glossary (terms we keep getting wrong)

| Term | Meaning here |
|---|---|
| **Development map** | The target map. It does **not** exist in any game build. We regenerate it. |
| **`original_development`** | The authentic original development data on hand: 466 root ADTs, 352 with WDL, 271 real terrain, 1,144 blanks; 2,252 minimaps; 616 PM4; 70 WL*. The **base**. |
| **Donor tile** | A whole tile from the zarr archive (0.5.3 / 3.0.1 / 2.0.0) used as a source. Not a chunk. |
| **Chunk** | One 16×16-cell MCNK (145 MCVT vertices). 256 per tile. |
| **Chunk-peak-festival** | The rejected per-chunk brush patchwork (Spec 315 `brush-apply`): scattered chunk pastes, "cheese grater". |
| **A5 (noon data)** | `v317-lk-museum-merged`: Museum base + `highpass(8)` + `blur(2)` residual. MAE 3.89 yd, roughness ratio 3.49, seam 2.21. "Kinda functional", chunk-scale noise. |
| **A5b (over-corrected)** | `v317-lk-museum-smooth-merged`: `highpass(8)` → `DetrendPlane` → `GaussianBlur(12)`. MAE 0.55 yd, roughness ratio 1.15, but essentially the Museum terrain. |
| **Donor residual transfer** | Spec 314 `wdl_mesh_refiner.py`: `H_out = F_T + t·R_w`, taper perimeter, hard-restore 545 WDL anchors. 3.36 yd MAE. |
| **Normal refiner** | Spec 314 `wdl_normal_refiner.py`: solve height on the 33,025 native MCNK vertices from MCNR normals + 545 WDL anchors. 0.855 yd (Alpha), 1.618 yd (Wrath). |
| **Swath reconstruct** | Spec 315 `DevelopmentSwathReconstructSupport.cs`: match whole tiles by WDL/minimap shape, paste whole tiles. 258 swath-pasted, 262 unmatched, median MAE 0. |

## The pieces (small ideas)

1. **Target vs base vs source.** Target = development map. Base = `original_development`. Source =
   zarr archive (game data). `335-dev` and Museum are not sources.
2. **The gap.** 1,144 blank tiles + missing signals in `original_development`.
3. **The noon data (A5).** Museum base + residual. Functional, but the residual had 1–2 chunk-scale
   noise because it was computed per-tile and applied per-chunk without inter-chunk continuity.
4. **The over-correction (A5b).** Blurring removed the chunk noise but also removed the generated
   detail; the output became the Museum.
5. **The donor-tile tooling already in the codebase.**
   - Spec 314 `wdl_mesh_refiner.py` — donor residual transfer (3.36 yd).
   - Spec 314 `wdl_normal_refiner.py` — normal integration on the native MCNK graph (0.855 yd).
   - Spec 315 `DevelopmentSwathReconstructSupport.cs` — whole-tile swath paste.
   - `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` — byte-level MCVT/MCNR writer.
6. **The missing input.** The Spec 314 mesh catalog (`output/zarr/wdl-mesh-catalog.ocdbt`) and its
   inputs (`wdl-refiner.ocdbt`, `donor-samples.json`) do not exist. They must be built from the
   zarr archive.

## Problems → solutions

| Problem | Solution (deterministic, in codebase) |
|---|---|
| Minimap→height learned converter failed repeatedly (Spec 114/117/121/139/317) | Stop using it. Use the donor-tile residual transfer + normal refiner. |
| A5 residual had 1–2 chunk-scale noise | The normal refiner solves on the native MCNK vertex graph (33,025 vertices), which enforces inter-chunk continuity via shared edges. The donor residual transfer tapers the perimeter and hard-restores the 545 WDL anchors, so adjacent tiles keep an exact shared seam. |
| A5b over-smoothed and eliminated the generated data | Do not blur the residual. Use the donor residual transfer (taper + anchor restore) or the normal refiner (least squares on the native graph). |
| Per-chunk brush patchwork ("cheese grater") | Whole-tile donor residual transfer, not chunk pastes. |
| Mesh catalog missing | Build it from the zarr archive with `wdl_mesh_catalog.py ingest` (needs the WDL store + donor manifest). |
| 1,144 blank tiles have no MCNR normals | Use the donor residual transfer (donor mesh from 0.5.3/3.0.1 matched by WDL shape) for the blanks; use the normal refiner for the 271 real-terrain tiles that have MCNR. |

## The deterministic method (candidate)

**Spec 314 donor residual transfer + normal refiner**, applied to the development map:

1. Build the WDL store + mesh catalog from the zarr archive (0.5.3, 3.0.1).
2. For each development tile, rank donor tiles by centered WDL shape MAE.
3. Transfer the donor's fine residual above its own WDL fan onto the target's WDL fan, taper the
   perimeter, hard-restore the 545 target WDL anchors.
4. For tiles with MCNR normals (the 271 real-terrain tiles), optionally refine with the normal
   refiner.
5. Write the 257×257 field with `PatchTileTerrainFromHeight257` (all 256 chunks, MCVT/MCNR).

## Open questions (grill)

1. Is the deterministic method the **donor residual transfer** (Spec 314 `wdl_mesh_refiner.py`), the
   **normal refiner** (Spec 314 `wdl_normal_refiner.py`), or the **whole-tile swath paste**
   (Spec 315 `DevelopmentSwathReconstructSupport.cs`)?
2. Does the operator want the donor residual transfer to replace the Museum-anchored residual
   entirely, or to be the residual on top of the `original_development` base?
3. Is the mesh catalog build (from the zarr archive) acceptable as the next bounded step, or is
   there a simpler path that does not need the catalog?
