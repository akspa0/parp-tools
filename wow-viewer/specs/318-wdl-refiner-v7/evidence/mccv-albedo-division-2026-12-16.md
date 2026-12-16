# Receipt — MCCV albedo division (2026-12-16)

**Status**: breakthrough on the deterministic route. Albedo division makes the inversion fit the true hillshade, with photometric MAE 0.0012 and Laplacian 0.12 on a real development tile. No training, no depth regeneration.

## Changes

- `src/harvester/v318/albedo.py` — new: `mccv_luma_from_archive` (donor archive `mccv_rgb`), `mccv_luma_from_npy` (raw `.rgb` dump or `.npy`), `divide_albedo` (minimap luma / MCCV luma, floored and smoothed).
- `tools/inspect/WowViewer.Tool.Inspect/AdtMccvDumpSupport.cs` — new `inspect adt mccv-dump --input <adt> --output <rgb>`: dumps a tile's 257×257 MCCV RGB grid as raw bytes. C# owns ADT parsing; Python never reads ADT binaries.
- `Program.cs` — dispatch case under `adt`.

## Real development tile proof (tile 1_1)

MCCV dumped from `test_data/WoWMuseum/335-dev/.../development_1_1.adt` (256 MCLY/MCCV chunks), minimap from `output/tmp/v317-real/minimaps-fixed/development_1_1.png`.

| Target | Photo MAE | Height range | Mean Laplacian | Converged |
|---|---:|---:|---:|---|
| Raw minimap luma | 0.0599 | 11.9…83.0 yd | 0.29 | yes |
| **Albedo-divided (MCCV)** | **0.0012** | 12.0…83.0 yd | **0.12** | **yes** |

The albedo-divided target is almost perfectly explained by the known hillshade forward model (MAE 0.0012). The recovered height is smooth (Laplacian 0.12, below the Museum's ~0.42). This is the "clean light variant" the amendment called for, and it works on 3.x development data exactly as the operator said it would.

## Honest limits

- Tile 1_1 has authored MCCV; many development tiles (e.g. 0_2, 0_0) have none — those still need the fallback path (raw luma or donor MCCV from a 3.0.1 revision).
- The lighting grid picked azimuth 0°, elevation 45° for this tile; the C# `MinimapShadingMatch` / Light DBC path should replace the coarse grid with provenance-backed lighting.
- No viewer proof; the operator owns the visual verdict.
- No training was run; no depth maps were regenerated.

## Next

1. Wire `mccv-dump` + `divide_albedo` into `v318_invert.py` as the default path when MCCV is available.
2. Run a bounded set of development tiles with authored MCCV and measure height MAE vs Museum + Laplacian.
3. For tiles without MCCV, use donor MCCV from the 3.0.1 archive revisions (Northrend/ExteriorTest) or the raw-luma fallback.
4. Only if the deterministic path still fails on a tile, train the 30M ONNX model as a bounded residual refiner.
