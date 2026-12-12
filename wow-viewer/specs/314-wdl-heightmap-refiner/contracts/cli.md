# CLI and Artifact Contracts

Run `scripts/wdl_heightmap_refiner.py` in the harvester environment.

| Command | Inputs | Outputs |
| --- | --- | --- |
| `ingest-mare` | `--db`, `--npz`, `--build`, `--map` | Register `tile_xy`, `outer`, `inner` from `WowViewer.Tool.WdlRead`. Return written and unchanged counts and elapsed time. |
| `refine` | `--db`, `--build`, `--map`, `--x`, `--y`, `--lane`, optional `--method`, `--output` | Lookup by exact tile identity. Write `height_257.npy`, viewer heightmap PNG/JSON and a manifest with source, method, hash and timings. |
| `benchmark` | `--db`, `--manifest`, `--output` | Read declared donor rows, compare all fixed methods and record missing native pairs. Write metrics and hashes for every method, and a prediction with a comparison image for the default. |

The benchmark manifest specifies donor Zarr paths, exact build/map, tile coordinates, and the calibration, holdout or challenge split. Paths relative to the manifest are resolved at read time. Native MARE and sampled donor controls use distinct lane keys. Runtime errors and missing keyed prediction inputs exit nonzero. A benchmark may report native coverage gaps when requested donor targets were read and at least one lane produced a comparison for each tile.

Viewer imports use `tile_<x>_<y>_height_257.png` as 16-bit grayscale with a same-stem JSON containing `MinHeight` and `MaxHeight`. Canonical NPY stays float32. Comparison images use a common elevation range and show signed error.
