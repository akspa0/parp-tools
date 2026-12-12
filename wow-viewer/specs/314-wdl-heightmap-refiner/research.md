# Research: WDL-to-Heightmap Refiner

## Stage 1 deterministic interpolation

The viewer renders each coarse cell as a four-triangle fan through its center. Evaluate that geometry on the dense grid with fixed barycentric weights. It reproduces the 17×17 outer and 16×16 inner values, remains within each cell's observed range, and derives shared edges from their endpoint values. Its piecewise-linear slopes motivate a bounded smooth candidate. [Viewer terrain renderer](../../src/viewer/WoWViewer/Terrain/WdlTerrainRenderer.cs) · [Independent WDL topology reference](https://github.com/samwhosung/wow-1121-client-internals/blob/main/docs/terrain.md) · [GDAL linear gridding](https://github.com/OSGeo/gdal/blob/master/doc/source/programs/gdal_grid.rst#linear)

| Method | Evaluation role |
| --- | --- |
| Outer bilinear | Lowest-cost reference and a measure of the value of the center samples. |
| Existing quincunx + bilinear | Both node families. Its half-step fill uses interior centers at a tile boundary, so matching source corners can still produce different dense borders. |
| Triangle fan | Candidate with exact nodes, local range and an edge rule shared between tiles. |
| Bounded smooth center correction | Candidate with a bilinear base plus the difference at the center multiplied by `256u²(1-u)²v²(1-v)²`. The term and its first derivatives vanish on cell edges. Clip to the range of the observed corners and center. |
| General cubic and learned DEM interpolation | SciPy's Clough–Tocher is a smooth scattered-data interpolator with a different boundary rule. Hugging Face TerrainSR learns plausible terrestrial detail from 100 m → 10 m pairs and takes a water mask. WDL node retention and accuracy are local benchmark criteria. |

[Existing v24 lattice interpolation](../../data-harvester/src/harvester/v24/lattice.py) · [SciPy Clough–Tocher source](https://github.com/scipy/scipy/blob/main/scipy/interpolate/_interpnd.pyx) · [TerrainSR model card](https://huggingface.co/joe-gibbs/terrainsr/blob/main/README.md) · [VDSR4DEM](https://github.com/OpenDEM/VDSR4DEM)

## Indexed raw WDL

Store build/map/tile records in TensorStore's OCDBT B+tree and write the raw outer and inner arrays through the Zarr v3 driver. A lookup uses the identity key and its published revision. Pattern search needs an explicit index. Spec 313's plain-file storage choice serves its planned C# reader. [Spec 313](../313-zarr-donor-datastore/spec.md) · [TensorStore Zarr v3](https://google.github.io/tensorstore/driver/zarr3/index.html) · [OCDBT](https://google.github.io/tensorstore/kvstore/ocdbt/index.html)

## Stage 2 minimap to WDL

**Goal**: Estimate coarse elevations from authored RGB minimap tiles. The output is two WDL node grids and presence or confidence in Stage 1's coordinate frame. Give model predictions their own provenance.

1. **Qualify pairs.** Join authored minimap RGB and independent native MARE by build, map and tile. Require image provenance, coverage, codec/orientation, masks and WDL digest. Check asymmetric tiles against the WDL viewer orientation. Alpha Kalidar's manifest marks `minimap_rgb` as synthesized and reports 16 `minimap_rgb_authored` rows. Audit those 16 and the Wrath v16 minimap lineage before counting native pairs. Retain height-rendered images as controls so evaluation on authored input reflects the real signal.
2. **Freeze splits.** Hold out contiguous regions or whole maps within a build. Group geographic counterparts and near duplicates across builds before splitting. Report authored/native coverage and cross-build transfer separately. Track availability under a confidence threshold.
3. **Measure baselines.** Use a training-region median and ridge regression on pooled RGB and image gradients. Measure absolute bias and centered shape separately. If a tile datum is provided, give that run its own declared input contract and baseline.
4. **Evaluate the existing small model family.** Start with `StageAMinimapOnly`, a 64×64 pooled RGB U-Net that already returns both WDL grids. It predicts normalized height, so evaluate a declared datum-and-scale calibration or the separate bounds head in `WdlPriorNet` to produce yards. The Spec 268 prototype gives an outer-grid comparator. Operator runs training after dataset and budget approval. Output 17×17 outer and 16×16 inner arrays, validity or confidence for each family, and model/input identities.
5. **Gate the stage.** Report MAE/RMSE and bias in yards for outer and inner separately, centered shape error, seam disagreement, uncertainty calibration and CPU latency. Require improvement over the relevant trivial baseline on each retained family. Use known WDL where available and abstain on ambiguous inputs.
6. **Gate the composition.** Run the same Stage 1 version with native WDL, predicted WDL and target-derived WDL. Score against the same held-out terrain. Compare native-to-predicted WDL error and downstream elevation error to attribute loss to the stage where it appears.

[Existing RGB-only Stage A](../../data-harvester/src/harvester/v24/stage_a.py) · [WDL prior model](../../data-harvester/src/harvester/spec103/wdl_prior_model.py) · [Spec 268 prototype](../../data-harvester/src/harvester/v60/minimap_to_wdl_model.py) · [Clean pair exporter](../../data-harvester/src/harvester/v60/batch_export_clean_pairs.py) · [Hugging Face camera-depth comparator](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf)
