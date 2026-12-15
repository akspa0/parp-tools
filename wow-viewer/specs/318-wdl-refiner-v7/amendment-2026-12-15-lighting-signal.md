# Amendment — Spec 318: baked minimap lighting as the primary signal

**Date**: 2026-12-15
**Status**: proposed — awaits operator approval before code
**Operator words**: "the minimaps have baked hillshade light which is from the LIT or Light DBC's… this data is really the signal you're looking for… I don't know that blind model training is the best solution to this problem."

## What the operator is right about

The authored minimap is not albedo. It is albedo × baked hillshade, where the hillshade comes from the map's LIT file and the zone's Light/LightParams/LightIntBand/LightFloatBand DBC entries at a particular time of day. The shading pattern therefore encodes the terrain normals convolved with a known light direction — it is a photometric measurement of the mesh, not just a picture. Feeding raw minimap RGB into a U-Net and hoping it learns this is blind: the model must rediscover the forward lighting model from pixels while simultaneously separating albedo, objects and relief.

## Existing tooling already in the repo (verified this session)

| Capability | Implementation | What it gives us |
|---|---|---|
| Tint-based time-of-day inference | `WowViewer.Core.IO.Maps.MinimapLightingProvenance` (`EstimatedTimeOfDayHours`, `TimeOfDayConfidence`, `TimeOfDayEvidence`, `McshDarkeningCorrelation`) | per-tile light temperature / capture-hour candidate from baked tint |
| Shading-based hour sweep | `WowViewer.Core.IO.Maps.MinimapShadingMatch` (Spec 111, 0.5.3.3368-only) — sweeps `TerrainMinimapCompositor` candidates through `TerrainSolarDirection`, correlates luma patterns | `ShadingMatchedTimeOfDayHours` + confidence, independent of tint |
| Exact-build light DBC chain | `WowViewer.Core.IO.Lighting.BuildScopedLightDbcProfileResolver` + `LightDbcCatalog` (Light, LightParams, LightIntBand, LightFloatBand, LightSkybox) | zone light entries, direct/ambient/fog bands at a given hour |
| Photometric solver | `harvester.v60.minimap_lighting_solver.solve_minimap_lighting` | fits azimuth, elevation, ambient, diffuse, specular from normals + observed luma |
| Clean light variant | `harvester.v60.domain_translation_model.DomainTranslationUNet` + `minimap_hillshade_correlator.MinimapHillshadeCorrelator.translate_minimap` | translates real textured minimap → object-free synthetic DXT1 hillshade |
| Differentiable forward model | `harvester.v50.terrain_lighting_torch.render_hillshade_torch`, `fit_affine_shading_torch`, `shape_loss` | height → normals → Lambert hillshade, differentiable; already used by `v50_refine_height_from_residual.py` to optimise height directly against a shading target with **no neural network** |

## Proposed revised pipeline (replaces blind end-to-end training as the primary path)

1. **Lighting inference per tile** — run `MinimapShadingMatch` / `MinimapLightingProvenance` on the authored minimap to get a time-of-day candidate and confidence; resolve the zone's Light DBC bands at that hour. Record provenance; never claim capture proof.
2. **Clean light variant on the fly** — produce an object-free hillshade of the tile either by (a) `DomainTranslationUNet` (real minimap → synthetic DXT1 hillshade) or (b) rendering the donor/target height through `TerrainMinimapCompositor` at the inferred hour. This removes albedo, roads, roofs and doodads from the signal.
3. **Photometric inversion, not blind regression** — optimise a 257×257 height field so its differentiable hillshade matches the clean light variant, with the 545 WDL anchors as hard constraints and the WDL fan as the initial condition. This is the `v50_refine_height_from_residual.py` pattern: a known forward model inverted by gradient descent, not a learned black box.
4. **Learned model as refiner, not oracle** — the v7-lineage ONNX model is retained only where inversion is ambiguous (flat terrain, missing lighting, mismatched minimaps). Its input becomes the clean light variant + lighting parameters + WDL, not raw RGB. Its output is a residual on the inverted height, bounded by the same Laplacian spike gate.
5. **Convergence test before training** — measure whether the inverted height converges across tiles that share a light profile. If it does, the deterministic path is the answer and training is unnecessary for those tiles. Only divergent tiles go to the learned refiner.

## What changes in Spec 318

- US1 corpus: add `lighting_provenance`, `time_of_day_hours`, `light_dbc_bands`, and `clean_light_variant` arrays to each sample.
- US2 model: input channels change from raw minimap RGB to clean light variant + lighting parameters; the model becomes a bounded residual refiner.
- New US0 (P0): deterministic photometric inversion + convergence measurement, ahead of any training.
- Success criteria: add "inverted height reproduces the clean light variant within photometric MAE threshold on held-out tiles" and "convergence measured per light profile before any training spend".

## Why this is not scope creep

This is a correction to the premise of US2, not a new feature. The operator's message identifies a missing signal that changes what the model should even be trained on. Per governance, this amendment is proposed and awaits approval before code is written. The already-landed corpus/model/ONNX code remains valid as the refiner path and the ONNX deployment path.

## Decision requested

Approve the revised pipeline (deterministic lighting-aware inversion first, learned model as bounded refiner) so the plan/tasks can be amended and implementation can start on US0. Alternatively, keep the current blind-training path and accept that the model must rediscover the lighting forward model from pixels.
