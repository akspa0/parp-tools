# Implementation Plan: WDL-to-Heightmap Refiner

**Feature** `314-wdl-heightmap-refiner` · **Date** 2026-12-11 · [Spec](spec.md)

## Summary

Build one CPU interpolation stage with no trainable weights, replay it by tile key from an OCDBT-backed WDL store, and compare it with baselines on 0.5.3.3368 and 3.3.5.12340 donor heights. Plan the image-based coarse stage as a separate acceptance gate.

## Technical Context

| Area | Decision |
| --- | --- |
| Runtime | Existing data-harvester Python environment with NumPy, Zarr, PyArrow and Pillow. TensorStore 0.1.87 for the indexed WDL store. |
| Inputs | Read-only v50.1 Alpha and v16 Wrath Zarr rows, existing `WowViewer.Tool.WdlRead` MARE interchange and deterministic analytic controls. |
| Methods | Outer bilinear, existing v24 quincunx, viewer-topology four-triangle fan, and bounded smooth center correction. Only candidates that preserve both node families and shared edges qualify as the default. |
| Selection | Freeze sample identities before evaluation. Choose the full-anchor, seam-safe candidate with the lowest mean calibration MAE on native-WDL pairs when available. Keep donor-derived controls and held-out outcomes out of selection. Break ties in favor of the simpler triangle fan. |
| Evaluation | Compare on common masks at dense and native-vertex scopes. Measure MAE, RMSE, absolute p95, slope error, anchor disagreement and reproducibility. Publish numbers by method, build, split and lane. |
| Storage | `zarr3` typed arrays over local `ocdbt`. Use exact prefix keys for build/map/tile and a published record that commits a specific immutable revision. Spec 313 uses a separate plain-file backend for direct C# interchange. |
| Viewer | Export height PNG plus JSON and exact NPY. Use `wdl-read` for raw input. Visual review is operator-owned. |
| Performance | Measure first and warmed exact-key reads separately from generation and registration. Register the available native map exports through the same importer. |

## Operator Intent and Constitution Check

- Use both requested builds, account for native WDL coverage, and avoid training the upscaler. Keep the minimap stage independent and plan-only in this delivery.
- Keep donor sources read-only and generated artifacts in managed output. Read the existing native reader export with its established shape. Predict from WDL through an entry point that needs no target data.
- Use native WDL and derived controls with separate evidence. Numeric output and on-disk image interoperability support this slice. Viewer acceptance remains open until operator observation.
- Use `SPECIFY_FEATURE_DIRECTORY` to scope Spec Kit to this feature while preserving the active 313 work. The harness delegate model is the fallback for the unavailable preferred OpenRouter model.

## Project Structure

```text
data-harvester/
├── src/harvester/v60/wdl_refiner.py
├── src/harvester/v60/wdl_store.py
├── src/harvester/v60/wdl_refiner_benchmark.py
├── scripts/wdl_heightmap_refiner.py
└── tests/v60/test_wdl_refiner*.py
specs/314-wdl-heightmap-refiner/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── contracts/cli.md
├── quickstart.md
├── tasks.md
└── evidence/
```

## Delivery Phases

1. Qualify actual native and derived donor sources, dependencies and the sample split. Freeze method candidates and acceptance checks.
2. Prove the pure refiner and OCDBT store independently. Connect them through the CLI.
3. Register native map exports. Run paired donor and analytic comparisons twice, select the default on calibration data, and verify artifacts and keyed prediction from a separate process.
4. Hand off the [minimap-to-WDL plan](research.md#stage-2-minimap-to-wdl) alongside the Stage 1 results.

## Normal and donor-mesh increment

The [dated amendment](amendment-2026-12-11-mesh-normals.md) adds an anchored CPU normal integrator, a read-through TensorStore mesh catalog and explicit residual donation. Keep the image-only proxy as its own benchmark lane. Use the existing WDL and dense donor arrays on both builds, with a source-specific frame for stored normals. Start with existing authored Alpha imagery for measured image input.
