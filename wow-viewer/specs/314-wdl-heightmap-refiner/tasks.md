# Tasks: WDL-to-Heightmap Refiner

[Execution receipt and criterion evidence](evidence/native-wdl-donor-benchmark-2026-12-11.md).

## Phase 1 — Setup

- [x] T001 Resolve source identity, array shapes and native WDL coverage for both builds. Record the sample manifest and platform evidence in `evidence/`.

## Phase 2 — Foundation

- [x] T002 Implement the deterministic `Result.height`, `Result.method` and `Result.digest` in [data-model.md](data-model.md) with native knots and seams in `data-harvester/src/harvester/v60/wdl_refiner.py`.
- [x] T003 [P] Implement `TileKey.build`, `TileKey.map`, `TileKey.x`, `TileKey.y`, `TileKey.lane`, `WdlTile.outer`, `WdlTile.inner`, `WdlTile.source` and `WdlTile.digest` from [data-model.md](data-model.md) in `data-harvester/src/harvester/v60/wdl_store.py`. Verify concurrent replay and index publication against local TensorStore.

## Phase 3 — US1 Regenerate terrain from WDL

- [x] T004 [US1] Route existing viewer export registration and keyed WDL-only generation through `data-harvester/scripts/wdl_heightmap_refiner.py`. Verify the repeatable NPY and viewer heightmap interchange described in [contracts/cli.md](contracts/cli.md).

## Phase 4 — US2 Compare against donor terrain

- [x] T005 [US2] Read `DonorTarget.height`, `DonorTarget.mask`, `DonorTarget.store`, `DonorTarget.row` and `RunTile.split` from [data-model.md](data-model.md) via existing Zarr and Parquet interfaces in `data-harvester/src/harvester/v60/wdl_refiner_benchmark.py`.
- [x] T006 [US2] Write `Result.metrics` as specified in [data-model.md](data-model.md), including controls and signed error comparisons, in `data-harvester/src/harvester/v60/wdl_refiner_benchmark.py`.
- [x] T007 [US2] Run the frozen manifests twice, select a default using calibration data, and record per-build held-out accuracy and reproduction evidence in `evidence/`.

## Phase 5 — US3 Plan minimap to WDL

- [x] T008 [US3] Validate the standalone model, split, baseline, uncertainty and chained evaluation plan in `research.md`.

## Phase 6 — Handoff

- [x] T009 Verify exact commands and paths in `quickstart.md` and publish the numeric acceptance receipt. Track operator-viewer review in `evidence/`.

T002 and T003 can proceed in isolated implementation slices after T001. T004 combines them. T005 and T006 share the benchmark module. T007 independently proves the whole data path. T008 is a planning deliverable and can be validated independently of Stage 1 scores. T009 records the final state.

## Phase 7 — Normal-guided mesh and donor search

[Operator amendment](amendment-2026-12-11-mesh-normals.md).

- [x] T010 Implement native-vertex normal integration with WDL and edge anchors in `data-harvester/src/harvester/v60/wdl_normal_refiner.py`. Receipt: [normal-refiner-2026-12-11.md](evidence/normal-refiner-2026-12-11.md) (Alpha MCNR 0.85 vs fan 2.66 yd MAE; Wrath 1.62 vs 2.33; anchors/perimeter/shared edges exact; Wrath v16 store is renderer-frame, corrected).
- [x] T011 [P] Index both donor maps, rank coarse WDL shapes and read the chosen dense mesh through TensorStore in `data-harvester/src/harvester/v60/wdl_mesh_catalog.py`. Receipt: [mesh-catalog-2026-12-11.md](evidence/mesh-catalog-2026-12-11.md) (5 tiles / 1,280 chunk rows ingested, idempotent replay, byte-identical reads, explicit `normal_frame`).
- [x] T012 Add explicit donor fine-detail transfer, 4×4 MCNK pack and the image-proxy comparison to `data-harvester/scripts/wdl_mesh_refiner.py` and its experiment library. Receipt: [mesh-refiner-2026-12-11.md](evidence/mesh-refiner-2026-12-11.md) (transfer 3.36 vs raw-copy 28.05 yd MAE; anchors/perimeter exact; 0 yd added seam; `(16,145)` pack).
- [x] T013 Verify exact mesh reads, anchor/seam retention, method quality and run timing on the existing donor Zarr datasets. Record real output in `evidence/`. Receipts: [mesh-catalog-2026-12-11.md](evidence/mesh-catalog-2026-12-11.md), [normal-refiner-2026-12-11.md](evidence/normal-refiner-2026-12-11.md), [mesh-refiner-2026-12-11.md](evidence/mesh-refiner-2026-12-11.md), [adt-donor-patch-2026-12-11.md](evidence/adt-donor-patch-2026-12-11.md).
- [x] T014 Apply the T012 height field to a real LK ADT, terrain-only and review-gated. Receipt: [adt-donor-patch-2026-12-11.md](evidence/adt-donor-patch-2026-12-11.md) (256 chunks changed, non-mesh identity true, `adt validate` 1/1, two-run SHA-256 identical).
