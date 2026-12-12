# Feature Specification: WDL-to-Heightmap Refiner

**Feature**: `314-wdl-heightmap-refiner`  
**Created**: 2026-12-11  
**Status**: Stage 1 implemented and numerically verified in both donor builds. Stage 2 planned.  
**Input**: Build a small deterministic 16× WDL terrain refiner, verify it with the existing 0.5.3 and 3.3.5 donor Zarr data, use the storage approach in Spec 313, and plan a separate minimap-to-WDL model.

## User Scenarios & Testing

### User Story 1 — Regenerate a terrain heightmap from WDL (P1)

As a terrain tool operator, I can provide a donor tile's WDL samples by build, map and tile coordinate and produce a full-resolution heightmap on CPU. I can look up stored raw WDL directly and repeat the same operation without reopening the donor sources.

**Independent test**: Register WDL from an existing viewer-tool export, read it by exact identity, regenerate twice in separate runs, and compare the resulting float32 heightmap hashes and source knots.

1. Given complete WDL corner and center samples, when I run the refiner, then it produces a finite 257×257 height field in world yards, preserving the source WDL samples at their native positions.
2. Given neighboring tiles whose source WDL edges agree, when I refine each independently, then their exported heightmap edges agree.
3. Given a missing tile, incomplete samples, or a record with different source content under the same identity, when I attempt a lookup or registration, then I get an explicit result identifying the problem and the stored tile stays usable.

### User Story 2 — Compare methods on donor terrain (P1)

As a terrain tool operator, I can compare the refiner and common interpolation baselines against existing donor height fields, and review their errors alongside deterministic controls.

**Independent test**: Run a fixed sample manifest against both builds, generate numeric and visual comparisons, and trace every result to its input identity and source type.

1. Given a matched WDL and donor height field, when I compare methods, then I get comparable absolute, squared and slope errors in consistent units, sample coverage, and per-tile results.
2. Given WDL derived from the target terrain, when I run a control, then the results identify it as a control with the form of derivation. An absent native pair appears as a coverage gap.
3. Given held-out donor tiles, when I compare the chosen deterministic default with the baselines, then I can see how far it reproduces the donor, where it misses detail, and whether its measured accuracy improves on the baselines.

### User Story 3 — Plan a standalone minimap-to-WDL model (P2)

As a terrain model operator, I want a plan that uses the minimap as the input to a separate coarse-elevation model and evaluates it before passing a WDL prediction into the heightmap refiner.

**Independent test**: Inspect the stage-two data, model and evaluation plan for a verified-label requirement, a blocked holdout split, a trivial baseline, an output contract, and separately scored downstream evaluation.

### Edge Cases

- Native WDL is sparse across the map and can disagree with the donor ADT because of quantization, legacy source differences or incompatible alignment.
- The same tile coordinate can recur in different eras, maps or provenance lanes. Tile identity includes all three of build, map and coordinate and separates native WDL from controls.
- Real terrain can have holes, flat data, and masked or absent vertices. Scoring uses the declared valid data and records coverage.
- Equal source edges should produce equal refined edges. Source edge disagreements must be measurable.

## Requirements

### Functional Requirements

- **FR-001**: Refine WDL corner and center values to a 257×257 terrain height field using a deterministic CPU method with no learned weights.
- **FR-002**: Preserve source anchors, height units and orientation. Replay by tile key or explicit source and method version.
- **FR-003**: Use TensorStore's Zarr v3 driver on its OCDBT key-value store for the WDL repository. Support bulk registration from existing viewer WDL exports, exact tile lookup, source identity and idempotent replay.
- **FR-004**: Read donor Zarr stores as supplied and compare real 0.5.3 and 3.3.5 height fields with native WDL where present. Label projections from donor targets and analytic fixtures as controls.
- **FR-005**: Record method, tile identity, units, masks, error metrics, source and result digests, and measured CPU and lookup timing. Export an exact height array and a viewer-compatible heightmap for review.
- **FR-006**: Plan a standalone minimap-to-WDL stage with separate supervision, confidence and evaluation. Keep its development schedule independent of the deterministic refiner.

### Key Entities

- **Tile identity** — Source build, map and coordinates with a declared provenance lane.
- **WDL record** — Corner and center arrays with their decoder or derivation identity and content digest.
- **Donor target** — Full-resolution ground height and a valid sample mask, bound to a Zarr location and row.
- **Refiner result** — A dense height field, method version, reproduction hash and optional metrics against a donor target.

## Success Criteria

- **SC-001**: On the bounded evaluation inputs, valid refinements are 257×257 finite height fields, full strength methods preserve all 545 source anchors exactly, and a shared source edge reproduces identically on both tiles.
- **SC-002**: Two separate runs reproduce the same canonical float32 bytes for the same WDL and method. Repeating unchanged registration leaves the stored identities and payloads unchanged.
- **SC-003**: Report at least one verified donor target for each requested build with MAE, RMSE, 95th-percentile absolute error, slope error and valid point count. Give native and control results separately and document any absent native pairs. Use a deterministic default selected from bounded comparisons and preserve the native topology baseline for reference.
- **SC-004**: An exact WDL lookup after registration reads by key without scanning donor Zarr or WDL files. Record measured lookup time and distinguish it from scan or ingest time.
- **SC-005**: The secondary plan identifies label sources, split strategy, explicit coarse output shape, plausible baseline, per-signal acceptance metrics and how to test the stack with measured, predicted and control WDL.

## Assumptions

- 16× refers to intervals and keeps both endpoints. WDL has 16 coarse intervals and each output axis has 256 intervals.
- WDL constrains a coarse surface. Multiple fine terrain surfaces can have the same WDL so reconstruction accuracy is empirical.
- This slice uses existing on-disk donors and local controls, writes new experiment artifacts under the managed output root, and leaves operator-owned training, harvests and live viewer verification in their existing lanes.

## 2026-12-11 mesh and normals amendment

The operator requested a small normal-guided refiner plus indexed access to donor meshes and an explicit donation output. The [amendment](amendment-2026-12-11-mesh-normals.md) defines the native counts, compact evaluation and standalone outputs.
