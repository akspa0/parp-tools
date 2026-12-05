# Spec 303: Tasks Ledger

## Phase 1: Core Topological Clustering & Extended Descriptor

- [x] **T-303-01**: Extend `Pm4CrossTileCompoundDescriptor` with `IReadOnlyList<Vector3>? MspvWorldPoints` and `IReadOnlyCollection<Pm4CrossTileLinkTarget>? MslkCrossTileTargets`.
- [x] **T-303-02**: Update `Pm4SpatialClustering.ClusterCrossTileCompounds` to evaluate:
  1. Explicit MSLK cross-tile target matching (`TargetTile == b.Tile && TargetMsur in b.Surfaces`).
  2. MSPV interface node coincidence ($\le 0.5\,\text{yd}$).
  3. MSCN connector anchor coincidence ($\le 0.5\,\text{yd}$).
- [x] **T-303-03**: Add unit tests in `Pm4SpatialClusteringTests.cs` verifying MSPV coincidence clustering and explicit MSLK cross-tile topological link clustering.
- [x] **T-303-04**: Build solution and run focused unit tests with `--no-build`.

## Phase 2: Viewer Compound Object Service Integration

- [x] **T-303-05**: Update `Pm4CompoundObjectService.cs` to populate `MspvWorldPoints` and `MslkCrossTileTargets` from constituent surfaces during cross-tile stitching.
- [x] **T-303-06**: Verify cross-tile stitching integrates MSPV and MSLK data seamlessly alongside MSCN.
- [x] **T-303-07**: Run solution build and ensure 0 errors.

## Phase 3: Telemetry, UI Documentation & Verification

- [x] **T-303-08**: Surface MSPV vs MSCN node definitions and topological telemetry in PM4 inspection UI (`Pm4WorkbenchSidebarService` tooltips).
- [x] **T-303-09**: Run `Verify-UiReference.ps1` to ensure UI registry remains clean.
- [x] **T-303-10**: Author evidence receipt in `evidence/receipt-spec303.md`.

