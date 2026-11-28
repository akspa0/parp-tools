# Spec 303: Implementation Plan

## 1. Technical Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data Layer ["PM4 Raw Chunks"]
        MSUR["MSUR (Surfaces)"]
        MSLK["MSLK (Links & Cross-Tile Seams)"]
        MSPI["MSPI (Path Indices)"]
        MSPV["MSPV (Wall/Step Vertices)"]
        MSCN["MSCN (Boundary Chains)"]
    end

    subgraph Topological Resolution ["Connective Geometry Layer"]
        MSLK -->|FirstIndex + Count| MSPI
        MSPI -->|Indices| MSPV
        MSLK -->|LinkId & RefIndex| CrossTileTarget["(TargetTileX, TargetTileY, TargetMsurIndex)"]
        MSUR -->|MSLK Window| MSLK
    end

    subgraph Clustering Engine ["Pm4SpatialClustering & Compound Service"]
        CompoundA["Compound Object Tile A"]
        CompoundB["Compound Object Tile B"]
        
        CompoundA --> DescriptorA["Pm4CrossTileCompoundDescriptor: MSCN + MSPV + MSLK Links"]
        CompoundB --> DescriptorB["Pm4CrossTileCompoundDescriptor: MSCN + MSPV + MSLK Links"]
        
        DescriptorA & DescriptorB --> Clustering["Pm4SpatialClustering.ClusterCrossTileCompounds"]
        Clustering -->|1. Explicit MSLK Adjacency| Unified["Unified Cross-Tile Compound"]
        Clustering -->|2. MSPV Seam Coincidence <= 0.5 yd| Unified
        Clustering -->|3. MSCN Seam Coincidence <= 0.5 yd| Unified
    end
```

## 2. File & Service Modifications

### `WowViewer.Core.PM4` (Core Library)
- **`Models/Pm4CrossTileCompoundDescriptor.cs`**:
  - Add `IReadOnlyList<Vector3> MspvWorldPoints`.
  - Add `IReadOnlyCollection<(int TargetTileX, int TargetTileY, int TargetMsurIndex)>? MslkCrossTileTargets`.
- **`Services/Pm4SpatialClustering.cs`**:
  - Enhance `ClusterCrossTileCompounds`:
    - Check explicit cross-tile topological match: if any target in `A.MslkCrossTileTargets` points to a surface owned by compound `B` on `B.TileX, B.TileY` (or vice versa), cluster them.
    - Check `MSPV` interface point coincidence ($\le \text{tolerance}$).
    - Fall back to `MSCN` coincidence and boundary AABB proximity.

### `WoWViewer` (Viewer Shell)
- **`Terrain/Pm4/Services/Pm4CompoundObjectService.cs`**:
  - In `StitchCrossTileCompoundObjects`:
    - Populate `MspvWorldPoints` from staged/loaded tile MSPV points.
    - Populate `MslkCrossTileTargets` from constituent surface `MSLK` records.
- **`Workbench/Services/Pm4Workbench/Pm4WorkbenchService.cs` / `SceneHoverAndPickService.cs`**:
  - Surface detailed explanation and node telemetry in the PM4 Inspector:
    - Display clear explanation of `MSPV` (magenta: vertical wall/step portals between surfaces & across tile cuts) and `MSCN` (cyan: boundary contour chains).
    - Expose link telemetry when inspecting compound objects.

## 3. Phase Roadmap

- **Phase 1: Extended Cross-Tile Descriptor & Topological Clustering**
  - Update `Pm4CrossTileCompoundDescriptor` with MSPV and MSLK cross-tile links.
  - Implement dual-chunk coincidence and explicit MSLK topology check in `Pm4SpatialClustering.ClusterCrossTileCompounds`.
  - Add comprehensive unit tests in `WowViewer.Core.PM4.Tests`.

- **Phase 2: Compound Service & Scene Wiring**
  - Wire `Pm4CompoundObjectService` to harvest MSPV and MSLK cross-tile links from constituent hulls.
  - Verify that multi-tile structures across seams unify seamlessly in loaded scenes.

- **Phase 3: Inspector Telemetry & Documentation**
  - Clarify and document the role of MSPV and MSCN in the UI and format documentation.
  - Document findings and generate evidence receipt.

