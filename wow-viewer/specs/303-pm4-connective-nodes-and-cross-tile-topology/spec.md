# Spec 303: PM4 Connective Nodes (MSPV/MSCN) & Topological Cross-Tile / Cross-Object Assembly

## 1. Overview & Problem Statement

In the PM4 viewer, two distinct node marker layers are rendered:
1. **MSCN Nodes (cyan cubes)**: Boundary contour chains representing navigation contour sequences across walkable terrain and structures.
2. **MSPV Nodes (magenta cubes)**: Connection/wall vertices reached through `MSLK` adjacency links and `MSPI` index arrays.

Empirical observations in the viewport (particularly on multi-tile maps such as `development.wdt` across tiles `17_51`, `13_50`, `13_51`, etc.) reveal that these nodes consistently cluster at two critical structural interfaces:
- **Object Intersections**: Where M2 models (docks, stairs, ramps, bridges) meet WMO structures or ADT terrain, forming vertical transitions, steps, and doorway portals.
- **Cross-Tile Seams**: Where physical structures or terrain cross 533.33-yard ADT/PM4 tile boundaries, placing interface nodes and vertical portals directly on tile borders.

In Spec 301, cross-tile compound object stitching was introduced, but relied exclusively on geometric proximity ($\le 0.5\,\text{yd}$) of `MSCN` points. While effective for simple seam crossings, this approach leaves significant connective information unused:
- `MSLK` records explicitly define true topological adjacency across tiles (`LinkId` packs `targetTileX` and `targetTileY`, and `RefIndex` names the target `MSUR` surface).
- `MSPV` records provide exact 3D interface boundary vertices for wall and step portals linking disconnected or height-differing surfaces.
- Node inspection in the viewer currently lacks interactive telemetry showing which surfaces, links, and cross-tile connections own each clicked or hovered node.

This specification:
1. Codifies the exact empirical identity and mathematical role of `MSPV` and `MSCN` nodes in PM4 navigation data.
2. Augments cross-tile compound assembly in `Pm4SpatialClustering` by integrating `MSPV` interface node coincidence and deterministic `MSLK` cross-tile topological links alongside `MSCN`.
3. Adds node picking/inspection telemetry in the viewer cockpit to report the owning surface, link family, and cross-tile target of any clicked or hovered `MSPV`/`MSCN` node.

## 2. User Stories & Acceptance Criteria

### User Story 1: Comprehensive Connective Node Telemetry & Clarification
**As a** reverse engineer and world reconstruction researcher,  
**I want** to understand exactly what the cyan (`MSCN`) and magenta (`MSPV`) nodes represent and inspect their individual properties in the viewer,  
**So that** I can verify how game structures connect to one another and span across map tiles.

- **AC-001**: Cockpit/Inspector telemetry displays the role of `MSPV` (step/wall portal vertices derived from `MSLK` $\rightarrow$ `MSPI`) and `MSCN` (boundary contour chains).
- **AC-002**: Clicking or hovering near an `MSPV` node identifies its owning `MSLK` record, surface index, and target tile/surface.

### User Story 2: Enhanced Cross-Tile & Cross-Object Compound Assembly
**As an** operator inspecting complex multi-tile or intersecting structures,  
**I want** compound object assembly to incorporate `MSPV` interface points and explicit `MSLK` topological links,  
**So that** structures that lack direct MSCN boundary coincidence but share MSPV seam portals or explicit MSLK cross-tile links are unified into single compound objects.

- **AC-003**: `Pm4CrossTileCompoundDescriptor` is extended to include `MspvWorldPoints` and explicit `MslkCrossTileTargets`.
- **AC-004**: `Pm4SpatialClustering.ClusterCrossTileCompounds` unifies structures if they share coincident `MSPV` points ($\le 0.5\,\text{yd}$) or have reciprocal `MSLK` cross-tile surface links.
- **AC-005**: Structures spanning tile boundaries are accurately unified even when `MSCN` chains are sparse or interrupted.

## 3. Constraints & Architectural Boundaries

- **Core Library Separation**: Core clustering and data structures live strictly in `WowViewer.Core.PM4`. No UI or OpenGL types in core libraries.
- **Format Reader Integrity**: Do not alter raw chunk parsing in `CorePm4DocumentReader` or `Pm4ResearchReader`. Raw file parsing is verified format code.
- **Performance**: Cross-tile clustering must remain lightweight ($\le 10\,\text{ms}$ across typical 9-tile active camera windows) by indexing boundary nodes.
- **Receipts Required**: Verification via unit tests and build checks per AGENTS.md §9.2.

