# Spec 286 U4 — Category Metadata & Fallback Evidence

**Date:** 2026-11-27  
**Task:** T034 (`specs/286-view-controls-userguide/tasks.md`)  
**Seams inspected:** `SceneHoverAndPickService.cs`, `WorldScene.cs` (lines 3735–3990), `ExternalSpawnLayer.cs`, `WorldObjectInstance.cs`, `HoveredAssetInfo.cs`.

## 1. Existing authoritative metadata available at selection/hover/bounds time

| Input source | Available fields | Category resolved | Evidence rule |
|---|---|---|---|
| `ExternalSpawnLayer.IsNpcSpawn(in inst)` / `AssetKind == "NPC Spawn"` | Explicit SQL/population `SpawnType.Creature` (`AssetKind = "NPC Spawn"`) | `NpcSpawn` (`NPC`) | Explicit spawn record precedence (when `colorSpawns` enabled) |
| `ExternalSpawnLayer.IsGameObjectSpawn(in inst)` / `AssetKind == "GameObject Spawn"` | Explicit SQL/population `SpawnType.GameObject` (`AssetKind = "GameObject Spawn"`) | `GameObjectSpawn` (`GameObject`) | Explicit spawn record precedence (when `colorSpawns` enabled) |
| `WorldScene.Selection` / `VisibleWmoInstance` / `HoveredAssetInfo` | `ObjectType.Wmo` / `AssetKind == "WMO"` | `WMO` | Explicit MODF/root WMO placement kind |
| `Pm4OverlayScene` (`SelectedCompoundObject`, `SelectedPm4ObjectKey`, `HoveredAssetInfo`) | `AssetKind == "PM4"` | `Pm4` (`PM4 Surface`) | Explicit PM4 overlay surface |
| `WlLiquidBody` / `HoveredAssetInfo` | `AssetKind == "WL liquid"` or `"Liquid"` | `Liquid` | Explicit liquid body metadata |
| `TaxiAndAreaPoiSelectionService` | `AssetKind` in `{"Taxi Node", "Taxi Route", "Area POI"}` | `Navigation` | Explicit DBC taxi/POI record |
| `WorldObjectInstance.ModelPath` / `ModelName` / `HoveredAssetInfo.SourcePath` | Virtual client archive path & stem | `Tree` (`Tree`) **only** when bounded foliage directory/token matches | Directory segment in `{Trees, Tree, Bushes, Shrubs, Canopy}` or identifier token in `{tree, treecanopy, sapling, evergreen, pine, oak, willow, palm, birch, cypress, redwood, teldrassil, worldtree}` |
| `ObjectType.WmoDoodad` / `AssetKind == "WMO Doodad"` (non-tree) | Explicit MODD set entry | `WmoDoodad` (`WMO Doodad`) | Explicit WMO doodad entry without tree semantics |
| Any other M2/MDX placement or unclassified target | No semantic category table in ADT `MDDF` | `Unknown` (`<Kind> (Unknown)` / `Unknown`) | Honest fallback; never infers tree semantics from M2/MDX format family or substring false positives (`street`, `three`) |

## 2. Preserved scene & emphasis invariants

- Selected-object pulsing yellow highlight (`selectedBoundsAccentA`) and WMO-doodad unresolved-bounds orange warning (`doodadPlaceholderBounds`) remain independent of semantic category color (`T033`, `T037`).
- `ShowBoundingBoxes`, `ShowSelectedObjectBounds`, `ShowSpawnBoundingBoxesOnly`, and `ColorSpawnBoundingBoxes` toggles, frustum visibility lists (`frame.Visibility.VisibleMdx` / `VisibleWmos`), and draw counts are untouched.
- Zero fields or methods were added to `WorldScene` or `ViewerApp` (`AGENTS.md` §10).
