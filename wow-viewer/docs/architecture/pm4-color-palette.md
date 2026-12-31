# PM4 Color Palette

**Status**: Active (reconciled 2026-12-04 against Specs 288 & 302) | **Owner**: WoWViewer

## Rule

Three color families, three jobs. Never mix them.

| Family | Use | Saturation |
|---|---|---|
| **Light pastels** | Containers, borders, bounds | Low–medium light values |
| **Categorical / Semantic mesh** | Surface polygons and cluster hues | Distinct mid-to-high hues reserved per palette mode |
| **Saturated signals** | Markers, highlights, selection | High-contrast markers (`Pm4ColorSelection`, `Pm4ColorHighlight`, `MSCN`/`MSPV` cubes) |

---

## Light Pastels — Containers / Bounds (`Pm4OverlayColors.cs`)

| Token | RGB | Use |
|---|---|---|
| `Pm4ColorObjectBounds` | `(1.00, 0.75, 0.80)` | Per-object bounds (sub-merged) |
| `Pm4ColorCk24Bounds` | `(0.70, 1.00, 0.80)` | Per-CK24 / compound bounds token (type-keyed overrides also exist in `Pm4OverlayMeshRenderer`) |
| `Pm4ColorSelectedBounds` | `(1.00, 1.00, 0.95)` | Selected object inner bounds |
| `Pm4ColorMddfBounds` | `(1.00, 0.70, 1.00)` | `MDDF` (M2) instance bounds |
| `Pm4ColorModfBounds` | `(0.75, 0.95, 1.00)` | `MODF` (WMO) instance bounds |

---

## Mesh Palettes (`Pm4ColorCodingEngine.cs`, Spec 288 & Spec 302)

`Pm4CoreColorPalette` supports `InstanceCluster` (default), `SemanticCategory`, `ElevationRamp`, `MatchStatus`, `PlacementZ`, `Tile`, `MshdRegion`, and `SurfaceCount`:

1. **`InstanceCluster` (Default)**: Calls `ComputeInstanceColor(...)` using golden-ratio HSV (`s = 0.78, v = 0.92`) seeded by `ck24` when nonzero, or quantized `(X, Y, Z)` anchor when `ck24 == 0` so adjacent doodads receive distinct hues.
2. **`SemanticCategory`**: Maps `MSUR.GroupKey` (`+0x00`, `DominantGroupKey`, fallback `Ck24Type`) via `ComputeSemanticCategoryColor`:

| Constant (`Pm4ColorCodingEngine`) | Surface Class | RGB | Meaning (Titi `PM4.md`, 2026-12-31) |
|---|---|---|---|
| `ColorDoodad` | `0x03` | `(0.96, 0.48, 0.22)` | M2 doodad walkable floor (`0x1C = 0`; coral/tangerine) |
| `ColorFloorLowest` | `0x10` | `(0.20, 0.82, 0.40)` | WMO interior floor (forest green) |
| `ColorFloorCommon` | `0x11`, `0x12` | `(0.15, 0.75, 0.90)` | WMO interior (+`MOGP 0x8000`) / WMO exterior floor (cyan) |
| `ColorFloorUpper` | `0x13` | `(0.30, 0.52, 0.95)` | WMO exterior (+`MOGP 0x8000`) floor (royal blue) |
| `ColorFloorAngled` | `0x14`, `0x15` | `(0.72, 0.35, 0.90)` | WMO floor under liquid (+`MOGP 0x8000` for `0x15`; `0x1C` = liquid surface; violet) |
| `ColorTerrainLinker` | `0x01` | `(0.85, 0.85, 0.30)` | Legacy fallback class `0x01` (lime) |
| `ColorConnector` | `0x02` | `(0.10, 0.95, 0.85)` | Legacy fallback class `0x02` (turquoise) |
| `ColorGeneric` | other | `(0.65, 0.68, 0.72)` | Unclassified / generic surface (slate) |

*(Spec 302: when `SemanticCategory` mode is active, `Pm4OverlayMeshRenderer` preserves the underlying semantic surface colors on selected objects instead of overwriting them flatly.)*

3. **`ElevationRamp`**: Smoothly interpolates world `Z` across Navy `(0.08, 0.12, 0.40)` → Cyan `(0.12, 0.65, 0.85)` → Green `(0.25, 0.85, 0.38)` → Orange `(0.95, 0.62, 0.15)` → Pale Gold `(0.98, 0.95, 0.82)`.
4. **`MatchStatus`**: `ColorMatched` `(0.22, 0.88, 0.38)`, `ColorUnmatched` `(0.95, 0.38, 0.28)` (`0x03`), `ColorDuplicated` `(1.00, 0.82, 0.10)`, `ColorIgnored` `(0.50, 0.55, 0.60)`.

---

## Markers / Saturated Signals (`Pm4OverlayColors.cs` & `Pm4ColorCodingEngine.cs`)

| Token | RGB | Use |
|---|---|---|
| `Pm4ColorMscn` / `ColorConnector` | `(0.10, 0.95, 1.00)` / `(0.10, 0.95, 0.85)` | `MSCN` path-graph points (`MSCN[i<len(MSUR)]` polygon frame points + `MSCN[len(MSUR)+connectionId]` portal points; **not** indexed by `MSUR._0x18`) |
| `Pm4ColorMspv` / `ColorWall` | `(1.00, 0.20, 0.80)` / `(0.95, 0.78, 0.18)` | `MSPV` portal/wall vertices (cubes via `Pm4OverlayColors`; wall segments via `Pm4ColorCodingEngine.ColorWall`) |
| `Pm4ColorMprl` / `ColorTerrainLinker` | `(0.40, 0.80, 0.85)` / `(0.85, 0.85, 0.30)` | `MPRL` terrain-contact points |
| `Pm4ColorCentroid` | `(0.70, 0.55, 0.50)` | Per-object centroid pin |
| `Pm4ColorHighlight` | `(0.20, 1.00, 0.95)` | Search/highlight match |
| `Pm4ColorSelection` | `(1.00, 0.95, 0.20)` | Active selection highlight |

---

## Source of Truth

- **Palette engine & RGB tokens**: `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4ColorCodingEngine.cs`
- **Viewer overlay tokens & legacy fallbacks**: `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayColors.cs`
- **Viewer color service & mesh renderer**: `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4ColorCodingService.cs`, `Pm4OverlayMeshRenderer.cs`
- **Chunk semantics**: [`wow-viewer/docs/architecture/pm4-chunk-semantics.md`](pm4-chunk-semantics.md)
