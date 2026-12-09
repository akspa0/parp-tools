using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using ImGuiNET;
using WowViewer.Core.IO.PM4Terrain;
using WoWViewer.Terrain.Pm4.Services;

namespace WoWViewer.Terrain.Pm4;

/// <summary>
/// Hierarchical PM4 tree browser offering two synchronized views:
/// 1) MPRR Terrain Leaves (grouped by quadtree leaf type -> cell size/depth -> tile -> leaf).
/// 2) MSUR Object Classes (grouped by verified MSUR._0x00 surface class -> tile -> object).
/// </summary>
internal sealed class Pm4HierarchyTreeService
{
    private const int MaxRowsPerTileBucket = 200;

    public static Pm4HierarchyTreeService Instance { get; } = new();

    private bool _mprrSubdividedOnly;
    private bool _mprrWithMprlOnly;
    private string _msurFilter = string.Empty;

    private Pm4HierarchyTreeService()
    {
    }

    public void Draw(Pm4OverlayScene overlay)
    {
        ArgumentNullException.ThrowIfNull(overlay);

        if (!ImGui.BeginTabBar("##Pm4HierarchyTabs"))
            return;

        if (ImGui.BeginTabItem("MPRR Terrain Leaves##Pm4TabMprrLeaves"))
        {
            DrawMprrTerrainLeafTree(overlay);
            ImGui.EndTabItem();
        }

        if (ImGui.BeginTabItem("MSUR Object Classes##Pm4TabMsurClasses"))
        {
            DrawMsurObjectClassTree(overlay);
            ImGui.EndTabItem();
        }

        ImGui.EndTabBar();
    }

    private void DrawMprrTerrainLeafTree(Pm4OverlayScene overlay)
    {
        Pm4TerrainOverlayService terrainOverlay = overlay.TerrainOverlay;
        IReadOnlyList<Pm4TerrainTileMesh> loadedTiles = terrainOverlay.GetLoadedTilesSnapshot();

        if (ImGui.SmallButton("All##MprrFilterAll"))
        {
            terrainOverlay.VisibleLeafClassMask = 0x7Fu;
            terrainOverlay.HighlightedLeaf = null;
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("Liquid Only##MprrFilterLiquid"))
        {
            terrainOverlay.VisibleLeafClassMask = (1u << 3) | (1u << 5) | (1u << 6);
            terrainOverlay.HighlightedLeaf = null;
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("Steep/Obj##MprrFilterSteepObj"))
        {
            terrainOverlay.VisibleLeafClassMask = (1u << 2) | (1u << 4) | (1u << 6);
            terrainOverlay.HighlightedLeaf = null;
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("Clear Highlight##MprrClearHighlight"))
            terrainOverlay.HighlightedLeaf = null;

        ImGui.Checkbox("Only subdivided (side < 32)##MprrSubdividedOnly", ref _mprrSubdividedOnly);
        ImGui.SameLine();
        ImGui.Checkbox("Only MPRL > 0##MprrWithMprlOnly", ref _mprrWithMprlOnly);

        if (!overlay.ShowPm4TerrainLayer)
            ImGui.TextDisabled("Note: PM4 Terrain layer is currently off; clicking a leaf turns it on.");

        if (loadedTiles.Count == 0)
        {
            ImGui.TextDisabled("No MPRR terrain tiles loaded in the active camera window yet.");
            return;
        }

        var entriesByType = new Dictionary<byte, List<(int TileX, int TileY, MprrLeaf Leaf)>>();
        foreach (Pm4TerrainTileMesh tile in loadedTiles)
        {
            foreach (MprrLeaf leaf in tile.Grid.Leaves)
            {
                if (_mprrSubdividedOnly && leaf.Side >= MprrTerrainGrid.CellsPerChunk)
                    continue;
                if (_mprrWithMprlOnly && leaf.MprlCount == 0)
                    continue;

                if (!entriesByType.TryGetValue(leaf.Type, out var list))
                {
                    list = [];
                    entriesByType[leaf.Type] = list;
                }
                list.Add((tile.TileX, tile.TileY, leaf));
            }
        }

        if (entriesByType.Count == 0)
        {
            ImGui.TextDisabled("No MPRR leaves match the active filters.");
            return;
        }

        List<byte> orderedTypes = OrderKeys(entriesByType.Keys, Pm4SemanticLabels.KnownMprrLeafTypes);
        foreach (byte leafType in orderedTypes)
        {
            List<(int TileX, int TileY, MprrLeaf Leaf)> leaves = entriesByType[leafType];
            int shaderClass = Pm4SemanticLabels.ToTerrainShaderClass(leafType);
            bool visible = terrainOverlay.IsLeafClassVisible(shaderClass);
            if (ImGui.Checkbox($"##MprrTypeVis_{leafType:X2}", ref visible))
                terrainOverlay.SetLeafClassVisible(shaderClass, visible);

            ImGui.SameLine();
            Vector4 swatch = Pm4SemanticLabels.GetMprrLeafColor(shaderClass);
            ImGui.ColorButton(
                $"##MprrTypeColor_{leafType:X2}",
                swatch,
                ImGuiColorEditFlags.NoTooltip | ImGuiColorEditFlags.NoPicker,
                new Vector2(12f, 12f));
            ImGui.SameLine();

            int totalCells = leaves.Sum(static item => item.Leaf.Side * item.Leaf.Side);
            string typeLabel = Pm4SemanticLabels.DescribeMprrLeafType(leafType);
            if (!ImGui.TreeNodeEx($"{typeLabel} ({leaves.Count} leaves, {totalCells} cells)##MprrTypeNode_{leafType:X2}"))
                continue;

            var bySize = leaves
                .GroupBy(static item => (item.Leaf.Side, item.Leaf.Depth))
                .OrderByDescending(static grp => grp.Key.Side);

            foreach (var sizeGroup in bySize)
            {
                int side = sizeGroup.Key.Side;
                int depth = sizeGroup.Key.Depth;
                List<(int TileX, int TileY, MprrLeaf Leaf)> sizeEntries = sizeGroup.ToList();
                if (!ImGui.TreeNodeEx($"Side {side}x{side} (depth {depth}) - {sizeEntries.Count} leaves##MprrSize_{leafType:X2}_{side}"))
                    continue;

                var byTile = sizeEntries
                    .GroupBy(static item => (item.TileX, item.TileY))
                    .OrderBy(static grp => grp.Key.TileX)
                    .ThenBy(static grp => grp.Key.TileY);

                foreach (var tileGroup in byTile)
                {
                    int tileX = tileGroup.Key.TileX;
                    int tileY = tileGroup.Key.TileY;
                    List<(int TileX, int TileY, MprrLeaf Leaf)> tileLeaves = tileGroup.ToList();
                    if (!ImGui.TreeNodeEx($"Tile {tileX:D2}_{tileY:D2} ({tileLeaves.Count})##MprrTile_{leafType:X2}_{side}_{tileX}_{tileY}"))
                        continue;

                    int shown = 0;
                    foreach (var entry in tileLeaves)
                    {
                        if (shown >= MaxRowsPerTileBucket)
                            break;
                        shown++;

                        MprrLeaf leaf = entry.Leaf;
                        bool isHighlighted = terrainOverlay.HighlightedLeaf is { } hl
                            && hl.TileX == entry.TileX
                            && hl.TileY == entry.TileY
                            && hl.Leaf.BlockIndex == leaf.BlockIndex;
                        string liquidSuffix = (leaf.Type & 0x08) != 0 && leaf.LiquidHeightQuarterYards != -1
                            ? $"  Liq:{leaf.LiquidHeightQuarterYards / 4f:F2}yd"
                            : string.Empty;
                        string rowLabel = $"#{leaf.BlockIndex} [{leaf.FirstCellX},{leaf.FirstCellY}..{leaf.LastCellX},{leaf.LastCellY}] MPRL:{leaf.MprlCount}{liquidSuffix}##MprrLeaf_{tileX}_{tileY}_{leaf.BlockIndex}";
                        if (ImGui.Selectable(rowLabel, isHighlighted))
                        {
                            if (isHighlighted)
                            {
                                terrainOverlay.HighlightedLeaf = null;
                            }
                            else
                            {
                                terrainOverlay.HighlightedLeaf = (entry.TileX, entry.TileY, leaf);
                                overlay.ShowPm4TerrainLayer = true;
                            }
                        }
                    }

                    if (tileLeaves.Count > MaxRowsPerTileBucket)
                        ImGui.TextDisabled($"... +{tileLeaves.Count - MaxRowsPerTileBucket} more leaves");

                    ImGui.TreePop();
                }

                ImGui.TreePop();
            }

            ImGui.TreePop();
        }
    }

    private void DrawMsurObjectClassTree(Pm4OverlayScene overlay)
    {
        var objectsByClass = new Dictionary<byte, List<(int TileX, int TileY, Pm4OverlayObject Obj)>>();
        foreach ((var tileCoord, List<Pm4OverlayObject> tileObjects) in overlay._pm4TileObjects)
        {
            foreach (Pm4OverlayObject obj in tileObjects)
            {
                if (!objectsByClass.TryGetValue(obj.DominantGroupKey, out var list))
                {
                    list = [];
                    objectsByClass[obj.DominantGroupKey] = list;
                }
                list.Add((tileCoord.tileX, tileCoord.tileY, obj));
            }
        }

        if (ImGui.SmallButton("Show All Classes##MsurTreeShowAll"))
        {
            foreach (byte cls in Pm4SemanticLabels.KnownSurfaceClasses)
                overlay.SetPm4SurfaceClassVisible(cls, true);
            foreach (byte cls in objectsByClass.Keys)
                overlay.SetPm4SurfaceClassVisible(cls, true);
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("M2 Only (0x03)##MsurTreeM2Only"))
        {
            foreach (byte cls in Pm4SemanticLabels.KnownSurfaceClasses)
                overlay.SetPm4SurfaceClassVisible(cls, cls == 0x03);
            foreach (byte cls in objectsByClass.Keys)
                overlay.SetPm4SurfaceClassVisible(cls, cls == 0x03);
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("WMO Only (0x10..0x15)##MsurTreeWmoOnly"))
        {
            foreach (byte cls in Pm4SemanticLabels.KnownSurfaceClasses)
                overlay.SetPm4SurfaceClassVisible(cls, cls != 0x03);
            foreach (byte cls in objectsByClass.Keys)
                overlay.SetPm4SurfaceClassVisible(cls, cls != 0x03);
        }

        ImGui.InputTextWithHint("Filter##MsurTreeFilter", "Search class, tile, part, Z...", ref _msurFilter, 128);

        if (objectsByClass.Count == 0)
        {
            ImGui.TextDisabled("No loaded PM4 objects to classify.");
            return;
        }

        string trimmedFilter = _msurFilter.Trim();
        List<byte> orderedClasses = OrderKeys(objectsByClass.Keys, Pm4SemanticLabels.KnownSurfaceClasses);
        foreach (byte surfaceClass in orderedClasses)
        {
            List<(int TileX, int TileY, Pm4OverlayObject Obj)> allInClass = objectsByClass[surfaceClass];
            List<(int TileX, int TileY, Pm4OverlayObject Obj)> filtered = string.IsNullOrEmpty(trimmedFilter)
                ? allInClass
                : allInClass.Where(item => MatchesObjectFilter(item.TileX, item.TileY, item.Obj, trimmedFilter)).ToList();

            if (filtered.Count == 0)
                continue;

            bool visible = overlay.IsPm4SurfaceClassVisible(surfaceClass);
            if (ImGui.Checkbox($"##MsurClassVis_{surfaceClass:X2}", ref visible))
                overlay.SetPm4SurfaceClassVisible(surfaceClass, visible);
            ImGui.SameLine();

            int totalSurfaces = filtered.Sum(static item => item.Obj.SurfaceCount);
            string classDesc = Pm4SemanticLabels.DescribeSurfaceClass(surfaceClass);
            if (!ImGui.TreeNodeEx($"0x{surfaceClass:X2} {classDesc} ({filtered.Count} objects, {totalSurfaces} surfs)##MsurClassNode_{surfaceClass:X2}"))
                continue;

            var byTile = filtered
                .GroupBy(static item => (item.TileX, item.TileY))
                .OrderBy(static grp => grp.Key.TileX)
                .ThenBy(static grp => grp.Key.TileY);

            foreach (var tileGroup in byTile)
            {
                int tileX = tileGroup.Key.TileX;
                int tileY = tileGroup.Key.TileY;
                List<(int TileX, int TileY, Pm4OverlayObject Obj)> tileObjs = tileGroup
                    .OrderBy(static item => item.Obj.ObjectPartId)
                    .ToList();

                if (!ImGui.TreeNodeEx($"Tile {tileX:D2}_{tileY:D2} ({tileObjs.Count})##MsurTile_{surfaceClass:X2}_{tileX}_{tileY}"))
                    continue;

                int shown = 0;
                foreach (var entry in tileObjs)
                {
                    if (shown >= MaxRowsPerTileBucket)
                        break;
                    shown++;

                    Pm4OverlayObject obj = entry.Obj;
                    string zText = obj.Ck24 != 0 && obj.DominantGroupKey != 0x03
                        ? $"Z={BitConverter.UInt32BitsToSingle(obj.Ck24 << 8):F1}"
                        : "Z=none";
                    bool isSelected = overlay.SelectedPm4ObjectKey == (entry.TileX, entry.TileY, obj.Ck24, obj.ObjectPartId);
                    string rowLabel = $"Part {obj.ObjectPartId}  {zText}  ({obj.SurfaceCount} surfs, {obj.Triangles.Count} tris)##MsurObj_{tileX}_{tileY}_{obj.Ck24}_{obj.ObjectPartId}";
                    if (ImGui.Selectable(rowLabel, isSelected))
                        overlay.SelectPm4Object((entry.TileX, entry.TileY, obj.Ck24, obj.ObjectPartId));
                }

                if (tileObjs.Count > MaxRowsPerTileBucket)
                    ImGui.TextDisabled($"... +{tileObjs.Count - MaxRowsPerTileBucket} more objects");

                ImGui.TreePop();
            }

            ImGui.TreePop();
        }
    }

    private static bool MatchesObjectFilter(int tileX, int tileY, Pm4OverlayObject obj, string filter)
    {
        string tileText = $"{tileX:D2}_{tileY:D2}";
        string classText = $"0x{obj.DominantGroupKey:X2} {Pm4SemanticLabels.DescribeSurfaceClass(obj.DominantGroupKey)}";
        string zText = obj.Ck24 != 0 && obj.DominantGroupKey != 0x03
            ? $"{BitConverter.UInt32BitsToSingle(obj.Ck24 << 8):F1}"
            : "none";
        string partText = obj.ObjectPartId.ToString();

        return tileText.Contains(filter, StringComparison.OrdinalIgnoreCase)
            || classText.Contains(filter, StringComparison.OrdinalIgnoreCase)
            || zText.Contains(filter, StringComparison.OrdinalIgnoreCase)
            || partText.Contains(filter, StringComparison.OrdinalIgnoreCase);
    }

    private static List<byte> OrderKeys(IEnumerable<byte> observedKeys, byte[] preferredOrder)
    {
        var observed = new HashSet<byte>(observedKeys);
        var ordered = new List<byte>(observed.Count);
        foreach (byte preferred in preferredOrder)
        {
            if (observed.Remove(preferred))
                ordered.Add(preferred);
        }
        ordered.AddRange(observed.OrderBy(static b => b));
        return ordered;
    }
}
