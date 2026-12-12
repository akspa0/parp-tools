using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Low-resolution development terrain from the original WDL in native yards.</summary>
public static class OriginalWdlTerrain
{
    private const string Map = "development";

    public static void Write(string root, IReadOnlyList<WdlTileSummary> tiles)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(root);
        ArgumentNullException.ThrowIfNull(tiles);
        var coordinates = new HashSet<(int, int)>();
        foreach (var tile in tiles)
            if (tile.TileX >= 64 || tile.TileY >= 64 || !coordinates.Add((tile.TileX, tile.TileY)))
                throw new InvalidDataException($"Invalid or duplicate development tile {tile.TileX}_{tile.TileY}.");

        string directory = Directory.CreateDirectory(Path.Combine(root, "World", "Maps", Map)).FullName;
        var overview = new List<WdlHeightTile>(tiles.Count);
        foreach (var tile in tiles)
        {
            string path = Path.Combine(directory, $"{Map}_{tile.TileX}_{tile.TileY}.adt");
            var blank = BlankAdtFactory.CreateBlank(Map, tile.TileX, tile.TileY);
            File.WriteAllBytes(path, AdtTerrainWriter.ApplyHeightmap(LkAdtWriter.Build(blank), path, Expand(tile)));
            overview.Add(new WdlHeightTile(tile.TileX, tile.TileY,
                tile.OuterHeights, tile.InnerHeights));
        }
        LkWdtWriter.Write(Path.Combine(directory, $"{Map}.wdt"), coordinates, BlankAdtFactory.CreateBlankWdtOptions());
        WdlWriter.Write(Path.Combine(directory, $"{Map}.wdl"), overview);
    }


    /// <summary>Split each WDL cell into four triangles sharing its real inner sample.</summary>
    public static float[] Expand(WdlTileSummary tile)
    {
        ArgumentNullException.ThrowIfNull(tile);
        var heights = new float[257 * 257];
        for (int y = 0; y <= 256; y++)
        for (int x = 0; x <= 256; x++)
        {
            // The final outer row and column belong to the last cell, at local coordinate 16.
            int cx = Math.Min(x / 16, 15), cy = Math.Min(y / 16, 15);
            int dx = x - cx * 16 - 8, dy = y - cy * 16 - 8;
            bool horizontalEdge = Math.Abs(dy) >= Math.Abs(dx);
            int ex = cx + (!horizontalEdge && dx > 0 ? 1 : 0);
            int ey = cy + (horizontalEdge && dy > 0 ? 1 : 0);
            int a = tile.GetOuterHeight(ex, ey);
            int b = horizontalEdge ? tile.GetOuterHeight(ex + 1, ey) : tile.GetOuterHeight(ex, ey + 1);
            int center = tile.GetInnerHeight(cx, cy);

            // Barycentric weights sum to 16. Interpolate in native yards.
            int distance = horizontalEdge ? Math.Abs(dy) : Math.Abs(dx);
            int along = horizontalEdge ? dx : dy;
            heights[y * 257 + x] = ((distance - along) * a + (distance + along) * b
                + (16 - 2 * distance) * center) / 16f;
        }
        return heights;
    }
}
