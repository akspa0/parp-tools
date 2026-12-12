using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class OriginalWdlTerrainTests
{
    [Fact]
    public void ExpandPreservesAll545SamplesInYardsIncludingLastEdges()
    {
        var tile = CreateTile();
        var heights = OriginalWdlTerrain.Expand(tile);
        Assert.Equal(257 * 257, heights.Length);
        for (int y = 0; y < 17; y++)
        for (int x = 0; x < 17; x++)
            Assert.Equal(tile.GetOuterHeight(x, y), heights[(16 * y) * 257 + 16 * x]);
        for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++)
            Assert.Equal(tile.GetInnerHeight(x, y), heights[(16 * y + 8) * 257 + 16 * x + 8]);

        // Halfway from the first corner to the center, and along the final outer edge.
        Assert.Equal((tile.GetOuterHeight(0, 0) + tile.GetInnerHeight(0, 0)) / 2f, heights[4 * 257 + 4]);
        Assert.Equal((tile.GetOuterHeight(16, 15) + tile.GetOuterHeight(16, 16)) / 2f, heights[248 * 257 + 256]);
    }

    [Fact]
    public void WriteCreatesReadableLkTerrainAndIncludesFlatWdlTile()
    {
        var tile = CreateTile();
        var flat = new WdlTileSummary(63, 0, new short[289], new short[256], 0, 0);
        string root = Path.Combine(AppContext.BaseDirectory, $"original-wdl-{Guid.NewGuid():N}");
        try
        {
            OriginalWdlTerrain.Write(root, [tile, flat]);
            string directory = Path.Combine(root, "World", "Maps", "development");
            using var stream = File.OpenRead(Path.Combine(directory, "development.wdt"));
            var wdt = WdtSummaryReader.Read(stream, MapFileSummaryReader.Read(stream, "development.wdt"));
            Assert.Equal(2, wdt.TilesWithData);
            var wdl = WdlSummaryReader.Read(Path.Combine(directory, "development.wdl"));
            Assert.Equal(2, wdl.TileCount);
            Assert.True(wdl.TryGetTile(63, 0, out _));
            Assert.True(wdl.TryGetTile(4, 12, out var overview));
            Assert.Equal((short)-128, overview!.GetOuterHeight(0, 0));
            Assert.Equal((short)512, overview.GetInnerHeight(0, 0));

            foreach (var source in new[] { tile, flat })
            {
                string path = Path.Combine(directory, $"development_{source.TileX}_{source.TileY}.adt");
                var adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, source.TileX, source.TileY);
                Assert.Equal(256, adt.Chunks.Count);
                foreach (var chunk in adt.Chunks)
                {
                    int x = chunk.IndexX, y = chunk.IndexY;
                    Assert.Equal(145, chunk.Heights.Length);
                    Assert.Equal(source.GetOuterHeight(x, y), chunk.BaseHeight + chunk.Heights[0]);
                    Assert.Equal(source.GetOuterHeight(x + 1, y), chunk.BaseHeight + chunk.Heights[8]);
                    Assert.Equal(source.GetOuterHeight(x, y + 1), chunk.BaseHeight + chunk.Heights[136]);
                    Assert.Equal(source.GetOuterHeight(x + 1, y + 1), chunk.BaseHeight + chunk.Heights[144]);
                    // Four alternating 9+8 vertex row pairs precede the central 9-vertex row.
                    Assert.Equal(source.GetInnerHeight(x, y), chunk.BaseHeight + chunk.Heights[72]);
                }
            }
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    private static WdlTileSummary CreateTile()
    {
        var outer = Enumerable.Range(0, 289).Select(i => (short)(i - 128)).ToArray();
        var inner = Enumerable.Range(0, 256).Select(i => (short)(512 - i)).ToArray();
        return new WdlTileSummary(4, 12, outer, inner, -128, 512);
    }
}
