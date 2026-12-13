using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class LkAdtAlphaEncoderTests
{
    private static float[] BuildTileAlpha()
    {
        var grid = new float[LkAdtAlphaEncoder.TileAlphaSize * LkAdtAlphaEncoder.TileAlphaSize * 4];
        for (int i = 0; i < grid.Length; i += 4)
        {
            grid[i] = 1f;       // layer 0 is the opaque base
            grid[i + 1] = 0.5f; // layer 1
            grid[i + 2] = 1f;   // layer 2
            grid[i + 3] = 0f;   // layer 3
        }
        return grid;
    }

    [Fact]
    public void BuildLayers_NoAlpha_ReturnsOpaqueLayers()
    {
        (IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) = LkAdtAlphaEncoder.BuildLayers(
            [1u, 2u], [0, 1], tileAlpha: null, chunkRow: 0, chunkCol: 0);

        Assert.Equal(2, layers.Count);
        Assert.All(layers, layer => Assert.Equal(0u, layer.Flags));
        Assert.All(layers, layer => Assert.Equal(0u, layer.AlphaOffset));
        Assert.Null(alpha);
    }

    [Fact]
    public void BuildLayers_WithAlpha_SlicesBlocksAndSetsOffsets()
    {
        float[] tileAlpha = BuildTileAlpha();

        (IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) = LkAdtAlphaEncoder.BuildLayers(
            [1u, 2u, 3u], [0, 1, 2], tileAlpha, chunkRow: 0, chunkCol: 0);

        Assert.Equal(3, layers.Count);
        Assert.Equal(0u, layers[0].Flags);
        Assert.Equal(LkAdtAlphaEncoder.UseAlphaMapFlag, layers[1].Flags);
        Assert.Equal(0u, layers[1].AlphaOffset);
        Assert.Equal(LkAdtAlphaEncoder.UseAlphaMapFlag, layers[2].Flags);
        Assert.Equal(4096u, layers[2].AlphaOffset);

        Assert.NotNull(alpha);
        Assert.Equal(8192, alpha!.Length);
        Assert.All(alpha.AsSpan(0, 4096).ToArray(), value => Assert.Equal(128, value));
        Assert.All(alpha.AsSpan(4096, 4096).ToArray(), value => Assert.Equal(255, value));
    }

    [Fact]
    public void SliceChunkAlpha_ReadsTheRequestedChunkRegion()
    {
        float[] tileAlpha = BuildTileAlpha();
        const int chunkRow = 1;
        const int chunkCol = 2;
        const int layer = 1;
        // The tile grid is 256x256: each chunk owns a 16x16 block, so chunk-local
        // pixel (5,7) maps to tile pixel (chunkRow*16 + 5/4, chunkCol*16 + 7/4).
        int source = ((((chunkRow * 16) + (5 / 4)) * 256) + ((chunkCol * 16) + (7 / 4))) * 4 + layer;
        tileAlpha[source] = 0.25f;

        byte[] alpha = LkAdtAlphaEncoder.SliceChunkAlpha(tileAlpha, chunkRow, chunkCol, layer);

        Assert.Equal(4096, alpha.Length);
        Assert.Equal(64, alpha[(5 * 64) + 7]);
        Assert.Equal(128, alpha[0]);
    }

    [Fact]
    public void BuildLayers_PreservesLayerSlotGap()
    {
        float[] tileAlpha = BuildTileAlpha();

        (IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) = LkAdtAlphaEncoder.BuildLayers(
            [1u, 3u], [0, 2], tileAlpha, chunkRow: 0, chunkCol: 0);

        Assert.Equal(2, layers.Count);
        Assert.Equal(LkAdtAlphaEncoder.UseAlphaMapFlag, layers[1].Flags);
        Assert.NotNull(alpha);
        Assert.All(alpha!, value => Assert.Equal(255, value));
    }
}
