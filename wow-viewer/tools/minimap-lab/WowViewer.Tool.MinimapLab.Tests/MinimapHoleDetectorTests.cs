using WowViewer.Tool.MinimapLab;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MinimapHoleDetectorTests
{
    private static ushort[] CreateGrid(Func<int, int, (float R, float G, float B)> pixel)
    {
        ushort[] grid = new ushort[MinimapHoleDetector.GridSize * MinimapHoleDetector.GridSize * 3];
        for (int y = 0; y < MinimapHoleDetector.GridSize; y++)
        {
            for (int x = 0; x < MinimapHoleDetector.GridSize; x++)
            {
                (float r, float g, float b) = pixel(x, y);
                int off = ((y * MinimapHoleDetector.GridSize) + x) * 3;
                grid[off + 0] = (ushort)MathF.Round(r * 65535f);
                grid[off + 1] = (ushort)MathF.Round(g * 65535f);
                grid[off + 2] = (ushort)MathF.Round(b * 65535f);
            }
        }
        return grid;
    }

    [Theory]
    [InlineData(0.45f, 0.10f, 0.22f, true)]   // burgundy / maroon cave
    [InlineData(0.60f, 0.18f, 0.30f, true)]   // lighter burgundy
    [InlineData(0.70f, 0.42f, 0.12f, false)]  // orange desert
    [InlineData(0.85f, 0.12f, 0.10f, false)]  // bright red rock
    [InlineData(0.10f, 0.05f, 0.08f, false)]  // near-black shadow
    [InlineData(0.20f, 0.55f, 0.25f, false)]  // green grass
    [InlineData(0.15f, 0.25f, 0.65f, false)]  // blue water
    public void IsBurgundy_ClassifiesMinimapColors(float r, float g, float b, bool expected)
        => Assert.Equal(expected, MinimapHoleDetector.IsBurgundy(r, g, b));

    [Fact]
    public void DetectChunkHoleMask_SetsExactSubBlockBit()
    {
        // Chunk (2,3) covers cells x=32..47, y=48..63; 4x4-cell sub-block (subX=1, subY=2) covers x=36..39, y=56..59.
        ushort[] grid = CreateGrid((x, y) =>
            x is >= 36 and < 40 && y is >= 56 and < 60
                ? (0.45f, 0.10f, 0.22f)
                : (0.20f, 0.55f, 0.25f));

        ushort mask = MinimapHoleDetector.DetectChunkHoleMask(grid, 2, 3);
        Assert.Equal((ushort)(1 << ((2 * 4) + 1)), mask);
    }

    [Fact]
    public void DetectChunkHoleMask_RequiresMinimumBurgundyFraction()
    {
        // Only 2 of 16 pixels in sub-block (0,0) are burgundy (12.5% < 25% default).
        ushort[] grid = CreateGrid((x, y) =>
            x < 2 && y < 1
                ? (0.45f, 0.10f, 0.22f)
                : (0.20f, 0.55f, 0.25f));

        Assert.Equal(0, MinimapHoleDetector.DetectChunkHoleMask(grid, 0, 0));
        Assert.Equal((ushort)1, MinimapHoleDetector.DetectChunkHoleMask(grid, 0, 0, 0.10f));
    }

    [Fact]
    public void DetectTileHoleMasks_Produces256ChunkMasks()
    {
        ushort[] grid = CreateGrid((_, _) => (0.20f, 0.55f, 0.25f));
        ushort[] masks = MinimapHoleDetector.DetectTileHoleMasks(grid);
        Assert.Equal(256, masks.Length);
        Assert.All(masks, static m => Assert.Equal(0, m));
    }

    [Fact]
    public void DetectChunkHoleMask_RejectsInvalidInputs()
    {
        ushort[] grid = CreateGrid((_, _) => (0.20f, 0.55f, 0.25f));
        Assert.Throws<ArgumentException>(() => MinimapHoleDetector.DetectChunkHoleMask(new ushort[10], 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => MinimapHoleDetector.DetectChunkHoleMask(grid, 16, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => MinimapHoleDetector.DetectChunkHoleMask(grid, 0, 0, 1.5f));
    }
}
