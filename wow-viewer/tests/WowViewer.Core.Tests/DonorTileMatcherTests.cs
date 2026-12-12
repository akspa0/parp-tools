using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorTileMatcherTests
{
    [Fact]
    public void LastTileCanBeatFirstTileOnAnUnlistedMap()
    {
        var donors = new[] { Tile(0, 0, (_, _) => -10), Tile(63, 63, Height) };
        var row = Assert.Single(DonorTileMatcher.Match("Hidden_Map", "test", donors, [Target(Height)]));

        Assert.Equal("Hidden_Map", row.DonorMap);
        Assert.Equal("test", row.DonorBuild);
        Assert.Equal("4_12", row.DevelopmentTile);
        Assert.Equal((63 * 16, 63 * 16), (row.WindowX, row.WindowY));
        Assert.True(row.Exact);
        Assert.Equal(0d, row.Ssd);
    }

    [Fact]
    public void SubcellWindowRequiresAllFourTilesAtAnInteriorCorner()
    {
        var donors = new[]
        {
            Tile(7, 13, Height),
            Tile(8, 13, (x, y) => Height(16 + x, y)),
            Tile(7, 14, (x, y) => Height(x, 16 + y)),
            Tile(8, 14, (x, y) => Height(16 + x, 16 + y))
        };
        var target = Target((x, y) => Height(x + 3, y + 11));
        var row = Assert.Single(DonorTileMatcher.Match("Test", "build", donors, [target]));
        Assert.True(row.Exact);
        Assert.Equal((7 * 16 + 3, 13 * 16 + 11), (row.WindowX, row.WindowY));

        var incomplete = Assert.Single(DonorTileMatcher.Match("Test", "build", donors[..3], [target]));
        Assert.False(incomplete.Exact);
        Assert.True(incomplete.Ssd > 0);
    }

    [Fact]
    public void LedgerRotatesScaledDevelopmentPatchIntoDonorSpace()
    {
        // The transfer reader inverts the ledger rotation to sample the donor.
        var target = Target((x, y) => Height(y, 16 - x));
        var row = Assert.Single(DonorTileMatcher.Match("Test", "build", [Tile(9, 6, Height)], [target]));
        Assert.Equal("rot90", row.Transform, ignoreCase: true);
        Assert.True(row.Exact);
        Assert.Equal(0d, row.WdlDeltaYd);
        Assert.Equal(0d, row.MeanAbsZd);
    }

    private static int Height(int x, int y) => x * x + 37 * y - 200;

    private static WdlHeightTile Tile(int x, int y, Func<int, int, int> height) =>
        new(x, y, Grid(height), new short[256]);

    private static WdlTileSummary Target(Func<int, int, int> height)
    {
        short[] outer = Grid((x, y) => 8 * height(x, y));
        return new WdlTileSummary(4, 12, outer, new short[256], outer.Min(), outer.Max());
    }

    private static short[] Grid(Func<int, int, int> height) =>
        Enumerable.Range(0, 289).Select(i => checked((short)height(i % 17, i / 17))).ToArray();
}
