using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorSignalResolverTests
{
    [Fact]
    public void ResolveReturnsRecordWithExactHeightsForIndexedTile()
    {
        var tile = Cell(3, 5, 1, 11, 10, 20, 30, 40, 25);
        var resolver = FileDonorSignalResolver.FromWdlSummaries([("Azeroth", tile)]);

        var record = resolver.Resolve("Azeroth", 3, 5);

        Assert.NotNull(record);
        Assert.Equal("Azeroth", record.Map);
        Assert.Equal(3, record.TileX);
        Assert.Equal(5, record.TileY);
        Assert.Equal<short>(tile.OuterHeights, record.OuterHeights);
        Assert.Equal<short>(tile.InnerHeights, record.InnerHeights);
        Assert.Empty(record.TextureIds);
        Assert.Empty(record.AlphaFlags);
    }

    [Fact]
    public void ResolveReturnsNullForMissingMapOrTileAndIsOrdinalCaseSensitive()
    {
        var tile = Cell(3, 5, 1, 11, 10, 20, 30, 40, 25);
        var resolver = FileDonorSignalResolver.FromWdlSummaries([("Azeroth", tile)]);

        Assert.Null(resolver.Resolve("Kalimdor", 3, 5));
        Assert.Null(resolver.Resolve("Azeroth", 4, 5));
        Assert.Null(resolver.Resolve("azeroth", 3, 5));
    }

    [Fact]
    public void IndexOrderingIsDeterministicUnderOrdinalComparer()
    {
        var a = Cell(1, 1, 0, 0, 1, 2, 3, 4, 9);
        var b = Cell(2, 2, 0, 0, 5, 6, 7, 8, 10);
        var forward = FileDonorSignalResolver.FromWdlSummaries([("Z", a), ("A", b)]);
        var reverse = FileDonorSignalResolver.FromWdlSummaries([("A", b), ("Z", a)]);

        Assert.Equal<short>(a.OuterHeights, forward.Resolve("Z", 1, 1)!.OuterHeights);
        Assert.Equal<short>(a.OuterHeights, reverse.Resolve("Z", 1, 1)!.OuterHeights);
        Assert.Equal<short>(b.OuterHeights, forward.Resolve("A", 2, 2)!.OuterHeights);
        Assert.Equal<short>(b.OuterHeights, reverse.Resolve("A", 2, 2)!.OuterHeights);
    }

    [Fact]
    public void ExplicitOrdinalIndexConstructorResolvesSameAsFactory()
    {
        var tile = Cell(7, 9, 2, 3, 11, 12, 13, 14, 15);
        var index = new Dictionary<string, WdlTileSummary>(StringComparer.Ordinal)
        {
            ["Kalimdor/7_9"] = tile,
        };
        var resolver = new FileDonorSignalResolver(index);

        var record = resolver.Resolve("Kalimdor", 7, 9);

        Assert.NotNull(record);
        Assert.Equal<short>(tile.OuterHeights, record.OuterHeights);
        Assert.Equal<short>(tile.InnerHeights, record.InnerHeights);
    }

    private static WdlTileSummary Cell(int tx, int ty, int x, int y, int nw, int ne, int sw, int se, int center)
    {
        var outer = new short[WdlTileSummary.OuterHeightCount];
        var inner = new short[WdlTileSummary.InnerHeightCount];
        int i = 17 * y + x;
        outer[i] = (short)nw;
        outer[i + 1] = (short)ne;
        outer[i + 17] = (short)sw;
        outer[i + 18] = (short)se;
        inner[16 * y + x] = (short)center;
        return new WdlTileSummary(tx, ty, outer, inner,
            Math.Min(outer.Min(), inner.Min()), Math.Max(outer.Max(), inner.Max()));
    }
}
