using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Real-fixture checks for the Titi-named MPRR quadtree surface added to <see cref="MprrTerrainGrid"/>.
/// Expected counts come from the T022 receipt
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md</c>;
/// field names and tree shape follow
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> section "Terrain: MPRR".
/// These are format/structure tests only: no runtime, visual or rendering claim is made.
/// </summary>
public sealed class MprrTerrainGridTitiStructureTests
{
    private const int TileArea = MprrTerrainGrid.GridSize * MprrTerrainGrid.GridSize;

    [Theory]
    [InlineData("13_28", 256, 0)]
    [InlineData("14_50", 6_667, 5)]
    [InlineData("33_38", 5_971, 5)]
    [InlineData("42_49", 13_516, 5)]
    public void RealFixtures_MatchTitiLeafCountAndMaxDepth(string tile, int expectedLeaves, int expectedMaxDepth)
    {
        MprrTerrainGrid grid = BuildGrid(tile);

        Assert.Equal(expectedLeaves, grid.Leaves.Count);
        Assert.Equal(expectedLeaves, grid.LeafCount);
        Assert.Equal(expectedMaxDepth, grid.MaxDepth);
    }

    [Fact]
    public void Tile13_28_IsUnsubdividedControl()
    {
        MprrTerrainGrid grid = BuildGrid("13_28");

        Assert.Empty(grid.InnerNodes);
        Assert.Single(grid.LeafSizeHistogram);
        Assert.Equal(256, grid.LeafSizeHistogram[32]);
        Assert.All(grid.Leaves, static leaf =>
        {
            Assert.Equal(32, leaf.Side);
            Assert.Equal(0, leaf.Depth);
            Assert.True(leaf.IsRoot);
        });
    }

    [Fact]
    public void Tile33_38_MatchesT022SideHistogram()
    {
        MprrTerrainGrid grid = BuildGrid("33_38");

        Assert.Equal(6, grid.LeafSizeHistogram.Count);
        Assert.Equal(174, grid.LeafSizeHistogram[32]);
        Assert.Equal(118, grid.LeafSizeHistogram[16]);
        Assert.Equal(399, grid.LeafSizeHistogram[8]);
        Assert.Equal(1_177, grid.LeafSizeHistogram[4]);
        Assert.Equal(1_763, grid.LeafSizeHistogram[2]);
        Assert.Equal(2_340, grid.LeafSizeHistogram[1]);
    }

    [Theory]
    [InlineData("13_28")]
    [InlineData("14_50")]
    [InlineData("33_38")]
    [InlineData("42_49")]
    public void Leaves_PartitionTileExactlyOnce(string tile)
    {
        MprrTerrainGrid grid = BuildGrid(tile);
        var coverage = new byte[TileArea];
        long area = 0;

        foreach (MprrLeaf leaf in grid.Leaves)
        {
            int side = leaf.Side;
            Assert.Equal(leaf.LastCellY - leaf.FirstCellY + 1, side);
            Assert.True((side & (side - 1)) == 0, "leaf side must be a power of two");
            area += (long)side * side;

            for (int y = leaf.FirstCellY; y <= leaf.LastCellY; y++)
            {
                for (int x = leaf.FirstCellX; x <= leaf.LastCellX; x++)
                    coverage[(y * MprrTerrainGrid.GridSize) + x]++;
            }
        }

        Assert.Equal(TileArea, area);
        Assert.All(coverage, static count => Assert.Equal((byte)1, count));
        Assert.Equal(TileArea, grid.CoveredCellCount);
    }

    [Fact]
    public void LeafAt_ReturnsOwningLeafForCornersAndCentre()
    {
        MprrTerrainGrid grid = BuildGrid("33_38");

        foreach (MprrLeaf leaf in grid.Leaves)
        {
            Assert.Same(leaf, grid.LeafAt(leaf.FirstCellX, leaf.FirstCellY));
            Assert.Same(leaf, grid.LeafAt(leaf.LastCellX, leaf.LastCellY));
            Assert.Same(leaf, grid.LeafAt(
                (leaf.FirstCellX + leaf.LastCellX) / 2,
                (leaf.FirstCellY + leaf.LastCellY) / 2));
        }

        Assert.Null(grid.LeafAt(-1, 0));
        Assert.Null(grid.LeafAt(0, -1));
        Assert.Null(grid.LeafAt(MprrTerrainGrid.GridSize, 0));
        Assert.Null(grid.LeafAt(0, MprrTerrainGrid.GridSize));
    }

    [Theory]
    [InlineData("14_50")]
    [InlineData("33_38")]
    [InlineData("42_49")]
    public void InnerNodeChildren_AreInRangeAndNotSelfReferences(string tile)
    {
        string path = FindPm4(tile);
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

        Assert.NotEmpty(grid.InnerNodes);
        foreach (MprrInnerNode node in grid.InnerNodes)
        {
            Assert.Equal(4, node.Child.Count);
            foreach (int child in node.Child)
            {
                Assert.InRange(child, 0, blocks.Count - 1);
                Assert.NotEqual(node.BlockIndex, child);
            }
        }
    }

    [Fact]
    public void FlattenedCells_StillAgreeWithTitiLeaves()
    {
        MprrTerrainGrid grid = BuildGrid("33_38");

        foreach (MprrLeaf leaf in grid.Leaves)
        {
            MprrTerrainCell cell = grid[leaf.FirstCellX, leaf.FirstCellY];
            Assert.Equal(leaf.Type, cell.TypeFlags);
            Assert.Equal(leaf.IsLiquid, cell.HasLiquid);
        }
    }

    [Fact]
    public void NegativeQuarterYardLiquidLeaf_ClassifiedAsLiquidWithMinusQuarterYard()
    {
        // Titi PM4.md#liquid-height (2026-12-29): liquid height i16 is truncated toward zero,
        // so 0xFFFF (-1) on a leaf with bit 0x08 set is a valid -0.25 yd surface height.
        const ushort type0x09 = 0x09 << 8;
        MprrBlockKind kind = MprrBlock16.Classify(
            pair0Low: 0, pair0High: type0x09,
            pair1Low: 0xFFFF, pair1High: 0,
            pair2Low: 0, pair2High: 0,
            pair3Low: 7, pair3High: 7,
            blockCount: 1);
        Assert.Equal(MprrBlockKind.FlaggedVariant, kind);

        var block = new MprrBlock16(0, 0, type0x09, 0xFFFF, 0, 0, 0, 7, 7, kind);
        MprrTerrainGrid grid = MprrTerrainGrid.Build([block]);
        Assert.Single(grid.Leaves);
        Assert.True(grid.Leaves[0].IsLiquid);
        Assert.Equal((short)-1, grid.Leaves[0].LiquidHeightQuarterYards);
        MprrTerrainCell cell = grid[0, 0];
        Assert.True(cell.HasLiquid);
        Assert.Equal(-0.25f, cell.LiquidHeightYards);

        // Non-liquid leaf with 0xFFFF remains a non-liquid Leaf sentinel.
        const ushort type0x03 = 0x03 << 8;
        Assert.Equal(MprrBlockKind.Leaf, MprrBlock16.Classify(0, type0x03, 0xFFFF, 0, 0, 0, 7, 7, 1));
        Assert.Equal(0.601815f, MprrTerrainGrid.SteepNormalZThreshold);
    }

    private static MprrTerrainGrid BuildGrid(string tile)
        => MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(FindPm4(tile)));

    private static string FindPm4(string tile)
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(
                dir.FullName, "test_data", "development", "World", "Maps", "development",
                $"development_{tile}.pm4");
            if (File.Exists(candidate))
                return candidate;
        }

        throw new FileNotFoundException($"Repository fixture development_{tile}.pm4 was not found.");
    }
}
