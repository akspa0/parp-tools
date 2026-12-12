using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorSectionMatcherTests
{
    [Fact]
    public void EnumerateReturnsExpectedWindowCountsAndOrdering()
    {
        var cell = DonorSectionMatcher.Enumerate(BrushSectionGranularity.Cell);
        Assert.Equal(new SectionWindow(0, 0, 16), Assert.Single(cell));

        Assert.Equal(
            new[] { new SectionWindow(0, 0, 8), new SectionWindow(8, 0, 8),
                    new SectionWindow(0, 8, 8), new SectionWindow(8, 8, 8) },
            DonorSectionMatcher.Enumerate(BrushSectionGranularity.Half));

        var quarter = DonorSectionMatcher.Enumerate(BrushSectionGranularity.Quarter);
        Assert.Equal(16, quarter.Count);
        Assert.All(quarter, w => Assert.Equal(4, w.Size));
        Assert.Equal(new SectionWindow(0, 0, 4), quarter[0]);
        Assert.Equal(new SectionWindow(12, 12, 4), quarter[15]);
    }

    [Fact]
    public void ReadSectionReadsOnlySameParityAnchors()
    {
        var tile = IndexedTile(3, 5);
        var (anchors, flat) = DonorSectionMatcher.ReadSection(tile, new SectionWindow(8, 0, 8));

        // Outer corners (8,0),(16,0),(8,8),(16,8) and inner center (12,4) — never mixed parity.
        Assert.Equal(new short[] { 9, 17, 145, 153, 1076 }, anchors);
        Assert.False(flat);
    }

    [Fact]
    public void OneDonorSectionFansOutToTwoRotatedTargetSections()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Donor", SingleCellTile(3, 5, 10, 20, 30, 40, 25));

        // A Cell window reads the tile's four outer corners + center inner vertex, so the targets
        // set those five positions directly (base 20 elsewhere). Distinct corners avoid D4 ties.
        var identityTarget = WindowTile(36, 20, 10, 20, 30, 40, 25);
        var mirroredTarget = WindowTile(36, 21, 20, 10, 40, 30, 25); // FlipX of the donor

        var window = new SectionWindow(0, 0, 16);
        var a = Assert.Single(DonorSectionMatcher.MatchSection(matcher, identityTarget, window, 0.5f, out int ca));
        var b = Assert.Single(DonorSectionMatcher.MatchSection(matcher, mirroredTarget, window, 0.5f, out int cb));

        Assert.Equal(1, ca);
        Assert.Equal(1, cb);
        Assert.Equal("Donor", a.Map);
        Assert.Equal("Donor", b.Map);
        Assert.Equal((a.X, a.Y), (b.X, b.Y));
        Assert.Equal(DonorDihedralTransform.Identity, a.Transform);
        Assert.Equal(DonorDihedralTransform.FlipX, b.Transform);
        Assert.NotEqual(a.Transform, b.Transform);
    }

    [Fact]
    public void FlatSectionIsWithheld()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Donor", SingleCellTile(3, 5, 10, 20, 20, 20, 25));
        var flatTarget = WindowTile(36, 20, 20, 20, 20, 20, 20);

        var candidates = DonorSectionMatcher.MatchSection(
            matcher, flatTarget, new SectionWindow(0, 0, 16), 0.5f, out int candidateCount);

        Assert.Empty(candidates);
        Assert.Equal(-1, candidateCount);
    }

    private static WdlTileSummary IndexedTile(int tx, int ty)
    {
        var outer = Enumerable.Range(0, 289).Select(i => (short)(i + 1)).ToArray();
        var inner = Enumerable.Range(0, 256).Select(i => (short)(1000 + i)).ToArray();
        return new WdlTileSummary(tx, ty, outer, inner, 1, 1255);
    }

    // Donor cells are indexed by WdlCellMatcher.Add, so only cell (0,0) is non-flat here.
    private static WdlTileSummary SingleCellTile(int tx, int ty, int nw, int ne, int sw, int se, int center)
    {
        var outer = Enumerable.Repeat((short)20, 289).ToArray();
        var inner = Enumerable.Repeat((short)20, 256).ToArray();
        outer[0] = (short)nw;
        outer[1] = (short)ne;
        outer[17] = (short)sw;
        outer[18] = (short)se;
        inner[0] = (short)center;
        return new WdlTileSummary(tx, ty, outer, inner, outer.Min(), outer.Max());
    }

    // Sets the five anchors read by ReadSection for the whole-cell window (0,0,16).
    private static WdlTileSummary WindowTile(int tx, int ty, int nw, int ne, int sw, int se, int center)
    {
        var outer = Enumerable.Repeat((short)20, 289).ToArray();
        var inner = Enumerable.Repeat((short)20, 256).ToArray();
        outer[0] = (short)nw;
        outer[16] = (short)ne;
        outer[16 * 17] = (short)sw;
        outer[16 * 17 + 16] = (short)se;
        inner[8 * 16 + 8] = (short)center;
        return new WdlTileSummary(tx, ty, outer, inner, outer.Min(), outer.Max());
    }
}
