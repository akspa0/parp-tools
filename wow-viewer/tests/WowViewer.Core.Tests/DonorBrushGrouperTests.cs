using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// T016: brush grouping contract. Promotion needs >= 2 agreeing chunks; edge disagreement must not
/// over-group; ambiguous rows resolve only when a candidate matches an adjacent brush.
/// </summary>
public sealed class DonorBrushGrouperTests
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    private static BrushRow Row(
        string target, int cx, int cy,
        string? donorMap, string? donorTile, int? dcx, int? dcy,
        DonorDihedralTransform? transform, float? zScale, float? zOffset,
        string status, short[] anchors, IReadOnlyList<CellCandidate>? candidates = null)
        => new(target, cx, cy, donorMap, donorTile, dcx, dcy, transform, zScale, zOffset,
            status, anchors, candidates);

    private static short[] Anchors(short nw, short ne, short sw, short se, short center)
        => [nw, ne, sw, se, center];

    private static BrushRow Unique(int cx, short[] anchors, int dcx = 0) =>
        Row("0_0", cx, 0, "Donor", "3_5", dcx, 0,
            DonorDihedralTransform.Identity, 1f, 0f, "unique", anchors);

    [Fact]
    public void PromotesTwoChunkAgreeingComponent()
    {
        var rows = new[]
        {
            Unique(0, Anchors(10, 20, 30, 40, 25), dcx: 0),
            Unique(1, Anchors(20, 50, 40, 60, 35), dcx: 1),
        };

        var brushes = DonorBrushGrouper.Group(rows);

        var brush = Assert.Single(brushes);
        Assert.Equal(new[] { 0, 1 }, brush.Members);
        Assert.True(brush.EdgeContinuity);
        Assert.Equal("donor", brush.ProvenanceLevel);
        Assert.Equal(DonorDihedralTransform.Identity, brush.Transform);
        Assert.Equal(1f, brush.ZScale);
        Assert.Equal("Donor", brush.SourceRegion.Map);
        Assert.Equal("development", brush.TargetRegion.Map);
        // Global chunk bbox: donor chunks (48,80)..(49,80); target chunks (0,0)..(1,0).
        Assert.Equal((48, 80, 49, 80),
            (brush.SourceRegion.Tile0X, brush.SourceRegion.Tile0Y,
             brush.SourceRegion.Tile1X, brush.SourceRegion.Tile1Y));
        Assert.Equal((0, 0, 1, 0),
            (brush.TargetRegion.Tile0X, brush.TargetRegion.Tile0Y,
             brush.TargetRegion.Tile1X, brush.TargetRegion.Tile1Y));
    }

    [Fact]
    public void RejectsSingleChunkComponent()
    {
        var rows = new[] { Unique(0, Anchors(10, 20, 30, 40, 25)) };

        Assert.Empty(DonorBrushGrouper.Group(rows));
    }

    [Fact]
    public void RejectsOverGroupingWhenEdgeHeightsDisagree()
    {
        var rows = new[]
        {
            Unique(0, Anchors(10, 20, 30, 40, 25), dcx: 0),
            // NW/SW do not match the left row's NE/SE, so the pair is not adjacent.
            Unique(1, Anchors(99, 50, 98, 60, 35), dcx: 1),
        };

        Assert.Empty(DonorBrushGrouper.Group(rows));
    }

    [Fact]
    public void DisambiguatesAmbiguousRowWhoseCandidateMatchesAdjacentBrush()
    {
        var rows = new[]
        {
            Unique(0, Anchors(10, 20, 30, 40, 25), dcx: 0),
            Unique(1, Anchors(20, 50, 40, 60, 35), dcx: 1),
            Row("0_0", 2, 0, null, null, null, null, null, null, null, "ambiguous",
                Anchors(50, 70, 60, 80, 45),
                new[] { new CellCandidate("Donor", 50, 80, DonorDihedralTransform.Identity, 0.1f, 1f, 0f) }),
        };

        var brush = Assert.Single(DonorBrushGrouper.Group(rows));
        Assert.Equal(new[] { 0, 1, 2 }, brush.Members);
    }

    [Fact]
    public void GroupingIsDeterministicAcrossTwoCalls()
    {
        var rows = new[]
        {
            Unique(0, Anchors(10, 20, 30, 40, 25), dcx: 0),
            Unique(1, Anchors(20, 50, 40, 60, 35), dcx: 1),
            Row("0_0", 2, 0, null, null, null, null, null, null, null, "ambiguous",
                Anchors(50, 70, 60, 80, 45),
                new[] { new CellCandidate("Donor", 50, 80, DonorDihedralTransform.Identity, 0.1f, 1f, 0f) }),
        };

        byte[] first = JsonSerializer.SerializeToUtf8Bytes(DonorBrushGrouper.Group(rows), Json);
        byte[] second = JsonSerializer.SerializeToUtf8Bytes(DonorBrushGrouper.Group(rows), Json);

        Assert.Equal(first, second);
    }
}
