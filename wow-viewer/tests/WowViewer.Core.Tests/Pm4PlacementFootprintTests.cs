using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.PM4.Footprint;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 US3 M2 footprint and placement-association tests.</summary>
public sealed class Pm4PlacementFootprintTests
{
    [Fact]
    public void ObjectCoveredMaskIsBuiltFromRealPm4()
    {
        string? root = FindRoot();
        if (root is null) return;

        string pm4 = Path.Combine(root, "test_data", "development", "World", "Maps", "development", "development_14_50.pm4");
        if (!File.Exists(pm4)) return;

        var mask = PlacementAlignmentService.BuildObjectCoveredMask(Pm4MprrAnalyzer.ParseFile(pm4));
        int covered = 0;
        for (int y = 0; y < PlacementAlignmentService.GridSize; y++)
            for (int x = 0; x < PlacementAlignmentService.GridSize; x++)
                if (mask[y, x]) covered++;

        Assert.True(covered > 0, "Real PM4 produced no object-covered MPRR cells.");
        Assert.True(covered < PlacementAlignmentService.GridSize * PlacementAlignmentService.GridSize);
    }

    [Fact]
    public void ProjectFootprintCellsFollowsMprrAxisConvention()
    {
        // MPRR cell x runs along world −Y and cell y along world −X, with cell (0,0) at the tile's
        // corner of largest world X and Y (Titi PM4.md §Coordinates). Tile-local (0,0) is the
        // minimum-world corner, so it must project near cell (511, 511); a placement at maximum
        // world X / minimum world Y (local X = TileSpan, Y = 0) must project near cell x≈511, y≈0.
        // The pre-2026-12-06 convention (grid x from local X) failed this test.
        var atMinCorner = new AuthenticatedPlacement(
            "m2-min", new Vector2(0f, 0f), 1f, false, PlacementCase.Isolated);
        IReadOnlyList<(int X, int Y)> minCells =
            PlacementAlignmentService.ProjectFootprintCells(atMinCorner);
        Assert.NotEmpty(minCells);
        Assert.All(minCells, c =>
        {
            Assert.InRange(c.X, 508, 511);
            Assert.InRange(c.Y, 508, 511);
        });

        var atMaxXMinY = new AuthenticatedPlacement(
            "m2-maxx", new Vector2(PlacementAlignmentService.TileSpanYards, 0f), 1f, false,
            PlacementCase.Isolated);
        IReadOnlyList<(int X, int Y)> maxXCells =
            PlacementAlignmentService.ProjectFootprintCells(atMaxXMinY);
        Assert.NotEmpty(maxXCells);
        Assert.All(maxXCells, c =>
        {
            Assert.InRange(c.X, 508, 511);
            Assert.InRange(c.Y, 0, 3);
        });
    }

    [Fact]
    public void CellMetricsUseSeparatePrecisionRecallAndIoU()
    {
        var predicted = new bool[4, 4];
        var actual = new bool[4, 4];
        predicted[0, 0] = predicted[0, 1] = predicted[1, 0] = true;
        actual[0, 0] = actual[0, 1] = actual[1, 0] = actual[2, 2] = true;

        CellMetrics metrics = CellOverlapMetrics.Compute(predicted, actual);
        Assert.Equal(3, metrics.PredictedCells);
        Assert.Equal(4, metrics.ActualCells);
        Assert.Equal(3, metrics.Intersection);
        Assert.Equal(1.0, metrics.Precision, 4);
        Assert.Equal(0.75, metrics.Recall, 4);
        Assert.Equal(0.75, metrics.Overlap, 4);
    }

    [Fact]
    public void InstanceMetricsAndProposalsAccountForAbsentFootprints()
    {
        var mask = new bool[PlacementAlignmentService.GridSize, PlacementAlignmentService.GridSize];
        var placements = new[]
        {
            new AuthenticatedPlacement("m2-1", new Vector2(100, 100), 4f, false, PlacementCase.Isolated),
            new AuthenticatedPlacement("wmo-1", new Vector2(200, 200), 8f, true, PlacementCase.WmoInterior)
        };

        InstanceMetrics metrics = InstanceAssociationMetrics.Compute(placements, mask);
        Assert.Equal(2, metrics.Eligible);
        Assert.Equal(0, metrics.Matched);
        Assert.Equal(2, metrics.Abstained);
        Assert.Equal(1.0, metrics.AbstentionCoverage, 4);

        var proposals = PlacementProposalEvaluator.Evaluate(placements, mask);
        Assert.All(proposals, p => Assert.True(p.Abstained));
        Assert.All(proposals, p => Assert.Null(p.TransformError));
        Assert.All(proposals, p => Assert.Null(p.AssetId));
    }

    [Fact]
    public void RealAdtPlacementsAreAuthenticatedAndStratified()
    {
        string? root = FindRoot();
        if (root is null) return;

        string adt = Path.Combine(root, "test_data", "development", "World", "Maps", "development", "development_14_50_obj0.adt");
        if (!File.Exists(adt)) return;

        var data = LkAdtReader.Read(File.ReadAllBytes(adt), null, null, 50, 14);
        var placements = data.ModelPlacements
            .Select((m, i) => new AuthenticatedPlacement($"m2-{i}", new Vector2(m.Position.X, m.Position.Y), m.Scale, false, PlacementCase.Isolated))
            .Concat(data.WorldModelPlacements.Select((w, i) => new AuthenticatedPlacement($"wmo-{i}", new Vector2(w.Position.X, w.Position.Y), w.Scale, true, PlacementCase.WmoInterior)))
            .ToArray();

        Assert.NotEmpty(placements);
        var byCase = InstanceAssociationMetrics.ByCase(placements, new bool[PlacementAlignmentService.GridSize, PlacementAlignmentService.GridSize]);
        Assert.True(byCase.ContainsKey(PlacementCase.Isolated) || byCase.ContainsKey(PlacementCase.WmoInterior));
        Assert.All(byCase.Values, m => Assert.Equal(m.Eligible, m.Matched + m.Abstained));
    }

    private static string? FindRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx"))) return current.FullName;
            current = current.Parent;
        }
        return null;
    }
}
