using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q02 rectangle fit logic and its controls. These tests
/// exercise arithmetic only; they are not evidence of real-file semantics (see the phase receipt).
/// Expectations follow the FETCHED upstream L499-501: a = 209 on (31,38..42), c = 376/534/534/534/440.
/// </summary>
public sealed class Pm4MshdRectangleProbeTests
{
    [Fact]
    public void DocumentedPositiveGroupFitsExactly()
    {
        var report = Pm4MshdRectangleProbe.Analyze(DocumentedGroup());

        Pm4MshdRectangleGroup group = Assert.Single(report.Groups, g => g.B == 974);
        Pm4MshdAxisFit aFit = Assert.IsType<Pm4MshdAxisFit>(group.AFit);
        Pm4MshdAxisFit cFit = Assert.IsType<Pm4MshdAxisFit>(group.CFit);
        Assert.Equal(10, aFit.TileCount);
        Assert.Equal(10, aFit.ExactMatches);
        Assert.Equal(10, cFit.ExactMatches);
        Assert.Equal(1.0, aFit.ExactRate, 6);
        Assert.Equal(1.0, cFit.ExactRate, 6);
        Assert.Equal(0, aFit.MeanAbsError, 6);
        Assert.Equal(0, cFit.MeanAbsError, 6);
        Assert.Equal(1, group.ConnectedComponents);

        Pm4MshdPositiveGroupCheck check = Assert.Single(report.PositiveGroups, g => g.Name == "31_38..31_42");
        Assert.True(check.AllPresent);
        Assert.True(check.BMatches);
        Assert.True(check.AMatches);
        Assert.True(check.CMatches);
        Assert.Equal("209,209,209,209,209", check.FoundA);
        Assert.Equal("376,534,534,534,440", check.FoundC);

        Pm4MshdPositiveGroupCheck single = Assert.Single(report.PositiveGroups, g => g.Name == "30_38");
        Assert.True(single.AMatches);
        Assert.True(single.CMatches);
    }

    [Fact]
    public void FitPredictsPartialOverlapAtRectangleEnds()
    {
        var report = Pm4MshdRectangleProbe.Analyze(DocumentedGroup());
        Pm4MshdRectangleGroup group = Assert.Single(report.Groups, g => g.B == 974);
        Pm4MshdAxisFit aFit = Assert.IsType<Pm4MshdAxisFit>(group.AFit);
        Pm4MshdAxisFit cFit = Assert.IsType<Pm4MshdAxisFit>(group.CFit);

        // A follows the filename's first number (stored y): x=30 full, x=31 partial.
        Assert.Equal(534, aFit.Tiles.Where(t => t.TileIndex == 30).Select(t => t.Predicted).Distinct().Single());
        Assert.Equal(209, aFit.Tiles.Where(t => t.TileIndex == 31).Select(t => t.Predicted).Distinct().Single());
        // C follows the filename's second number (stored x): partial at y=38 and y=42.
        Assert.Equal(376, cFit.Tiles.Where(t => t.TileIndex == 38).Select(t => t.Predicted).Distinct().Single());
        Assert.Equal(534, cFit.Tiles.Where(t => t.TileIndex == 39).Select(t => t.Predicted).Distinct().Single());
        Assert.Equal(534, cFit.Tiles.Where(t => t.TileIndex == 40).Select(t => t.Predicted).Distinct().Single());
        Assert.Equal(534, cFit.Tiles.Where(t => t.TileIndex == 41).Select(t => t.Predicted).Distinct().Single());
        Assert.Equal(440, cFit.Tiles.Where(t => t.TileIndex == 42).Select(t => t.Predicted).Distinct().Single());
        Assert.All(aFit.Tiles.Concat(cFit.Tiles), t => Assert.Equal(0, t.Error, 6));
    }

    [Fact]
    public void ShuffledGroupLabelsReduceFitQuality()
    {
        var report = Pm4MshdRectangleProbe.Analyze(TwoGroups());

        Assert.Equal(1.0, report.ObservedFit.ExactRate, 6);
        Assert.True(report.ShuffledLabelFit.ExactRate < report.ObservedFit.ExactRate,
            $"observed {report.ObservedFit.ExactRate}, shuffled {report.ShuffledLabelFit.ExactRate}");
        Assert.Equal(report.ObservedFit.TileAxisPairs, report.ShuffledLabelFit.TileAxisPairs);
    }

    [Fact]
    public void RandomRectanglePlacementReducesFitQuality()
    {
        var report = Pm4MshdRectangleProbe.Analyze(TwoGroups());

        Assert.Equal(1.0, report.ObservedFit.ExactRate, 6);
        Assert.True(report.RandomRectangleFit.ExactRate < report.ObservedFit.ExactRate,
            $"observed {report.ObservedFit.ExactRate}, random {report.RandomRectangleFit.ExactRate}");
        Assert.Equal(report.ObservedFit.TileAxisPairs, report.RandomRectangleFit.TileAxisPairs);
    }

    [Fact]
    public void ZeroByteFilesAreCountedButExcludedFromGroups()
    {
        var observations = new List<Pm4MshdRectangleObservation>(DocumentedGroup())
        {
            Obs("development_00_00.pm4", 0, 0, 0, 0, 0, zeroByte: true),
            Obs("development_00_01.pm4", 0, 1, 0, 0, 0, zeroByte: true),
        };

        var report = Pm4MshdRectangleProbe.Analyze(observations);

        Assert.Equal(12, report.FilesTotal);
        Assert.Equal(10, report.FilesNonZero);
        Assert.Equal(2, report.FilesZeroByte);
        Assert.Equal(10, report.FilesWithMshd);
        Assert.Equal(10, report.Groups.Sum(g => g.TileCount));
    }

    [Fact]
    public void NoGeometryArmDetectsB1Tiles()
    {
        var observations = new[]
        {
            Obs("development_10_10.pm4", 10, 10, 0, 1, 0, surfaces: 0),
            Obs("development_10_11.pm4", 10, 11, 0, 1, 0, surfaces: 0),
            Obs("development_10_12.pm4", 10, 12, 0, 1, 0, surfaces: 0),
            Obs("development_11_10.pm4", 11, 10, 534, 974, 534, surfaces: 12),
            Obs("development_11_11.pm4", 11, 11, 534, 974, 534, surfaces: 9),
        };

        var report = Pm4MshdRectangleProbe.Analyze(observations);
        Pm4MshdNoGeometryArm arm = report.NoGeometryArm;

        Assert.Equal(3, arm.B1Tiles);
        Assert.Equal(3, arm.B1WithZeroSurfaces);
        Assert.Equal(3, arm.ZeroSurfaceTiles);
        Assert.Equal(3, arm.ZeroSurfaceWithB1);
        Assert.Equal(0, arm.B1WithNonZeroAOrC);
    }

    [Fact]
    public void MsvtSpanArmMeasuresStoredAxisCorrelation()
    {
        var observations = new[]
        {
            Obs("development_20_10.pm4", 20, 10, 100, 7, 50, msvtX: 50, msvtY: 100),
            Obs("development_20_11.pm4", 20, 11, 200, 7, 150, msvtX: 150, msvtY: 200),
            Obs("development_20_12.pm4", 20, 12, 300, 7, 250, msvtX: 250, msvtY: 300),
            Obs("development_20_13.pm4", 20, 13, 400, 7, 350, msvtX: 350, msvtY: 400),
            Obs("development_20_14.pm4", 20, 14, 500, 7, 450, msvtX: 450, msvtY: 500),
        };

        var report = Pm4MshdRectangleProbe.Analyze(observations);

        Pm4MshdCorrelation aY = Assert.Single(report.Correlations,
            c => c.Field == "A" && c.Metric == "MsvtSpanY" && c.Scope == "all");
        Pm4MshdCorrelation cX = Assert.Single(report.Correlations,
            c => c.Field == "C" && c.Metric == "MsvtSpanX" && c.Scope == "all");
        Assert.Equal(1.0, aY.Pearson, 6);
        Assert.Equal(1.0, cX.Pearson, 6);
        Assert.Equal(5, aY.Samples);
    }

    [Fact]
    public void MdbhRivalCorrelationIsMeasured()
    {
        var observations = new[]
        {
            Obs("development_21_10.pm4", 21, 10, 100, 5, 100, mdbh: 1),
            Obs("development_21_11.pm4", 21, 11, 200, 5, 200, mdbh: 2),
            Obs("development_21_12.pm4", 21, 12, 300, 5, 300, mdbh: 3),
            Obs("development_21_13.pm4", 21, 13, 400, 5, 400, mdbh: 4),
        };

        var report = Pm4MshdRectangleProbe.Analyze(observations);

        Pm4MshdCorrelation aMdbh = Assert.Single(report.Correlations,
            c => c.Field == "A" && c.Metric == "MdbhCount" && c.Scope == "all");
        Assert.Equal(1.0, aMdbh.Pearson, 6);
    }

    [Fact]
    public void UnfittableAxesAreExcludedFromAllSummaries()
    {
        var observations = new[]
        {
            Obs("development_30_30.pm4", 30, 30, 534, 974, 534),
        };

        var report = Pm4MshdRectangleProbe.Analyze(observations);

        Assert.Equal(0, report.ObservedFit.FittableAxes);
        Assert.Equal(0, report.ObservedFitNoB1.FittableAxes);
        Assert.Equal(0, report.ShuffledLabelFit.FittableAxes);
        Assert.Equal(0, report.RandomRectangleFit.FittableAxes);
        Assert.Equal(0, report.ObservedFit.TileAxisPairs);
        Assert.Equal(0, report.Groups.Sum(g => (g.AFit is null ? 0 : 1) + (g.CFit is null ? 0 : 1)));
    }

    [Fact]
    public void PositiveGroupCheckReportsMissingTiles()
    {
        var observations = DocumentedGroup().Where(static o => o.TileX == 31).Take(3).ToArray();

        var report = Pm4MshdRectangleProbe.Analyze(observations);
        Pm4MshdPositiveGroupCheck check = Assert.Single(report.PositiveGroups, g => g.Name == "31_38..31_42");

        Assert.False(check.AllPresent);
        Assert.Equal(3, check.FoundTiles);
        Assert.Equal(5, check.ExpectedTiles);
        Assert.False(check.AMatches);
        Assert.False(check.CMatches);
    }

    private static Pm4MshdRectangleObservation[] DocumentedGroup()
        =>
    [
        Obs("development_30_38.pm4", 30, 38, 534, 974, 376),
        Obs("development_30_39.pm4", 30, 39, 534, 974, 534),
        Obs("development_30_40.pm4", 30, 40, 534, 974, 534),
        Obs("development_30_41.pm4", 30, 41, 534, 974, 534),
        Obs("development_30_42.pm4", 30, 42, 534, 974, 440),
        Obs("development_31_38.pm4", 31, 38, 209, 974, 376),
        Obs("development_31_39.pm4", 31, 39, 209, 974, 534),
        Obs("development_31_40.pm4", 31, 40, 209, 974, 534),
        Obs("development_31_41.pm4", 31, 41, 209, 974, 534),
        Obs("development_31_42.pm4", 31, 42, 209, 974, 440),
    ];

    private static Pm4MshdRectangleObservation[] TwoGroups()
        =>
    [
        .. DocumentedGroup(),
        Obs("development_40_48.pm4", 40, 48, 534, 3285, 300),
        Obs("development_40_49.pm4", 40, 49, 534, 3285, 534),
        Obs("development_40_50.pm4", 40, 50, 534, 3285, 534),
        Obs("development_40_51.pm4", 40, 51, 534, 3285, 534),
        Obs("development_40_52.pm4", 40, 52, 534, 3285, 250),
        Obs("development_41_48.pm4", 41, 48, 180, 3285, 300),
        Obs("development_41_49.pm4", 41, 49, 180, 3285, 534),
        Obs("development_41_50.pm4", 41, 50, 180, 3285, 534),
        Obs("development_41_51.pm4", 41, 51, 180, 3285, 534),
        Obs("development_41_52.pm4", 41, 52, 180, 3285, 250),
    ];

    private static Pm4MshdRectangleObservation Obs(
        string id, int x, int y, uint a, uint b, uint c,
        double msvtX = 0, double msvtY = 0, int surfaces = 1, long mdbh = 0,
        bool zeroByte = false, bool hasMshd = true)
        => new(id, x, y, zeroByte ? 0 : 12304, zeroByte, hasMshd, a, b, c,
            msvtX, msvtY, 0, 0, 0, 0, surfaces, mdbh);
}
