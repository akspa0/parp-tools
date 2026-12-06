using System.Globalization;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q02 stored-vs-computed follow-up. These tests exercise
/// arithmetic, control wiring and determinism only; they are not evidence of real-file semantics
/// (see the phase receipt). Expectations follow the FETCHED upstream L499-501.
/// </summary>
public sealed class Pm4MshdRectangleOriginProbeTests
{
    [Fact]
    public void ComputedGeometryYieldsZeroMarginAndBeatsWrongGroup()
    {
        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(ComputedTiles());

        Pm4MshdOriginCriterion criterion = Assert.Single(report.Criteria,
            c => c.Name == "computed-Msvt-matching-axis");
        Assert.Equal("(b) COMPUTED", criterion.Rival);
        Assert.Equal("wrong-group", criterion.Control);
        Assert.Equal(0.0, criterion.Mae!.Value, 6);
        Assert.Equal(1.0, criterion.Pearson!.Value, 6);
        Assert.True(DetailNumber(criterion.Detail, "wrongGroupMae") > criterion.Mae,
            criterion.Detail);
        Assert.Equal("supports-computed", criterion.Verdict);
    }

    [Fact]
    public void UnrelatedGeometryProducesNonZeroMargin()
    {
        Pm4MshdOriginTile[] tiles = ComputedTiles()
            .Select(t => t with
            {
                MsvtMinX = 0, MsvtMaxX = 10, MsvtMinY = 0, MsvtMaxY = 10,
                MsvtCount = 2,
            }).ToArray();

        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(tiles);

        Pm4MshdOriginCriterion criterion = Assert.Single(report.Criteria,
            c => c.Name == "computed-Msvt-matching-axis");
        Assert.True(criterion.Mae > 100, criterion.Detail);
        Assert.NotEqual("supports-computed", criterion.Verdict);
    }

    [Fact]
    public void ShuffledLabelControlIsReportedWithFixedSeed()
    {
        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(ComputedTiles());

        Pm4MshdOriginCriterion criterion = Assert.Single(report.Criteria,
            c => c.Name == "computed-shuffled-labels");
        Assert.Equal("shuffled-labels", criterion.Control);
        Assert.Equal(report.EndpointSamples.Count, criterion.Samples);
        Assert.Contains("true=", criterion.Detail, StringComparison.Ordinal);
        Assert.Contains("shuffled=", criterion.Detail, StringComparison.Ordinal);
        Assert.Contains("Msvt:", criterion.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void NamedCrossAxisPairsAreReconciled()
    {
        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(ComputedTiles());

        foreach ((string field, string metric) in new[]
                 {
                     ("A", "MprlSpanX"), ("C", "MscnSpanY"), ("C", "MsvtSpanY"),
                 })
        {
            Pm4MshdCrossAxisCheck[] checks = report.CrossAxisChecks
                .Where(c => c.Field == field && c.Metric == metric).ToArray();
            Assert.Equal(2, checks.Length);
            Assert.Contains(checks, c => c.Scope == "all");
            Assert.Contains(checks, c => c.Scope == "geometry");
            foreach (Pm4MshdCrossAxisCheck check in checks)
            {
                Assert.Equal(8, check.Samples);
                Assert.InRange(check.OriginalR, -1.0, 1.0);
                Assert.InRange(check.WrongGroupR, -1.0, 1.0);
                Assert.InRange(check.WithinGroupR, -1.0, 1.0);
                Assert.Equal(Math.Abs(check.OriginalR) > 1e-9 && Math.Abs(check.WrongGroupR) >= 0.5 * Math.Abs(check.OriginalR), check.SurvivesWrongGroup);
                Assert.Equal(Math.Abs(check.OriginalR) > 1e-9 && Math.Abs(check.WithinGroupR) >= 0.5 * Math.Abs(check.OriginalR), check.SurvivesWithinGroup);
            }
        }
    }

    [Fact]
    public void PositiveGroupsReproduceUpstreamClaim()
    {
        Pm4MshdOriginTile[] tiles =
        [
            Tile("development_30_38.pm4", 30, 38, 534, 974, 376),
            Tile("development_30_39.pm4", 30, 39, 534, 974, 534),
            Tile("development_30_40.pm4", 30, 40, 534, 974, 534),
            Tile("development_30_41.pm4", 30, 41, 534, 974, 534),
            Tile("development_30_42.pm4", 30, 42, 534, 974, 440),
            Tile("development_31_38.pm4", 31, 38, 209, 974, 376),
            Tile("development_31_39.pm4", 31, 39, 209, 974, 534),
            Tile("development_31_40.pm4", 31, 40, 209, 974, 534),
            Tile("development_31_41.pm4", 31, 41, 209, 974, 534),
            Tile("development_31_42.pm4", 31, 42, 209, 974, 440),
        ];

        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(tiles);

        Pm4MshdPositiveGroupCheck group = Assert.Single(report.PositiveGroups, g => g.Name == "31_38..31_42");
        Assert.True(group.AllPresent);
        Assert.True(group.BMatches);
        Assert.True(group.AMatches);
        Assert.True(group.CMatches);
        Assert.Equal("209,209,209,209,209", group.FoundA);
        Assert.Equal("376,534,534,534,440", group.FoundC);
    }

    [Fact]
    public void SameBComponentsWithDifferentEndpointsAreNotConstant()
    {
        // Two disconnected components share B=5 but carry different endpoint residuals.
        Pm4MshdOriginTile[] tiles =
        [
            Tile("development_10_10.pm4", 10, 10, 100, 5, 100),
            Tile("development_10_11.pm4", 10, 11, 100, 5, 534),
            Tile("development_11_10.pm4", 11, 10, 534, 5, 100),
            Tile("development_11_11.pm4", 11, 11, 534, 5, 534),
            Tile("development_20_20.pm4", 20, 20, 200, 5, 200),
            Tile("development_20_21.pm4", 20, 21, 200, 5, 534),
            Tile("development_21_20.pm4", 21, 20, 534, 5, 200),
            Tile("development_21_21.pm4", 21, 21, 534, 5, 534),
        ];

        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(tiles);

        Pm4MshdConstantBCheck[] checks = report.ConstantBChecks.Where(c => c.B == 5).ToArray();
        Assert.Equal(2, checks.Length);
        Assert.All(checks, check =>
        {
            Assert.Equal(2, check.Components);
            Assert.Equal(1, check.AxesCompared);
            Assert.Equal(0, check.ConstantAxes);
            Assert.Equal(0.0, check.Rate);
        });

        Pm4MshdOriginCriterion criterion = Assert.Single(report.Criteria,
            c => c.Name == "stored-constant-same-b");
        Assert.Equal("refutes-naive-stored", criterion.Verdict);
    }

    [Fact]
    public void StoredRoundnessAndDiscretenessCriteriaAreMeasured()
    {
        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.Analyze(ComputedTiles());

        Pm4MshdOriginCriterion alignment = Assert.Single(report.Criteria,
            c => c.Name == "stored-tile-aligned-endpoints");
        Assert.Equal("(a) STORED", alignment.Rival);
        Assert.Equal(report.EndpointSamples.Count * 2, alignment.Denominator);
        Assert.NotNull(alignment.Rate);
        Assert.NotNull(alignment.Mae);

        Pm4MshdOriginCriterion discrete = Assert.Single(report.Criteria,
            c => c.Name == "stored-discrete-endpoints");
        Assert.Equal(report.EndpointSamples.Count, discrete.Denominator);
        Assert.Contains("distinct-lo-residuals=", discrete.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void ReportIsDeterministic()
    {
        Pm4MshdOriginTile[] tiles = ComputedTiles();
        Pm4MshdOriginReport first = Pm4MshdRectangleOriginProbe.Analyze(tiles);
        Pm4MshdOriginReport second = Pm4MshdRectangleOriginProbe.Analyze(tiles);

        Assert.Equal(first.Criteria.Count, second.Criteria.Count);
        for (int i = 0; i < first.Criteria.Count; i++)
        {
            Assert.Equal(first.Criteria[i].Name, second.Criteria[i].Name);
            Assert.Equal(first.Criteria[i].Mae, second.Criteria[i].Mae);
            Assert.Equal(first.Criteria[i].Detail, second.Criteria[i].Detail);
        }
        Assert.Equal(first.CrossAxisChecks.Count, second.CrossAxisChecks.Count);
        Assert.Equal(first.EndpointSamples.Count, second.EndpointSamples.Count);
    }

    // ── Fixtures ───────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Two 2x2 groups whose fitted endpoints exactly equal their group MSVT extrema on both axes.
    /// Group B=7: lo=5774 (residual 434), hi=6408 (residual 534). Group B=9: lo=11014 (residual
    /// 334), hi=11748 (residual 534). Wrong-group pairing therefore produces a non-zero margin.
    /// </summary>
    private static Pm4MshdOriginTile[] ComputedTiles()
        =>
    [
        Tile("development_10_10.pm4", 10, 10, 100, 7, 100, msvtX0: 5774, msvtX1: 5800, msvtY0: 5774, msvtY1: 5800),
        Tile("development_10_11.pm4", 10, 11, 100, 7, 534, msvtX0: 6300, msvtX1: 6408, msvtY0: 5774, msvtY1: 5800),
        Tile("development_11_10.pm4", 11, 10, 534, 7, 100, msvtX0: 5774, msvtX1: 5800, msvtY0: 6300, msvtY1: 6408),
        Tile("development_11_11.pm4", 11, 11, 534, 7, 534, msvtX0: 6300, msvtX1: 6408, msvtY0: 6300, msvtY1: 6408),
        Tile("development_20_20.pm4", 20, 20, 200, 9, 200, msvtX0: 11014, msvtX1: 11040, msvtY0: 11014, msvtY1: 11040),
        Tile("development_20_21.pm4", 20, 21, 200, 9, 534, msvtX0: 11700, msvtX1: 11748, msvtY0: 11014, msvtY1: 11040),
        Tile("development_21_20.pm4", 21, 20, 534, 9, 200, msvtX0: 11014, msvtX1: 11040, msvtY0: 11700, msvtY1: 11748),
        Tile("development_21_21.pm4", 21, 21, 534, 9, 534, msvtX0: 11700, msvtX1: 11748, msvtY0: 11700, msvtY1: 11748),
    ];

    private static Pm4MshdOriginTile Tile(
        string id, int x, int y, uint a, uint b, uint c,
        double msvtX0 = 0, double msvtX1 = 0, double msvtY0 = 0, double msvtY1 = 0,
        double mscnX0 = 0, double mscnX1 = 0, double mscnY0 = 0, double mscnY1 = 0,
        double mprlX0 = 0, double mprlX1 = 0, double mprlY0 = 0, double mprlY1 = 0)
        => new(id, x, y, a, b, c,
            msvtX1 > msvtX0 ? 2 : 0, msvtX0, msvtX1, msvtY0, msvtY1,
            mscnX1 > mscnX0 ? 2 : 0, mscnX0, mscnX1, mscnY0, mscnY1,
            mprlX1 > mprlX0 ? 2 : 0, mprlX0, mprlX1, mprlY0, mprlY1,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 1);

    private static double DetailNumber(string detail, string key)
    {
        int start = detail.IndexOf(key + "=", StringComparison.Ordinal);
        if (start < 0)
            return double.NaN;
        start += key.Length + 1;
        int end = detail.IndexOf(';', start);
        if (end < 0)
            end = detail.Length;
        return double.Parse(detail[start..end], CultureInfo.InvariantCulture);
    }
}
