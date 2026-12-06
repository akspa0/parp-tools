using System.Text.Json;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q05 <c>MSUR._0x1C</c> probe. These tests exercise arithmetic,
/// matching, counterexample construction and control wiring only; they are not evidence of real-file
/// semantics (see the phase receipt). Expectations follow the fetched upstream L1056/L1086/L1147/L1150.
/// </summary>
public sealed class Pm4MsurPlacementZProbeTests
{
    [Fact]
    public void BitExactMatchAgainstOwnTileAndNeighbour()
    {
        const float z = 100f;
        Pm4MsurZSurface surface = Surface("development_0_0.pm4", 0, 0, 0, 3, z);
        Pm4MsurZPlacement[] placements =
        [
            Placement(0, "0_0", 0, 0, 0, "WMO", z, 1024, 5, 5),
            Placement(1, "1_0", 1, 0, 0, "WMO", z + 50, 1024, 5, 5),
        ];

        Pm4MsurZReport report = Pm4MsurPlacementZProbe.Analyze([surface], placements);

        Pm4MsurZCriterion exact = Criterion(report, "nine-tile-bit-exact");
        Assert.Equal(1, exact.Denominator);
        Assert.Equal(1, exact.Matches);
        Assert.Equal(1.0, exact.Rate!.Value, 6);
        Assert.Equal(0.0, exact.Mae!.Value, 6);
        Assert.Equal("supports-placement-z", exact.Verdict);
        Assert.Equal(1, Criterion(report, "nine-tile-within-0.001").Matches);
    }

    [Fact]
    public void EqualElevationCounterexampleStillTracksModfHeight()
    {
        const float z = 73.25f;
        Pm4MsurZSurface surface = Surface("development_0_0.pm4", 0, 0, 0, 3, z);
        Pm4MsurZPlacement[] placements =
        [
            Placement(0, "0_0", 0, 0, 0, "WMO", z, 1024, 3, 4),
            Placement(1, "0_0", 0, 0, 1, "WMO", z, 1024, 7, 6),
        ];

        Pm4MsurZReport report = Pm4MsurPlacementZProbe.Analyze([surface], placements);

        Pm4MsurZCriterion equal = Criterion(report, "counterexample-equal-elevation-bit-exact");
        Assert.Equal(1, equal.Denominator);
        Assert.Equal(1, equal.Matches);
        Assert.Equal(1.0, equal.Rate!.Value, 6);
        Assert.Equal("supports-placement-z", equal.Verdict);
    }

    [Fact]
    public void ScaledPlacementStillTracksModfHeight()
    {
        const float z = 41.5f;
        Pm4MsurZSurface surface = Surface("development_0_0.pm4", 0, 0, 0, 3, z);
        Pm4MsurZPlacement[] placements =
        [
            Placement(0, "0_0", 0, 0, 0, "WMO", z, 2048, 5, 5),
            Placement(1, "0_0", 0, 0, 1, "M2", z + 10, 1536, 6, 6),
        ];

        Pm4MsurZReport report = Pm4MsurPlacementZProbe.Analyze([surface], placements);

        Pm4MsurZCriterion scaled = Criterion(report, "counterexample-scaled-bit-exact");
        Assert.Equal(1, scaled.Denominator);
        Assert.Equal(1, scaled.Matches);
        Assert.Equal(1.0, scaled.Rate!.Value, 6);
        Assert.Equal("supports-placement-z", scaled.Verdict);
    }

    [Fact]
    public void Bit04Class20FloorMatchesNamedLiquidHeightNotPlacementZ()
    {
        const float liquid = 95.474f;
        Pm4MsurZSurface surface = Surface("development_0_0.pm4", 0, 0, 0, 20, liquid);
        Pm4MsurZPlacement[] placements =
        [
            Placement(0, "0_0", 0, 0, 0, "WMO", 200f, 1024, 5, 5),
        ];

        Pm4MsurZReport report = Pm4MsurPlacementZProbe.Analyze([surface], placements);

        Assert.Equal(0, Criterion(report, "bit04-class20-21-bit-exact").Matches);
        Pm4MsurZCriterion unmatched = Criterion(report, "bit04-unmatched-by-placement");
        Assert.Equal(1, unmatched.Denominator);
        Assert.Equal(1, unmatched.Matches);
        Assert.Equal("supports-liquid", unmatched.Verdict);

        Pm4MsurZCriterion named = Criterion(report, "bit04-named-liquid-canals-95.474");
        Assert.Equal(1, named.Matches);
        Assert.Equal("supports-liquid", named.Verdict);
        Assert.Equal(0, Criterion(report, "bit04-named-liquid-moonwell-94.321").Matches);
    }

    [Fact]
    public void ShuffledAndWrongTileControlsSeparateFromTrueCorrespondence()
    {
        var surfaces = new List<Pm4MsurZSurface>();
        var placements = new List<Pm4MsurZPlacement>();
        for (int i = 0; i < 8; i++)
        {
            float z = 10f + i * 7f;
            surfaces.Add(Surface("development_0_0.pm4", 0, 0, i, 3, z, x: i + 1));
            placements.Add(Placement(i, "0_0", 0, 0, i, "WMO", z, 1024, i + 1, 5));
        }
        // A second tile with a placement inside the same footprint but a different Z makes the
        // wrong-tile control measurable.
        placements.Add(Placement(8, "1_0", 1, 0, 0, "WMO", 999f, 1024, 4, 5));

        Pm4MsurZReport report = Pm4MsurPlacementZProbe.Analyze(surfaces, placements);

        Pm4MsurZCriterion truth = Criterion(report, "nine-tile-bit-exact");
        Assert.Equal(8, truth.Denominator);
        Assert.Equal(8, truth.Matches);

        Pm4MsurZCriterion shuffled = Criterion(report, "control-shuffled-placement-z");
        Assert.Equal("shuffled placement rows (seed 20261206)", shuffled.Control);
        Assert.True(shuffled.Matches < truth.Matches, shuffled.Detail);
        Assert.Equal("control-separates", shuffled.Verdict);

        Pm4MsurZCriterion wrongTile = Criterion(report, "control-wrong-tile");
        Assert.Equal("wrong-tile placements", wrongTile.Control);
        Assert.True(wrongTile.Matches < truth.Matches, wrongTile.Detail);
        Assert.Equal("control-separates", wrongTile.Verdict);
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        Pm4MsurZSurface[] surfaces =
        [
            Surface("development_0_0.pm4", 0, 0, 0, 3, 100f),
            Surface("development_0_0.pm4", 0, 0, 1, 20, 95.474f),
        ];
        Pm4MsurZPlacement[] placements =
        [
            Placement(0, "0_0", 0, 0, 0, "WMO", 100f, 1024, 5, 5),
            Placement(1, "1_0", 1, 0, 0, "WMO", 200f, 1024, 5, 5),
        ];

        Pm4MsurZReport first = Pm4MsurPlacementZProbe.Analyze(surfaces, placements);
        Pm4MsurZReport second = Pm4MsurPlacementZProbe.Analyze(surfaces, placements);

        // Records hold IReadOnlyList/array members, so compare the serialized report — the same
        // byte-stable contract the CLI JSON writer and the harness hash check rely on.
        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
        Assert.Contains(Pm4MsurPlacementZProbe.ShuffleSeed.ToString(), first.Notes[1], StringComparison.Ordinal);
    }

    private static Pm4MsurZCriterion Criterion(Pm4MsurZReport report, string name)
        => Assert.Single(report.Criteria, c => c.Name == name);

    private static Pm4MsurZSurface Surface(
        string fileId, int tileX, int tileY, int index, byte groupKey, float z, double x = 0)
        => new(fileId, tileX, tileY, index, groupKey, BitConverter.SingleToUInt32Bits(z), z,
            x, x + 10, 0, 10);

    private static Pm4MsurZPlacement Placement(
        int index, string tileId, int tileX, int tileY, int row, string kind,
        float z, int scale, double x, double y)
        => new(index, tileId, tileX, tileY, row, kind, (uint)(1000 + row), z, scale, 0, x, y);
}
