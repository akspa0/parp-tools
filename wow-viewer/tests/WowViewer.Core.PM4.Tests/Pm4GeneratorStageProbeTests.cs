using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 generator-stage probe. These tests exercise transform
/// inversion, ring matching, controls and empty/missing cases only; they are not evidence of
/// real-file semantics (see the phase receipt).
/// </summary>
public sealed class Pm4GeneratorStageProbeTests
{
    [Fact]
    public void SameModelRingsAcrossPlacementsMatchAndVerdictSupports()
    {
        Vector3[] square = Square(0f, 0f, 4f);
        Pm4GeneratorStageRing[] rings =
        [
            Ring("a.pm4", 0, "world/a.wmo", square),
            Ring("b.pm4", 1, "world/a.wmo", square),
        ];

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(rings, []);

        Pm4GeneratorStageCriterion primary = Criterion(report, "same-model-primary-0.05");
        Assert.Equal(2, primary.Denominator);
        Assert.Equal(2, primary.Matches);
        Assert.Equal(1.0, primary.Rate!.Value, 6);
        Assert.Equal("supports-shared-stage1", primary.Verdict);
        Assert.Equal(1, report.PairComparisons);
        Assert.Equal(2, report.ComparableRings);
    }

    [Fact]
    public void DifferentModelControlSeparatesFromTrueCorrespondence()
    {
        Vector3[] square = Square(0f, 0f, 4f);
        Vector3[] triangle = Triangle(20f, 20f, 6f);
        Pm4GeneratorStageRing[] rings =
        [
            Ring("a.pm4", 0, "world/a.wmo", square),
            Ring("b.pm4", 1, "world/a.wmo", square),
            Ring("c.pm4", 2, "world/b.wmo", triangle),
            Ring("d.pm4", 3, "world/b.wmo", triangle),
        ];

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(rings, []);

        Assert.Equal(1.0, Criterion(report, "same-model-primary-0.05").Rate!.Value, 6);
        Pm4GeneratorStageCriterion cross = Criterion(report, "control-different-model");
        Assert.True(cross.Denominator > 0);
        Assert.Equal(0, cross.Matches);
        Assert.Equal("control-separates", cross.Verdict);
    }

    [Fact]
    public void ShuffledModelControlSeparatesFromTrueCorrespondence()
    {
        Vector3[] squareA = Square(0f, 0f, 4f);
        Vector3[] squareB = Square(40f, 40f, 4f);
        Pm4GeneratorStageRing[] rings =
        [
            Ring("a.pm4", 0, "world/a.wmo", squareA),
            Ring("b.pm4", 1, "world/a.wmo", squareA),
            Ring("c.pm4", 2, "world/b.wmo", squareB),
            Ring("d.pm4", 3, "world/b.wmo", squareB),
        ];

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(rings, []);

        Assert.Equal(1.0, Criterion(report, "same-model-primary-0.05").Rate!.Value, 6);
        Pm4GeneratorStageCriterion shuffled = Criterion(report, "control-shuffled-model");
        Assert.True(shuffled.Denominator > 0);
        Assert.Equal(0, shuffled.Matches);
        Assert.Equal("control-separates", shuffled.Verdict);
    }

    [Fact]
    public void PositiveSelfControlIsExactAtZeroTolerance()
    {
        Pm4GeneratorStageRing[] rings = [Ring("a.pm4", 0, "world/a.wmo", Square(0f, 0f, 4f))];

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(rings, []);

        Pm4GeneratorStageCriterion self = Criterion(report, "control-positive-self");
        Assert.Equal(1, self.Denominator);
        Assert.Equal(1, self.Matches);
        Assert.Equal(1.0, self.Rate!.Value, 6);
        Assert.Equal("control-separates", self.Verdict);
    }

    [Fact]
    public void StrictToleranceRejectsPerturbedCornersThatPrimaryToleranceAccepts()
    {
        Vector3[] baseRing = Square(0f, 0f, 4f);
        Vector3[] perturbed = baseRing.Select(v => v + new Vector3(0.01f, 0f, 0f)).ToArray();
        Pm4GeneratorStageRing[] rings =
        [
            Ring("a.pm4", 0, "world/a.wmo", baseRing),
            Ring("b.pm4", 1, "world/a.wmo", perturbed),
        ];

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(rings, []);

        Assert.Equal(1.0, Criterion(report, "same-model-primary-0.05").Rate!.Value, 6);
        Assert.Equal(0, Criterion(report, "same-model-strict-0.001").Matches);
    }

    [Fact]
    public void RingMatchRequiresCornerCountWindingAndCyclicShift()
    {
        Vector3[] square = Square(0f, 0f, 4f);
        Vector3[] rotatedStart = [square[2], square[3], square[0], square[1]];
        Vector3[] reversed = square.Reverse().ToArray();
        Vector3[] triangle = Triangle(0f, 0f, 4f);

        Assert.True(Pm4GeneratorStageProbe.RingsMatch(square, rotatedStart, 1e-6, out double delta));
        Assert.InRange(delta, 0.0, 1e-6);
        Assert.False(Pm4GeneratorStageProbe.RingsMatch(square, reversed, 1e-6, out _));
        Assert.False(Pm4GeneratorStageProbe.RingsMatch(square, triangle, 1e-6, out _));
        Assert.False(Pm4GeneratorStageProbe.RingsMatch(square, square.Select(v => v + Vector3.One * 0.1f).ToArray(), 1e-6, out _));
    }

    [Fact]
    public void InverseTransformRoundTripsGeneratorPlacement()
    {
        Vector3 position = new(1200f, 900f, 73.25f);
        Vector3 rotation = new(0.03f, -0.02f, 0.35f);
        Vector3 local = new(3.5f, -2.25f, 0.75f);

        // Reproduce Pm4Generator.BuildPlacementTransform (WMO scale = 1) and its world->PM4 step.
        Matrix4x4 forward = Matrix4x4.CreateRotationZ(MathF.PI)
            * Matrix4x4.CreateRotationX(rotation.X)
            * Matrix4x4.CreateRotationY(rotation.Y)
            * Matrix4x4.CreateRotationZ(rotation.Z)
            * Matrix4x4.CreateTranslation(position);
        Vector3 world = Vector3.Transform(local, forward);
        Vector3 pm4Raw = new(Pm4CoordinateService.MapOrigin - world.X, Pm4CoordinateService.MapOrigin - world.Y, world.Z);
        Vector3 placement = Pm4CoordinateService.Pm4LocalToAdtPlacement(pm4Raw);

        Vector3 recovered = Pm4GeneratorStageProbe.ToModelCoordinates(
            placement, position, rotation, Pm4GeneratorStageTransform.Generator);

        // The PM4 raw step subtracts from MapOrigin in float32, so ~0.0005 yd of quantization at
        // map scale is expected; this is the float32 placement precision the upstream claim names.
        Assert.Equal(local.X, recovered.X, 3);
        Assert.Equal(local.Y, recovered.Y, 3);
        Assert.Equal(local.Z, recovered.Z, 3);
        Assert.InRange(Vector3.Distance(local, recovered), 0.0, 0.002);
    }

    [Fact]
    public void EmptyAndSinglePlacementCasesRetainDenominatorsWithoutCrashing()
    {
        Pm4GeneratorStageReport empty = Pm4GeneratorStageProbe.Analyze([], []);
        Assert.Equal(0, empty.MsurPolygons);
        Assert.Equal(0, empty.ComparableRings);
        Assert.Null(Criterion(empty, "same-model-primary-0.05").Rate);
        Assert.Equal("inconclusive", Criterion(empty, "same-model-primary-0.05").Verdict);

        Pm4GeneratorStageRing[] single =
        [
            Ring("a.pm4", 0, "world/a.wmo", Square(0f, 0f, 4f)),
            Ring("b.pm4", 1, "world/b.wmo", Square(20f, 20f, 4f)),
        ];
        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.Analyze(
            single, [], ringsUnmatched: 3, ringsAbsentAdt: 2, ambiguousMatches: 1);

        Assert.Equal(0, report.ComparableRings);
        Assert.Equal(3, report.RingsUnmatched);
        Assert.Equal(2, report.RingsAbsentAdt);
        Assert.Equal(1, report.AmbiguousMatches);
        Assert.Equal(2, report.Residuals.Count);
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        Vector3[] square = Square(0f, 0f, 4f);
        Pm4GeneratorStageRing[] rings =
        [
            Ring("a.pm4", 0, "world/a.wmo", square),
            Ring("b.pm4", 1, "world/a.wmo", square),
            Ring("c.pm4", 2, "world/b.wmo", Triangle(30f, 30f, 5f)),
        ];

        Pm4GeneratorStageReport first = Pm4GeneratorStageProbe.Analyze(rings, []);
        Pm4GeneratorStageReport second = Pm4GeneratorStageProbe.Analyze(rings, []);

        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
        Assert.Contains(Pm4GeneratorStageProbe.ShuffleSeed.ToString(), first.Notes[1], StringComparison.Ordinal);
    }

    private static Pm4GeneratorStageCriterion Criterion(Pm4GeneratorStageReport report, string name)
        => Assert.Single(report.Criteria, c => c.Name == name);

    private static Pm4GeneratorStageRing Ring(
        string fileId, int placementIndex, string modelPath, IReadOnlyList<Vector3> corners)
        => new(fileId, 0, 0, placementIndex, 3, placementIndex, modelPath, placementIndex,
            Vector3.Zero, corners, Pm4GeneratorStageProbe.SignedArea(corners), false);

    private static Vector3[] Square(float x, float y, float size)
        =>
        [
            new(x, y, 10f), new(x + size, y, 10f),
            new(x + size, y + size, 10f), new(x, y + size, 10f),
        ];

    private static Vector3[] Triangle(float x, float y, float size)
        => [new(x, y, 10f), new(x + size, y, 10f), new(x, y + size, 10f)];
}
