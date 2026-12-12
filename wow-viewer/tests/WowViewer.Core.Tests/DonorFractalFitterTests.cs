using System.Reflection;
using System.Runtime.InteropServices;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 315 T025: the P7 fractal fitter is deterministic, threshold-gated and heights-only. These
/// tests drive the fitter with synthetic anchor fields so no MPQ, ADT or minimap file is required.
/// </summary>
public sealed class DonorFractalFitterTests
{
    private const int FieldSize = DonorFractalFitter.FieldSize;
    private static readonly FractalRegion Region = FractalRegion.SingleTile("development", 32, 24);

    private static float[] Plane(float baseHeight, float slopeX, float slopeY)
    {
        var field = new float[FieldSize * FieldSize];
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
            field[(y * FieldSize) + x] = baseHeight + (slopeX * x) + (slopeY * y);
        return field;
    }

    private static float[] CurvedSurface(float baseHeight, float amplitude)
    {
        var field = new float[FieldSize * FieldSize];
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
        {
            float u = x / (float)(FieldSize - 1);
            float v = y / (float)(FieldSize - 1);
            field[(y * FieldSize) + x] =
                baseHeight + (amplitude * MathF.Sin(2f * MathF.PI * u) * MathF.Sin(2f * MathF.PI * v));
        }

        return field;
    }

    private static float[] Checkerboard(float low, float high)
    {
        var field = new float[FieldSize * FieldSize];
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
            field[(y * FieldSize) + x] = ((x + y) & 1) == 0 ? high : low;
        return field;
    }

    private static byte[] Bytes(float[] field) =>
        MemoryMarshal.AsBytes(field.AsSpan()).ToArray();

    [Fact]
    public void AnalyticPlaneReconstructsWithNearZeroMae()
    {
        float[] target = Plane(100f, 0.5f, 0.25f);

        var candidates = DonorFractalFitter.Fit(Region, target, null, seed: 7, thresholdMaeYd: 0.5f);
        var best = DonorFractalFitter.Best(candidates);

        Assert.NotNull(best);
        Assert.True(best!.ReconstructionMaeYd < 0.01f,
            $"plane reconstruction MAE was {best.ReconstructionMaeYd} yd");
        Assert.Equal("candidate", best.Status);
        Assert.False(best.MinimapAvailable);
        Assert.Null(best.MinimapMaeYd);
    }

    [Fact]
    public void CurvatureCaseProducesBoundedDeterministicFit()
    {
        float[] target = CurvedSurface(100f, 20f);

        var first = DonorFractalFitter.Fit(Region, target, null, seed: 11, thresholdMaeYd: 15f);
        var second = DonorFractalFitter.Fit(Region, target, null, seed: 11, thresholdMaeYd: 15f);
        var best = DonorFractalFitter.Best(first);

        Assert.NotNull(best);
        Assert.True(best!.ReconstructionMaeYd > 0.1f,
            $"curved surface should not reconstruct exactly, MAE was {best.ReconstructionMaeYd} yd");
        Assert.True(best.ReconstructionMaeYd < 15f,
            $"curved surface MAE was {best.ReconstructionMaeYd} yd");
        Assert.Equal("candidate", best.Status);

        Assert.Equal(first.Count, second.Count);
        for (int i = 0; i < first.Count; i++)
        {
            Assert.Equal(first[i].Generator, second[i].Generator);
            Assert.Equal(first[i].Params, second[i].Params);
            Assert.Equal(first[i].ReconstructionMaeYd, second[i].ReconstructionMaeYd);
        }
    }

    [Fact]
    public void CandidateAboveThresholdIsRejectedNotDropped()
    {
        float[] target = Checkerboard(50f, 150f);

        var candidates = DonorFractalFitter.Fit(Region, target, null, seed: 3, thresholdMaeYd: 0.5f);

        int expected = DonorFractalFitter.CandidateParams(FractalGenerator.Fbm).Count
            + DonorFractalFitter.CandidateParams(FractalGenerator.Ridged).Count
            + DonorFractalFitter.CandidateParams(FractalGenerator.DomainWarpFbm).Count;
        Assert.Equal(expected, candidates.Count);
        Assert.All(candidates, candidate => Assert.Equal("rejected", candidate.Status));
        Assert.All(candidates, candidate => Assert.True(candidate.ReconstructionMaeYd > 0.5f));
    }

    [Fact]
    public void SameSeedAndParamsProduceByteIdenticalField()
    {
        var parameters = new FractalParams(4, 2f, 0.5f, 0.35f, 4f);

        foreach (var generator in new[]
                 {
                     FractalGenerator.Fbm, FractalGenerator.Ridged, FractalGenerator.DomainWarpFbm,
                 })
        {
            float[] first = DonorFractalFitter.Generate(generator, seed: 42, parameters);
            float[] second = DonorFractalFitter.Generate(generator, seed: 42, parameters);

            Assert.Equal(FieldSize * FieldSize, first.Length);
            Assert.Equal(Bytes(first), Bytes(second));
            Assert.All(first, value => Assert.InRange(value, 0f, 1f));
        }
    }

    [Fact]
    public void DifferentSeedChangesTheField()
    {
        var parameters = new FractalParams(4, 2f, 0.5f, 0f, 1f);

        float[] first = DonorFractalFitter.Generate(FractalGenerator.Fbm, seed: 1, parameters);
        float[] second = DonorFractalFitter.Generate(FractalGenerator.Fbm, seed: 2, parameters);

        Assert.NotEqual(Bytes(first), Bytes(second));
    }

    [Fact]
    public void MissingMinimapIsRecordedHonestlyAndScoresOnWdlOnly()
    {
        float[] target = Plane(100f, 0.5f, 0.25f);

        var candidates = DonorFractalFitter.Fit(Region, target, null, seed: 5, thresholdMaeYd: 0.5f);

        Assert.All(candidates, candidate =>
        {
            Assert.False(candidate.MinimapAvailable);
            Assert.Null(candidate.MinimapMaeYd);
            Assert.Equal(candidate.WdlMaeYd, candidate.ReconstructionMaeYd);
        });
    }

    [Fact]
    public void MinimapProxyParticipatesInTheBlendedScore()
    {
        float[] target = CurvedSurface(100f, 20f);
        var luminance = new float[DonorFractalFitter.CellCount * DonorFractalFitter.CellCount];
        for (int i = 0; i < luminance.Length; i++)
            luminance[i] = i / (float)(luminance.Length - 1);

        var candidates = DonorFractalFitter.Fit(Region, target, luminance, seed: 5, thresholdMaeYd: 15f);

        Assert.All(candidates, candidate =>
        {
            Assert.True(candidate.MinimapAvailable);
            Assert.NotNull(candidate.MinimapMaeYd);
            float expected = (DonorFractalFitter.WdlWeight * candidate.WdlMaeYd)
                + (DonorFractalFitter.MinimapWeight * candidate.MinimapMaeYd!.Value);
            Assert.Equal(expected, candidate.ReconstructionMaeYd, 4);
        });
    }

    [Fact]
    public void FitterExposesNoAdtWritingApi()
    {
        Type type = typeof(DonorFractalFitter);
        string[] forbiddenTokens = ["write", "save", "apply", "export", "patch", "emit"];

        foreach (MethodInfo method in type.GetMethods(
                     BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly))
        {
            string name = method.Name.ToLowerInvariant();
            Assert.DoesNotContain(forbiddenTokens, token => name.Contains(token, StringComparison.Ordinal));
            Assert.DoesNotContain("Adt", method.ReturnType.Name, StringComparison.OrdinalIgnoreCase);
            foreach (ParameterInfo parameter in method.GetParameters())
                Assert.DoesNotContain("Adt", parameter.ParameterType.Name, StringComparison.OrdinalIgnoreCase);
        }

        foreach (Type nested in type.GetNestedTypes(BindingFlags.Public))
            Assert.DoesNotContain("Adt", nested.Name, StringComparison.OrdinalIgnoreCase);
    }
}
