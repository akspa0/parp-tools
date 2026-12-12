using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Determinism contract for the 315 match ledger. T007 will add Z-scale fit tests here; this slice
/// only fixes the byte-identical two-run serialization rule (same contract as the T014a ledger).
/// </summary>
public sealed class DonorBrushMatcherTests
{
    private static readonly JsonSerializerOptions LedgerJson = new(JsonSerializerDefaults.Web);

    // SortedDictionary with an ordinal comparer is an ordered dictionary: key order is guaranteed,
    // and no row carries a timestamp, so two serializations of unchanged input are byte-identical.
    private static IReadOnlyList<SortedDictionary<string, object?>> RepresentativeLedgerRows()
    {
        var rows = new List<SortedDictionary<string, object?>>();
        foreach (var (target, donorMap, transform) in new[]
        {
            ("0_0", "EasternKingdom", "flipx"),
            ("1_0", "Kalimdor", "identity"),
        })
        {
            rows.Add(new SortedDictionary<string, object?>(StringComparer.Ordinal)
            {
                ["target"] = target,
                ["chunkX"] = 3,
                ["chunkY"] = 11,
                ["donorMap"] = donorMap,
                ["donorTile"] = "12_7",
                ["donorChunkX"] = 5,
                ["donorChunkY"] = 2,
                ["transform"] = transform,
                ["zScale"] = 2.0f,
                ["zOffset"] = 1.5f,
                ["heightMaeYd"] = 0.25f,
                ["status"] = "unique",
            });
        }
        return rows;
    }

    private static byte[] SerializeLedger() =>
        JsonSerializer.SerializeToUtf8Bytes(RepresentativeLedgerRows(), LedgerJson);

    [Fact]
    public void LedgerSerializationIsByteIdenticalAcrossTwoRuns()
    {
        Assert.Equal(SerializeLedger(), SerializeLedger());
    }

    [Fact]
    public void FitZScaleRecoversExactScaleAndOffset()
    {
        ReadOnlySpan<short> donor = [10, 20, 30, 40, 25];
        ReadOnlySpan<short> target = [25, 45, 65, 85, 55]; // 2 * donor + 5

        var fit = DonorBrushMatcher.FitZScale(donor, target);

        Assert.NotNull(fit);
        Assert.Equal(2f, fit.Value.ZScale, 4);
        Assert.Equal(5f, fit.Value.ZOffset, 4);
        Assert.Equal(0f, fit.Value.Mae, 4);
    }

    [Fact]
    public void FitZScaleAcceptsScaledMirroredFixture()
    {
        ReadOnlySpan<short> donor = [10, 20, 30, 40, 25];
        // Target = FlipX(donor) * 2 + 5 = (45,25,85,65,55). Scatter the target corners back into
        // donor space with the same D4 mapping the matcher uses before fitting.
        ReadOnlySpan<short> target = [45, 25, 85, 65, 55];
        Span<short> donorSpaceTarget = stackalloc short[5];
        for (int i = 0; i < 4; i++)
        {
            var (x, y) = DonorHeight257Sampler.TransformDensePoint(i % 2, i / 2, DonorDihedralTransform.FlipX, 1);
            donorSpaceTarget[(int)y * 2 + (int)x] = target[i];
        }
        donorSpaceTarget[4] = target[4]; // center is invariant under D4

        var fit = DonorBrushMatcher.FitZScale(donor, donorSpaceTarget);

        Assert.NotNull(fit);
        Assert.Equal(2f, fit.Value.ZScale, 4);
        Assert.Equal(5f, fit.Value.ZOffset, 4);
        Assert.Equal(0f, fit.Value.Mae, 4);
    }

    [Theory]
    [InlineData(0.1f)] // below the 0.25 lower bound
    [InlineData(5f)]   // above the 4.0 upper bound
    public void FitZScaleRejectsOutOfRangeScale(float scale)
    {
        ReadOnlySpan<short> donor = [0, 20, 40, 60, 30];
        ReadOnlySpan<short> target = [
            (short)(scale * donor[0]), (short)(scale * donor[1]), (short)(scale * donor[2]),
            (short)(scale * donor[3]), (short)(scale * donor[4])];

        Assert.Null(DonorBrushMatcher.FitZScale(donor, target));
    }

    [Fact]
    public void FitZScaleRejectsResidualAboveThreshold()
    {
        ReadOnlySpan<short> donor = [10, 20, 30, 40, 25];
        ReadOnlySpan<short> target = [10, 20, 30, 40, 35]; // center off by 10 yd

        Assert.Null(DonorBrushMatcher.FitZScale(donor, target));
    }

    [Fact]
    public void FitZScaleRejectsFlatDonor()
    {
        ReadOnlySpan<short> donor = [10, 10, 10, 10, 10];
        ReadOnlySpan<short> target = [10, 20, 30, 40, 25];

        Assert.Null(DonorBrushMatcher.FitZScale(donor, target));
    }
}
