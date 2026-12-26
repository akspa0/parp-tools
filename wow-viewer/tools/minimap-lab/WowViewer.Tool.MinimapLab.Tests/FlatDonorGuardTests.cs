using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Regression coverage for the flat-donor guard: blank/flat donors and visual-only
/// matches must never claim Exact/High confidence or enter the donor manifest.
/// </summary>
public sealed class FlatDonorGuardTests
{
    [Fact]
    public void BlankFlatDonor_NeverScoresExact_AgainstBlankOrReliefTarget()
    {
        float[] flatOuter = new float[DonorClientIndex.OuterHeightCount];
        Array.Fill(flatOuter, 100f);
        byte[] flatThumb = new byte[DonorClientIndex.ThumbRgbByteCount];
        Array.Fill(flatThumb, (byte)128);

        DonorTileDescriptor flatDonor = MakeDonor("FlatMap", flatOuter, flatThumb);
        float[] reliefOuter = BuildReliefOuter17();
        byte[] reliefThumb = BuildReliefThumb32();

        // Blank target + blank donor: target has no signal, so no row is emitted at all.
        DonorMatchManifest blankManifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [flatDonor],
            [new TargetTileSignals(10, 10, TargetWdl17: flatOuter, TargetMinimap32Rgb: flatThumb)]);
        Assert.Empty(blankManifest.Tiles);

        // Relief target + blank donor: donor is rejected by the flat-donor guard.
        DonorMatchManifest reliefManifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [flatDonor],
            [new TargetTileSignals(10, 10, TargetWdl17: reliefOuter, TargetMinimap32Rgb: reliefThumb)]);
        TargetDonorMatchRow row = Assert.Single(reliefManifest.Tiles);
        Assert.Null(row.Best);
        Assert.Empty(row.TopCandidates);
        Assert.DoesNotContain(row.TopCandidates, c => c.Confidence is "Exact" or "High");
    }

    [Fact]
    public void VisualOnlyDonor_RejectedWhenTargetHasHeightSignal()
    {
        float[] reliefOuter = BuildReliefOuter17();
        byte[] reliefThumb = BuildReliefThumb32();
        DonorTileDescriptor visualOnlyDonor = MakeDonor("VisualOnly", outer17: null, reliefThumb);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [visualOnlyDonor],
            [new TargetTileSignals(10, 10, TargetWdl17: reliefOuter, TargetMinimap32Rgb: reliefThumb)]);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.Null(row.Best);
        Assert.Empty(row.TopCandidates);
    }

    [Fact]
    public void VisualOnlyMatch_OnVisualOnlyTarget_CappedAtMediumNeverExact()
    {
        byte[] reliefThumb = BuildReliefThumb32();
        DonorTileDescriptor visualOnlyDonor = MakeDonor("VisualOnly", outer17: null, reliefThumb);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [visualOnlyDonor],
            [new TargetTileSignals(10, 10, TargetMinimap32Rgb: reliefThumb)]);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.NotNull(row.Best);
        Assert.Equal("Medium", row.Best.Confidence);
        Assert.True(row.Best.CombinedScore < 0.82f, $"Visual-only score must stay below High threshold, got {row.Best.CombinedScore}");
        Assert.All(row.TopCandidates, c => Assert.Equal("Medium", c.Confidence));
    }

    [Fact]
    public void NegativeHeightCorrelation_RejectedWhenHeightComparable()
    {
        float[] reliefOuter = BuildReliefOuter17();
        float[] invertedOuter = new float[reliefOuter.Length];
        float mean = reliefOuter.Average();
        for (int i = 0; i < reliefOuter.Length; i++)
            invertedOuter[i] = (2f * mean) - reliefOuter[i];

        byte[] reliefThumb = BuildReliefThumb32();
        DonorTileDescriptor invertedDonor = MakeDonor("Inverted", invertedOuter, reliefThumb);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [invertedDonor],
            [new TargetTileSignals(10, 10, TargetWdl17: reliefOuter, TargetMinimap32Rgb: reliefThumb)],
            allowD4Rotations: false);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.Null(row.Best);
        Assert.Empty(row.TopCandidates);
    }

    [Fact]
    public void FlatDonorExcludedFromManifest_EvenWhenReliefDonorPresent()
    {
        float[] reliefOuter = BuildReliefOuter17();
        byte[] reliefThumb = BuildReliefThumb32();
        float[] flatOuter = new float[reliefOuter.Length];
        Array.Fill(flatOuter, 100f);
        byte[] flatThumb = new byte[DonorClientIndex.ThumbRgbByteCount];
        Array.Fill(flatThumb, (byte)128);

        DonorTileDescriptor flatDonor = MakeDonor("FlatMap", flatOuter, flatThumb);
        DonorTileDescriptor goodDonor = MakeDonor("GoodMap", reliefOuter, reliefThumb);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [flatDonor, goodDonor],
            [new TargetTileSignals(10, 10, TargetWdl17: reliefOuter, TargetMinimap32Rgb: reliefThumb)]);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.NotNull(row.Best);
        Assert.Equal("GoodMap", row.Best.DonorMap);
        Assert.Equal("Exact", row.Best.Confidence);
        Assert.DoesNotContain(row.TopCandidates, c => c.DonorMap == "FlatMap");
    }

    private static DonorTileDescriptor MakeDonor(string mapName, float[]? outer17, byte[]? thumb32)
    {
        float mean = 0f;
        float std = 0f;
        if (outer17 is not null)
            DonorClientIndex.ComputeHeightStats(outer17, out mean, out std);
        float lumaStd = thumb32 is not null ? DonorClientIndex.ComputeThumbLumaStd(thumb32) : 0f;
        return new DonorTileDescriptor(
            ClientRoot: "synthetic/client",
            ClientTag: "synthetic",
            MapName: mapName,
            Format: nameof(ClientMapFormat.StandardLK),
            TileX: 0,
            TileY: 0,
            Outer17: outer17,
            HeightStd: std,
            HeightMean: mean,
            MinimapThumb32Rgb: thumb32,
            MinimapLumaStd: lumaStd);
    }

    private static float[] BuildReliefOuter17()
    {
        float[] grid = new float[DonorClientIndex.OuterHeightCount];
        for (int y = 0; y < DonorClientIndex.OuterGridSize; y++)
            for (int x = 0; x < DonorClientIndex.OuterGridSize; x++)
                grid[(y * DonorClientIndex.OuterGridSize) + x] =
                    50f + (12f * MathF.Sin(x * 0.7f)) + (9f * MathF.Cos(y * 0.9f)) + (x * 1.3f);
        return grid;
    }

    private static byte[] BuildReliefThumb32()
    {
        byte[] rgb = new byte[DonorClientIndex.ThumbRgbByteCount];
        for (int y = 0; y < DonorClientIndex.ThumbSize; y++)
            for (int x = 0; x < DonorClientIndex.ThumbSize; x++)
            {
                int off = ((y * DonorClientIndex.ThumbSize) + x) * 3;
                rgb[off + 0] = (byte)Math.Clamp(80 + (x * 4), 0, 255);
                rgb[off + 1] = (byte)Math.Clamp(60 + (y * 5), 0, 255);
                rgb[off + 2] = (byte)Math.Clamp(40 + ((x + y) * 3), 0, 255);
            }
        return rgb;
    }
}
