using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class WholeTileDonorCopyTests
{
    private const string Alpha053ClientRoot = @"H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft";

    [Theory]
    [InlineData("Alpha053", true)]
    [InlineData("alpha053", true)]
    [InlineData("ALPHA053", true)]
    [InlineData("alpha", true)]
    [InlineData("Alpha", true)]
    [InlineData("StandardLK", false)]
    [InlineData("", false)]
    [InlineData(null, false)]
    public void IsAlpha053_MatchesAlphaFormatsOnly(string? format, bool expected) =>
        Assert.Equal(expected, WholeTileDonorCopyPolicy.IsAlpha053(format));

    [Fact]
    public void EffectiveWholeTileMinScore_UsesLowerThresholdForAlpha053Only()
    {
        Assert.Equal(0.70f, WholeTileDonorCopyPolicy.EffectiveWholeTileMinScore(
            MakeRow(38, 25, MakeCandidate("Alpha053", 0.7056593f)), 0.82f));
        Assert.Equal(0.82f, WholeTileDonorCopyPolicy.EffectiveWholeTileMinScore(
            MakeRow(38, 25, MakeCandidate("StandardLK", 0.95f)), 0.82f));
        Assert.Equal(0.82f, WholeTileDonorCopyPolicy.EffectiveWholeTileMinScore(
            MakeRow(38, 25, null), 0.82f));
        Assert.Equal(0.65f, WholeTileDonorCopyPolicy.EffectiveWholeTileMinScore(
            MakeRow(38, 25, MakeCandidate("Alpha053", 0.7056593f)), 0.82f, 0.65f));
    }

    [Fact]
    public void IsAcceptedWholeTileCopy_RequiresAlpha053CandidateAtOrAboveThreshold()
    {
        Assert.True(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, MakeCandidate("Alpha053", 0.7056593f))));
        Assert.False(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, MakeCandidate("Alpha053", 0.6999999f))));
        Assert.False(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, MakeCandidate("StandardLK", 0.95f))));
        Assert.False(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(MakeRow(38, 25, null)));
        Assert.True(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, MakeCandidate("Alpha053", 0.68f)), 0.65f));
        // Best=null with a qualifying Alpha053 TopCandidates entry (real ek-donors-053.json shape).
        Assert.True(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, null, top: [MakeCandidate("Alpha053", 0.7056593f, "Azeroth", 0, 0)])));
        Assert.False(WholeTileDonorCopyPolicy.IsAcceptedWholeTileCopy(
            MakeRow(38, 25, null, top: [MakeCandidate("StandardLK", 0.95f)])));
    }

    [Fact]
    public void ResolveAcceptedCopies_Selects38_25Azeroth0_0AndOrdersByTileYThenX()
    {
        DonorCandidateMatch azeroth00 = MakeCandidate("Alpha053", 0.7056593f, "Azeroth", 0, 0);
        DonorCandidateMatch alphaHigh = MakeCandidate("Alpha053", 0.91f, "Azeroth", 1, 1);
        DonorCandidateMatch alphaLow = MakeCandidate("Alpha053", 0.69f, "Azeroth", 2, 2);
        DonorCandidateMatch standardHigh = MakeCandidate("StandardLK", 0.95f, "Azeroth", 3, 3);

        DonorMatchManifest manifest = new(
            Version: 2,
            TargetMap: "development",
            CreatedUtc: DateTimeOffset.UtcNow,
            TargetTileCount: 6,
            DonorPoolCount: 1,
            MatchedExactOrHigh: 2,
            MatchedMedium: 0,
            Tiles:
            [
                MakeRow(40, 10, standardHigh),
                MakeRow(38, 25, azeroth00),
                MakeRow(12, 30, alphaHigh),
                MakeRow(10, 30, alphaLow),
                MakeRow(5, 5, null, top: [azeroth00]),
                MakeRow(9, 9, MakeCandidate("Alpha053", 0.88f, "Azeroth", 4, 4),
                    chunkPatches: [new TargetChunkPatchMatchRow(0, 0, 4, false, MakeChunkCandidate(0.95f), [])]),
            ]);

        Dictionary<(int TileX, int TileY), DonorCandidateMatch> copies =
            WholeTileDonorCopyService.ResolveAcceptedCopies(manifest);

        Assert.Equal(4, copies.Count);
        Assert.Equal([(5, 5), (9, 9), (38, 25), (12, 30)], copies.Keys.ToList());
        Assert.Same(azeroth00, copies[(38, 25)]);
        Assert.Same(azeroth00, copies[(5, 5)]);
        Assert.Equal("Azeroth", copies[(38, 25)].DonorMap);
        Assert.Equal(0, copies[(38, 25)].DonorTileX);
        Assert.Equal(0, copies[(38, 25)].DonorTileY);
        Assert.Equal(0.7056593f, copies[(38, 25)].CombinedScore);
    }

    [Fact]
    public void ResolveAcceptedCopies_RealEkDonors053Manifest_Accepts38_25Azeroth0_0()
    {
        string? manifestPath = FindRepoFile("wow-viewer/output/minimap-lab/ek-donors-053.json");
        Assert.NotNull(manifestPath);

        Dictionary<(int TileX, int TileY), DonorCandidateMatch> copies =
            WholeTileDonorCopyService.ResolveAcceptedCopies(manifestPath);

        Assert.True(copies.ContainsKey((38, 25)));
        Assert.Equal("Azeroth", copies[(38, 25)].DonorMap);
        Assert.Equal(0, copies[(38, 25)].DonorTileX);
        Assert.Equal(0, copies[(38, 25)].DonorTileY);
        Assert.True(WholeTileDonorCopyPolicy.IsAlpha053(copies[(38, 25)].DonorFormat));
        Assert.Equal(0.7056593f, copies[(38, 25)].CombinedScore, precision: 5);
    }

    private static string? FindRepoFile(string relativePath)
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, relativePath.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }
        return null;
    }

    [Fact]
    public void ApplyVerbatimHeights_MissingClientRoot_WarnsAndDoesNotThrow()
    {
        DonorCandidateMatch missingRoot = MakeCandidate("Alpha053", 0.75f, "Azeroth", 0, 0)
            with { ClientRoot = @"Z:\nonexistent\0.5.3\client" };
        Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
        {
            [(38, 25)] = new GuidedTileHeight(38, 25, new float[257, 257], GuidedTileTier.GuideOnly, false),
        };
        using StringWriter logOut = new();
        using StringWriter logErr = new();

        int replaced = WholeTileDonorCopyService.ApplyVerbatimHeights(
            fused, new Dictionary<(int TileX, int TileY), DonorCandidateMatch> { [(38, 25)] = missingRoot }, logOut, logErr);

        Assert.Equal(0, replaced);
        Assert.Contains("does not exist", logErr.ToString(), StringComparison.OrdinalIgnoreCase);
        Assert.Contains("replaced=0/1", logOut.ToString(), StringComparison.OrdinalIgnoreCase);
        Assert.Equal(GuidedTileTier.GuideOnly, fused[(38, 25)].Tier);
    }

    [Fact]
    public void ApplyVerbatimHeights_ReplacesFusedHeightWithExactDonorGrid()
    {
        // Session-dependent check: requires the local 0.5.3 client root; skip with a clear reason when absent.
        if (!Directory.Exists(Alpha053ClientRoot))
            return; // Skip: real 0.5.3 client root not available at H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft.

        DonorCandidateMatch azeroth00 = MakeCandidate("Alpha053", 0.7056593f, "Azeroth", 0, 0)
            with { ClientRoot = Alpha053ClientRoot };
        using ViewerClientSession session = new(Alpha053ClientRoot);
        float[,]? expected = DonorClientIndex.LoadDonorHeight257(
            session, azeroth00.DonorMap, azeroth00.DonorFormat, azeroth00.DonorTileX, azeroth00.DonorTileY, DonorDihedralTransform.Identity);
        Assert.NotNull(expected); // 0.5.3 client root present: Azeroth_0_0 donor height grid must be readable.

        float[,] sentinel = new float[257, 257];
        sentinel[0, 0] = -9999f;
        Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
        {
            [(38, 25)] = new GuidedTileHeight(38, 25, sentinel, GuidedTileTier.GuideOnly, false),
        };
        using StringWriter logOut = new();
        using StringWriter logErr = new();

        int replaced = WholeTileDonorCopyService.ApplyVerbatimHeights(
            fused, new Dictionary<(int TileX, int TileY), DonorCandidateMatch> { [(38, 25)] = azeroth00 }, logOut, logErr);

        Assert.Equal(1, replaced);
        Assert.Contains("replaced=1/1", logOut.ToString(), StringComparison.OrdinalIgnoreCase);
        Assert.Equal(GuidedTileTier.DonorAdt, fused[(38, 25)].Tier);
        Assert.True(fused[(38, 25)].Anchored);
        Assert.NotSame(sentinel, fused[(38, 25)].Height257);
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                Assert.Equal(expected[y, x], fused[(38, 25)].Height257[y, x]);
        }
    }

    [Fact]
    public void ComputeWdlZOffset_RemovesPlus50YdDonorOffset_PreservingRelief()
    {
        float[,] donor257 = new float[257, 257];
        short[] wdlOuter = new short[WdlTileSummary.OuterHeightCount];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                float relief = (20 * ((x / 16) % 3)) - (10 * ((y / 16) % 4));
                donor257[y, x] = 100f + relief + 50f; // donor sits +50 yd above WDL datum
            }
        }
        for (int r = 0; r < WdlTileSummary.OuterGridSize; r++)
        {
            for (int c = 0; c < WdlTileSummary.OuterGridSize; c++)
                wdlOuter[(r * WdlTileSummary.OuterGridSize) + c] =
                    (short)MathF.Round(donor257[r * 16, c * 16] - 50f);
        }

        WdlTileSummary wdlTile = new(38, 25, wdlOuter, new short[WdlTileSummary.InnerHeightCount], 0, 200);
        float? dz = WholeTileDonorCopyService.ComputeWdlZOffset(wdlTile, donor257);

        Assert.NotNull(dz);
        Assert.Equal(-50f, dz.Value, precision: 3);
        // Relief is untouched: differences between adjacent vertices remain identical after the shift.
        Assert.Equal(donor257[100, 100] - donor257[100, 99], (donor257[100, 100] + dz.Value) - (donor257[100, 99] + dz.Value), precision: 5);
    }

    [Fact]
    public void ApplyVerbatimHeights_WdlAlignment_RemovesPlus50YdDonorOffset()
    {
        if (!Directory.Exists(Alpha053ClientRoot))
            return; // Skip: real 0.5.3 client root not available.

        DonorCandidateMatch azeroth00 = MakeCandidate("Alpha053", 0.7056593f, "Azeroth", 0, 0)
            with { ClientRoot = Alpha053ClientRoot };
        using ViewerClientSession session = new(Alpha053ClientRoot);
        float[,]? rawDonor = DonorClientIndex.LoadDonorHeight257(
            session, azeroth00.DonorMap, azeroth00.DonorFormat, azeroth00.DonorTileX, azeroth00.DonorTileY, DonorDihedralTransform.Identity);
        Assert.NotNull(rawDonor);

        // Target WDL is exactly 50 yd below the donor datum; dz must be -50 yd.
        short[] wdlOuter = new short[WdlTileSummary.OuterHeightCount];
        for (int r = 0; r < WdlTileSummary.OuterGridSize; r++)
            for (int c = 0; c < WdlTileSummary.OuterGridSize; c++)
                wdlOuter[(r * WdlTileSummary.OuterGridSize) + c] = (short)MathF.Round(rawDonor[r * 16, c * 16] - 50f);
        WdlTileSummary wdlTile = new(38, 25, wdlOuter, new short[WdlTileSummary.InnerHeightCount], 0, 200);
        WdlSummary wdl = BuildWdlSummary(wdlTile);

        Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
        {
            [(38, 25)] = new GuidedTileHeight(38, 25, new float[257, 257], GuidedTileTier.GuideOnly, false),
        };
        using StringWriter logOut = new();
        using StringWriter logErr = new();

        int replaced = WholeTileDonorCopyService.ApplyVerbatimHeights(
            fused, new Dictionary<(int TileX, int TileY), DonorCandidateMatch> { [(38, 25)] = azeroth00 }, logOut, logErr, wdl);

        Assert.Equal(1, replaced);
        float expectedDz = WholeTileDonorCopyService.ComputeWdlZOffset(wdlTile, rawDonor)!.Value;
        Assert.InRange(expectedDz, -50.5f, -49.5f); // +50 yd donor offset removed against WDL
        string log = logOut.ToString();
        Assert.Contains($"dz={expectedDz:+0.000;-0.000;0.000}", log, StringComparison.Ordinal);
        Assert.Contains($"mean|dz|={MathF.Abs(expectedDz):F3}", log, StringComparison.Ordinal);
        Assert.Contains($"max|dz|={MathF.Abs(expectedDz):F3}", log, StringComparison.Ordinal);
        Assert.Contains("WDL Z-alignment", log, StringComparison.Ordinal);
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                Assert.Equal(rawDonor[y, x] + expectedDz, fused[(38, 25)].Height257[y, x], precision: 3);
        }
    }

    private static WdlSummary BuildWdlSummary(WdlTileSummary tile)
    {
        WdlTileSummary?[] grid = new WdlTileSummary?[64 * 64];
        grid[(tile.TileY * 64) + tile.TileX] = tile;
        return new WdlSummary("synthetic.wdl", 1, grid);
    }

    private static DonorCandidateMatch MakeCandidate(
        string format,
        float score,
        string donorMap = "Azeroth",
        int tileX = 0,
        int tileY = 0) =>
        new(
            ClientRoot: Alpha053ClientRoot,
            ClientTag: "World of Warcraft",
            DonorMap: donorMap,
            DonorFormat: format,
            DonorTileX: tileX,
            DonorTileY: tileY,
            Transform: "Identity",
            HeightCorr: 0f,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: 0f,
            CombinedScore: score,
            Confidence: "High");

    private static DonorChunkCandidateMatch MakeChunkCandidate(float score) =>
        new(
            ClientRoot: Alpha053ClientRoot,
            ClientTag: "World of Warcraft",
            DonorMap: "Azeroth",
            DonorFormat: "StandardLK",
            DonorTileX: 0,
            DonorTileY: 0,
            DonorChunkX: 0,
            DonorChunkY: 0,
            SizeChunks: 4,
            Transform: "Identity",
            HeightCorr: 0f,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: 0f,
            CombinedScore: score,
            Confidence: "High");

    private static TargetDonorMatchRow MakeRow(
        int tileX,
        int tileY,
        DonorCandidateMatch? best,
        IReadOnlyList<DonorCandidateMatch>? top = null,
        IReadOnlyList<TargetChunkPatchMatchRow>? chunkPatches = null) =>
        new(
            TileX: tileX,
            TileY: tileY,
            HasTargetWdl: false,
            HasTargetPred: false,
            HasTargetMinimap: true,
            Best: best,
            TopCandidates: top ?? (best is null ? [] : [best]),
            ChunkPatches: chunkPatches);
}
