using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Services;

using Xunit.Abstractions;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class GuidedTerrainFusionTests(ITestOutputHelper output)
{
    private const float TileSize = 533.3333333f;

    [Fact]
    public void ExpandWdlFloat_MatchesOriginalWdlTerrainExpand()
    {
        short[] outerShorts = new short[17 * 17];
        short[] innerShorts = new short[16 * 16];
        float[,] outerFloat = new float[17, 17];
        float[,] innerFloat = new float[16, 16];
        short minH = short.MaxValue;
        short maxH = short.MinValue;

        for (int r = 0; r < 17; r++)
        {
            for (int c = 0; c < 17; c++)
            {
                short val = (short)(Math.Round((r * 7.0) - (c * 4.5) + (18.0 * Math.Sin(r * 0.6) * Math.Cos(c * 0.5))));
                outerShorts[(r * 17) + c] = val;
                outerFloat[r, c] = val;
                minH = short.Min(minH, val);
                maxH = short.Max(maxH, val);
            }
        }

        for (int r = 0; r < 16; r++)
        {
            for (int c = 0; c < 16; c++)
            {
                short val = (short)(Math.Round((r * 7.0) - (c * 4.5) + (12.0 * Math.Cos((r + c) * 0.4)) + 5.0));
                innerShorts[(r * 16) + c] = val;
                innerFloat[r, c] = val;
                minH = short.Min(minH, val);
                maxH = short.Max(maxH, val);
            }
        }

        WdlTileSummary summary = new(10, 12, outerShorts, innerShorts, minH, maxH);
        float[] expectedFlat = OriginalWdlTerrain.Expand(summary);
        float[,] actual = GuidedTerrainFusionService.ExpandWdlFloat(outerFloat, innerFloat);

        float maxDiff = 0f;
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                float diff = MathF.Abs(actual[y, x] - expectedFlat[(y * 257) + x]);
                if (diff > maxDiff)
                    maxDiff = diff;
            }
        }

        Assert.InRange(maxDiff, 0f, 1e-4f);
    }

    [Fact]
    public void Tier2_WdlPlusMinimap_PreservesExactWdlVertices_HighFreqDetail_AndFlatOcean()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Tile (10, 10): hilly WDL with range > 30 yd
            short[] hillOuter = new short[17 * 17];
            short[] hillInner = new short[16 * 16];
            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    hillOuter[(r * 17) + c] = (short)(20 + (r * 3) + (c * 2));
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    hillInner[(r * 16) + c] = (short)(22 + (r * 3) + (c * 2));

            // Tile (20, 20): completely flat ocean at Z = 0
            short[] oceanOuter = new short[17 * 17];
            short[] oceanInner = new short[16 * 16];

            WdlWriter.Write(
                Path.Combine(guideDir, "testmap.wdl"),
                [
                    new WdlHeightTile(10, 10, hillOuter, hillInner),
                    new WdlHeightTile(20, 20, oceanOuter, oceanInner),
                ]);

            // Predicted heights: arbitrary DC (+500) + strong high-frequency bumps between WDL vertices
            float[,] hillPred = new float[257, 257];
            float[,] oceanPred = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    // High-frequency wave peaking between the 16-pixel WDL outer & 8-pixel inner vertices
                    float hiFreq = 6.0f * MathF.Sin(MathF.PI * x / 8f) * MathF.Sin(MathF.PI * y / 8f);
                    hillPred[y, x] = 500f + (0.2f * y) + hiFreq;
                    oceanPred[y, x] = 3.5f * MathF.Sin(x * 0.25f) * MathF.Cos(y * 0.25f);
                }
            }

            Dictionary<(int, int), float[,]> preds = new()
            {
                [(10, 10)] = hillPred,
                [(20, 20)] = oceanPred,
            };

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "testmap",
                    ExplicitHeightScale: 1.0f,
                    DetailWeight: 1.0f));

            Assert.Equal(2, result.WdlPlusMinimapCount);
            Assert.Equal(2, result.Tiles.Count);

            // Check hilly tile (10, 10)
            GuidedTileHeight hillOut = result.Tiles[(10, 10)];
            Assert.Equal(GuidedTileTier.WdlPlusMinimap, hillOut.Tier);
            Assert.True(hillOut.Anchored);

            // Tracks WDL macro heights closely (eliminating arbitrary +500 pred DC) while remaining C1 smooth
            float maxOuterErr = 0f;
            double sumOuterErr = 0.0;
            for (int r = 0; r < 17; r++)
            {
                for (int c = 0; c < 17; c++)
                {
                    float expected = hillOuter[(r * 17) + c];
                    float err = MathF.Abs(hillOut.Height257[r * 16, c * 16] - expected);
                    if (err > maxOuterErr) maxOuterErr = err;
                    sumOuterErr += err;
                }
            }

            double meanOuterErr = sumOuterErr / (17 * 17);
            Assert.True(meanOuterErr < 1.5, $"Expected mean WDL outer error < 1.5 yd, got {meanOuterErr:F3}");
            Assert.True(maxOuterErr < 5.0f, $"Expected max WDL outer error < 5.0 yd, got {maxOuterErr:F3}");

            double sumInnerErr = 0.0;
            for (int r = 0; r < 16; r++)
            {
                for (int c = 0; c < 16; c++)
                {
                    float expected = hillInner[(r * 16) + c];
                    sumInnerErr += MathF.Abs(hillOut.Height257[(r * 16) + 8, (c * 16) + 8] - expected);
                }
            }

            double meanInnerErr = sumInnerErr / (16 * 16);
            Assert.True(meanInnerErr < 1.5, $"Expected mean WDL inner error < 1.5 yd, got {meanInnerErr:F3}");

            // Non-zero high-frequency detail preserved between WDL vertices (e.g. at (4, 4))
            WdlSummary wdlRead = WdlSummaryReader.Read(Path.Combine(guideDir, "testmap.wdl"));
            Assert.True(wdlRead.TryGetTile(10, 10, out WdlTileSummary? hillWdlSummary));
            float[,] pureWdl = GuidedTerrainFusionService.ExpandWdlSummary(hillWdlSummary!);
            float maxInteriorDetail = 0f;
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float delta = MathF.Abs(hillOut.Height257[y, x] - pureWdl[y, x]);
                    if (delta > maxInteriorDetail)
                        maxInteriorDetail = delta;
                }
            }

            Assert.True(maxInteriorDetail > 3.0f, $"Expected preserved high-frequency minimap detail > 3 yd, got {maxInteriorDetail:F3}");

            // Check flat ocean tile (20, 20): completely flat
            GuidedTileHeight oceanOut = result.Tiles[(20, 20)];
            Assert.Equal(GuidedTileTier.WdlPlusMinimap, oceanOut.Tier);
            float maxOceanAbs = 0f;
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    maxOceanAbs = MathF.Max(maxOceanAbs, MathF.Abs(oceanOut.Height257[y, x]));

            Assert.InRange(maxOceanAbs, 0f, 1e-4f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MultiAnchorStitch_AndCoonsBridge_BridgesGapSmoothlyAndWatertight()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Anchored west tile (10, 10) at Z = +100, anchored east tile (12, 10) at Z = +20
            WdlWriter.Write(
                Path.Combine(guideDir, "bridge.wdl"),
                [
                    CreateConstantWdlTile(10, 10, 100),
                    CreateConstantWdlTile(12, 10, 20),
                ]);

            // Unanchored middle tile (11, 10) at Z = 0 with a localized +15 yd Gaussian bump at center (128, 128)
            float[,] middlePred = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float dx = (x - 128f) / 24f;
                    float dy = (y - 128f) / 24f;
                    middlePred[y, x] = 15.0f * MathF.Exp(-0.5f * ((dx * dx) + (dy * dy)));
                }
            }

            Dictionary<(int, int), float[,]> preds = new()
            {
                [(10, 10)] = CreateConstantGrid(0f),
                [(11, 10)] = middlePred,
                [(12, 10)] = CreateConstantGrid(0f),
            };

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "bridge",
                    ExplicitHeightScale: 1.0f,
                    HarmonicSweeps: 6,
                    SeamBlendWidth: 8));

            Assert.Equal(2, result.WdlPlusMinimapCount);
            Assert.Equal(1, result.MinimapOnlyCount);
            Assert.Equal(3, result.AnchoredComponentTiles);
            Assert.Equal(0, result.IsolatedComponentTiles);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            float[,] west = result.Tiles[(10, 10)].Height257;
            float[,] mid = result.Tiles[(11, 10)].Height257;
            float[,] east = result.Tiles[(12, 10)].Height257;
            Assert.False(result.Tiles[(11, 10)].Anchored);

            // Exact watertight seams on both borders, anchored near +100 (west) and +20 (east)
            for (int r = 0; r < 257; r++)
            {
                Assert.InRange(MathF.Abs(west[r, 256] - mid[r, 0]), 0f, 1e-4f);
                Assert.InRange(MathF.Abs(mid[r, 256] - east[r, 0]), 0f, 1e-4f);
            }

            Assert.InRange(west[0, 128], 98f, 102f);
            Assert.InRange(east[0, 128], 18f, 22f);

            // Smooth monotonic macro ramp along edge y=0 (where bump is ~0): ~100 -> ~80 -> ~60 -> ~40 -> ~20
            Assert.InRange(mid[0, 64], 72f, 88f);
            Assert.InRange(mid[0, 128], 56f, 64f);
            Assert.InRange(mid[0, 192], 32f, 48f);
            Assert.True(mid[0, 0] > mid[0, 64] && mid[0, 64] > mid[0, 128] && mid[0, 128] > mid[0, 192] && mid[0, 192] > mid[0, 256]);

            // Interior bump at (128, 128) preserved (~60 + 15 = 75)
            float centerBumpHeight = mid[128, 128] - mid[0, 128];
            Assert.InRange(centerBumpHeight, 12.5f, 17.5f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void IsolatedMinimapOnlyIsland_ZeroAnchors_PinsFifthPercentileNearZero()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "empty_guide");
            Directory.CreateDirectory(guideDir);

            // Two adjacent minimap-only tiles with large arbitrary offsets (+250 and +180)
            float[,] tileA = new float[257, 257];
            float[,] tileB = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    tileA[y, x] = 250f + (0.1f * y) + (0.05f * x);
                    tileB[y, x] = 180f + (0.1f * y) + (0.05f * x);
                }
            }

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]>
                {
                    [(30, 30)] = tileA,
                    [(31, 30)] = tileB,
                },
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "island",
                    ExplicitHeightScale: 1.0f));

            Assert.Equal(2, result.MinimapOnlyCount);
            Assert.Equal(0, result.AnchoredComponentTiles);
            Assert.Equal(2, result.IsolatedComponentTiles);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            List<float> allSamples = new(2 * 257 * 257);
            foreach (GuidedTileHeight tile in result.Tiles.Values)
            {
                for (int y = 0; y < 257; y++)
                    for (int x = 0; x < 257; x++)
                        allSamples.Add(tile.Height257[y, x]);
            }

            allSamples.Sort();
            float p05 = allSamples[(int)MathF.Floor(0.05f * (allSamples.Count - 1))];
            Assert.InRange(MathF.Abs(p05), 0f, 0.5f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier3_Pm4PlusMinimap_AnchorsToMprl_BoostsSteepCells_AndConstrainsLiquidBed()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "pm4_guide");
            Directory.CreateDirectory(guideDir);

            const int tx = 15;
            const int ty = 15;

            // Build synthetic PM4 with:
            // - MPRR steep leaf (0x05) over cells [64..191, 64..191] -> dense [32..95, 32..95]
            // - MPRR liquid leaf (0x09) over cells [256..383, 256..383] -> dense [128..191, 128..191], liquid Z = 100 yd (400 qyd)
            // - MPRL interior contacts near dense (64, 64) at worldZ = 105.0 yd
            List<Pm4GenerationMprr> mprrWords = [];
            AppendMprrLeaf(mprrWords, typeFlags: 0x05, liquidQuarterYards: unchecked((short)0xFFFF), minX: 64, minY: 64, maxX: 191, maxY: 191);
            AppendMprrLeaf(mprrWords, typeFlags: 0x09, liquidQuarterYards: 400, minX: 256, minY: 256, maxX: 383, maxY: 383);
            AppendMprrLeaf(mprrWords, typeFlags: 0x03, liquidQuarterYards: unchecked((short)0xFFFF), minX: 0, minY: 0, maxX: 63, maxY: 63);

            ushort tileId = (ushort)((ty << 8) | tx);
            List<Pm4GenerationMprl> mprlEntries =
            [
                CreateMprlEntry(tileId, tx, ty, denseX: 20f, denseY: 20f, worldZ: 105.0f, isInterior: true),
                CreateMprlEntry(tileId, tx, ty, denseX: 24f, denseY: 20f, worldZ: 105.2f, isInterior: true),
                CreateMprlEntry(tileId, tx, ty, denseX: 20f, denseY: 24f, worldZ: 104.8f, isInterior: false),
            ];

            Pm4GenerationData pm4Data = new(
                Version: 12304,
                Mshd: new Pm4GenerationMshd(0, 1, 0, 0, 0, 0, 0, 0),
                Mspv: [],
                Mspi: [],
                Msvt: [],
                Msvi: [],
                Msur: [],
                Mscn: [],
                Mprl: mprlEntries,
                Mprr: mprrWords,
                Mslk: [],
                Mdbh: null,
                Mdbi: [],
                Mdbf: [],
                Mdos: [],
                Mdsf: []);

            File.WriteAllBytes(Path.Combine(guideDir, $"pm4map_{tx:D2}_{ty:D2}.pm4"), Pm4BinaryWriter.Write(pm4Data));

            // Predicted heightmap starting around Z = 0, with a sharp high-freq peak inside steep zone (dense 60, 60)
            // and flat Z = 0 everywhere else (so after +105 shift, liquid zone sits at 105 > 100 - 1.0 and must be pulled down)
            float[,] pred = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    // Sharp peak centered at (60, 60), strictly between WDL 16-px / 8-px vertices so high-pass detail is strongly positive
                    float dx = (x - 60f) / 2.5f;
                    float dy = (y - 60f) / 2.5f;
                    pred[y, x] = 8.0f * MathF.Exp(-0.5f * ((dx * dx) + (dy * dy)));
                }
            }

            Dictionary<(int, int), float[,]> preds = new() { [(tx, ty)] = pred };

            GuidedFusionResult boosted = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "pm4map",
                    ExplicitHeightScale: 1.0f,
                    SteepBoost: 0.5f));

            GuidedFusionResult unboosted = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "pm4map",
                    ExplicitHeightScale: 1.0f,
                    SteepBoost: 0.0f));

            Assert.Equal(1, boosted.Pm4PlusMinimapCount);
            GuidedTileHeight tile = boosted.Tiles[(tx, ty)];
            Assert.Equal(GuidedTileTier.Pm4PlusMinimap, tile.Tier);
            Assert.True(tile.Anchored);

            // 1. Anchored to MPRL ground contact Z ≈ 105 near (20, 20)
            Assert.InRange(tile.Height257[20, 20], 103.5f, 106.5f);

            // 2. Steep ridge peak at (60, 60) is strictly higher with SteepBoost=0.5 vs 0.0
            float boostedPeak = tile.Height257[60, 60];
            float unboostedPeak = unboosted.Tiles[(tx, ty)].Height257[60, 60];
            Assert.True(boostedPeak > unboostedPeak + 1.5f, $"Expected steep boost > 1.5 yd, got boosted={boostedPeak:F3}, unboosted={unboostedPeak:F3}");

            // 3. Liquid cell at dense (160, 160) pulled down from 105 toward 100 - 2.7 = 97.3 (blend 0.5 => ~101.15)
            float liquidBedZ = tile.Height257[160, 160];
            Assert.InRange(liquidBedZ, 97.0f, 102.5f);
            Assert.True(liquidBedZ < tile.Height257[20, 20] - 2.5f, $"Expected liquid bed pulled below land level, got bed={liquidBedZ:F3}, land={tile.Height257[20, 20]:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapBuilderCommand_GuidedEndToEnd_WritesValidAdtsWdtWdlAndJsonReport()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string reportPath = Path.Combine(tempDir, "reports", "guided.json");
            Directory.CreateDirectory(guideDir);

            // 1. Guide real root ADT at (10, 10) with Z = 80 + gentle ramp
            float[,] realAdtHeight = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    realAdtHeight[y, x] = 80f + (0.04f * y) + (0.02f * x);

            WriteSyntheticRootAdt(Path.Combine(guideDir, "devtest_10_10.adt"), "devtest", 10, 10, realAdtHeight);

            // 2. Guide WDL covering (10, 10), (11, 10), and (12, 10)
            WdlHeightTile wdl1010 = WdlWriter.ExtractTileHeightsFromAlpha(realAdtHeight, 10, 10);
            float[,] guide1110 = new float[257, 257];
            float[,] guide1210 = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    guide1110[y, x] = 80f + (0.04f * y) + (0.02f * (256 + x));
                    guide1210[y, x] = 80f + (0.04f * y) + (0.02f * (512 + x));
                }
            }

            WdlWriter.Write(
                Path.Combine(guideDir, "devtest.wdl"),
                [
                    wdl1010,
                    WdlWriter.ExtractTileHeightsFromAlpha(guide1110, 11, 10),
                    WdlWriter.ExtractTileHeightsFromAlpha(guide1210, 12, 10),
                ]);

            // 3. Prediction folders for:
            //    (10, 10): has Real ADT -> Tier 1 (preserved verbatim) + albedo MCCV
            //    (11, 10): has WDL -> Tier 2 (WdlPlusMinimap) + albedo MCCV
            //    (11, 11): no ADT/WDL -> Tier 4 (MinimapOnly), stitched to (11, 10) + albedo MCCV
            //    (12, 10): NO pred folder -> Tier 2b (GuideOnly)
            WritePredTile(Path.Combine(predDir, "10_10"), CreateConstantGrid(999f));
            WritePredTile(Path.Combine(predDir, "11_10"), CreateWaveGrid(0f, 3.0f));
            WritePredTile(Path.Combine(predDir, "11_11"), CreateWaveGrid(10f, 2.0f));

            using StringWriter logOut = new();
            using StringWriter logErr = new();

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "devtest",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Albedo,
                    MccvGain: 1.0f,
                    MccvSharpen: 0.0f,
                    BuildWdl: true,
                    GuideMapDir: guideDir,
                    PreserveRealAdts: true,
                    IncludeGuideOnlyTiles: true,
                    DetailWeight: 1.0f,
                    SteepBoost: 0.35f,
                    ExplicitHeightScale: 1.0f,
                    GuideReportPath: reportPath),
                logOut,
                logErr);

            Assert.NotNull(result.GuidedFusion);
            Assert.Equal(4, result.TilesWritten);
            Assert.Equal(3, result.MccvTilesWritten); // (12, 10) is GuideOnly without pred albedo
            Assert.Equal(1, result.GuidedFusion!.RealAdtCount);
            Assert.Equal(1, result.GuidedFusion.WdlPlusMinimapCount);
            Assert.Equal(1, result.GuidedFusion.GuideOnlyCount);
            Assert.Equal(0, result.GuidedFusion.Pm4PlusMinimapCount);
            Assert.Equal(1, result.GuidedFusion.MinimapOnlyCount);
            Assert.Equal(4, result.GuidedFusion.AnchoredComponentTiles);
            Assert.Equal(0, result.GuidedFusion.IsolatedComponentTiles);
            Assert.InRange(result.GuidedFusion.MaxPostStitchSeamError, 0f, 1e-4f);

            // Verify WDT, WDL, and all 4 ADTs exist and parse cleanly
            Assert.True(File.Exists(result.WdtPath));
            Assert.NotNull(result.WdlPath);
            Assert.True(File.Exists(result.WdlPath!));

            WdlSummary outWdl = WdlSummaryReader.Read(result.WdlPath!);
            Assert.Equal(4, outWdl.TileCount);
            Assert.True(outWdl.TryGetTile(10, 10, out _));
            Assert.True(outWdl.TryGetTile(11, 10, out _));
            Assert.True(outWdl.TryGetTile(12, 10, out _));
            Assert.True(outWdl.TryGetTile(11, 11, out _));

            // Verify Tier 1 Real ADT (10, 10) preserved verbatim MCVT heights (not overwritten by 999f pred!)
            string adt1010Path = Path.Combine(result.MapDirectory, "devtest_10_10.adt");
            string adt1110Path = Path.Combine(result.MapDirectory, "devtest_11_10.adt");
            string adt1111Path = Path.Combine(result.MapDirectory, "devtest_11_11.adt");
            string adt1210Path = Path.Combine(result.MapDirectory, "devtest_12_10.adt");
            Assert.True(File.Exists(adt1010Path));
            Assert.True(File.Exists(adt1110Path));
            Assert.True(File.Exists(adt1111Path));
            Assert.True(File.Exists(adt1210Path));

            LkAdtData outAdt1010 = LkAdtReader.Read(File.ReadAllBytes(adt1010Path), null, null, 10, 10);
            Assert.Equal(256, outAdt1010.Chunks.Count);
            foreach (LkMcnkData chunk in outAdt1010.Chunks)
            {
                Assert.NotNull(chunk.MccvColors);
                for (int i = 0; i < 145; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                    float z = chunk.BaseHeight + chunk.Heights[i];
                    Assert.InRange(MathF.Abs(z - realAdtHeight[sy, sx]), 0f, 1e-3f);
                }
            }

            // Verify watertight seam AND matching normals between (11, 10) bottom edge and (11, 11) top edge
            LkAdtData outAdt1110 = LkAdtReader.Read(File.ReadAllBytes(adt1110Path), null, null, 11, 10);
            LkAdtData outAdt1111 = LkAdtReader.Read(File.ReadAllBytes(adt1111Path), null, null, 11, 11);
            for (int cx = 0; cx < 16; cx++)
            {
                LkMcnkData topChunk = outAdt1110.Chunks[(15 * 16) + cx];
                LkMcnkData botChunk = outAdt1111.Chunks[cx];
                for (int col = 0; col < 9; col++)
                {
                    int idxBottomRow = 136 + col; // row 16 of chunk 15
                    int idxTopRow = col;          // row 0 of chunk 0
                    float zTop = topChunk.BaseHeight + topChunk.Heights[idxBottomRow];
                    float zBot = botChunk.BaseHeight + botChunk.Heights[idxTopRow];
                    Assert.InRange(MathF.Abs(zTop - zBot), 0f, 1e-3f);

                    byte t0 = topChunk.Normals[(idxBottomRow * 3) + 0];
                    byte t1 = topChunk.Normals[(idxBottomRow * 3) + 1];
                    byte t2 = topChunk.Normals[(idxBottomRow * 3) + 2];
                    byte b0 = botChunk.Normals[(idxTopRow * 3) + 0];
                    byte b1 = botChunk.Normals[(idxTopRow * 3) + 1];
                    byte b2 = botChunk.Normals[(idxTopRow * 3) + 2];
                    Assert.True(
                        t0 == b0 && t1 == b1 && t2 == b2,
                        $"Normal mismatch at cx={cx}, col={col} (x={(cx * 16) + (col * 2)}): top=({unchecked((sbyte)t0)},{unchecked((sbyte)t1)},{unchecked((sbyte)t2)}) bot=({unchecked((sbyte)b0)},{unchecked((sbyte)b1)},{unchecked((sbyte)b2)})");
                }
            }

            // Verify JSON report
            Assert.True(File.Exists(reportPath));
            using JsonDocument reportJson = JsonDocument.Parse(File.ReadAllText(reportPath));
            JsonElement root = reportJson.RootElement;
            Assert.Equal("devtest", root.GetProperty("map").GetString());
            Assert.Equal(4, root.GetProperty("tiles_written").GetInt32());
            Assert.Equal(1, root.GetProperty("tier1_real_adt_count").GetInt32());
            Assert.Equal(1, root.GetProperty("tier2_wdl_plus_minimap_count").GetInt32());
            Assert.Equal(1, root.GetProperty("tier2b_guide_only_count").GetInt32());
            Assert.Equal(1, root.GetProperty("tier4_minimap_only_count").GetInt32());
            Assert.True(root.GetProperty("max_post_stitch_seam_error").GetSingle() <= 1e-4f);
            Assert.True(root.TryGetProperty("median_tile_seam_kink", out _));
            Assert.True(root.TryGetProperty("median_chunk_crease_ratio", out _));
            Assert.True(root.TryGetProperty("median_inner_dev_ratio", out _));
            Assert.Equal(2, root.GetProperty("wdl_evaluated_tile_count").GetInt32());
            Assert.True(root.GetProperty("wdl_mean_abs_error_yards").GetSingle() < 2.0f);
            Assert.True(root.TryGetProperty("wdl_p95_abs_error_yards", out _));
            Assert.True(root.TryGetProperty("wdl_max_abs_error_yards", out _));
            Assert.Equal(1.0f, root.GetProperty("options").GetProperty("wdl_trust").GetSingle());
            Assert.Equal(0f, root.GetProperty("max_mccv_seam_diff").GetSingle());
            Assert.Equal(0f, result.MaxMccvSeamDiff);
            Assert.Contains("Guided fusion:", logOut.ToString(), StringComparison.Ordinal);
            Assert.Contains("wdlErr(n=2):", logOut.ToString(), StringComparison.Ordinal);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void UnifiedMultigrid_SmoothTiltedSineHillAcrossTileBorder_EliminatesSeamKinkAndChunkCrease()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Continuous analytic tilted sine hill spanning a 2x2 tile patch (513x513 dense samples = 1066.67 yd).
            const float denseStepYards = TileSize / 256f;
            static float EvalHill(int gx, int gy)
            {
                float wx = gx * denseStepYards;
                float wy = gy * denseStepYards;
                return 40f + (0.04f * wx) + (0.03f * wy)
                    + (35f * MathF.Sin((2f * MathF.PI * gx) / 512f) * MathF.Cos((2f * MathF.PI * gy) / 512f));
            }

            static (float Nx, float Ny, float Nz) EvalHillNormal(int gx, int gy)
            {
                // dh/dx_yd = ny/nz, dh/dy_yd = nx/nz
                float k = (2f * MathF.PI) / (512f * denseStepYards);
                float wx = gx * denseStepYards;
                float wy = gy * denseStepYards;
                float dhDx = 0.04f + (35f * k * MathF.Cos(k * wx) * MathF.Cos(k * wy));
                float dhDy = 0.03f - (35f * k * MathF.Sin(k * wx) * MathF.Sin(k * wy));
                float len = MathF.Sqrt((dhDy * dhDy) + (dhDx * dhDx) + 1f);
                return (dhDy / len, dhDx / len, 1f / len);
            }

            Dictionary<(int, int), float[,]> trueHeights = new();
            Dictionary<(int, int), float[,]> predHeights = new();
            Dictionary<(int, int), float[,,]> predNormals = new();

            for (int dy = 0; dy < 2; dy++)
            {
                for (int dx = 0; dx < 2; dx++)
                {
                    int tx = 10 + dx, ty = 10 + dy;
                    float[,] hTrue = new float[257, 257];
                    float[,] hPred = new float[257, 257];
                    float[,,] nPred = new float[257, 257, 3];
                    float fakeDc = (dx * 45f) - (dy * 30f) + 120f; // arbitrary per-tile DC offset

                    for (int y = 0; y < 257; y++)
                    {
                        int gy = (dy * 256) + y;
                        for (int x = 0; x < 257; x++)
                        {
                            int gx = (dx * 256) + x;
                            float z = EvalHill(gx, gy);
                            hTrue[y, x] = z;
                            hPred[y, x] = z + fakeDc;
                            (float nx, float ny, float nz) = EvalHillNormal(gx, gy);
                            nPred[y, x, 0] = nx;
                            nPred[y, x, 1] = ny;
                            nPred[y, x, 2] = nz;
                        }
                    }

                    trueHeights[(tx, ty)] = hTrue;
                    predHeights[(tx, ty)] = hPred;
                    predNormals[(tx, ty)] = nPred;
                }
            }

            // Provide quantized WDL anchors ONLY on diagonal tiles (10, 10) and (11, 11); (11, 10) and (10, 11) are MinimapOnly.
            WdlWriter.Write(
                Path.Combine(guideDir, "hillmap.wdl"),
                [
                    WdlWriter.ExtractTileHeightsFromAlpha(trueHeights[(10, 10)], 10, 10),
                    WdlWriter.ExtractTileHeightsFromAlpha(trueHeights[(11, 11)], 11, 11),
                ]);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                predHeights,
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "hillmap",
                    ExplicitHeightScale: 1.0f,
                    DetailWeight: 1.0f),
                predictedNormals: predNormals);

            Assert.Equal(4, result.Tiles.Count);
            Assert.Equal(2, result.WdlPlusMinimapCount);
            Assert.Equal(2, result.MinimapOnlyCount);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);
            Assert.True(
                result.MedianTileSeamKink < 0.5f,
                $"Expected continuous cross-tile slope with MedianTileSeamKink < 0.5, got {result.MedianTileSeamKink:F4}");
            Assert.True(
                result.MedianChunkCreaseRatio < 1.3f,
                $"Expected smooth WDL chunk transitions with MedianChunkCreaseRatio < 1.3, got {result.MedianChunkCreaseRatio:F4}");
            output.WriteLine($"TiltedSineHill: seamKink={result.MedianTileSeamKink:F4}, chunkCrease={result.MedianChunkCreaseRatio:F4}, wdlMae={result.WdlMeanAbsErrorYards:F3}, wdlP95={result.WdlP95AbsErrorYards:F3}, wdlMax={result.WdlMaxAbsErrorYards:F3}");

            // Verify overall elevation accuracy across all 4 tiles (including the 2 unanchored MinimapOnly tiles!)
            double sumAbsErr = 0.0;
            int total = 0;
            foreach (((int tx, int ty) coord, GuidedTileHeight tile) in result.Tiles)
            {
                float[,] expected = trueHeights[coord];
                for (int y = 0; y < 257; y += 2)
                {
                    for (int x = 0; x < 257; x += 2)
                    {
                        sumAbsErr += Math.Abs(tile.Height257[y, x] - expected[y, x]);
                        total++;
                    }
                }
            }

            double mae = sumAbsErr / total;
            Assert.True(mae < 2.0, $"Expected continent-wide MAE < 2.0 yd across anchored + unanchored tiles, got {mae:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void DirectGradientInnerDiamonds_LiftsSubCellRidgeCrest_AndPreservesPlanarity()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Constant WDL at Z = 50 on tile (20, 20)
            WdlWriter.Write(Path.Combine(guideDir, "ridge.wdl"), [CreateConstantWdlTile(20, 20, 50)]);

            float[,] predH = CreateConstantGrid(0f);
            float[,,] predN = new float[257, 257, 3];

            // Top half (y <= 128): sub-cell checkerboard ridge crests where outer corners slope sharply uphill toward each cell's inner center
            // Bottom half (y >= 136): pure uniform linear plane (slope sx = 0.25, sy = 0.15)
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float sx, sy;
                    if (y <= 128)
                    {
                        // Within each 2-cell outer period: corners at (4*k, 4*j) slope (+0.5, +0.5),
                        // corners at (4*k+2, 4*j) slope (-0.5, +0.5), etc. -> peaks inside cell (2*k, 2*j)!
                        int cx = (x / 2) & 1;
                        int cy = (y / 2) & 1;
                        sx = cx == 0 ? 0.55f : -0.55f;
                        sy = cy == 0 ? 0.55f : -0.55f;
                    }
                    else
                    {
                        sx = 0.25f;
                        sy = 0.15f;
                    }

                    float len = MathF.Sqrt((sy * sy) + (sx * sx) + 1f);
                    predN[y, x, 0] = sy / len;
                    predN[y, x, 1] = sx / len;
                    predN[y, x, 2] = 1f / len;
                }
            }

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]> { [(20, 20)] = predH },
                new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "ridge",
                    ExplicitHeightScale: 1.0f,
                    DetailWeight: 1.0f),
                predictedNormals: new Dictionary<(int, int), float[,,]> { [(20, 20)] = predN });

            float[,] h = result.Tiles[(20, 20)].Height257;

            // Check a sub-cell ridge crest cell (r=20, c=20) -> outer (40,40),(40,42),(42,40),(42,42), inner (41,41)
            float ridgeAvg4 = 0.25f * (h[40, 40] + h[40, 42] + h[42, 40] + h[42, 42]);
            float ridgeInnerDev = h[41, 41] - ridgeAvg4;
            Assert.True(
                ridgeInnerDev > 0.5f,
                $"Expected sub-cell ridge crest inner diamond elevation > 0.5 yd above outer avg4, got {ridgeInnerDev:F4}");

            // Check linear plane cell in bottom half (r=100, c=60) -> outer (200,120).., inner (201,121)
            float planeAvg4 = 0.25f * (h[200, 120] + h[200, 122] + h[202, 120] + h[202, 122]);
            float planeInnerDev = MathF.Abs(h[201, 121] - planeAvg4);
            Assert.True(
                planeInnerDev < 1e-3f,
                $"Expected zero spurious inner deviation on a linear plane, got {planeInnerDev:F6}");

            Assert.True(result.MedianInnerDevRatio > 0.05f, $"Expected non-zero MedianInnerDevRatio, got {result.MedianInnerDevRatio:F4}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static WdlHeightTile CreateConstantWdlTile(int tx, int ty, short z)
    {
        short[] outer = new short[17 * 17];
        short[] inner = new short[16 * 16];
        Array.Fill(outer, z);
        Array.Fill(inner, z);
        return new WdlHeightTile(tx, ty, outer, inner);
    }

    private static float[,] CreateConstantGrid(float z)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = z;
        return grid;
    }

    private static float[,] CreateWaveGrid(float baseZ, float amp)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = baseZ + (amp * MathF.Sin(MathF.PI * x / 8f) * MathF.Sin(MathF.PI * y / 8f));
        return grid;
    }

    private static void AppendMprrLeaf(
        List<Pm4GenerationMprr> words,
        byte typeFlags,
        short liquidQuarterYards,
        ushort minX,
        ushort minY,
        ushort maxX,
        ushort maxY)
    {
        ushort pair0Low = 0; // firstMprlIndex
        ushort pair0High = (ushort)(typeFlags << 8); // mprlCount=0, type=typeFlags
        ushort pair1Low = unchecked((ushort)liquidQuarterYards);
        ushort pair1High = 0;
        words.Add(new Pm4GenerationMprr(pair0Low, pair0High));
        words.Add(new Pm4GenerationMprr(pair1Low, pair1High));
        words.Add(new Pm4GenerationMprr(minX, minY));
        words.Add(new Pm4GenerationMprr(maxX, maxY));
    }

    [Fact]
    public void GuideOnly_SteepWdlCliff_HasNoLaplacianPointDimplesOrOvershoot()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "cliff_guide");
            Directory.CreateDirectory(guideDir);

            // Replicate a steep GuideOnly WDL cliff like development tile 47_21 (0 yd floor rising to 150 yd plateau)
            short[] outer = new short[17 * 17];
            short[] inner = new short[16 * 16];
            static short CliffZ(float col)
            {
                float t = Math.Clamp((col - 5.5f) / 3.0f, 0f, 1f);
                float smooth = t * t * (3f - (2f * t));
                return (short)MathF.Round(150f * smooth);
            }

            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    outer[(r * 17) + c] = CliffZ(c);
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    inner[(r * 16) + c] = CliffZ(c + 0.5f);

            WdlWriter.Write(Path.Combine(guideDir, "cliffmap.wdl"), [new WdlHeightTile(47, 21, outer, inner)]);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]>(),
                new GuidedFusionOptions(guideDir, "cliffmap", IncludeGuideOnlyTiles: true));

            Assert.Equal(1, result.GuideOnlyCount);
            float[,] h = result.Tiles[(47, 21)].Height257;

            // 1. No Gibbs overshoot outside [0, 150]
            float minH = float.PositiveInfinity, maxH = float.NegativeInfinity;
            for (int r = 0; r <= 128; r++)
                for (int c = 0; c <= 128; c++)
                {
                    float v = h[r * 2, c * 2];
                    if (v < minH) minH = v;
                    if (v > maxH) maxH = v;
                }
            Assert.InRange(minH, -0.5f, 0.5f);
            Assert.InRange(maxH, 149.5f, 150.5f);

            // 2. Measure discrete Laplacian |ΔH| at WDL pin vertices (r%8==0,c%8==0 or r%8==4,c%8==4) vs non-pin neighbors
            // Old sparse point-spring code spiked >10x at WDL pins ("tenderized chicken" dimples); dense smooth prior has ~1x.
            double pinLapSum = 0.0, otherLapSum = 0.0;
            int pinCnt = 0, otherCnt = 0;
            for (int r = 2; r <= 126; r++)
            {
                for (int c = 32; c <= 80; c++) // across the entire cliff face
                {
                    float lap = MathF.Abs(
                        (4f * h[r * 2, c * 2])
                        - h[(r - 1) * 2, c * 2] - h[(r + 1) * 2, c * 2]
                        - h[r * 2, (c - 1) * 2] - h[r * 2, (c + 1) * 2]);
                    bool isWdlPin = ((r % 8 == 0) && (c % 8 == 0)) || ((r % 8 == 4) && (c % 8 == 4));
                    if (isWdlPin) { pinLapSum += lap; pinCnt++; }
                    else { otherLapSum += lap; otherCnt++; }
                }
            }
            double pinMean = pinLapSum / pinCnt;
            double otherMean = otherLapSum / otherCnt;
            double dimpleRatio = pinMean / Math.Max(otherMean, 1e-4);
            output.WriteLine($"GuideOnly_SteepWdlCliff: dimpleRatio={dimpleRatio:F4}, chunkCrease={result.MedianChunkCreaseRatio:F4}, wdlMae={result.WdlMeanAbsErrorYards:F3}, wdlP95={result.WdlP95AbsErrorYards:F3}, wdlMax={result.WdlMaxAbsErrorYards:F3}");
            Assert.InRange(dimpleRatio, 0.0, 1.35);
            Assert.True(result.WdlMeanAbsErrorYards < 1.5f, $"Expected WdlMeanAbsErrorYards < 1.5 yd, got {result.WdlMeanAbsErrorYards:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier1_5_DonorAdt_PreservesRealSculptedInnerRelief_AndBridgesNeighborSeamlessly()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "donor_guide");
            Directory.CreateDirectory(guideDir);

            // Tile (20, 20): real sculpted DonorAdt at Z ≈ +80 with sharp inner-vertex ridge micro-relief
            float[,] donor257 = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                {
                    float baseZ = 80f + (15f * MathF.Sin((x / 256f) * MathF.PI));
                    bool isInner = (x & 1) == 1 && (y & 1) == 1;
                    donor257[y, x] = baseZ + (isInner ? 1.8f : 0f);
                }

            // Tile (21, 20): MinimapOnly neighbor starting near Z = 0
            float[,] pred257 = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    pred257[y, x] = 4f * MathF.Sin((x / 256f) * MathF.PI);

            Dictionary<(int, int), float[,]> preds = new() { [(21, 20)] = pred257 };
            Dictionary<(int, int), GuidedDonorTile> donors = new() { [(20, 20)] = new GuidedDonorTile(donor257, HasTargetWdlAnchor: true) };

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(guideDir, "donormap", ExplicitHeightScale: 1.0f),
                donorTiles: donors);

            Assert.Equal(1, result.DonorAdtCount);
            Assert.Equal(1, result.MinimapOnlyCount);
            Assert.Equal(GuidedTileTier.DonorAdt, result.Tiles[(20, 20)].Tier);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            // Donor tile preserves its real sculpted inner-vertex relief (~1.8 yd above avg4 of outer corners)
            float[,] fusedDonor = result.Tiles[(20, 20)].Height257;
            float avg4 = 0.25f * (fusedDonor[128, 128] + fusedDonor[128, 130] + fusedDonor[130, 128] + fusedDonor[130, 130]);
            Assert.InRange(fusedDonor[129, 129] - avg4, 1.7f, 1.9f);

            // MinimapOnly neighbor (21, 20) seamlessly lifted to Z ≈ 80 along the shared border!
            float[,] fusedNeighbor = result.Tiles[(21, 20)].Height257;
            Assert.InRange(fusedNeighbor[128, 0], 78f, 82f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void WlLiquidBody_GroundsWdlLessTileToExactWorldZ_AndLiftsConnectedIsland()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "wl_guide");
            Directory.CreateDirectory(guideDir);

            WriteSyntheticWlwFile(Path.Combine(guideDir, "lake_25_25.wlw"), tileX: 25, tileY: 25, surfaceZ: 120.0f);

            // Two WDL-less tiles initially at Z = 0: (25, 25) covered by WLW at Z = +120, neighbor (26, 25) minimap-only
            Dictionary<(int, int), float[,]> preds = new()
            {
                [(25, 25)] = CreateConstantGrid(0f),
                [(26, 25)] = CreateConstantGrid(0f),
            };

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(guideDir, "wlmap", ExplicitHeightScale: 1.0f));

            Assert.Equal(1, result.WlFileCount);
            Assert.True(result.WlTileCount >= 1, $"Expected WlTileCount >= 1, got {result.WlTileCount}");
            Assert.True(result.WlGroundedTileCount >= 1, $"Expected WlGroundedTileCount >= 1, got {result.WlGroundedTileCount}");
            Assert.Equal(2, result.AnchoredComponentTiles);
            Assert.Equal(0, result.IsolatedComponentTiles);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            GuidedTileHeight lakeTile = result.Tiles[(25, 25)];
            GuidedTileHeight neighborTile = result.Tiles[(26, 25)];
            Assert.True(lakeTile.Anchored);
            Assert.False(neighborTile.Anchored);

            // Underwater vertices on (25, 25) sit cleanly below 120.0 yd around ~117.3 yd
            for (int y = 32; y <= 224; y += 32)
            {
                for (int x = 32; x <= 224; x += 32)
                {
                    float z = lakeTile.Height257[y, x];
                    Assert.True(z < 120.0f, $"Expected underwater vertex ({x},{y}) below 120.0 yd, got {z:F3}");
                    Assert.InRange(z, 115.5f, 119.0f);
                }
            }

            // Connected minimap-only neighbor (26, 25) is lifted to ~117.3 yd with watertight seam
            Assert.InRange(neighborTile.Height257[128, 0], 115.5f, 119.0f);
            Assert.InRange(neighborTile.Height257[128, 128], 115.5f, 119.0f);
            Assert.InRange(MathF.Abs(lakeTile.Height257[128, 256] - neighborTile.Height257[128, 0]), 0f, 1e-4f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void SubTileDonorPatchMask_PreservesDonorReliefInsidePatch_AndBlendsSmoothlyOutside()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "subtile_donor_guide");
            Directory.CreateDirectory(guideDir);

            // Base tile (20, 20) WDL + minimap at Z = +50
            WdlWriter.Write(Path.Combine(guideDir, "patchmap.wdl"), [CreateConstantWdlTile(20, 20, 50)]);
            float[,] pred257 = CreateConstantGrid(50f);

            // 65x65 (4x4-chunk) donor patch over [0..64, 0..64] at Z = +90 with +1.8 yd sculpted inner relief
            float[,] donor257 = new float[257, 257];
            bool[,] mask257 = new bool[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    bool inPatch = y <= 64 && x <= 64;
                    mask257[y, x] = inPatch;
                    bool isInner = (x & 1) == 1 && (y & 1) == 1;
                    donor257[y, x] = inPatch ? (90f + (isInner ? 1.8f : 0f)) : 50f;
                }
            }

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]> { [(20, 20)] = pred257 },
                new GuidedFusionOptions(guideDir, "patchmap", ExplicitHeightScale: 1.0f),
                donorTiles: new Dictionary<(int, int), GuidedDonorTile>
                {
                    [(20, 20)] = new GuidedDonorTile(donor257, HasTargetWdlAnchor: true, Mask257: mask257),
                });

            Assert.Equal(1, result.DonorAdtCount);
            GuidedTileHeight tile = result.Tiles[(20, 20)];
            Assert.Equal(GuidedTileTier.DonorAdt, tile.Tier);
            Assert.True(tile.Anchored);

            float[,] h = tile.Height257;

            // 1. Inside [0..64, 0..64], exact +1.8 yd inner diamond relief is preserved
            float inAvg4 = 0.25f * (h[30, 30] + h[30, 32] + h[32, 30] + h[32, 32]);
            Assert.InRange(h[31, 31] - inAvg4, 1.7f, 1.9f);
            Assert.InRange(h[20, 20], 85f, 92f);

            // 2. Outside [0..64, 0..64], terrain remains at WDL/minimap Z ≈ +50 with flat inner vertices
            float outAvg4 = 0.25f * (h[180, 180] + h[180, 182] + h[182, 180] + h[182, 182]);
            Assert.InRange(MathF.Abs(h[181, 181] - outAvg4), 0f, 0.05f);
            Assert.InRange(h[180, 180], 48f, 52f);

            // 3. Smooth transition across patch boundary x = 64 (no hard 40 yd step discontinuity!)
            float borderStep = MathF.Abs(h[32, 66] - h[32, 64]);
            Assert.True(borderStep < 6.0f, $"Expected smooth transition across x=64 (< 6 yd per outer cell), got {borderStep:F3} yd");
            Assert.True(h[32, 60] > h[32, 64] && h[32, 64] > h[32, 68] && h[32, 68] > h[32, 80],
                $"Expected monotonic smooth decay across patch boundary: x60={h[32, 60]:F2}, x64={h[32, 64]:F2}, x68={h[32, 68]:F2}, x80={h[32, 80]:F2}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void BuildGuided_CopiesPm4AndWlOverlays_WhenEnabled()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDirEnabled = Path.Combine(tempDir, "out_enabled");
            string outDirDisabled = Path.Combine(tempDir, "out_disabled");
            string reportPath = Path.Combine(tempDir, "reports", "overlay_report.json");
            Directory.CreateDirectory(guideDir);

            // Create real .wlw and .pm4 guide files in guideDir
            string srcWlw = Path.Combine(guideDir, "overlay_25_25.wlw");
            string srcPm4 = Path.Combine(guideDir, "ovmap_25_25.pm4");
            WriteSyntheticWlwFile(srcWlw, tileX: 25, tileY: 25, surfaceZ: 75.0f);
            Pm4GenerationData pm4Data = new(
                Version: 12304,
                Mshd: new Pm4GenerationMshd(0, 1, 0, 0, 0, 0, 0, 0),
                Mspv: [], Mspi: [], Msvt: [], Msvi: [], Msur: [], Mscn: [],
                Mprl: [], Mprr: [], Mslk: [],
                Mdbh: null, Mdbi: [], Mdbf: [], Mdos: [], Mdsf: []);
            File.WriteAllBytes(srcPm4, Pm4BinaryWriter.Write(pm4Data));

            WritePredTile(Path.Combine(predDir, "25_25"), CreateConstantGrid(0f));

            // 1. Default (CopyGuideOverlays = true): copies .pm4 and .wlw into <out>/World/Maps/<map>/
            using StringWriter logOut = new();
            using StringWriter logErr = new();
            MapBuilderResult resEnabled = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "ovmap",
                    OutputDir: outDirEnabled,
                    GuideMapDir: guideDir,
                    ExplicitHeightScale: 1.0f,
                    GuideReportPath: reportPath),
                logOut,
                logErr);

            Assert.Equal(1, resEnabled.CopiedPm4Overlays);
            Assert.Equal(1, resEnabled.CopiedWlOverlays);
            string dstPm4 = Path.Combine(resEnabled.MapDirectory, "ovmap_25_25.pm4");
            string dstWlw = Path.Combine(resEnabled.MapDirectory, "overlay_25_25.wlw");
            Assert.True(File.Exists(dstPm4));
            Assert.True(File.Exists(dstWlw));
            Assert.Equal(File.ReadAllBytes(srcPm4), File.ReadAllBytes(dstPm4));
            Assert.Equal(File.ReadAllBytes(srcWlw), File.ReadAllBytes(dstWlw));
            Assert.Contains("Copied guide overlays: pm4=1, wl=1", logOut.ToString(), StringComparison.Ordinal);

            // Verify JSON report fields
            using JsonDocument reportJson = JsonDocument.Parse(File.ReadAllText(reportPath));
            JsonElement root = reportJson.RootElement;
            Assert.Equal(1, root.GetProperty("wl_file_count").GetInt32());
            Assert.True(root.GetProperty("wl_tile_count").GetInt32() >= 1);
            Assert.True(root.GetProperty("wl_grounded_tile_count").GetInt32() >= 1);
            Assert.Equal(1, root.GetProperty("copied_pm4_overlays").GetInt32());
            Assert.Equal(1, root.GetProperty("copied_wl_overlays").GetInt32());

            // Incremental re-run skips unchanged overlay files
            MapBuilderResult resIncremental = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "ovmap",
                    OutputDir: outDirEnabled,
                    GuideMapDir: guideDir,
                    ExplicitHeightScale: 1.0f),
                TextWriter.Null,
                TextWriter.Null);
            Assert.Equal(0, resIncremental.CopiedPm4Overlays);
            Assert.Equal(0, resIncremental.CopiedWlOverlays);
            Assert.True(File.Exists(dstPm4));
            Assert.True(File.Exists(dstWlw));

            // 2. Opt-out (CopyGuideOverlays = false): skips copying overlays
            MapBuilderResult resDisabled = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "ovmap",
                    OutputDir: outDirDisabled,
                    GuideMapDir: guideDir,
                    ExplicitHeightScale: 1.0f,
                    CopyGuideOverlays: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(0, resDisabled.CopiedPm4Overlays);
            Assert.Equal(0, resDisabled.CopiedWlOverlays);
            Assert.False(File.Exists(Path.Combine(resDisabled.MapDirectory, "ovmap_25_25.pm4")));
            Assert.False(File.Exists(Path.Combine(resDisabled.MapDirectory, "overlay_25_25.wlw")));
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ObjectMaskDamping_HarmonicallyFlattensFakeBuildingBumpUnderObjectMask_WhilePreservingSurroundingHills()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            static float MeasureRange(float[,] h, int x0, int x1, int y0, int y1)
            {
                float min = float.PositiveInfinity, max = float.NegativeInfinity;
                for (int y = y0; y <= y1; y++)
                    for (int x = x0; x <= x1; x++)
                    {
                        float v = h[y, x];
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                return max - min;
            }

            // (a) WDL-less MinimapOnly tile: proves object-mask damping independently of WDL.
            string emptyGuideDir = Path.Combine(tempDir, "obj_damping_minimap_only");
            Directory.CreateDirectory(emptyGuideDir);

            float[,] predH = new float[257, 257];
            float[,] objMask256 = new float[256, 256];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float rHill = MathF.Sqrt(((x - 50f) * (x - 50f)) + ((y - 128f) * (y - 128f))) / 36f;
                    float hill = rHill < 1f ? 22f * 0.5f * (1f + MathF.Cos(MathF.PI * rHill)) : 0f;

                    float rBldg = MathF.Sqrt(((x - 170f) * (x - 170f)) + ((y - 130f) * (y - 130f))) / 26f;
                    float spire = rBldg < 1f ? 30f * 0.5f * (1f + MathF.Cos(MathF.PI * rBldg)) : 0f;

                    predH[y, x] = 50f + hill + spire;
                }
            }

            for (int y = 100; y <= 160; y++)
                for (int x = 140; x <= 200; x++)
                    objMask256[y, x] = 1.0f;

            Dictionary<(int, int), float[,]> preds = new() { [(20, 20)] = predH };
            Dictionary<(int, int), float[,]> masks = new() { [(20, 20)] = objMask256 };

            GuidedFusionResult dampedNoWdl = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(emptyGuideDir, "objmap", ExplicitHeightScale: 1.0f, ObjectMaskDamping: 0.85f),
                predictedObjectMasks: masks);

            GuidedFusionResult undampedNoWdl = GuidedTerrainFusionService.Fuse(
                preds,
                new GuidedFusionOptions(emptyGuideDir, "objmap", ExplicitHeightScale: 1.0f, ObjectMaskDamping: 0.0f),
                predictedObjectMasks: masks);

            float[,] hDamped = dampedNoWdl.Tiles[(20, 20)].Height257;
            float[,] hUndamped = undampedNoWdl.Tiles[(20, 20)].Height257;

            float dampedBldgRange = MeasureRange(hDamped, 140, 200, 100, 160);
            float undampedBldgRange = MeasureRange(hUndamped, 140, 200, 100, 160);
            Assert.True(undampedBldgRange > 15f, $"Expected strong undamped building spire (> 15 yd), got {undampedBldgRange:F3}");
            Assert.True(
                dampedBldgRange < 0.35f * undampedBldgRange,
                $"Expected damped building range < 0.35 * undamped ({0.35f * undampedBldgRange:F3}), got damped={dampedBldgRange:F3} vs undamped={undampedBldgRange:F3}");

            float dampedHillRange = MeasureRange(hDamped, 0, 99, 0, 256);
            float undampedHillRange = MeasureRange(hUndamped, 0, 99, 0, 256);
            Assert.True(undampedHillRange > 15f, $"Expected real hill relief > 15 yd, got {undampedHillRange:F3}");
            Assert.True(
                dampedHillRange > 0.85f * undampedHillRange,
                $"Expected preserved hill relief > 85% ({0.85f * undampedHillRange:F3}), got damped={dampedHillRange:F3} vs undamped={undampedHillRange:F3}");

            // (b) WDL-backed tile where the real hill is in the WDL and a sharp sub-chunk fake building
            //     spire (absent from WDL) sits under the object mask.
            string wdlGuideDir = Path.Combine(tempDir, "obj_damping_with_wdl");
            Directory.CreateDirectory(wdlGuideDir);

            float[,] realHillGrid = new float[257, 257];
            float[,] predWithSharpSpire = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float rHill = MathF.Sqrt(((x - 50f) * (x - 50f)) + ((y - 128f) * (y - 128f))) / 36f;
                    float hill = rHill < 1f ? 22f * 0.5f * (1f + MathF.Cos(MathF.PI * rHill)) : 0f;
                    realHillGrid[y, x] = 50f + hill;

                    // Sharp sub-chunk building spire (radius 10 dense px = 5 outer cells = ~21 yd)
                    float rSpire = MathF.Sqrt(((x - 170f) * (x - 170f)) + ((y - 130f) * (y - 130f))) / 10f;
                    float spire = rSpire < 1f ? 24f * 0.5f * (1f + MathF.Cos(MathF.PI * rSpire)) : 0f;
                    predWithSharpSpire[y, x] = realHillGrid[y, x] + spire;
                }
            }

            WdlWriter.Write(
                Path.Combine(wdlGuideDir, "objwdl.wdl"),
                [WdlWriter.ExtractTileHeightsFromAlpha(realHillGrid, 20, 20)]);

            Dictionary<(int, int), float[,]> wdlPreds = new() { [(20, 20)] = predWithSharpSpire };
            GuidedFusionResult dampedWdl = GuidedTerrainFusionService.Fuse(
                wdlPreds,
                new GuidedFusionOptions(wdlGuideDir, "objwdl", ExplicitHeightScale: 1.0f, ObjectMaskDamping: 0.85f),
                predictedObjectMasks: masks);
            GuidedFusionResult undampedWdl = GuidedTerrainFusionService.Fuse(
                wdlPreds,
                new GuidedFusionOptions(wdlGuideDir, "objwdl", ExplicitHeightScale: 1.0f, ObjectMaskDamping: 0.0f),
                predictedObjectMasks: masks);

            float dampedWdlSpire = MeasureRange(dampedWdl.Tiles[(20, 20)].Height257, 150, 190, 110, 150);
            float undampedWdlSpire = MeasureRange(undampedWdl.Tiles[(20, 20)].Height257, 150, 190, 110, 150);
            Assert.True(undampedWdlSpire > 10f, $"Expected sharp undamped sub-chunk spire > 10 yd on WDL tile, got {undampedWdlSpire:F3}");
            Assert.True(
                dampedWdlSpire < 0.35f * undampedWdlSpire,
                $"Expected damped sub-chunk spire < 0.35 * undamped ({0.35f * undampedWdlSpire:F3}), got damped={dampedWdlSpire:F3} vs undamped={undampedWdlSpire:F3}");

            float dampedWdlHill = MeasureRange(dampedWdl.Tiles[(20, 20)].Height257, 0, 99, 0, 256);
            Assert.True(dampedWdlHill > 18f, $"Expected real WDL hill preserved (> 18 yd), got {dampedWdlHill:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void StrictWdlAdherence_ObeysSteepWdlMountainAndValley_EvenWhenStage3CPredictsFlatOrInverted_AndPreservesSubChunkDetail()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "steep_wdl_guide");
            Directory.CreateDirectory(guideDir);

            // Steep WDL mountain/valley spanning 0 -> 280 yd (smooth mountain centered at (8, 8) + valley)
            short[] outer = new short[17 * 17];
            short[] inner = new short[16 * 16];
            static float EvalMountain(float cx, float cy)
            {
                float dx = (cx - 8f) / 4.2f;
                float dy = (cy - 8f) / 4.2f;
                float peak = 280f * MathF.Exp(-0.5f * ((dx * dx) + (dy * dy)));
                return Math.Clamp(peak, 0f, 280f);
            }

            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    outer[(r * 17) + c] = (short)MathF.Round(EvalMountain(c, r));
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    inner[(r * 16) + c] = (short)MathF.Round(EvalMountain(c + 0.5f, r + 0.5f));

            WdlWriter.Write(Path.Combine(guideDir, "mtnmap.wdl"), [new WdlHeightTile(30, 30, outer, inner)]);

            // Stage 3C predicts a COMPLETELY INVERTED macro slope (-0.8 * mountain + tilted plane)
            // PLUS crisp sub-chunk ridges (sin(pi*x/8) * sin(pi*y/8))!
            float[,] predH = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float invertedMacro = 200f - (0.8f * EvalMountain(x / 16f, y / 16f)) + (0.25f * x);
                    float subChunkRidge = 5.5f * MathF.Sin(MathF.PI * x / 8f) * MathF.Sin(MathF.PI * y / 8f);
                    predH[y, x] = invertedMacro + subChunkRidge;
                }
            }

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]> { [(30, 30)] = predH },
                new GuidedFusionOptions(guideDir, "mtnmap", ExplicitHeightScale: 1.0f, DetailWeight: 1.0f));

            Assert.Equal(1, result.WdlEvaluatedTileCount);
            Assert.True(result.WdlMeanAbsErrorYards < 2.0f, $"Expected WdlMeanAbsErrorYards < 2.0 yd, got {result.WdlMeanAbsErrorYards:F3}");
            Assert.True(result.WdlP95AbsErrorYards < 5.0f, $"Expected WdlP95AbsErrorYards < 5.0 yd, got {result.WdlP95AbsErrorYards:F3}");

            float[,] h = result.Tiles[(30, 30)].Height257;
            float peakZ = h[128, 128];
            Assert.InRange(peakZ, 275f, 285f);

            // Verify crisp sub-chunk interior detail (> 2.5 yd) preserved between WDL vertices
            WdlSummary wdlSummary = WdlSummaryReader.Read(Path.Combine(guideDir, "mtnmap.wdl"));
            Assert.True(wdlSummary.TryGetTile(30, 30, out WdlTileSummary? tileWdl));
            float[,] pureWdl = GuidedTerrainFusionService.ExpandWdlSummary(tileWdl!);
            float maxSubChunkDetail = 0f;
            for (int r = 2; r < 14; r++)
            {
                for (int c = 2; c < 14; c++)
                {
                    // Peak of sin(pi*x/8)*sin(pi*y/8) at (c*16 + 4, r*16 + 4)
                    int py = (r * 16) + 4, px = (c * 16) + 4;
                    maxSubChunkDetail = MathF.Max(maxSubChunkDetail, MathF.Abs(h[py, px] - pureWdl[py, px]));
                }
            }
            Assert.True(maxSubChunkDetail > 2.5f, $"Expected sub-chunk interior detail > 2.5 yd, got {maxSubChunkDetail:F3}");
            output.WriteLine($"StrictWdl_SteepMountain: wdlMae={result.WdlMeanAbsErrorYards:F3}, wdlP95={result.WdlP95AbsErrorYards:F3}, wdlMax={result.WdlMaxAbsErrorYards:F3}, peakZ={peakZ:F2}, subChunkDetail={maxSubChunkDetail:F3}, chunkCrease={result.MedianChunkCreaseRatio:F4}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void StrictWdlAdherence_ZFloatingDonorWithContradictingMacroSlope_ObeysTargetWdlWhileKeepingDonorChisel()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "donor_wdl_guide");
            Directory.CreateDirectory(guideDir);

            // Target WDL hill centered at (8, 8), rising from 40 -> 140 yd
            short[] outer = new short[17 * 17];
            short[] inner = new short[16 * 16];
            static float EvalTargetHill(float cx, float cy)
            {
                float dx = (cx - 8f) / 5.0f;
                float dy = (cy - 8f) / 5.0f;
                return 40f + (100f * MathF.Exp(-0.5f * ((dx * dx) + (dy * dy))));
            }
            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    outer[(r * 17) + c] = (short)MathF.Round(EvalTargetHill(c, r));
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    inner[(r * 16) + c] = (short)MathF.Round(EvalTargetHill(c + 0.5f, r + 0.5f));

            WdlWriter.Write(Path.Combine(guideDir, "donorfid.wdl"), [new WdlHeightTile(22, 22, outer, inner)]);

            // Z-floating DonorAdt with a contradicting 80-yd macro ramp + 1.8 yd inner-diamond chisel
            float[,] donorRaw = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                {
                    float ramp = 300f + (80f * (x / 256f)) - (40f * (y / 256f));
                    float chisel = ((x & 1) == 1 && (y & 1) == 1) ? 1.8f : 0f;
                    donorRaw[y, x] = ramp + chisel;
                }

            GuidedDonorTileAccumulator acc = new();
            Assert.True(acc.AddVerbatimPatch(donorRaw, dstChunkX: 0, dstChunkY: 0, sizeChunks: 16));
            GuidedDonorTile zFloatingDonor = acc.Build();
            Assert.False(zFloatingDonor.HasTargetWdlAnchor);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]>(),
                new GuidedFusionOptions(guideDir, "donorfid", ExplicitHeightScale: 1.0f),
                donorTiles: new Dictionary<(int, int), GuidedDonorTile> { [(22, 22)] = zFloatingDonor });

            Assert.Equal(1, result.DonorAdtCount);
            Assert.Equal(1, result.WdlEvaluatedTileCount);
            Assert.True(result.WdlMeanAbsErrorYards < 2.5f, $"Expected WdlMeanAbsErrorYards < 2.5 yd, got {result.WdlMeanAbsErrorYards:F3}");

            // Verify donor's 1.8 yd inner-diamond chisel is preserved across interior cells
            float[,] h = result.Tiles[(22, 22)].Height257;
            double innerSum = 0.0;
            int innerCount = 0;
            for (int r = 16; r < 112; r++)
                for (int c = 16; c < 112; c++)
                {
                    float avg4 = 0.25f * (h[r * 2, c * 2] + h[r * 2, (c + 1) * 2] + h[(r + 1) * 2, c * 2] + h[(r + 1) * 2, (c + 1) * 2]);
                    innerSum += h[(r * 2) + 1, (c * 2) + 1] - avg4;
                    innerCount++;
                }
            float meanChisel = (float)(innerSum / innerCount);
            Assert.InRange(meanChisel, 1.7f, 1.9f);
            output.WriteLine($"StrictWdl_ZFloatingDonor: wdlMae={result.WdlMeanAbsErrorYards:F3}, wdlP95={result.WdlP95AbsErrorYards:F3}, wdlMax={result.WdlMaxAbsErrorYards:F3}, meanChisel={meanChisel:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void StrictWdlAdherence_RealAdtElevationCliffNeighbor_ConfinesTransitionToSeamAndPreservesInteriorWdl()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "cliff_neighbor_guide");
            Directory.CreateDirectory(guideDir);

            // Reproduce real development tile 27_36: RealAdt at Z = 0 adjacent to WDL tile at Z = +500
            WriteSyntheticRootAdt(Path.Combine(guideDir, "devcliff_26_36.adt"), "devcliff", 26, 36, CreateConstantGrid(0f));
            WdlWriter.Write(
                Path.Combine(guideDir, "devcliff.wdl"),
                [
                    CreateConstantWdlTile(26, 36, 0),
                    CreateConstantWdlTile(27, 36, 500),
                ]);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]>
                {
                    [(26, 36)] = CreateConstantGrid(0f),
                    [(27, 36)] = CreateConstantGrid(0f),
                },
                new GuidedFusionOptions(guideDir, "devcliff", ExplicitHeightScale: 1.0f));

            Assert.Equal(1, result.RealAdtCount);
            Assert.Equal(1, result.WdlPlusMinimapCount);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            // Interior vertices (>= 16 dense px from RealAdt left border x = 0) adhere to Z = +500 within MAE < 3.0 yd
            float[,] h = result.Tiles[(27, 36)].Height257;
            double sumErr = 0.0;
            int cnt = 0;
            for (int y = 0; y < 257; y += 2)
                for (int x = 16; x < 257; x += 2)
                {
                    sumErr += Math.Abs(h[y, x] - 500f);
                    cnt++;
                }
            double interiorMae = sumErr / cnt;
            Assert.True(interiorMae < 3.0, $"Expected interior MAE (< 3.0 yd) at x >= 16 from RealAdt cliff, got {interiorMae:F3} yd");
            output.WriteLine($"StrictWdl_RealAdtCliff: maxSeamErr={result.MaxPostStitchSeamError:F6}, interiorMae={interiorMae:F3}, tileWdlMae={result.WdlMeanAbsErrorYards:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void StrictWdlAdherence_FlatNonZeroWdlPlateau_SuppressesFakeMacroDome()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "flat_plateau_guide");
            Directory.CreateDirectory(guideDir);

            // Flat non-zero WDL plateau at Z = +120 yd
            WdlWriter.Write(Path.Combine(guideDir, "plateaumap.wdl"), [CreateConstantWdlTile(18, 18, 120)]);

            // Attacked by a bogus 60-yd tile-wide Stage 3C dome
            float[,] predDome = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    predDome[y, x] = 120f + (60f * MathF.Sin(MathF.PI * x / 256f) * MathF.Sin(MathF.PI * y / 256f));

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]> { [(18, 18)] = predDome },
                new GuidedFusionOptions(guideDir, "plateaumap", ExplicitHeightScale: 1.0f));

            Assert.Equal(1, result.WdlEvaluatedTileCount);
            Assert.True(result.WdlMeanAbsErrorYards < 2.0f, $"Expected WdlMeanAbsErrorYards < 2.0 yd, got {result.WdlMeanAbsErrorYards:F3}");
            Assert.True(result.WdlMaxAbsErrorYards < 8.0f, $"Expected WdlMaxAbsErrorYards < 8.0 yd, got {result.WdlMaxAbsErrorYards:F3}");
            output.WriteLine($"StrictWdl_FlatPlateauDome: wdlMae={result.WdlMeanAbsErrorYards:F3}, wdlP95={result.WdlP95AbsErrorYards:F3}, wdlMax={result.WdlMaxAbsErrorYards:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapBuilderCommand_AutoDiscoversObjectMaskPng_AndFlattensBuildingSpireEndToEnd()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            Directory.CreateDirectory(guideDir);

            WdlWriter.Write(Path.Combine(guideDir, "objcli.wdl"), [CreateConstantWdlTile(20, 20, 50)]);

            float[,] predH = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                {
                    float rBldg = MathF.Sqrt(((x - 170f) * (x - 170f)) + ((y - 130f) * (y - 130f))) / 26f;
                    predH[y, x] = 50f + (rBldg < 1f ? 30f * 0.5f * (1f + MathF.Cos(MathF.PI * rBldg)) : 0f);
                }

            string tileDir = Path.Combine(predDir, "20_20");
            WritePredTile(tileDir, predH);
            using (Image<L8> maskImg = new(256, 256, new L8(0)))
            {
                for (int y = 100; y <= 160; y++)
                    for (int x = 140; x <= 200; x++)
                        maskImg[x, y] = new L8(255);
                maskImg.SaveAsPng(Path.Combine(tileDir, "m_obj_pred.png"));
            }

            using StringWriter logOut = new();
            using StringWriter logErr = new();
            MapBuilderResult res = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "objcli",
                    OutputDir: outDir,
                    GuideMapDir: guideDir,
                    ExplicitHeightScale: 1.0f,
                    TransferObjects: false,
                    CopyGuideOverlays: false),
                logOut,
                logErr);

            Assert.Contains("objMaskTiles=1", logOut.ToString(), StringComparison.Ordinal);
            float[,] h = res.GuidedFusion!.Tiles[(20, 20)].Height257;
            float minZ = float.PositiveInfinity, maxZ = float.NegativeInfinity;
            for (int y = 100; y <= 160; y++)
                for (int x = 140; x <= 200; x++)
                {
                    if (h[y, x] < minZ) minZ = h[y, x];
                    if (h[y, x] > maxZ) maxZ = h[y, x];
                }
            Assert.True((maxZ - minZ) < 6.0f, $"Expected auto-discovered m_obj_pred.png to flatten spire (< 6 yd), got {maxZ - minZ:F3} yd");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void WlWaterway_CarvesSmoothCanonicalChannelOnWdlBackedRiver_WithoutDisturbingDryWdlBanks()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "wl_wdl_river");
            Directory.CreateDirectory(guideDir);

            // WDL-backed tile (25, 25) flat at Z = +80 yd, crossed N-S by a narrow WLW river at surfaceZ = 79.0 yd over x in [40%..60%]
            WdlWriter.Write(Path.Combine(guideDir, "rivermap.wdl"), [CreateConstantWdlTile(25, 25, 80)]);
            WriteSyntheticWlwRectFile(
                Path.Combine(guideDir, "river_25_25.wlw"),
                minTileX: 25.40f, maxTileX: 25.60f,
                minTileY: 25.02f, maxTileY: 25.98f,
                surfaceZ: 79.0f);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]> { [(25, 25)] = CreateConstantGrid(80f) },
                new GuidedFusionOptions(guideDir, "rivermap", ExplicitHeightScale: 1.0f));

            Assert.Equal(1, result.WlFileCount);
            Assert.Equal(1, result.WlTileCount);
            Assert.Equal(1, result.WdlPlusMinimapCount);
            Assert.True(result.WdlMeanAbsErrorYards < 1.0f, $"Expected overall WDL MAE < 1.0 yd, got {result.WdlMeanAbsErrorYards:F3}");

            float[,] h = result.Tiles[(25, 25)].Height257;

            // (a) River center (x = 128) is carved smoothly below surfaceZ (79.0) into [75.0, 77.5]
            for (int y = 48; y <= 208; y += 16)
            {
                float centerZ = h[y, 128];
                Assert.True(centerZ < 79.0f, $"Expected river center (128,{y}) below 79.0 yd, got {centerZ:F3}");
                Assert.InRange(centerZ, 75.0f, 77.5f);
            }

            // (b) Smooth bank-to-center profile: channel center strictly deeper than near-shore river edge (no flat step)
            float dryBankZ = h[128, 100];      // outer col 50 (dry)
            float nearShoreZ = h[128, 102];    // outer col 51 (dist = 1 cell)
            float midSlopeZ = h[128, 104];     // outer col 52 (dist = 2 cells)
            float centerChannelZ = h[128, 128];// outer col 64 (channel center)
            Assert.InRange(dryBankZ, 79.75f, 80.25f);
            Assert.True(nearShoreZ < 79.0f, $"Expected near-shore edge submerged below 79.0, got {nearShoreZ:F3}");
            Assert.True(
                centerChannelZ < midSlopeZ && midSlopeZ < nearShoreZ && nearShoreZ < dryBankZ,
                $"Expected monotonic smooth shore-to-center channel profile: dry={dryBankZ:F2}, edge={nearShoreZ:F2}, mid={midSlopeZ:F2}, center={centerChannelZ:F2}");
            Assert.True(
                (nearShoreZ - centerChannelZ) > 1.2f,
                $"Expected channel center strictly deeper than near-shore edge (> 1.2 yd), got diff={nearShoreZ - centerChannelZ:F3}");

            // (c) Dry WDL vertices outside the river (x < 30% and x > 70%) remain strictly at 80.0 ± 0.25 yd
            for (int y = 0; y <= 256; y += 8)
            {
                for (int x = 0; x <= 76; x += 8)
                    Assert.InRange(h[y, x], 79.75f, 80.25f);
                for (int x = 180; x <= 256; x += 8)
                    Assert.InRange(h[y, x], 79.75f, 80.25f);
            }

            output.WriteLine($"WlWaterway_WdlRiver: dry={dryBankZ:F2}, edge={nearShoreZ:F2}, mid={midSlopeZ:F2}, center={centerChannelZ:F2}, wdlMae={result.WdlMeanAbsErrorYards:F3}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void WlWaterway_CrossTileRiver_PreservesWatertightSeamAndBankContinuity()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "wl_cross_tile_river");
            Directory.CreateDirectory(guideDir);

            // Two adjacent WDL-backed tiles (25, 25) and (26, 25) at Z = +80, crossed E-W by a WLW river at surfaceZ = 79.0 straddling x = 256 / x = 0
            WdlWriter.Write(
                Path.Combine(guideDir, "crossriver.wdl"),
                [
                    CreateConstantWdlTile(25, 25, 80),
                    CreateConstantWdlTile(26, 25, 80),
                ]);
            WriteSyntheticWlwRectFile(
                Path.Combine(guideDir, "river_cross.wlw"),
                minTileX: 25.25f, maxTileX: 26.75f,
                minTileY: 25.40f, maxTileY: 25.60f,
                surfaceZ: 79.0f);

            GuidedFusionResult result = GuidedTerrainFusionService.Fuse(
                new Dictionary<(int, int), float[,]>
                {
                    [(25, 25)] = CreateConstantGrid(80f),
                    [(26, 25)] = CreateConstantGrid(80f),
                },
                new GuidedFusionOptions(guideDir, "crossriver", ExplicitHeightScale: 1.0f));

            Assert.Equal(1, result.WlFileCount);
            Assert.Equal(2, result.WlTileCount);
            Assert.Equal(2, result.WdlPlusMinimapCount);
            Assert.InRange(result.MaxPostStitchSeamError, 0f, 1e-4f);

            float[,] hLeft = result.Tiles[(25, 25)].Height257;
            float[,] hRight = result.Tiles[(26, 25)].Height257;

            // Shared seam is watertight at every vertex and smoothly carved below 79.0 inside the river
            for (int y = 0; y < 257; y++)
                Assert.InRange(MathF.Abs(hLeft[y, 256] - hRight[y, 0]), 0f, 1e-4f);

            Assert.InRange(hLeft[128, 192], 75.0f, 77.5f);
            Assert.InRange(hLeft[128, 256], 75.0f, 77.5f);
            Assert.InRange(hRight[128, 0], 75.0f, 77.5f);
            Assert.InRange(hRight[128, 64], 75.0f, 77.5f);

            // Smooth cross-bank continuity right along the shared seam (center deeper than near-shore edge; dry banks intact at 80.0 ± 0.25)
            Assert.True(hLeft[128, 256] < hLeft[102, 256] - 1.2f, $"Expected deeper center at seam: center={hLeft[128, 256]:F2}, edge={hLeft[102, 256]:F2}");
            Assert.InRange(hLeft[48, 256], 79.75f, 80.25f);
            Assert.InRange(hRight[208, 0], 79.75f, 80.25f);
            output.WriteLine($"WlWaterway_CrossTile: seamErr={result.MaxPostStitchSeamError:F6}, seamCenter={hLeft[128, 256]:F2}, seamEdge={hLeft[102, 256]:F2}, seamDry={hLeft[48, 256]:F2}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void WlWaterway_BuriedPlaneUnderWdlHill_LeavesDryMountainUntouched()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideWithWl = Path.Combine(tempDir, "buried_wl");
            string guideNoWl = Path.Combine(tempDir, "no_wl");
            Directory.CreateDirectory(guideWithWl);
            Directory.CreateDirectory(guideNoWl);

            // Reproduce development 00_01 / 17_51: WDL basin at Z=14 on the left (col <= 4) rising smoothly to Z=+80 mountain on the right
            short[] outer = new short[17 * 17];
            short[] inner = new short[16 * 16];
            static float EvalHill(float col) => col <= 4f ? 14f : 14f + (66f * ((col - 4f) / 12f));
            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    outer[(r * 17) + c] = (short)MathF.Round(EvalHill(c));
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    inner[(r * 16) + c] = (short)MathF.Round(EvalHill(c + 0.5f));

            WdlHeightTile wdlTile = new(25, 25, outer, inner);
            WdlWriter.Write(Path.Combine(guideWithWl, "hillwl.wdl"), [wdlTile]);
            WdlWriter.Write(Path.Combine(guideNoWl, "hillwl.wdl"), [wdlTile]);
            WriteSyntheticWlwFile(Path.Combine(guideWithWl, "buried_25_25.wlw"), tileX: 25, tileY: 25, surfaceZ: 14.0f);

            WdlSummary wdlSummary = WdlSummaryReader.Read(Path.Combine(guideWithWl, "hillwl.wdl"));
            Assert.True(wdlSummary.TryGetTile(25, 25, out WdlTileSummary? tileWdl));
            float[,] pureWdl = GuidedTerrainFusionService.ExpandWdlSummary(tileWdl!);
            Dictionary<(int, int), float[,]> preds = new() { [(25, 25)] = pureWdl };

            GuidedFusionResult withWl = GuidedTerrainFusionService.Fuse(preds, new GuidedFusionOptions(guideWithWl, "hillwl", ExplicitHeightScale: 1.0f));
            GuidedFusionResult noWl = GuidedTerrainFusionService.Fuse(preds, new GuidedFusionOptions(guideNoWl, "hillwl", ExplicitHeightScale: 1.0f));

            float[,] hWl = withWl.Tiles[(25, 25)].Height257;
            float[,] hNoWl = noWl.Tiles[(25, 25)].Height257;

            // Left waterline basin (WDL == 14.0 inside WLW) carves cleanly below surfaceZ = 14.0
            for (int y = 48; y <= 208; y += 16)
            {
                float z = hWl[y, 32];
                Assert.True(z < 13.0f, $"Expected left basin (32,{y}) carved below 13.0 yd, got {z:F3}");
                Assert.InRange(z, 10.0f, 13.0f);
            }

            // Dry hillside (WDL >= 20 yd, >= +6 yd above WLW surfaceZ = 14.0) stays 100% untouched (zero crater!)
            float maxHillDiffFromWdl = 0f, maxHillDiffFromControl = 0f;
            int checkedDry = 0;
            for (int y = 0; y <= 256; y += 4)
            {
                for (int x = 0; x <= 256; x += 4)
                {
                    if (pureWdl[y, x] < 20.0f) continue;
                    maxHillDiffFromWdl = MathF.Max(maxHillDiffFromWdl, MathF.Abs(hWl[y, x] - pureWdl[y, x]));
                    maxHillDiffFromControl = MathF.Max(maxHillDiffFromControl, MathF.Abs(hWl[y, x] - hNoWl[y, x]));
                    checkedDry++;
                }
            }

            Assert.True(checkedDry > 1000, $"Expected > 1000 dry hillside samples, got {checkedDry}");
            Assert.True(maxHillDiffFromWdl < 0.25f, $"Expected dry hillside |h - wdl| < 0.25 yd, got {maxHillDiffFromWdl:F4}");
            Assert.InRange(maxHillDiffFromControl, 0f, 1e-4f);
            output.WriteLine($"WlWaterway_BuriedPlane: basinZ={hWl[128, 32]:F2}, maxHillDiffWdl={maxHillDiffFromWdl:F4}, maxHillDiffCtrl={maxHillDiffFromControl:F6}");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static void WriteSyntheticWlwFile(string path, int tileX, int tileY, float surfaceZ) =>
        WriteSyntheticWlwRectFile(path, tileX + 0.05f, tileX + 0.95f, tileY + 0.05f, tileY + 0.95f, surfaceZ);

    private static void WriteSyntheticWlwRectFile(string path, float minTileX, float maxTileX, float minTileY, float maxTileY, float surfaceZ)
    {
        WlBlockRecord block = new();
        for (int row = 0; row < 4; row++)
        {
            float tileSpaceY = (minTileY + ((row / 3f) * (maxTileY - minTileY))) * WlLiquidRasterizer.TileWorldSize;
            float worldX = WlLiquidRasterizer.MapOrigin - tileSpaceY;
            for (int col = 0; col < 4; col++)
            {
                float tileSpaceX = (minTileX + ((col / 3f) * (maxTileX - minTileX))) * WlLiquidRasterizer.TileWorldSize;
                float worldY = WlLiquidRasterizer.MapOrigin - tileSpaceX;
                block.Vertices[15 - ((row * 4) + col)] = new Vector3(worldX, worldY, surfaceZ);
            }
        }

        WlFileDocument doc = new()
        {
            Format = WlFileType.WLW,
            Magic = "*QIL"u8.ToArray(),
            Version = 1,
            Unk06 = 1,
            RawLiquidType = 0,
            Block2Count = 0,
            TrailingFlagByte = 1,
        };
        doc.Blocks.Add(block);
        WlFileWriter.Write(path, doc);
    }

    private static Pm4GenerationMprl CreateMprlEntry(
        ushort tileId,
        int tileX,
        int tileY,
        float denseX,
        float denseY,
        float worldZ,
        bool isInterior)
    {
        // Inverse of Pm4CoordinateService.MprlToAdtPlacement(pos) = (MapOrigin - pos.Z, MapOrigin - pos.X, pos.Y)
        float rawX = (tileX * TileSize) + (denseX * (TileSize / 256f));
        float rawZ = (tileY * TileSize) + (denseY * (TileSize / 256f));
        return new Pm4GenerationMprl(
            Unk00: tileId,
            Unk02: -1,
            Unk04: 0,
            Unk06: 0x8000,
            Position: new Vector3(rawX, worldZ, rawZ),
            Unk14: isInterior ? (short)-1 : (short)0,
            Unk16: isInterior ? (ushort)0x3FFF : (ushort)0);
    }

    private static void WritePredTile(string dir, float[,] height257)
    {
        Directory.CreateDirectory(dir);
        NpyWriter.Write(Path.Combine(dir, "h_mcvt_pred.npy"), height257);
        using Image<Rgba32> img = new(64, 64, new Rgba32(128, 180, 90, 255));
        img.SaveAsPng(Path.Combine(dir, "a_albedo_pred.png"));
    }

    private static void WriteSyntheticRootAdt(string path, string mapName, int tileX, int tileY, float[,] height257)
    {
        const float mapOrigin = 17066.6666667f;
        const float chunkSize = 33.3333333f;
        List<LkMcnkData> chunks = new(256);

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float minZ = float.PositiveInfinity;
                float[] absZ = new float[145];
                for (int i = 0; i < 145; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    absZ[i] = height257[sy, sx];
                    if (absZ[i] < minZ) minZ = absZ[i];
                }

                float[] rel = new float[145];
                byte[] norms = new byte[448];
                for (int i = 0; i < 145; i++)
                {
                    rel[i] = absZ[i] - minZ;
                    norms[(i * 3) + 2] = 127;
                }

                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = minZ,
                    Heights = rel,
                    Normals = norms,
                    Layers = [],
                    PosX = mapOrigin - (tileY * TileSize) - (cy * chunkSize),
                    PosY = mapOrigin - (tileX * TileSize) - (cx * chunkSize),
                    PosZ = minZ,
                });
            }
        }

        LkAdtData adt = new()
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = [],
            Chunks = chunks,
        };
        LkAdtWriter.Write(path, adt, MapConversionTargetFormat.LkAdtV18);
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_guided_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
