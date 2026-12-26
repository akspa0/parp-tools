using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Focused regression coverage for the four measured 2026-12-26 ek-map reconstruction defects:
/// minimap holes off by default, verbatim liquid terrain conformance, post-verbatim seam stitching,
/// and --include-flat-donors for small ocean islands.
/// </summary>
public sealed class MeasuredDefectFixTests
{
    [Fact]
    public void GuidedBuild_MinimapHolesOffByDefault_OptInFlagEnablesDetection()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string predDir = Path.Combine(tempDir, "pred");
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(predDir);
            Directory.CreateDirectory(guideDir);

            string tileDir = Path.Combine(predDir, "10_10");
            Directory.CreateDirectory(tileDir);
            NpyWriter.Write(Path.Combine(tileDir, "h_mcvt_pred.npy"), CreateConstantGrid(100f));
            WriteBurgundyMinimapPng(Path.Combine(tileDir, "i_input.png"));

            string defaultReport = Path.Combine(tempDir, "default-report.json");
            MapBuilderResult off = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "ektest",
                    OutputDir: Path.Combine(tempDir, "out-off"),
                    MccvSource: MccvSourceMode.Minimap,
                    MccvSharpen: 0f,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    GuideReportPath: defaultReport),
                TextWriter.Null,
                TextWriter.Null);

            using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(defaultReport)))
            {
                Assert.Equal(0, doc.RootElement.GetProperty("minimap_hole_chunks").GetInt32());
                Assert.False(doc.RootElement.GetProperty("options").GetProperty("detect_minimap_holes").GetBoolean());
            }
            LkAdtData offAdt = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(off.MapDirectory, "ektest_10_10.adt")), null, null, 10, 10);
            Assert.All(offAdt.Chunks, c => Assert.Equal(0, c.HoleMask));

            string optInReport = Path.Combine(tempDir, "optin-report.json");
            MapBuilderResult on = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "ektest",
                    OutputDir: Path.Combine(tempDir, "out-on"),
                    MccvSource: MccvSourceMode.Minimap,
                    MccvSharpen: 0f,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    GuideReportPath: optInReport,
                    DetectMinimapHoles: true),
                TextWriter.Null,
                TextWriter.Null);

            using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(optInReport)))
            {
                Assert.True(doc.RootElement.GetProperty("minimap_hole_chunks").GetInt32() > 0);
                Assert.True(doc.RootElement.GetProperty("options").GetProperty("detect_minimap_holes").GetBoolean());
            }
            LkAdtData onAdt = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(on.MapDirectory, "ektest_10_10.adt")), null, null, 10, 10);
            Assert.Contains(onAdt.Chunks, c => c.HoleMask != 0);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ApplyVerbatimWholeTileSurface_GatesFloatingLiquidAndCountsRejections()
    {
        const float ground = 100f;
        const int conformingIdx = (3 * 16) + 2;
        const int boundaryIdx = (5 * 16) + 6;
        const int floatingIdx = (9 * 16) + 11;

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[conformingIdx] = CreateTexturedChunk(CreateLiquidChunk(conformingIdx, ground));
        donorChunks[boundaryIdx] = CreateTexturedChunk(
            CreateLiquidChunk(boundaryIdx, ground + MapSurfaceTransferService.DonorLiquidGroundToleranceYards - 0.1f));
        donorChunks[floatingIdx] = CreateTexturedChunk(
            CreateLiquidChunk(floatingIdx, ground + MapSurfaceTransferService.DonorLiquidGroundToleranceYards + 0.1f));

        TileSurfaceData donor = new(
            [@"tileset\donor.blp"], donorChunks, null, 0u, "Donor");
        float[,] targetHeight = CreateConstantGrid(ground);

        TileSurfaceData result = MapSurfaceTransferService.ApplyVerbatimWholeTileSurface(
            donor, CreateConstantGrid(ground), DonorDihedralTransform.Identity, targetHeight,
            out int rejectedFloatingLiquidChunks);

        Assert.Equal(1, rejectedFloatingLiquidChunks);
        Assert.NotNull(result.Chunks[conformingIdx]!.LiquidData);
        Assert.NotNull(result.Chunks[boundaryIdx]!.LiquidData);
        Assert.Null(result.Chunks[floatingIdx]!.LiquidData);
        Assert.True(result.Chunks[floatingIdx]!.HasTextureData);
    }

    [Fact]
    public void HarmonizeCrossTileHeights_ReducesPostVerbatimSeamError()
    {
        Dictionary<(int TileX, int TileY), GuidedTileHeight> tiles = new()
        {
            [(0, 0)] = new GuidedTileHeight(0, 0, CreateConstantGrid(100f), GuidedTileTier.DonorAdt, true),
            [(1, 0)] = new GuidedTileHeight(1, 0, CreateConstantGrid(140f), GuidedTileTier.DonorAdt, true),
            [(0, 1)] = new GuidedTileHeight(0, 1, CreateConstantGrid(110f), GuidedTileTier.DonorAdt, true),
            [(1, 1)] = new GuidedTileHeight(1, 1, CreateConstantGrid(150f), GuidedTileTier.DonorAdt, true),
        };

        float before = WholeTileDonorCopyService.MeasureMaxSeamError(tiles);
        Assert.Equal(40f, before, precision: 3);

        float maxPostStitchSeamError = WholeTileDonorCopyService.HarmonizeCrossTileHeights(tiles);

        Assert.True(maxPostStitchSeamError < 1e-4f, $"Expected < 1e-4 yd, got {maxPostStitchSeamError}");
        Assert.Equal(maxPostStitchSeamError, WholeTileDonorCopyService.MeasureMaxSeamError(tiles), precision: 6);
        Assert.Equal(120f, tiles[(0, 0)].Height257[128, 256], precision: 3);
        Assert.Equal(120f, tiles[(1, 0)].Height257[128, 0], precision: 3);
        Assert.Equal(100f, tiles[(0, 0)].Height257[128, 128], precision: 3);
        Assert.Equal(150f, tiles[(1, 1)].Height257[128, 128], precision: 3);
    }

    [Fact]
    public void MatchDonors_IncludeFlatDonorsFlag_IndexesFlatIslandTiles()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            string mapDir = Path.Combine(clientRoot, "World", "Maps", "FlatIsland");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(Path.Combine(tempDir, "target"));

            LkWdtWriter.Write(
                Path.Combine(mapDir, "FlatIsland.wdt"),
                new HashSet<(int, int)> { (0, 0) },
                new LkWdtWriteOptions { HasMccv = false, HasBigAlpha = false });
            File.WriteAllBytes(
                Path.Combine(mapDir, "FlatIsland_0_0.adt"),
                LkAdtWriter.Build(new LkAdtData { MapName = "FlatIsland", TileX = 0, TileY = 0, Chunks = [] },
                    MapConversionTargetFormat.LkAdtV18));

            float[,] flatIsland = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    flatIsland[y, x] = 10f + (0.5f * x / 256f); // heightStd ~0.14 < 1.5, no minimap => lumaStd 0 < 4.0
            WdlWriter.Write(
                Path.Combine(mapDir, "FlatIsland.wdl"),
                [WdlWriter.ExtractTileHeightsFromAlpha(flatIsland, 0, 0)]);

            string defaultIndex = Path.Combine(tempDir, "default-index.json");
            int defaultExit = Program.Main([
                "match-donors", "--map", "ektarget", "--out", Path.Combine(tempDir, "default-manifest.json"),
                "--client-root", clientRoot, "--save-index", defaultIndex,
                "--guide-map-dir", Path.Combine(tempDir, "target"),
            ]);
            Assert.Equal(0, defaultExit);
            Assert.Empty(DonorClientIndex.Load(defaultIndex).Tiles);

            string includedIndex = Path.Combine(tempDir, "included-index.json");
            int includedExit = Program.Main([
                "match-donors", "--map", "ektarget", "--out", Path.Combine(tempDir, "included-manifest.json"),
                "--client-root", clientRoot, "--save-index", includedIndex,
                "--guide-map-dir", Path.Combine(tempDir, "target"),
                "--include-flat-donors",
            ]);
            Assert.Equal(0, includedExit);
            DonorTileDescriptor tile = Assert.Single(DonorClientIndex.Load(includedIndex).Tiles);
            Assert.Equal("FlatIsland", tile.MapName);
            Assert.Equal(0, tile.TileX);
            Assert.Equal(0, tile.TileY);
            Assert.True(tile.HeightStd < 1.5f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static float[,] CreateConstantGrid(float value)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = value;
        return grid;
    }

    private static void WriteBurgundyMinimapPng(string path)
    {
        using Image<Rgb24> image = new(128, 128);
        for (int y = 0; y < 128; y++)
            for (int x = 0; x < 128; x++)
                image[x, y] = new Rgb24(128, 26, 51);
        image.SaveAsPng(path);
    }

    private static AdtLiquidChunk CreateLiquidChunk(int chunkIndex, float height)
    {
        float[] heights = new float[81];
        Array.Fill(heights, height);
        return new AdtLiquidChunk(
            chunkIndex, null, null,
            [
                new AdtLiquidLayer(
                    1, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth, height, height,
                    0, 0, 8, 8, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
                    heights, new byte[81], null),
            ]);
    }

    private static TileChunkSurface CreateTexturedChunk(AdtLiquidChunk liquid) => new(
        [new LkMclyEntry(0u, 0u, 0u, 0u)],
        null, null, liquid, 0, 0, 0x40,
        Enumerable.Repeat((byte)128, 580).ToArray(), null, null, true);

    private static string CreateTestTempDir()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "measured-defect-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void CleanupTestTempDir(string path)
    {
        try { Directory.Delete(path, recursive: true); }
        catch (IOException) { }
    }
}
