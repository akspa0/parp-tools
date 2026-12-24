using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MapBuilderTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = 33.3333333f;

    [Fact]
    public void NpyReader_Read3DFloat32_RoundTripsNpyWriterExactly()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string npyPath = Path.Combine(tempDir, "normals_257.npy");
            float[,,] expected = new float[257, 257, 3];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    expected[y, x, 0] = (y - 128) / 256f;
                    expected[y, x, 1] = (x - 128) / 256f;
                    expected[y, x, 2] = 0.875f;
                }
            }

            NpyWriter.Write(npyPath, expected);
            float[,,] actual = NpyReader.Read3DFloat32(npyPath);

            Assert.Equal(257, actual.GetLength(0));
            Assert.Equal(257, actual.GetLength(1));
            Assert.Equal(3, actual.GetLength(2));

            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    Assert.Equal(expected[y, x, 0], actual[y, x, 0]);
                    Assert.Equal(expected[y, x, 1], actual[y, x, 1]);
                    Assert.Equal(expected[y, x, 2], actual[y, x, 2]);
                }
            }

            // 2D array must fail cleanly with rank error
            using MemoryStream rank2Stream = new();
            NpyWriter.Write(rank2Stream, new float[4, 4]);
            rank2Stream.Position = 0;
            InvalidDataException rankEx = Assert.Throws<InvalidDataException>(
                () => NpyReader.Read3DFloat32(rank2Stream, "rank2.npy"));
            Assert.Contains("rank 2", rankEx.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapBuilderCommand_EndToEnd_BuildsLkMapWithCalibratedBgraMccvNormalsAndWdl()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string predRoot = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");

            // Tile (32, 32): tilted plane with explicit normals and crisp quadrant-colored albedo
            string tile3232Dir = Path.Combine(predRoot, "32_32");
            float[,] height3232 = CreateTiltedHeightGrid(baseZ: 100f, slopeY: 0.4f, slopeX: 0.2f);
            float[,,] normals3232 = CreateUniformNormalGrid(nx: 0.25f, ny: -0.50f, nz: 0.8291562f);
            NpyWriter.Write(Path.Combine(tile3232Dir, "h_mcvt_pred.npy"), height3232);
            NpyWriter.Write(Path.Combine(tile3232Dir, "n_mcnr_pred.npy"), normals3232);
            WriteRedBlueAlbedoPng(Path.Combine(tile3232Dir, "a_albedo_pred.png"));

            // Tile (33, 32): tilted plane without explicit normals (tests central-difference fallback)
            string tile3332Dir = Path.Combine(predRoot, "33_32");
            float[,] height3332 = CreateTiltedHeightGrid(baseZ: 40f, slopeY: 0.3f, slopeX: 0.1f);
            NpyWriter.Write(Path.Combine(tile3332Dir, "h_mcvt_pred.npy"), height3332);
            WriteRedBlueAlbedoPng(Path.Combine(tile3332Dir, "a_albedo_pred.png"));

            using StringWriter logOut = new();
            using StringWriter logErr = new();

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predRoot,
                    MapName: "development",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Albedo,
                    MccvGain: 1.0f,
                    MccvSharpen: 0.0f,
                    HeightScale: 1.0f,
                    BuildWdl: true),
                logOut,
                logErr);

            string expectedMapDir = Path.Combine(outDir, "World", "Maps", "development");
            string expectedWdt = Path.Combine(expectedMapDir, "development.wdt");
            string expectedWdl = Path.Combine(expectedMapDir, "development.wdl");
            string expectedAdt3232 = Path.Combine(expectedMapDir, "development_32_32.adt");
            string expectedAdt3332 = Path.Combine(expectedMapDir, "development_33_32.adt");

            Assert.Equal(Path.GetFullPath(expectedMapDir), result.MapDirectory);
            Assert.Equal(Path.GetFullPath(expectedWdt), result.WdtPath);
            Assert.Equal(Path.GetFullPath(expectedWdl), result.WdlPath);
            Assert.Equal(2, result.TilesWritten);
            Assert.Equal(2, result.MccvTilesWritten);
            Assert.Equal(0, result.SkippedCount);

            Assert.True(File.Exists(expectedWdt));
            Assert.True(File.Exists(expectedWdl));
            Assert.True(File.Exists(expectedAdt3232));
            Assert.True(File.Exists(expectedAdt3332));

            // Read back development_32_32.adt via LkAdtReader
            LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(expectedAdt3232), null, null, 32, 32);
            Assert.Equal(256, adt.Chunks.Count);
            Assert.Empty(adt.TextureNames);

            sbyte expectedNx = (sbyte)MathF.Round(0.25f * 127f);
            sbyte expectedNy = (sbyte)MathF.Round(-0.50f * 127f);
            sbyte expectedNz = (sbyte)MathF.Round(0.8291562f * 127f);

            for (int chunkY = 0; chunkY < 16; chunkY++)
            {
                for (int chunkX = 0; chunkX < 16; chunkX++)
                {
                    LkMcnkData chunk = adt.Chunks[(chunkY * 16) + chunkX];
                    Assert.Equal(chunkX, chunk.IndexX);
                    Assert.Equal(chunkY, chunk.IndexY);
                    Assert.Equal(0, chunk.NLayers);
                    Assert.Empty(chunk.Layers);

                    float expectedPosX = MapOrigin - (32 * TileSize) - (chunkY * ChunkSize);
                    float expectedPosY = MapOrigin - (32 * TileSize) - (chunkX * ChunkSize);
                    Assert.Equal(expectedPosX, chunk.PosX, precision: 2);
                    Assert.Equal(expectedPosY, chunk.PosY, precision: 2);

                    // For monotonically increasing height grid, vertex 0 (top-left of chunk) is min = BaseHeight
                    TerrainVertexLattice.ResolveDenseCoordinates(chunkX, chunkY, 0, out int sX0, out int sY0);
                    Assert.Equal(height3232[sY0, sX0], chunk.BaseHeight, precision: 4);

                    Assert.Equal(145, chunk.Heights.Length);
                    for (int i = 0; i < 145; i++)
                    {
                        TerrainVertexLattice.ResolveDenseCoordinates(chunkX, chunkY, i, out int sX, out int sY);
                        float reconstructedZ = chunk.BaseHeight + chunk.Heights[i];
                        Assert.InRange(MathF.Abs(reconstructedZ - height3232[sY, sX]), 0f, 1e-4f);
                    }

                    Assert.Equal(448, chunk.Normals.Length);
                    Assert.Equal(expectedNx, unchecked((sbyte)chunk.Normals[0]));
                    Assert.Equal(expectedNy, unchecked((sbyte)chunk.Normals[1]));
                    Assert.Equal(expectedNz, unchecked((sbyte)chunk.Normals[2]));

                    Assert.NotNull(chunk.MccvColors);
                    Assert.Equal(580, chunk.MccvColors!.Length);
                }
            }

            // Verify BGRA MCCV order at top-left (pure red -> B=0, G=0, R≈128, A=255)
            LkMcnkData topLeftChunk = adt.Chunks[0];
            byte[] tlMccv = topLeftChunk.MccvColors!;
            Assert.Equal(0, tlMccv[0]);               // B
            Assert.Equal(0, tlMccv[1]);               // G
            Assert.InRange(tlMccv[2], 127, 128);      // R (~127.5)
            Assert.Equal(255, tlMccv[3]);             // A

            // Verify BGRA MCCV order at bottom-right (pure blue -> B≈128, G=0, R=0, A=255)
            LkMcnkData bottomRightChunk = adt.Chunks[255];
            byte[] brMccv = bottomRightChunk.MccvColors!;
            int lastOff = 144 * 4;
            Assert.InRange(brMccv[lastOff + 0], 127, 128); // B (~127.5)
            Assert.Equal(0, brMccv[lastOff + 1]);          // G
            Assert.Equal(0, brMccv[lastOff + 2]);          // R
            Assert.Equal(255, brMccv[lastOff + 3]);        // A

            // Verify central-difference normals on tile (33, 32):
            // dh/drow = 0.3 / (533.3333333 / 256) > 0 => nx > 0; dh/dcol = 0.1 / dx > 0 => ny > 0; nz > 0
            LkAdtData adt3332 = LkAdtReader.Read(File.ReadAllBytes(expectedAdt3332), null, null, 33, 32);
            LkMcnkData centerChunk = adt3332.Chunks[(8 * 16) + 8];
            sbyte cdNx = unchecked((sbyte)centerChunk.Normals[0]);
            sbyte cdNy = unchecked((sbyte)centerChunk.Normals[1]);
            sbyte cdNz = unchecked((sbyte)centerChunk.Normals[2]);
            Assert.True(cdNx > 0, $"Expected positive nx for positive dh/drow, got {cdNx}");
            Assert.True(cdNy > 0, $"Expected positive ny for positive dh/dcol, got {cdNy}");
            Assert.True(cdNx > cdNy, $"Expected nx > ny since slopeY (0.3) > slopeX (0.1), got nx={cdNx}, ny={cdNy}");
            Assert.True(cdNz > 100, $"Expected large positive nz, got {cdNz}");

            // Verify WDL contains both tiles
            WdlSummary wdlSummary = WdlSummaryReader.Read(expectedWdl);
            Assert.Equal(2, wdlSummary.TileCount);
            Assert.True(wdlSummary.TryGetTile(32, 32, out _));
            Assert.True(wdlSummary.TryGetTile(33, 32, out _));
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapBuilderCommand_MccvNoneAndBaseTexture_OmitsMccvAndPopulatesMtexMcly()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string predRoot = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string tileDir = Path.Combine(predRoot, "05_09");

            NpyWriter.Write(Path.Combine(tileDir, "h_mcvt_pred.npy"), CreateTiltedHeightGrid(10f, 0f, 0f));
            WriteRedBlueAlbedoPng(Path.Combine(tileDir, "a_albedo_pred.png"));

            const string baseTex = @"tileset\generic\white.blp";
            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predRoot,
                    MapName: "testmap",
                    OutputDir: outDir,
                    BaseTexture: baseTex,
                    MccvSource: MccvSourceMode.None,
                    BuildWdl: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(1, result.TilesWritten);
            Assert.Equal(0, result.MccvTilesWritten);
            Assert.Null(result.WdlPath);
            Assert.False(File.Exists(Path.Combine(result.MapDirectory, "testmap.wdl")));

            // Verify unpadded filename (5_9, not 05_09)
            string adtPath = Path.Combine(result.MapDirectory, "testmap_5_9.adt");
            Assert.True(File.Exists(adtPath));

            LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, 5, 9);
            Assert.Single(adt.TextureNames);
            Assert.Equal(baseTex, adt.TextureNames[0]);
            Assert.Equal(256, adt.Chunks.Count);

            foreach (LkMcnkData chunk in adt.Chunks)
            {
                Assert.Null(chunk.MccvColors);
                Assert.Equal(1, chunk.NLayers);
                Assert.Single(chunk.Layers);
                Assert.Equal(0u, chunk.Layers[0].TextureId);
            }
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapBuilderCommand_HarmonizesMismatchedCrossTileMccvBordersToZeroSeamJump()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string predRoot = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");

            // Three tiles forming an L-junction with intentionally mismatched solid albedo colors:
            // (10, 10): red, (11, 10): cyan, (10, 11): yellow
            WriteSolidTile(Path.Combine(predRoot, "10_10"), new Rgba32(240, 40, 40, 255));
            WriteSolidTile(Path.Combine(predRoot, "11_10"), new Rgba32(40, 220, 220, 255));
            WriteSolidTile(Path.Combine(predRoot, "10_11"), new Rgba32(230, 220, 40, 255));

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predRoot,
                    MapName: "seammap",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Albedo,
                    MccvGain: 1.0f,
                    MccvSharpen: 0.0f,
                    BuildWdl: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(3, result.TilesWritten);
            Assert.Equal(3, result.MccvTilesWritten);
            Assert.Equal(0f, result.MaxMccvSeamDiff);

            LkAdtData adt1010 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(result.MapDirectory, "seammap_10_10.adt")), null, null, 10, 10);
            LkAdtData adt1110 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(result.MapDirectory, "seammap_11_10.adt")), null, null, 11, 10);
            LkAdtData adt1011 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(result.MapDirectory, "seammap_10_11.adt")), null, null, 10, 11);

            // Verify exact 0 byte jump along vertical shared border (10,10) right col vs (11,10) left col
            for (int cy = 0; cy < 16; cy++)
            {
                LkMcnkData leftChunk = adt1010.Chunks[(cy * 16) + 15];
                LkMcnkData rightChunk = adt1110.Chunks[cy * 16];
                for (int row = 0; row < 9; row++)
                {
                    int idxRightCol = (row * 17) + 8;
                    int idxLeftCol = row * 17;
                    for (int ch = 0; ch < 4; ch++)
                    {
                        byte a = leftChunk.MccvColors![(idxRightCol * 4) + ch];
                        byte b = rightChunk.MccvColors![(idxLeftCol * 4) + ch];
                        Assert.Equal(a, b);
                    }
                }
            }

            // Verify exact 0 byte jump along horizontal shared border (10,10) bottom row vs (10,11) top row
            for (int cx = 0; cx < 16; cx++)
            {
                LkMcnkData topChunk = adt1010.Chunks[(15 * 16) + cx];
                LkMcnkData botChunk = adt1011.Chunks[cx];
                for (int col = 0; col < 9; col++)
                {
                    int idxBotRow = 136 + col;
                    int idxTopRow = col;
                    for (int ch = 0; ch < 4; ch++)
                    {
                        byte a = topChunk.MccvColors![(idxBotRow * 4) + ch];
                        byte b = botChunk.MccvColors![(idxTopRow * 4) + ch];
                        Assert.Equal(a, b);
                    }
                }
            }

            // Verify interior pixels of (10, 10) kept their original red color untouched (only 4-px border feathered)
            LkMcnkData centerChunk = adt1010.Chunks[(8 * 16) + 8];
            byte[] cMccv = centerChunk.MccvColors!;
            Assert.InRange(cMccv[0], 19, 21);   // B (~40/255 * 127.5 = 20)
            Assert.InRange(cMccv[1], 19, 21);   // G (~20)
            Assert.InRange(cMccv[2], 119, 121); // R (~240/255 * 127.5 = 120)
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static void WriteSolidTile(string tileDir, Rgba32 color)
    {
        Directory.CreateDirectory(tileDir);
        NpyWriter.Write(Path.Combine(tileDir, "h_mcvt_pred.npy"), CreateTiltedHeightGrid(20f, 0f, 0f));
        using Image<Rgba32> img = new(64, 64, color);
        img.SaveAsPng(Path.Combine(tileDir, "a_albedo_pred.png"));
    }

    private static float[,] CreateTiltedHeightGrid(float baseZ, float slopeY, float slopeX)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                grid[y, x] = baseZ + (y * slopeY) + (x * slopeX);
            }
        }

        return grid;
    }

    private static float[,,] CreateUniformNormalGrid(float nx, float ny, float nz)
    {
        float[,,] grid = new float[257, 257, 3];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                grid[y, x, 0] = nx;
                grid[y, x, 1] = ny;
                grid[y, x, 2] = nz;
            }
        }

        return grid;
    }

    private static void WriteRedBlueAlbedoPng(string path)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        using Image<Rgba32> img = new(256, 256);
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
            {
                // Top-left half pure red (255, 0, 0); bottom-right half pure blue (0, 0, 255)
                img[x, y] = (x < 128 && y < 128)
                    ? new Rgba32(255, 0, 0, 255)
                    : new Rgba32(0, 0, 255, 255);
            }
        }

        img.SaveAsPng(path);
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_map_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
