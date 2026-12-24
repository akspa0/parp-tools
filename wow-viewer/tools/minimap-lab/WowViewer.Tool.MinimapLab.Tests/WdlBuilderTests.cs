using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class WdlBuilderTests
{
    [Fact]
    public void NpyReader_Read2DFloat32_RoundTripsNpyWriterExactly()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string npyPath = Path.Combine(tempDir, "heights_257.npy");
            float[,] expected = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    expected[y, x] = ((y - 128) * 1.375f) + ((x - 128) * 0.625f) - 14.25f;
                }
            }

            NpyWriter.Write(npyPath, expected);
            float[,] actual = NpyReader.Read2DFloat32(npyPath);

            Assert.Equal(257, actual.GetLength(0));
            Assert.Equal(257, actual.GetLength(1));

            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    Assert.Equal(expected[y, x], actual[y, x]);
                }
            }
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void NpyReader_Read2DFloat32_SupportsNumPyV20AndRejectsUnsupportedDtypeOrRank()
    {
        using MemoryStream v2Stream = BuildNpyV20Stream(2, 3, [1.5f, -2.0f, 3.25f, 4.0f, -5.5f, 6.75f]);
        float[,] v2Data = NpyReader.Read2DFloat32(v2Stream, "v2_sample.npy");
        Assert.Equal(2, v2Data.GetLength(0));
        Assert.Equal(3, v2Data.GetLength(1));
        Assert.Equal(1.5f, v2Data[0, 0]);
        Assert.Equal(-2.0f, v2Data[0, 1]);
        Assert.Equal(3.25f, v2Data[0, 2]);
        Assert.Equal(4.0f, v2Data[1, 0]);
        Assert.Equal(-5.5f, v2Data[1, 1]);
        Assert.Equal(6.75f, v2Data[1, 2]);

        // 3D array must fail cleanly with rank error
        using MemoryStream rank3Stream = new();
        NpyWriter.Write(rank3Stream, new float[2, 2, 3]);
        rank3Stream.Position = 0;
        InvalidDataException rankEx = Assert.Throws<InvalidDataException>(
            () => NpyReader.Read2DFloat32(rank3Stream, "rank3.npy"));
        Assert.Contains("rank 3", rankEx.Message, StringComparison.OrdinalIgnoreCase);

        // Unsupported dtype (<f8) must fail cleanly
        using MemoryStream float64Stream = BuildCustomNpyV10HeaderStream("{'descr': '<f8', 'fortran_order': False, 'shape': (2, 2), }");
        InvalidDataException dtypeEx = Assert.Throws<InvalidDataException>(
            () => NpyReader.Read2DFloat32(float64Stream, "double.npy"));
        Assert.Contains("<f8", dtypeEx.Message, StringComparison.Ordinal);

        // Fortran order must fail cleanly
        using MemoryStream fortranStream = BuildCustomNpyV10HeaderStream("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }");
        InvalidDataException fortranEx = Assert.Throws<InvalidDataException>(
            () => NpyReader.Read2DFloat32(fortranStream, "fortran.npy"));
        Assert.Contains("Fortran", fortranEx.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void WdlBuilderCommand_EndToEnd_BuildsBinaryWdlFromThreeSyntheticTiles()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string heightsRoot = Path.Combine(tempDir, "heights");
            string outWdl = Path.Combine(tempDir, "out", "synthetic.wdl");

            WriteSyntheticTile(Path.Combine(heightsRoot, "10_20", "h_mcvt_pred.npy"), baseHeight: 20f, slopeY: 0.25f, slopeX: 0.10f);
            WriteSyntheticTile(Path.Combine(heightsRoot, "11_20", "h_mcvt_pred.npy"), baseHeight: -45f, slopeY: 0.15f, slopeX: 0.05f);
            WriteSyntheticTile(Path.Combine(heightsRoot, "32_32", "h_mcvt_pred.npy"), baseHeight: 180f, slopeY: 0.50f, slopeX: 0.20f);

            using StringWriter logOut = new();
            using StringWriter logErr = new();

            WdlBuilderResult buildResult = WdlBuilderCommand.Build(
                new WdlBuilderOptions(heightsRoot, outWdl),
                logOut,
                logErr);

            Assert.True(File.Exists(outWdl), "Expected binary .wdl output to exist.");
            Assert.Equal(3, buildResult.TilesWritten);
            Assert.Equal(0, buildResult.SkippedCount);
            Assert.Contains("tiles written: 3", logOut.ToString(), StringComparison.OrdinalIgnoreCase);

            WdlSummary summary = WdlSummaryReader.Read(outWdl);
            Assert.Equal(18u, summary.Version);
            Assert.Equal(3, summary.TileCount);

            Assert.True(summary.TryGetTile(10, 20, out WdlTileSummary? tile1020));
            Assert.NotNull(tile1020);
            Assert.Equal((short)20, tile1020!.MinHeight);
            Assert.Equal((short)Math.Round(20f + (256 * 0.25f) + (256 * 0.10f)), tile1020.MaxHeight);

            Assert.True(summary.TryGetTile(11, 20, out WdlTileSummary? tile1120));
            Assert.NotNull(tile1120);
            Assert.Equal((short)-45, tile1120!.MinHeight);
            Assert.Equal((short)Math.Round(-45f + (256 * 0.15f) + (256 * 0.05f)), tile1120.MaxHeight);

            Assert.True(summary.TryGetTile(32, 32, out WdlTileSummary? tile3232));
            Assert.NotNull(tile3232);
            Assert.Equal((short)180, tile3232!.MinHeight);
            Assert.Equal((short)Math.Round(180f + (256 * 0.50f) + (256 * 0.20f)), tile3232.MaxHeight);

            Assert.Equal(tile1120.MinHeight, buildResult.MinHeight);
            Assert.Equal(tile3232.MaxHeight, buildResult.MaxHeight);
            Assert.False(summary.TryGetTile(0, 0, out _));
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void WdlBuilderCommand_SupportsMapFilterMetaJsonAndPreferGtFallback()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string heightsRoot = Path.Combine(tempDir, "factors");
            string outWdl = Path.Combine(tempDir, "azeroth.wdl");

            // Map A: tile folder with meta.json overriding coordinates + both pred and gt files
            string tileA1 = Path.Combine(heightsRoot, "Azeroth", "custom_tile_folder");
            Directory.CreateDirectory(tileA1);
            File.WriteAllText(
                Path.Combine(tileA1, "meta.json"),
                """{"map": "Azeroth", "tile_x": 5, "tile_y": 7}""");
            WriteSyntheticTile(Path.Combine(tileA1, "h_mcvt_pred.npy"), baseHeight: 100f, slopeY: 0f, slopeX: 0f);
            WriteSyntheticTile(Path.Combine(tileA1, "h_mcvt.npy"), baseHeight: 250f, slopeY: 0f, slopeX: 0f);

            // Map A: tile folder with only h_mcvt.npy fallback and <map>_xx_yy naming
            WriteSyntheticTile(Path.Combine(heightsRoot, "Azeroth_06_07", "h_mcvt.npy"), baseHeight: 75f, slopeY: 0f, slopeX: 0f);

            // Map B: should be excluded when --map Azeroth is passed
            WriteSyntheticTile(Path.Combine(heightsRoot, "Kalimdor", "05_07", "h_mcvt_pred.npy"), baseHeight: -900f, slopeY: 0f, slopeX: 0f);

            WdlBuilderResult result = WdlBuilderCommand.Build(
                new WdlBuilderOptions(heightsRoot, outWdl, MapFilter: "Azeroth", PreferGroundTruth: true),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(2, result.TilesWritten);
            WdlSummary summary = WdlSummaryReader.Read(outWdl);
            Assert.Equal(2, summary.TileCount);

            Assert.True(summary.TryGetTile(5, 7, out WdlTileSummary? t57));
            Assert.Equal((short)250, t57!.MinHeight); // picked h_mcvt.npy because PreferGroundTruth=true
            Assert.Equal((short)250, t57.MaxHeight);

            Assert.True(summary.TryGetTile(6, 7, out WdlTileSummary? t67));
            Assert.Equal((short)75, t67!.MinHeight);
            Assert.Equal((short)75, t67.MaxHeight);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static void WriteSyntheticTile(string path, float baseHeight, float slopeY, float slopeX)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                grid[y, x] = baseHeight + (y * slopeY) + (x * slopeX);
            }
        }

        NpyWriter.Write(path, grid);
    }

    private static MemoryStream BuildNpyV20Stream(int rows, int cols, float[] values)
    {
        string dict = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}";
        int preambleLen = 12; // 6 magic + 2 version + 4 uint32 headerLen
        int unpadded = preambleLen + Encoding.ASCII.GetByteCount(dict) + 1;
        int pad = (64 - (unpadded % 64)) % 64;
        byte[] headerBytes = Encoding.ASCII.GetBytes(dict + new string(' ', pad) + "\n");

        MemoryStream ms = new();
        ReadOnlySpan<byte> preamble = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 2, 0];
        ms.Write(preamble);
        Span<byte> lenBuf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(lenBuf, (uint)headerBytes.Length);
        ms.Write(lenBuf);
        ms.Write(headerBytes);

        Span<byte> fBuf = stackalloc byte[4];
        foreach (float v in values)
        {
            BinaryPrimitives.WriteSingleLittleEndian(fBuf, v);
            ms.Write(fBuf);
        }

        ms.Position = 0;
        return ms;
    }

    private static MemoryStream BuildCustomNpyV10HeaderStream(string dict)
    {
        byte[] headerBytes = Encoding.ASCII.GetBytes(dict + "\n");
        MemoryStream ms = new();
        ReadOnlySpan<byte> preamble = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0];
        ms.Write(preamble);
        Span<byte> lenBuf = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(lenBuf, (ushort)headerBytes.Length);
        ms.Write(lenBuf);
        ms.Write(headerBytes);
        ms.Position = 0;
        return ms;
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_wdl_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
