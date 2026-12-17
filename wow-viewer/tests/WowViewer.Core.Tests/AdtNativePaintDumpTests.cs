using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 321 T003: the native paint dump must be deterministic (two runs byte-identical) in
/// single-file, directory and client whole-map modes.
/// </summary>
public sealed class AdtNativePaintDumpTests
{
    [Fact]
    public void Run_SingleFile_TwoRunsAreByteIdentical()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string adtPath = Path.Combine(root, "Test_1_2.adt");
            File.WriteAllBytes(adtPath, LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2)));
            string fileA = Path.Combine(root, "a_paint.bin");
            string fileB = Path.Combine(root, "b_paint.bin");

            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--input", adtPath, "--output", fileA]));
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--input", adtPath, "--output", fileB]));

            Assert.True(File.Exists(fileA));
            Assert.True(File.Exists(fileB));
            Assert.Equal(File.ReadAllBytes(fileA), File.ReadAllBytes(fileB));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_Directory_TwoRunsAreByteIdentical()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string inputDir = Path.Combine(root, "in");
            Directory.CreateDirectory(inputDir);
            File.WriteAllBytes(
                Path.Combine(inputDir, "Test_1_2.adt"),
                LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2)));
            File.WriteAllBytes(
                Path.Combine(inputDir, "Test_3_4.adt"),
                LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 3, 4)));
            string outA = Path.Combine(root, "out-a");
            string outB = Path.Combine(root, "out-b");

            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--input-dir", inputDir, "--output-dir", outA]));
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--input-dir", inputDir, "--output-dir", outB]));

            string[] filesA = Directory.GetFiles(outA)
                .Select(Path.GetFileName)
                .OrderBy(static name => name, StringComparer.Ordinal)
                .ToArray();
            string[] filesB = Directory.GetFiles(outB)
                .Select(Path.GetFileName)
                .OrderBy(static name => name, StringComparer.Ordinal)
                .ToArray();
            Assert.Equal(["Test_1_2_paint.bin", "Test_3_4_paint.bin"], filesA);
            Assert.Equal(filesA, filesB);
            foreach (string name in filesA)
            {
                Assert.Equal(
                    File.ReadAllBytes(Path.Combine(outA, name!)),
                    File.ReadAllBytes(Path.Combine(outB, name!)));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_ClientWholeMap_EnumeratesFromWdtAndIsDeterministic()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string clientRoot = Path.Combine(root, "client");
            Directory.CreateDirectory(clientRoot);
            byte[] wdt = LkWdtWriter.Build(new HashSet<(int, int)> { (1, 2), (3, 4), (5, 6) });
            MpqArchiveCatalogTests.CreateMpqArchive(
                Path.Combine(clientRoot, "common.mpq"),
                new MpqArchiveCatalogTests.MpqEntry(@"World\Maps\Test\Test.wdt", wdt),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Test\Test_1_2.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2))),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Test\Test_3_4.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 3, 4))));

            string outA = Path.Combine(root, "out-a");
            string outB = Path.Combine(root, "out-b");
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--client", clientRoot, "--map", "Test", "--output-dir", outA]));
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--client", clientRoot, "--map", "Test", "--output-dir", outB]));

            // Tile 5_6 is listed in the WDT but has no ADT: it is a named skip, not a file.
            string[] filesA = Directory.GetFiles(outA)
                .Select(Path.GetFileName)
                .OrderBy(static name => name, StringComparer.Ordinal)
                .ToArray();
            Assert.Equal(["Test_1_2_paint.bin", "Test_3_4_paint.bin"], filesA);
            foreach (string name in filesA)
            {
                Assert.Equal(
                    File.ReadAllBytes(Path.Combine(outA, name!)),
                    File.ReadAllBytes(Path.Combine(outB, name!)));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_ClientMapList_ProcessesEachMapInOrder()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string clientRoot = Path.Combine(root, "client");
            Directory.CreateDirectory(clientRoot);
            MpqArchiveCatalogTests.CreateMpqArchive(
                Path.Combine(clientRoot, "common.mpq"),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Alpha\Alpha.wdt",
                    LkWdtWriter.Build(new HashSet<(int, int)> { (0, 0) })),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Alpha\Alpha_0_0.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Alpha", 0, 0))),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Beta\Beta.wdt",
                    LkWdtWriter.Build(new HashSet<(int, int)> { (2, 3) })),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Beta\Beta_2_3.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Beta", 2, 3))));

            string outDir = Path.Combine(root, "out");
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--client", clientRoot, "--map", "Alpha,Beta", "--output-dir", outDir]));

            Assert.True(File.Exists(Path.Combine(outDir, "Alpha_0_0_paint.bin")));
            Assert.True(File.Exists(Path.Combine(outDir, "Beta_2_3_paint.bin")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_ClientAlphaWdt_ReadsTilesFromAlphaWdtNotLooseAdts()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string clientRoot = Path.Combine(root, "client");
            Directory.CreateDirectory(clientRoot);

            // Alpha 0.5.3 stores tiles inside the monolithic alpha WDT; there are no loose ADTs.
            // Build a 2-layer tile with a graded layer-1 alpha so the dump must read the WDT.
            const int Chunks = 16;
            var texIds = new int[Chunks, Chunks, 4];
            var layerMask = new bool[Chunks, Chunks, 4];
            var alphaPack = new float[256, 256, 4];
            for (int cy = 0; cy < Chunks; cy++)
            {
                for (int cx = 0; cx < Chunks; cx++)
                {
                    texIds[cx, cy, 0] = 0;
                    texIds[cx, cy, 1] = 1;
                    layerMask[cx, cy, 0] = true;
                    layerMask[cx, cy, 1] = true;
                }
            }
            for (int y = 0; y < 256; y++)
                for (int x = 0; x < 256; x++)
                    alphaPack[y, x, 1] = 0.5f;

            var tile = new AlphaTileData(
                sourcePath: "alpha-test",
                heightmap: new float[257, 257],
                mcalAlphaPack: alphaPack,
                mclyTextureIds: texIds,
                mclyLayerMask: layerMask,
                holeMask: new bool[Chunks, Chunks],
                textureNames: ["a.blp", "b.blp"],
                modelPlacements: [],
                worldModelPlacements: [],
                liquidChunks: []);
            byte[] wdt = AlphaWdtWriter.Build("Test", new Dictionary<(int, int), AlphaTileData> { [(1, 2)] = tile });
            Assert.True(AlphaWdtReader.IsAlphaWdt(wdt));

            MpqArchiveCatalogTests.CreateMpqArchive(
                Path.Combine(clientRoot, "common.mpq"),
                new MpqArchiveCatalogTests.MpqEntry(@"World\Maps\Test\Test.wdt", wdt));

            string outDir = Path.Combine(root, "out");
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(["--client", clientRoot, "--map", "Test", "--output-dir", outDir]));

            string paintPath = Path.Combine(outDir, "Test_1_2_paint.bin");
            Assert.True(File.Exists(paintPath));
            byte[] paint = File.ReadAllBytes(paintPath);
            Assert.Equal("PAINT1", System.Text.Encoding.ASCII.GetString(paint, 0, 6));
            Assert.Equal(1, BitConverter.ToInt32(paint, 6));
            Assert.Equal(2, BitConverter.ToInt32(paint, 10));
            Assert.Equal(256, BitConverter.ToInt32(paint, 14));

            // First chunk: 2 layers, layer 0 texId 0, layer 1 texId 1 with non-zero alpha.
            int at = 18;
            Assert.Equal(2, BitConverter.ToInt32(paint, at));
            at += 4;
            Assert.Equal(0, BitConverter.ToInt32(paint, at)); // layer 0 texId
            at += 16 + 4096; // layer 0 entry + empty alpha
            Assert.Equal(1, BitConverter.ToInt32(paint, at)); // layer 1 texId
            at += 16;
            Assert.Contains(paint.AsSpan(at, 4096).ToArray(), b => b > 0);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_ClientBoundedTiles_StillWritesOnlyRequestedTiles()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string clientRoot = Path.Combine(root, "client");
            Directory.CreateDirectory(clientRoot);
            MpqArchiveCatalogTests.CreateMpqArchive(
                Path.Combine(clientRoot, "common.mpq"),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Test\Test.wdt",
                    LkWdtWriter.Build(new HashSet<(int, int)> { (1, 2), (3, 4) })),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Test\Test_1_2.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2))),
                new MpqArchiveCatalogTests.MpqEntry(
                    @"World\Maps\Test\Test_3_4.adt",
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 3, 4))));

            string outDir = Path.Combine(root, "out");
            Assert.Equal(0, AdtNativePaintDumpSupport.Run(
                ["--client", clientRoot, "--map", "Test", "--tiles", "1_2", "--output-dir", outDir]));

            Assert.True(File.Exists(Path.Combine(outDir, "Test_1_2_paint.bin")));
            Assert.False(File.Exists(Path.Combine(outDir, "Test_3_4_paint.bin")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
