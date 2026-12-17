using WowViewer.Core.IO.Maps;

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
