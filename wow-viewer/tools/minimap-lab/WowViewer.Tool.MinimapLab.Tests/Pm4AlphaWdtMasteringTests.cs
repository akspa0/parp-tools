using System.Numerics;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Focused synthetic tests for Alpha 0.5.3 monolithic WDT PM4 mastering (no real-client MPQ reads).
/// </summary>
public sealed class Pm4AlphaWdtMasteringTests
{
    private const string MapName = "Azeroth";
    private const float MapOrigin = 17066.66666f;
    private const float TileSize = 533.33333f * 16f;

    [Fact]
    public void MasterMapFromAlphaWdt_WritesPm4WithMprr_FromSyntheticAlphaWdt()
    {
        using TempTestDir root = new();
        string outDir = root.SubDir("pm4_out");
        byte[] wdt = BuildSyntheticAlphaWdt([(0, 0), (1, 0)]);

        Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapFromAlphaWdt(
            wdt, MapName, outDir, Pm4MasteringOptions.MprrOnlyDefault);

        Assert.Equal(2, report.TilesMastered);
        Assert.Equal(0, report.TilesSkipped);
        Assert.Empty(report.Warnings);
        Assert.Equal(2, report.Tiles.Count);
        Assert.All(report.Tiles, t => Assert.True(t.MprrNodeCount > 0));

        foreach ((int x, int y) in new[] { (0, 0), (1, 0) })
        {
            string pm4Path = Path.Combine(outDir, $"{MapName}_{x:D2}_{y:D2}.pm4");
            Assert.True(File.Exists(pm4Path), $"Expected PM4 tile: {pm4Path}");
            byte[] pm4Bytes = File.ReadAllBytes(pm4Path);
            Assert.Contains("RRPM", Encoding.ASCII.GetString(pm4Bytes), StringComparison.Ordinal);
        }
    }

    [Fact]
    public void MasterMapFromAlphaWdt_SkipExisting_ResumesWithoutRewriting()
    {
        using TempTestDir root = new();
        string outDir = root.SubDir("pm4_out");
        byte[] wdt = BuildSyntheticAlphaWdt([(0, 0), (1, 0)]);

        Pm4MapMasteringReport first = Pm4MapMasteringService.MasterMapFromAlphaWdt(
            wdt, MapName, outDir, Pm4MasteringOptions.MprrOnlyDefault);
        Assert.Equal(2, first.TilesMastered);

        string pm4Path = Path.Combine(outDir, $"{MapName}_00_00.pm4");
        DateTime originalWrite = File.GetLastWriteTimeUtc(pm4Path);
        byte[] originalBytes = File.ReadAllBytes(pm4Path);

        List<Pm4TileMasteringProgress> progress = [];
        Pm4MapMasteringReport second = Pm4MapMasteringService.MasterMapFromAlphaWdt(
            wdt,
            MapName,
            outDir,
            Pm4MasteringOptions.MprrOnlyDefault,
            skipExisting: true,
            onTileProgress: progress.Add);

        Assert.Equal(0, second.TilesMastered);
        Assert.Equal(2, second.TilesSkipped);
        Assert.Empty(second.Warnings);
        Assert.Equal(2, progress.Count);
        Assert.All(progress, p => Assert.True(p.Skipped));
        Assert.Equal(originalBytes, File.ReadAllBytes(pm4Path));
        Assert.Equal(originalWrite, File.GetLastWriteTimeUtc(pm4Path));
    }

    [Fact]
    public void MasterMapFromAlphaWdt_TileFilter_MastersOnlyRequestedTiles()
    {
        using TempTestDir root = new();
        string outDir = root.SubDir("pm4_out");
        byte[] wdt = BuildSyntheticAlphaWdt([(0, 0), (1, 0), (2, 0)]);

        Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapFromAlphaWdt(
            wdt,
            MapName,
            outDir,
            Pm4MasteringOptions.MprrOnlyDefault,
            tileFilter: [(2, 0)]);

        Assert.Equal(1, report.TilesMastered);
        Assert.Equal(0, report.TilesSkipped);
        Assert.Empty(report.Warnings);
        Assert.True(File.Exists(Path.Combine(outDir, $"{MapName}_02_00.pm4")));
        Assert.False(File.Exists(Path.Combine(outDir, $"{MapName}_00_00.pm4")));
        Assert.False(File.Exists(Path.Combine(outDir, $"{MapName}_01_00.pm4")));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Pm4MasterCommand_Alpha053ClientRoot_MastersFromMonolithicWdt(bool allMaps)
    {
        using TempTestDir root = new();
        string clientRoot = root.SubDir("client_053");
        string outDir = root.SubDir("pm4_out");
        string mapDir = Path.Combine(clientRoot, "World", "Maps", MapName);
        Directory.CreateDirectory(mapDir);

        byte[] wdt = BuildSyntheticAlphaWdt([(0, 0), (1, 0)]);
        File.WriteAllBytes(Path.Combine(mapDir, $"{MapName}.wdt"), wdt);

        string[] args = allMaps
            ? ["--client-root", clientRoot, "--all-maps", "--out", outDir, "--mprr-only", "--jobs", "1"]
            : ["--client-root", clientRoot, "--map", MapName, "--out", outDir, "--mprr-only", "--jobs", "1"];

        int exit = Pm4MasterCommand.Run(args);

        Assert.Equal(0, exit);

        string mapOutDir = allMaps ? Path.Combine(outDir, MapName) : outDir;
        string reportPath = Path.Combine(mapOutDir, "pm4-master-report.json");
        Assert.True(File.Exists(reportPath), $"Expected report: {reportPath}");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(reportPath));
        Assert.Equal(2, doc.RootElement.GetProperty("tiles_mastered").GetInt32());
        Assert.Equal(0, doc.RootElement.GetProperty("warning_count").GetInt32());
        Assert.DoesNotContain("ADT not found in archive", File.ReadAllText(reportPath), StringComparison.Ordinal);

        foreach ((int x, int y) in new[] { (0, 0), (1, 0) })
        {
            string pm4Path = Path.Combine(mapOutDir, $"{MapName}_{x:D2}_{y:D2}.pm4");
            Assert.True(File.Exists(pm4Path), $"Expected PM4 tile: {pm4Path}");
            Assert.Contains("RRPM", Encoding.ASCII.GetString(File.ReadAllBytes(pm4Path)), StringComparison.Ordinal);
        }
    }

    private static byte[] BuildSyntheticAlphaWdt(IReadOnlyList<(int X, int Y)> coords)
    {
        Dictionary<(int, int), AlphaTileData> tiles = [];
        foreach ((int x, int y) in coords)
            tiles[(x, y)] = BuildSyntheticAlphaTile(x, y);
        return AlphaWdtWriter.Build(MapName, tiles);
    }

    private static AlphaTileData BuildSyntheticAlphaTile(int tileX, int tileY)
    {
        float[,] heightmap = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                heightmap[y, x] = 100f + (x * 0.01f);

        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        bool[,] holes = new bool[16, 16];
        float[,,] alphaPack = new float[256, 256, 4];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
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

        List<AlphaModelPlacement> models =
        [
            new AlphaModelPlacement(
                0,
                @"tileset\alpha_doodad.mdx",
                4242,
                new Vector3(
                    MapOrigin - (tileY * TileSize) - 100f,
                    MapOrigin - (tileX * TileSize) - 100f,
                    100f),
                Vector3.Zero,
                1f),
        ];

        return new AlphaTileData(
            sourcePath: "synthetic-alpha",
            heightmap: heightmap,
            mcalAlphaPack: alphaPack,
            mclyTextureIds: texIds,
            mclyLayerMask: layerMask,
            holeMask: holes,
            textureNames: [@"tileset\alpha_grass.blp", @"tileset\alpha_dirt.blp"],
            modelPlacements: models,
            worldModelPlacements: [],
            liquidChunks: []);
    }

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "pm4_alpha_wdt_tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(RootPath);
        }

        public string SubDir(string relative)
        {
            string path = Path.Combine(RootPath, relative);
            Directory.CreateDirectory(path);
            return path;
        }

        public void Dispose()
        {
            if (Directory.Exists(RootPath))
                Directory.Delete(RootPath, recursive: true);
        }
    }
}
