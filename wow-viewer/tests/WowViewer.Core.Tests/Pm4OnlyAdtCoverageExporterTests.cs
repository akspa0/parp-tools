using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 Slice F: PM4-only ADT coverage. Pins generation-skip semantics (base-covered tiles are
/// not regenerated), WDT union tile count, determinism (two runs byte-identical on the generated
/// set), MCCV bake onto freshly generated ADTs, the optional Museum texture overlay, the optional
/// MCCV sharpen filter, and that a generated ADT reads back cleanly (256 chunks, no placements).
/// Skips silently when the real test_data fixtures are absent.
/// </summary>
public sealed class Pm4OnlyAdtCoverageExporterTests
{
    // Both are pm4-only tiles (no base ADT in the real corpus), have minimap PNGs and Museum ADTs.
    private const int TileA = 0, TileAY = 2;   // 0_2  (also used as a fake base-covered tile)
    private const int TileB = 1, TileBY = 2;   // 1_2  (the tile we actually generate in tests)

    [Fact]
    public void Coverage_GeneratesOnlyMissingTiles_AndDeclaresUnionWdt()
    {
        (string pm4A, string pm4B, string pngB, string? museumB) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pm4A is null || pm4B is null || pngB is null)
            return;

        using var root = new TempDir("pm4-only-coverage");
        string pm4Dir = root.Path("pm4");
        string baseDir = root.Path("base");
        string outDir = root.Path("out");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(baseDir);
        File.Copy(pm4A, Path.Combine(pm4Dir, Path.GetFileName(pm4A)));
        File.Copy(pm4B, Path.Combine(pm4Dir, Path.GetFileName(pm4B)));
        // Fake base ADT for tile A -> it must be skipped (counted base-covered, not generated).
        File.WriteAllText(Path.Combine(baseDir, $"development_{TileA}_{TileAY}.adt"), "not-a-real-adt-but-name-counts");

        var exporter = new Pm4OnlyAdtCoverageExporter();
        Pm4OnlyCoverageResult r = exporter.Export(
            pm4Dir, baseDir, outDir, "development",
            minimapDirectory: Path.GetDirectoryName(pngB),
            bakeTileFilter: [$"{TileB}_{TileBY}"],
            writeWdt: true);

        Assert.Equal(2, r.Pm4Tiles);
        Assert.Equal(1, r.BaseCoveredTiles);
        Assert.Equal(1, r.GeneratedTiles);
        Assert.Equal([$"{TileB}_{TileBY}"], r.GeneratedTileIds);
        Assert.Equal(1, r.BakedTiles);
        // Union WDT = 1 base tile + 1 generated tile.
        Assert.Equal(2, r.WdtTileCount);
        Assert.True(File.Exists(r.WdtPath));

        // Generated ADT reads back cleanly as 256 chunks with no placements.
        byte[] bytes = File.ReadAllBytes(Path.Combine(outDir, $"development_{TileB}_{TileBY}.adt"));
        LkAdtData adt = LkAdtReader.Read(bytes, null, null, TileB, TileBY);
        Assert.Equal(256, adt.Chunks.Count);
        Assert.Empty(adt.WorldModelPlacements);
        Assert.Empty(adt.ModelPlacements);
    }

    [Fact]
    public void Coverage_IsDeterministicAcrossTwoRuns()
    {
        (string pm4A, string pm4B, string pngB, string? museumB) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pm4A is null || pm4B is null || pngB is null)
            return;

        using var root = new TempDir("pm4-only-coverage-det");
        string pm4Dir = root.Path("pm4");
        string baseDir = root.Path("base");
        string out1 = root.Path("out1");
        string out2 = root.Path("out2");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(baseDir);
        File.Copy(pm4A, Path.Combine(pm4Dir, Path.GetFileName(pm4A)));
        File.Copy(pm4B, Path.Combine(pm4Dir, Path.GetFileName(pm4B)));
        File.WriteAllText(Path.Combine(baseDir, $"development_{TileA}_{TileAY}.adt"), "base");

        var exporter = new Pm4OnlyAdtCoverageExporter();
        Pm4OnlyCoverageResult a = exporter.Export(
            pm4Dir, baseDir, out1, "development",
            minimapDirectory: Path.GetDirectoryName(pngB),
            bakeTileFilter: [$"{TileB}_{TileBY}"],
            museumAdtDirectory: museumB is null ? null : Path.GetDirectoryName(museumB),
            mccvFilter: MccvBakeFilters.MuseumStyle,
            writeWdt: true);
        Pm4OnlyCoverageResult b = exporter.Export(
            pm4Dir, baseDir, out2, "development",
            minimapDirectory: Path.GetDirectoryName(pngB),
            bakeTileFilter: [$"{TileB}_{TileBY}"],
            museumAdtDirectory: museumB is null ? null : Path.GetDirectoryName(museumB),
            mccvFilter: MccvBakeFilters.MuseumStyle,
            writeWdt: true);

        Assert.Equal(File.ReadAllBytes(Path.Combine(out1, $"development_{TileB}_{TileBY}.adt")),
                     File.ReadAllBytes(Path.Combine(out2, $"development_{TileB}_{TileBY}.adt")));
        Assert.Equal(File.ReadAllBytes(Path.Combine(out1, "development.wdt")),
                     File.ReadAllBytes(Path.Combine(out2, "development.wdt")));
    }

    [Fact]
    public void Bake_AppliesMccvToFreshlyGeneratedAdt()
    {
        (string pm4A, string pm4B, string pngB, string? museumB) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pm4A is null || pm4B is null || pngB is null)
            return;

        using var root = new TempDir("pm4-only-coverage-bake");
        string pm4Dir = root.Path("pm4");
        string baseDir = root.Path("base");
        string outDir = root.Path("out");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(baseDir);
        File.Copy(pm4A, Path.Combine(pm4Dir, Path.GetFileName(pm4A)));
        File.Copy(pm4B, Path.Combine(pm4Dir, Path.GetFileName(pm4B)));
        File.WriteAllText(Path.Combine(baseDir, $"development_{TileA}_{TileAY}.adt"), "base");

        var exporter = new Pm4OnlyAdtCoverageExporter();
        Pm4OnlyCoverageResult r = exporter.Export(
            pm4Dir, baseDir, outDir, "development",
            minimapDirectory: Path.GetDirectoryName(pngB),
            bakeTileFilter: [$"{TileB}_{TileBY}"],
            writeWdt: false);

        Assert.Equal(1, r.BakedTiles);
        Assert.Contains($"{TileB}_{TileBY}", r.BakedTileIds);

        // The baked tile carries MCCV payloads on all 256 chunks with flag 0x40.
        MccvProbeResult probe = MccvMinimapBaker.ProbeDirectory(outDir, "development", [$"{TileB}_{TileBY}"]);
        Assert.Equal(256, probe.ChunksWithMccvPayload);
        Assert.Equal(256, probe.ChunksWithFlag);
        Assert.Equal(1, probe.AdtsWithAnyMccvPayload);
    }

    [Fact]
    public void MuseumTextureOverlay_TransfersTexturesOntoGeneratedAdt()
    {
        (string pm4A, string pm4B, string pngB, string? museumB) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pm4A is null || pm4B is null || museumB is null)
            return;

        using var root = new TempDir("pm4-only-coverage-overlay");
        string pm4Dir = root.Path("pm4");
        string baseDir = root.Path("base");
        string museumDir = root.Path("museum");
        string outDir = root.Path("out");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(baseDir);
        Directory.CreateDirectory(museumDir);
        File.Copy(pm4A, Path.Combine(pm4Dir, Path.GetFileName(pm4A)));
        File.Copy(pm4B, Path.Combine(pm4Dir, Path.GetFileName(pm4B)));
        File.Copy(museumB, Path.Combine(museumDir, $"development_{TileB}_{TileBY}.adt"));
        File.WriteAllText(Path.Combine(baseDir, $"development_{TileA}_{TileAY}.adt"), "base");

        var exporter = new Pm4OnlyAdtCoverageExporter();
        Pm4OnlyCoverageResult r = exporter.Export(
            pm4Dir, baseDir, outDir, "development",
            museumAdtDirectory: museumDir,
            writeWdt: false);

        Assert.Equal(1, r.TextureOverlayTiles);
        LkAdtData adt = LkAdtReader.Read(
            File.ReadAllBytes(Path.Combine(outDir, $"development_{TileB}_{TileBY}.adt")), null, null, TileB, TileBY);
        // The blank factory seeds a single ocean texture; a successful Museum overlay gives more.
        Assert.True(adt.TextureNames.Count > 1, "expected Museum texture names, got the blank single texture");
    }

    [Fact]
    public void MuseumMccvCopy_IsByteFaithfulAndDeterministic()
    {
        (string pm4A, string pm4B, _, string? museumB) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pm4A is null || pm4B is null || museumB is null)
            return;

        using var root = new TempDir("pm4-only-museum-mccv");
        string pm4Dir = root.Path("pm4");
        string baseDir = root.Path("base");
        string museumDir = root.Path("museum");
        string out1 = root.Path("out1");
        string out2 = root.Path("out2");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(baseDir);
        Directory.CreateDirectory(museumDir);
        File.Copy(pm4A, Path.Combine(pm4Dir, Path.GetFileName(pm4A)));
        File.Copy(pm4B, Path.Combine(pm4Dir, Path.GetFileName(pm4B)));
        File.Copy(museumB, Path.Combine(museumDir, $"development_{TileB}_{TileBY}.adt"));
        File.WriteAllText(Path.Combine(baseDir, $"development_{TileA}_{TileAY}.adt"), "base");

        var exporter = new Pm4OnlyAdtCoverageExporter();
        Pm4OnlyCoverageResult a = exporter.Export(
            pm4Dir, baseDir, out1, "development",
            museumAdtDirectory: museumDir, copyMuseumMccv: true, writeWdt: false);
        Pm4OnlyCoverageResult b = exporter.Export(
            pm4Dir, baseDir, out2, "development",
            museumAdtDirectory: museumDir, copyMuseumMccv: true, writeWdt: false);

        Assert.Equal(1, a.MuseumMccvTiles);
        Assert.Equal(1, b.MuseumMccvTiles);
        Assert.Contains($"{TileB}_{TileBY}", a.BakedTileIds);
        // Deterministic across two runs.
        Assert.Equal(File.ReadAllBytes(Path.Combine(out1, $"development_{TileB}_{TileBY}.adt")),
                     File.ReadAllBytes(Path.Combine(out2, $"development_{TileB}_{TileBY}.adt")));

        // The copied MCCV payloads must equal the Museum ADT's payloads byte-for-byte.
        var museumChunks = MccvMinimapBaker.ExtractMccvChunks(File.ReadAllBytes(museumB), new List<string>());
        var outChunks = MccvMinimapBaker.ExtractMccvChunks(
            File.ReadAllBytes(Path.Combine(out1, $"development_{TileB}_{TileBY}.adt")), new List<string>());
        Assert.True(museumChunks.Count > 0, "Museum fixture has no MCCV payloads");
        Assert.Equal(museumChunks.Count, outChunks.Count);
        foreach (int key in museumChunks.Keys)
            Assert.Equal(museumChunks[key], outChunks[key]);
    }

    [Fact]
    public void MccvSharpenFilter_IsDeterministicAndChangesTheBake()
    {
        (_, _, string pngB, _) = Fixtures(TileA, TileAY, TileB, TileBY);
        if (pngB is null)
            return;

        using var root = new TempDir("mccv-sharpen");
        string outPlain = root.Path("plain");
        string outSharp1 = root.Path("sharp1");
        string outSharp2 = root.Path("sharp2");
        Directory.CreateDirectory(outPlain);
        Directory.CreateDirectory(outSharp1);
        Directory.CreateDirectory(outSharp2);

        // Build a tiny 16-chunk ADT (two MCNKs) so the bake path is exercised without test_data.
        byte[] tiny = BuildTinyAdt();
        var warnings = new List<string>();
        MccvBakeTileResult plain = MccvMinimapBaker.BakeTileFile(
            WriteTiny(outPlain), pngB, Path.Combine(outPlain, "tiny.adt"), MccvBrightnessMode.Halved, warnings);
        MccvBakeTileResult sharp1 = MccvMinimapBaker.BakeTileFile(
            WriteTiny(outSharp1), pngB, Path.Combine(outSharp1, "tiny.adt"),
            MccvBrightnessMode.Halved, warnings, MccvBakeFilters.MuseumStyle);
        MccvBakeTileResult sharp2 = MccvMinimapBaker.BakeTileFile(
            WriteTiny(outSharp2), pngB, Path.Combine(outSharp2, "tiny.adt"),
            MccvBrightnessMode.Halved, warnings, MccvBakeFilters.MuseumStyle);

        Assert.True(plain.Baked && sharp1.Baked && sharp2.Baked);
        Assert.NotEqual(File.ReadAllBytes(Path.Combine(outPlain, "tiny.adt")),
                        File.ReadAllBytes(Path.Combine(outSharp1, "tiny.adt")));
        // Filter is deterministic.
        Assert.Equal(File.ReadAllBytes(Path.Combine(outSharp1, "tiny.adt")),
                     File.ReadAllBytes(Path.Combine(outSharp2, "tiny.adt")));
    }

    // ------------------------------------------------------------------
    // Fixture + helpers
    // ------------------------------------------------------------------

    private static string WriteTiny(string dir)
    {
        string path = Path.Combine(dir, "tiny.adt");
        File.WriteAllBytes(path, BuildTinyAdt());
        return path;
    }

    private static byte[] BuildTinyAdt()
    {
        // Two 16x16 chunks with flat heights and a single ocean texture, built through the
        // real writer so the bake's strict-chunk-walk contract is exercised against LkAdtWriter.
        LkAdtData blank = BlankAdtFactory.CreateBlank("development", 0, 0);
        var chunks = new LkMcnkData[2];
        for (int i = 0; i < 2; i++)
        {
            LkMcnkData src = blank.Chunks[i];
            chunks[i] = new LkMcnkData
            {
                IndexX = i, IndexY = 0, Flags = src.Flags, AreaId = 0, NLayers = 1,
                HoleMask = 0, BaseHeight = 0, Heights = src.Heights, Normals = src.Normals,
                ShadowMap = src.ShadowMap, AlphaMapData = src.AlphaMapData, AlphaMapSize = src.AlphaMapSize,
                Layers = src.Layers, DoodadRefs = [], WorldModelRefs = [],
                LiquidData = null, MccvColors = src.MccvColors, MclvLighting = null,
                PosX = src.PosX, PosY = src.PosY, PosZ = 0,
            };
        }

        var adt = new LkAdtData
        {
            MapName = "development", TileX = 0, TileY = 0,
            TextureNames = blank.TextureNames, ModelNames = [], WorldModelNames = [],
            ModelPlacements = [], WorldModelPlacements = [],
            Chunks = chunks, MhdrFlags = 0, MfboFlightBounds = blank.MfboFlightBounds,
        };
        return LkAdtWriter.Build(adt);
    }

    private static (string? Pm4A, string? Pm4B, string? PngB, string? MuseumB) Fixtures(
        int tileAX, int tileAY, int tileBX, int tileBY)
    {
        string? root = FindRepoRoot();
        if (root is null)
            return (null, null, null, null);

        string pm4Dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string minimapDir = Path.Combine(root, "test_data", "original_development", "World", "Textures", "Minimap");
        string museumDir = Path.Combine(root, "test_data", "WoWMuseum", "335-dev", "World", "Maps", "development");

        string pm4A = Path.Combine(pm4Dir, $"development_{tileAX}_{tileAY}.pm4");
        string pm4B = Path.Combine(pm4Dir, $"development_{tileBX}_{tileBY}.pm4");
        string pngB = Path.Combine(minimapDir, $"development_{tileBX}_{tileBY}.png");
        string museumB = Path.Combine(museumDir, $"development_{tileBX}_{tileBY}.adt");

        return (
            File.Exists(pm4A) ? pm4A : null,
            File.Exists(pm4B) ? pm4B : null,
            File.Exists(pngB) ? pngB : null,
            File.Exists(museumB) ? museumB : null);
    }

    private static string? FindRepoRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
                return current.FullName;
            current = current.Parent;
        }

        return null;
    }

    private sealed class TempDir : IDisposable
    {
        private readonly string _root;

        public TempDir(string _ = "") =>
            _root = global::System.IO.Path.Combine(
                global::System.IO.Path.GetTempPath(), "wow-viewer-slice-f", Guid.NewGuid().ToString("N"));

        public string Path(string name) => global::System.IO.Path.Combine(_root, name);

        public void Dispose()
        {
            try { Directory.Delete(_root, recursive: true); }
            catch { /* best-effort cleanup */ }
        }
    }
}