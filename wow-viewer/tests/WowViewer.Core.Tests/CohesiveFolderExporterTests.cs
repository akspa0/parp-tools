using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T028: focused, deterministic checks for the cohesive viewer-openable folder export.
/// All scratch files live under the test output directory, never OS temp.
/// </summary>
public sealed class CohesiveFolderExporterTests : IDisposable
{
    private readonly List<string> _roots = [];

    [Fact]
    public void Export_CopiesAdtsByteIdentically_AutoCopiesWdl_AndWritesMatchingWdt()
    {
        Fixture f = CreateFixture();

        CohesiveFolderExportResult result = new CohesiveFolderExporter().Export(new CohesiveFolderExportOptions(
            f.Merged, f.Base, f.Output, "development", null, null, null, null));

        Assert.Equal(2, result.AdtCount);
        Assert.Equal(2, result.WdtTileCount);
        Assert.True(result.WdlCopied);
        Assert.Equal(0, result.AssetCount);
        Assert.Equal(2, result.Tiles.Count);
        Assert.Contains(result.Tiles, static t => t.Tile == "0_0" && t.HasMccv);
        Assert.Contains(result.Tiles, static t => t.Tile == "13_28" && !t.HasMccv);

        string sourceMap = Path.Combine(f.Merged, "World", "Maps", "development");
        string outputMap = Path.Combine(f.Output, "World", "Maps", "development");
        foreach (string name in new[] { "development_0_0.adt", "development_13_28.adt" })
            Assert.Equal(File.ReadAllBytes(Path.Combine(sourceMap, name)), File.ReadAllBytes(Path.Combine(outputMap, name)));
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(f.Base, "World", "Maps", "development", "development.wdl")),
            File.ReadAllBytes(Path.Combine(outputMap, "development.wdl")));

        string wdt = Path.Combine(outputMap, "development.wdt");
        Assert.True(File.Exists(wdt));
        Assert.Equal(2, WdtTileIndexReader.ReadOccupiedTiles(wdt).Count);

        Assert.True(File.Exists(result.ManifestPath));
        string manifest = File.ReadAllText(result.ManifestPath);
        Assert.Contains("311-T028", manifest);
        Assert.Contains("\"adtFiles\": 2", manifest);
        Assert.Contains("\"wdtTileCount\": 2", manifest);
    }

    [Fact]
    public void Export_FailsClosed_WhenWdlMissing()
    {
        Fixture f = CreateFixture();
        File.Delete(Path.Combine(f.Base, "World", "Maps", "development", "development.wdl"));

        var options = new CohesiveFolderExportOptions(f.Merged, f.Base, f.Output, "development", null, null, null, null);
        Assert.Throws<FileNotFoundException>(() => new CohesiveFolderExporter().Export(options));
        Assert.False(File.Exists(Path.Combine(f.Output, "cohesive-folder-manifest.json")));
    }

    [Fact]
    public void Export_HonoursExplicitWdlAndWdtPaths()
    {
        Fixture f = CreateFixture();
        string customWdl = Path.Combine(f.Root, "custom.wdl");
        byte[] wdlBytes = Encoding.ASCII.GetBytes("custom-wdl-payload-311-t028");
        File.WriteAllBytes(customWdl, wdlBytes);

        string customWdt = Path.Combine(f.Root, "custom.wdt");
        LkWdtWriter.Write(customWdt, new HashSet<(int X, int Y)> { (0, 0), (13, 28) },
            new LkWdtWriteOptions { HasMccv = true });
        byte[] wdtBytes = File.ReadAllBytes(customWdt);

        CohesiveFolderExportResult result = new CohesiveFolderExporter().Export(new CohesiveFolderExportOptions(
            f.Merged, f.Base, f.Output, "development", customWdl, customWdt, null, null));

        string outputMap = Path.Combine(f.Output, "World", "Maps", "development");
        Assert.Equal(wdlBytes, File.ReadAllBytes(Path.Combine(outputMap, "development.wdl")));
        Assert.Equal(wdtBytes, File.ReadAllBytes(Path.Combine(outputMap, "development.wdt")));
        Assert.True(result.WdlCopied);
        Assert.Equal(2, result.WdtTileCount);
    }

    [Fact]
    public void Export_TileFilterLimitsAdtsAndWdtCount()
    {
        Fixture f = CreateFixture();

        CohesiveFolderExportResult result = new CohesiveFolderExporter().Export(new CohesiveFolderExportOptions(
            f.Merged, f.Base, f.Output, "development", null, null, null, ["13_28"]));

        Assert.Equal(1, result.AdtCount);
        Assert.Equal(1, result.WdtTileCount);
        Assert.Single(result.Tiles);
        Assert.Equal("13_28", result.Tiles[0].Tile);

        string outputMap = Path.Combine(f.Output, "World", "Maps", "development");
        Assert.True(File.Exists(Path.Combine(outputMap, "development_13_28.adt")));
        Assert.False(File.Exists(Path.Combine(outputMap, "development_0_0.adt")));
        Assert.Single(WdtTileIndexReader.ReadOccupiedTiles(Path.Combine(outputMap, "development.wdt")));
    }

    [Fact]
    public void Export_CopiesFullBaseMap_AndOverlaysMergedAdts()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "test-output", "cohesive-folder-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        _roots.Add(root);

        string merged = Path.Combine(root, "merged");
        string baseDir = Path.Combine(root, "base");
        string output = Path.Combine(root, "out");
        string mergedMap = Path.Combine(merged, "World", "Maps", "development");
        string baseMap = Path.Combine(baseDir, "World", "Maps", "development");
        Directory.CreateDirectory(mergedMap);
        Directory.CreateDirectory(baseMap);

        // Base map: three tiles. Merged: only 0_0 (a regenerated replacement).
        byte[] base00 = AdtBytes(withMccv: false);
        byte[] base1328 = AdtBytes(withMccv: false);
        byte[] base55 = AdtBytes(withMccv: false);
        File.WriteAllBytes(Path.Combine(baseMap, "development_0_0.adt"), base00);
        File.WriteAllBytes(Path.Combine(baseMap, "development_13_28.adt"), base1328);
        File.WriteAllBytes(Path.Combine(baseMap, "development_5_5.adt"), base55);
        File.WriteAllBytes(Path.Combine(baseMap, "development.wdl"), Encoding.ASCII.GetBytes("wdl-payload-311-t028"));

        byte[] merged00 = AdtBytes(withMccv: true);
        File.WriteAllBytes(Path.Combine(mergedMap, "development_0_0.adt"), merged00);

        CohesiveFolderExportResult result = new CohesiveFolderExporter().Export(new CohesiveFolderExportOptions(
            merged, baseDir, output, "development", null, null, null, null));

        // Full map: 3 tiles, 0_0 overlaid by the merged ADT, 5_5 kept from base.
        Assert.Equal(3, result.AdtCount);
        Assert.Equal(3, result.WdtTileCount);
        Assert.Equal(3, result.Tiles.Count);

        string outputMap = Path.Combine(output, "World", "Maps", "development");
        Assert.Equal(merged00, File.ReadAllBytes(Path.Combine(outputMap, "development_0_0.adt")));
        Assert.Equal(base55, File.ReadAllBytes(Path.Combine(outputMap, "development_5_5.adt")));
        Assert.Equal(3, WdtTileIndexReader.ReadOccupiedTiles(Path.Combine(outputMap, "development.wdt")).Count);
    }

    private Fixture CreateFixture()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "test-output", "cohesive-folder-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        _roots.Add(root);

        string merged = Path.Combine(root, "merged");
        string baseDir = Path.Combine(root, "base");
        string output = Path.Combine(root, "out");
        string mergedMap = Path.Combine(merged, "World", "Maps", "development");
        string baseMap = Path.Combine(baseDir, "World", "Maps", "development");
        Directory.CreateDirectory(mergedMap);
        Directory.CreateDirectory(baseMap);

        File.WriteAllBytes(Path.Combine(mergedMap, "development_0_0.adt"), AdtBytes(withMccv: true));
        File.WriteAllBytes(Path.Combine(mergedMap, "development_13_28.adt"), AdtBytes(withMccv: false));
        File.WriteAllBytes(Path.Combine(baseMap, "development.wdl"), Encoding.ASCII.GetBytes("wdl-payload-311-t028"));
        return new Fixture(root, merged, baseDir, output);
    }

    private static byte[] AdtBytes(bool withMccv)
    {
        var bytes = new byte[64];
        for (int i = 0; i < bytes.Length; i++)
            bytes[i] = (byte)(i * 7 + 3);
        if (withMccv)
        {
            bytes[16] = (byte)'M';
            bytes[17] = (byte)'C';
            bytes[18] = (byte)'C';
            bytes[19] = (byte)'V';
        }
        return bytes;
    }

    public void Dispose()
    {
        foreach (string root in _roots)
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    private sealed record Fixture(string Root, string Merged, string Base, string Output);
}
