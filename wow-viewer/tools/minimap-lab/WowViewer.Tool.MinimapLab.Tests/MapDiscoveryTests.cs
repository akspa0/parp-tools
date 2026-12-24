using WowViewer.Core.IO.Files;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MapDiscoveryTests
{
    [Fact]
    public void ExtractMapDirectoriesFromMd5Index_HandlesFullAndShortPathsAndIgnoresMalformedEntries()
    {
        Md5TranslateIndex index = new();
        index.Add("textures/minimap/Northrend/map32_32.blp", "textures/minimap/deadbeef01.blp");
        index.Add("textures/minimap/Northrend/map32_33.blp", "textures/minimap/deadbeef02.blp");
        index.Add("Azeroth/map28_49.blp", "textures/minimap/cafe0001.blp");
        index.Add("world/textures/minimap/Kalimdor/map1_2.blp", "textures/minimap/cafe0002.blp");

        // Malformed or non-tile entries that must be ignored
        index.Add("deadbeef99.blp", "textures/minimap/deadbeef99.blp");
        index.Add("textures/minimaps/should_ignore/map00_00.blp", "textures/minimap/cafe0003.blp");
        index.Add("textures/minimap/../escape/map10_10.blp", "textures/minimap/cafe0004.blp");
        index.Add("textures/minimap/BadDir/not_a_tile.blp", "textures/minimap/cafe0005.blp");
        index.Add("textures/minimap/Too/Deep/map10_10.blp", "textures/minimap/cafe0006.blp");

        IReadOnlyList<string> dirs = ViewerClientSession.ExtractMapDirectoriesFromMd5Index(index);

        Assert.Equal(new[] { "azeroth", "kalimdor", "northrend" }, dirs);
    }

    [Fact]
    public void TryExtractMapDirectoryFromWdtPath_HandlesStandardAndAlphaMpqPaths()
    {
        Assert.True(ViewerClientSession.TryExtractMapDirectoryFromWdtPath(
            @"World\Maps\Northrend\Northrend.wdt", out string? northrend));
        Assert.Equal("Northrend", northrend);

        Assert.True(ViewerClientSession.TryExtractMapDirectoryFromWdtPath(
            "Data/World/Maps/Azeroth/Azeroth.wdt.mpq", out string? azeroth));
        Assert.Equal("Azeroth", azeroth);

        Assert.False(ViewerClientSession.TryExtractMapDirectoryFromWdtPath(
            @"World\Maps\Northrend\OtherName.wdt", out _));
        Assert.False(ViewerClientSession.TryExtractMapDirectoryFromWdtPath(
            @"Textures\Minimap\Northrend\map32_32.blp", out _));
    }

    [Theory]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48.adt", "Azeroth", 32, 48)]
    [InlineData("World/Maps/development/development_0_0.adt", "development", 0, 0)]
    [InlineData(@"Data\World\Maps\Isle_Of_Conquest\Isle_Of_Conquest_12_63.adt", "Isle_Of_Conquest", 12, 63)]
    [InlineData("Azeroth_5_9.adt", "Azeroth", 5, 9)]
    public void TryParseRootAdtPath_AcceptsValidRootAdtPaths(string path, string expectedMap, int expectedX, int expectedY)
    {
        Assert.True(MapDiscoveryHelpers.TryParseRootAdtPath(path, out string mapDir, out int x, out int y));
        Assert.Equal(expectedMap, mapDir);
        Assert.Equal(expectedX, x);
        Assert.Equal(expectedY, y);
    }

    [Theory]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48_tex0.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48_tex1.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48_obj0.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48_obj1.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_32_48_lod.adt")]
    [InlineData("Azeroth_32_48_tex0.adt")]
    [InlineData("Azeroth_32_48_obj0.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_64_10.adt")]
    [InlineData(@"World\Maps\Azeroth\Azeroth_-1_10.adt")]
    [InlineData(@"World\Maps\Azeroth\OtherMap_32_48.adt")]
    public void TryParseRootAdtPath_RejectsSplitAdtsAndOutOfRangeCoordinates(string invalidPath)
    {
        Assert.False(MapDiscoveryHelpers.TryParseRootAdtPath(invalidPath, out _, out _, out _));
    }

    [Fact]
    public void DiscoverMaps_FindsWdtLessLooseMapHiddenAdtsAndLayeredLooseMd5Translate()
    {
        string tempRoot = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_disc_{Guid.NewGuid():N}");
        try
        {
            string mapDir = Path.Combine(tempRoot, "World", "Maps", "SecretIsland");
            string minimapDir = Path.Combine(tempRoot, "Textures", "Minimap");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(minimapDir);

            // Create two root ADTs + split _tex0/_obj0 files with NO .wdt at all
            File.WriteAllBytes(Path.Combine(mapDir, "SecretIsland_10_12.adt"), [1, 2, 3, 4]);
            File.WriteAllBytes(Path.Combine(mapDir, "SecretIsland_10_12_tex0.adt"), [1, 2, 3, 4]);
            File.WriteAllBytes(Path.Combine(mapDir, "SecretIsland_11_12.adt"), [1, 2, 3, 4]);
            File.WriteAllBytes(Path.Combine(mapDir, "SecretIsland_11_12_obj0.adt"), [1, 2, 3, 4]);

            // Layer 1 (loose .txt): maps 10_12 -> hash_base.blp and minimap-only 12_12 -> hash_only.blp
            File.WriteAllText(
                Path.Combine(minimapDir, "md5translate.txt"),
                "dir: SecretIsland\nmap10_12.blp\thash_base.blp\nmap12_12.blp\thash_only.blp\n");

            // Layer 2 (loose .trs): overrides 10_12 -> hash_patch.blp (must win over .txt!)
            File.WriteAllText(
                Path.Combine(minimapDir, "md5translate.trs"),
                "dir: SecretIsland\nmap10_12.blp\thash_patch.blp\n");

            File.WriteAllBytes(Path.Combine(minimapDir, "hash_base.blp"), [0x42, 0x4C, 0x50, 0x32, 0x01]);
            File.WriteAllBytes(Path.Combine(minimapDir, "hash_patch.blp"), [0x42, 0x4C, 0x50, 0x32, 0x02]);
            File.WriteAllBytes(Path.Combine(minimapDir, "hash_only.blp"), [0x42, 0x4C, 0x50, 0x32, 0x03]);

            using ViewerClientSession session = new(tempRoot);
            Assert.Equal(2, session.Md5TranslateLayerCount);
            Assert.Equal(2, session.Md5TranslateEntryCount);

            IReadOnlyList<DiscoveredMapInfo> maps = session.DiscoverMaps();
            DiscoveredMapInfo secret = Assert.Single(maps);

            Assert.Equal("SecretIsland", secret.Directory);
            Assert.Equal(ClientMapFormat.StandardLK, secret.Format);
            Assert.Equal(2, secret.OccupiedTileCount);
            Assert.Equal(0, secret.WdtTileCount);
            Assert.Equal(2, secret.HiddenAdtTileCount);
            Assert.Equal(1, secret.ResolvableMinimapCount);
            Assert.Equal(2, secret.TotalMapMinimapCount);
            Assert.Equal(new (int, int)[] { (10, 12), (11, 12) }, secret.OccupiedTiles);

            // Verify .trs override resolved before .txt base
            byte[]? resolvedBytes = session.TryReadMinimapBlp("SecretIsland", 10, 12, out string? resolvedPath);
            Assert.NotNull(resolvedBytes);
            Assert.Equal((byte)0x02, resolvedBytes![4]);
            Assert.Contains("hash_patch.blp", resolvedPath, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void ParseTileList_ParsesValidCoordinatesAndDeduplicates()
    {
        IReadOnlyList<(int X, int Y)> tiles = Program.ParseTileList("32_32, 0_63, 32_32, 10_20");

        Assert.Equal(new (int, int)[] { (32, 32), (0, 63), (10, 20) }, tiles);
    }

    [Theory]
    [InlineData("")]
    [InlineData("32")]
    [InlineData("32_32_1")]
    [InlineData("abc_10")]
    public void ParseTileList_RejectsMalformedSpecs(string invalidSpec)
    {
        Assert.Throws<ArgumentException>(() => Program.ParseTileList(invalidSpec));
    }

    [Theory]
    [InlineData("-1_0")]
    [InlineData("0_64")]
    [InlineData("64_32")]
    public void ParseTileList_RejectsOutOfRangeCoordinates(string outOfRangeSpec)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Program.ParseTileList(outOfRangeSpec));
    }
}
