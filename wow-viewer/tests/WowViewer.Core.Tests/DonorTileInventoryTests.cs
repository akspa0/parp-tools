using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorTileInventoryTests
{
    [Fact]
    public void DbcDirectoryAddsUnlistedMapAndDeduplicatesAcrossSources()
    {
        var maps = DonorTileInventory.ReadMapNames(MapTable()).ToArray();
        Assert.Equal(new[] { "Hidden", "Listed" }, maps);
        var listed = DonorTileInventory.DiscoverMaps([@"World\Maps\LISTED\LISTED.wdt"]);
        int probes = 0;
        var tile = Assert.Single(DonorTileInventory.Enumerate(maps.Concat(listed), path =>
        {
            probes++;
            return path == @"World\Maps\Hidden\Hidden_63_0.adt";
        }));

        Assert.Equal(2 * 4096, probes);
        Assert.Equal(("Hidden", 63, 0), (tile.Map, tile.X, tile.Y));
    }

    [Fact]
    public void TruncatedDbcStringTableFailsInsteadOfLosingDirectories()
    {
        Assert.Throws<InvalidDataException>(() => DonorTileInventory.ReadMapNames(MapTable()[..^1]).ToArray());
    }

    [Fact]
    public void NoWdlRequiredAndUnlistedCornersSurviveWithoutDuplicateProbes()
    {
        var maps = DonorTileInventory.DiscoverMaps([
            @"World\Maps\dev_test\dev_test_5_9.adt",
            "/world/maps/DEV_TEST/DEV_TEST_5_9_tex0.adt",
            @"World\Maps\Empty\Empty.wdt",
            @"World\Minimaps\Other\map00_00.blp",
            @"World\Maps\..\bad.wdl"
        ]);
        Assert.Equal(new[] { "dev_test", "Empty" }, maps);
        var roots = new HashSet<string>
        {
            @"World\Maps\dev_test\dev_test_0_0.adt",
            @"World\Maps\dev_test\dev_test_63_0.adt",
            @"World\Maps\dev_test\dev_test_0_63.adt",
            @"World\Maps\dev_test\dev_test_63_63.adt",
            @"World\Maps\dev_test\dev_test_5_9.adt"
        };
        var probes = new HashSet<string>();
        var tiles = DonorTileInventory.Enumerate(maps, path =>
        {
            Assert.True(probes.Add(path), path);
            return roots.Contains(path);
        }).ToArray();

        Assert.Equal(2 * 4096, probes.Count);
        Assert.Equal(roots.Count, tiles.Length);
        Assert.True(roots.SetEquals(tiles.Select(t => t.Path)));
        Assert.All(tiles, t => Assert.Equal($@"World\Maps\dev_test\dev_test_{t.X}_{t.Y}.adt", t.Path));
    }

    [Fact]
    public void EmptyInventoryMakesNoProbes()
    {
        var maps = DonorTileInventory.DiscoverMaps([]);
        Assert.Empty(DonorTileInventory.Enumerate(maps, _ => throw new InvalidOperationException()));
    }

    internal static byte[] MapTable()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        var strings = "\0Hidden\0Listed\0hidden\0Display\0"u8;
        writer.Write("WDBC"u8);
        writer.Write(3); // rows
        writer.Write(3); // ID, directory, display name
        writer.Write(12);
        writer.Write(strings.Length);
        foreach (int offset in new[] { 1, 8, 15 })
        {
            writer.Write(100 + offset);
            writer.Write(offset);
            writer.Write(22);
        }
        writer.Write(strings);
        return stream.ToArray();
    }
}
