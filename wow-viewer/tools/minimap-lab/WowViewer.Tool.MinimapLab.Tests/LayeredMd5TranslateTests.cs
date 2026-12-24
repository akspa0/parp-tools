using System.Text;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class LayeredMd5TranslateTests
{
    [Fact]
    public void ParseStream_MergesBaseTxtPatchTrsAndLooseTrsWithLastWritePrecedenceAndFallback()
    {
        LayeredMd5TranslateIndex index = new();

        // Layer 1: base MPQ md5translate.txt (dir directive + explicit path)
        const string baseTxt = """
            # Base layer
            dir: Northrend
            map32_32.blp	base_hash_32_32.blp
            map32_33.blp	base_hash_32_33.blp
            Azeroth\map28_49.blp	azeroth_base.blp
            """;

        // Layer 2: patch MPQ delta md5translate.trs overrides one tile + adds a new map
        const string patchTrs = """
            dir: Northrend
            map32_32.blp	patch_hash_32_32.blp
            Kalimdor\map1_2.blp	kalimdor_patch.blp
            """;

        // Layer 3: loose disk md5translate.trs overrides Northrend 32_32 again (highest priority)
        const string looseTrs = """
            textures\minimap\Northrend\map32_32.blp loose_hash_32_32.blp
            """;

        using (MemoryStream ms = new(Encoding.UTF8.GetBytes(baseTxt)))
            Assert.Equal(3, LayeredMd5TranslateLoader.ParseStream(ms, index));
        index.RecordLayer("mpq[0]:base");

        using (MemoryStream ms = new(Encoding.UTF8.GetBytes(patchTrs)))
            Assert.Equal(2, LayeredMd5TranslateLoader.ParseStream(ms, index));
        index.RecordLayer("mpq[1]:patch");

        using (MemoryStream ms = new(Encoding.UTF8.GetBytes(looseTrs)))
            Assert.Equal(1, LayeredMd5TranslateLoader.ParseStream(ms, index));
        index.RecordLayer("loose:override");

        Assert.Equal(3, index.LayerCount);
        Assert.Equal(4, index.EntryCount);

        // Unpatched base keys survive intact
        IReadOnlyList<string> unpatched = index.GetHashCandidates("Northrend/map32_33.blp");
        Assert.Equal("textures/minimap/base_hash_32_33.blp", unpatched[0]);

        IReadOnlyList<string> azeroth = index.GetHashCandidates("Textures/Minimap/Azeroth/map28_49.blp");
        Assert.Equal("textures/minimap/azeroth_base.blp", azeroth[0]);

        // Patched + loose-overridden key tries loose FIRST, then patch, then base as fallbacks!
        IReadOnlyList<string> layered = index.GetHashCandidates("Textures/Minimap/Northrend/map32_32.blp");
        Assert.Equal("textures/minimap/loose_hash_32_32.blp", layered[0]);

        int loosePos = IndexOf(layered, "textures/minimap/loose_hash_32_32.blp");
        int patchPos = IndexOf(layered, "textures/minimap/patch_hash_32_32.blp");
        int basePos = IndexOf(layered, "textures/minimap/base_hash_32_32.blp");
        Assert.True(loosePos >= 0 && patchPos > loosePos && basePos > patchPos,
            $"Expected loose < patch < base ordering, got indices ({loosePos}, {patchPos}, {basePos}).");

        // No reverse hash->plain pollution in plain lookup
        Assert.Empty(index.GetHashCandidates("textures/minimap/base_hash_32_32.blp"));

        // Map directory and per-map coordinate enumeration
        Assert.Equal(new[] { "azeroth", "kalimdor", "northrend" }, index.GetAllMapDirectories());
        Assert.Equal(new (int, int)[] { (32, 32), (32, 33) }, index.GetTileCoordinatesForMap("Northrend"));
        Assert.Equal(new (int, int)[] { (1, 2) }, index.GetTileCoordinatesForMap("kalimdor"));
        Assert.Equal(new (int, int)[] { (28, 49) }, index.GetTileCoordinatesForMap("AZEROTH"));
    }

    [Fact]
    public void AddOrOverride_MovesReinsertedHashToFrontWithoutDuplicates()
    {
        LayeredMd5TranslateIndex index = new();
        index.AddOrOverride("Northrend/map10_10.blp", "textures/minimap/a.blp");
        index.AddOrOverride("Northrend/map10_10.blp", "textures/minimap/b.blp");
        index.AddOrOverride("Northrend/map10_10.blp", "textures/minimap/a.blp");

        IReadOnlyList<string> candidates = index.GetHashCandidates("northrend/map10_10.blp");
        Assert.Equal(new[] { "textures/minimap/a.blp", "textures/minimap/b.blp" }, candidates);
    }

    private static int IndexOf(IReadOnlyList<string> items, string target)
    {
        for (int i = 0; i < items.Count; i++)
        {
            if (string.Equals(items[i], target, StringComparison.OrdinalIgnoreCase))
                return i;
        }

        return -1;
    }
}
