using System.Text;
using WowViewer.Core.IO.Files;

namespace WowViewer.Core.Tests;

public sealed class Md5TranslateResolverTests
{
    [Fact]
    public void TryLoad_MapSpecificArchiveCandidate_BuildsExpectedMappings()
    {
        byte[] contents = Encoding.UTF8.GetBytes("map00_00.blp\t7b3d4f.blp\n");
        Dictionary<string, byte[]> archive = new(StringComparer.OrdinalIgnoreCase)
        {
            ["World\\Maps\\Azeroth\\md5translate.trs"] = contents,
        };

        bool loaded = Md5TranslateResolver.TryLoad(
            searchPaths: Array.Empty<string>(),
            archiveFileExists: path => archive.ContainsKey(path),
            archiveReadFile: path => archive.TryGetValue(path, out byte[]? bytes) ? bytes : null,
            index: out Md5TranslateIndex? index,
            extraCandidates: ["World/Maps/Azeroth/md5translate.trs"]);

        Assert.True(loaded);
        Assert.NotNull(index);

        string plainPath = "textures/minimap/azeroth/map00_00.blp";
        Assert.True(index!.PlainToHash.TryGetValue(plainPath, out string? hashedPath));
        Assert.Equal("textures/minimap/7b3d4f.blp", hashedPath);
    }

    [Fact]
    public void TryLoad_DiskCandidateWithDirDirective_UsesDirectoryContext()
    {
        string root = Path.Combine(Path.GetTempPath(), $"wowviewer-md5translate-{Guid.NewGuid():N}");
        try
        {
            string minimapDirectory = Path.Combine(root, "textures", "minimap");
            Directory.CreateDirectory(minimapDirectory);
            string filePath = Path.Combine(minimapDirectory, "md5translate.trs");
            File.WriteAllText(filePath, "dir:Kalimdor\nmap12_34.blp\tabcd1234.blp\n", Encoding.UTF8);

            bool loaded = Md5TranslateResolver.TryLoad(
                searchPaths: [root],
                archiveFileExists: static _ => false,
                archiveReadFile: static _ => null,
                index: out Md5TranslateIndex? index);

            Assert.True(loaded);
            Assert.NotNull(index);
            Assert.Equal(
                "textures/minimap/abcd1234.blp",
                index!.PlainToHash["textures/minimap/kalimdor/map12_34.blp"]);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TryLoad_DiskCandidateOverridesArchiveCandidate()
    {
        string root = Path.Combine(Path.GetTempPath(), $"wowviewer-md5translate-{Guid.NewGuid():N}");
        try
        {
            string mapDirectory = Path.Combine(root, "World", "Maps", "Azeroth");
            Directory.CreateDirectory(mapDirectory);
            File.WriteAllText(
                Path.Combine(mapDirectory, "md5translate.trs"),
                "map00_00.blp\tdiskhash.blp\n",
                Encoding.UTF8);

            byte[] archiveContents = Encoding.UTF8.GetBytes("map00_00.blp\tarchivehash.blp\n");
            Dictionary<string, byte[]> archive = new(StringComparer.OrdinalIgnoreCase)
            {
                ["World\\Maps\\Azeroth\\md5translate.trs"] = archiveContents,
            };

            bool loaded = Md5TranslateResolver.TryLoad(
                searchPaths: [root],
                archiveFileExists: path => archive.ContainsKey(path),
                archiveReadFile: path => archive.TryGetValue(path, out byte[]? bytes) ? bytes : null,
                index: out Md5TranslateIndex? index,
                extraCandidates: ["World/Maps/Azeroth/md5translate.trs"]);

            Assert.True(loaded);
            Assert.NotNull(index);
            Assert.Equal(
                "textures/minimap/diskhash.blp",
                index!.PlainToHash["textures/minimap/azeroth/map00_00.blp"]);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TryLoad_RootCandidateWithSpacedDirectory_PreservesAllHashVariants()
    {
        string root = Path.Combine(Path.GetTempPath(), $"wowviewer-md5translate-{Guid.NewGuid():N}");
        try
        {
            string minimapDirectory = Path.Combine(root, "Data", "textures", "Minimap");
            Directory.CreateDirectory(minimapDirectory);
            string filePath = Path.Combine(minimapDirectory, "md5translate.txt");
            File.WriteAllText(
                filePath,
                "dir:Emerald Dream\nEmerald Dream\\map24_25.blp\t875b7ac8e14d5601824624a357b340c1.blp\n",
                Encoding.UTF8);

            bool loaded = Md5TranslateResolver.TryLoad(
                searchPaths: [root],
                archiveFileExists: static _ => false,
                archiveReadFile: static _ => null,
                index: out Md5TranslateIndex? index);

            Assert.True(loaded);
            Assert.NotNull(index);

            IReadOnlyList<string> candidates = index!.GetHashCandidates("textures/minimap/emerald dream/map24_25.blp");
            Assert.Equal("textures/minimap/875b7ac8e14d5601824624a357b340c1.blp", index.PlainToHash["textures/minimap/emerald dream/map24_25.blp"]);
            Assert.Contains("textures/minimap/875b7ac8e14d5601824624a357b340c1.blp", candidates);
            Assert.Contains("world/textures/minimap/875b7ac8e14d5601824624a357b340c1.blp", candidates);
            Assert.Contains("textures/minimaps/875b7ac8e14d5601824624a357b340c1.blp", candidates);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TryLoadLayered_MergesBaseExpansionPatchAndLooseAcrossTxtAndTrsWithPatchPrecedence()
    {
        string root = Path.Combine(Path.GetTempPath(), $"wowviewer-md5translate-layered-{Guid.NewGuid():N}");
        try
        {
            // Base common.mpq (.txt) has Azeroth + Kalimdor
            byte[] baseTxt = Encoding.UTF8.GetBytes(
                "dir:Azeroth\n" +
                "Azeroth\\map30_30.blp\tbase_az_30_30.blp\n" +
                "Azeroth\\map31_31.blp\tbase_az_31_31.blp\n" +
                "dir:Kalimdor\n" +
                "Kalimdor\\map10_10.blp\tbase_kal_10_10.blp\n");

            // lichking.mpq (.trs) adds Northrend and updates Azeroth 30_30 (does NOT repeat Kalimdor or Azeroth 31_31)
            byte[] lichkingTrs = Encoding.UTF8.GetBytes(
                "dir:Azeroth\n" +
                "Azeroth\\map30_30.blp\tlk_az_30_30.blp\n" +
                "dir:Northrend\n" +
                "Northrend\\map20_20.blp\tlk_nr_20_20.blp\n");

            // patch-2.mpq (.trs) updates Northrend 20_20
            byte[] patchTrs = Encoding.UTF8.GetBytes(
                "dir:Northrend\n" +
                "Northrend\\map20_20.blp\tpatch_nr_20_20.blp\n");

            // Loose override updates Azeroth 31_31
            string minimapDir = Path.Combine(root, "textures", "Minimap");
            Directory.CreateDirectory(minimapDir);
            File.WriteAllText(
                Path.Combine(minimapDir, "md5translate.trs"),
                "dir:Azeroth\nAzeroth\\map31_31.blp\tloose_az_31_31.blp\n",
                Encoding.UTF8);

            IEnumerable<byte[]?> ReadCopies(string archivePath)
            {
                if (archivePath.Equals("textures\\Minimap\\md5translate.txt", StringComparison.OrdinalIgnoreCase))
                    return [baseTxt];
                if (archivePath.Equals("textures\\Minimap\\md5translate.trs", StringComparison.OrdinalIgnoreCase))
                    return [lichkingTrs, patchTrs];
                return [];
            }

            bool loaded = Md5TranslateResolver.TryLoadLayered(
                searchPaths: [root],
                archiveReadFileCopiesLowestFirst: ReadCopies,
                index: out Md5TranslateIndex? index,
                extraCandidates: null,
                loadedLayers: out IReadOnlyList<string> layers);

            Assert.True(loaded);
            Assert.NotNull(index);
            Assert.Equal(4, layers.Count);

            // Unpatched base entry survives
            Assert.Equal(
                "textures/minimap/base_kal_10_10.blp",
                index!.PlainToHash["textures/minimap/kalimdor/map10_10.blp"]);

            // lichking.mpq .trs overrides base .txt, with base kept as fallback
            IReadOnlyList<string> az30 = index.GetHashCandidates("textures/minimap/azeroth/map30_30.blp");
            Assert.Equal("textures/minimap/lk_az_30_30.blp", az30[0]);
            Assert.Contains("textures/minimap/base_az_30_30.blp", az30);
            Assert.True(
                az30.ToList().IndexOf("textures/minimap/lk_az_30_30.blp") <
                az30.ToList().IndexOf("textures/minimap/base_az_30_30.blp"));

            // patch-2.mpq .trs overrides lichking.mpq .trs
            IReadOnlyList<string> nr20 = index.GetHashCandidates("textures/minimap/northrend/map20_20.blp");
            Assert.Equal("textures/minimap/patch_nr_20_20.blp", nr20[0]);
            Assert.Contains("textures/minimap/lk_nr_20_20.blp", nr20);

            // loose disk .trs overrides archive base .txt
            IReadOnlyList<string> az31 = index.GetHashCandidates("textures/minimap/azeroth/map31_31.blp");
            Assert.Equal("textures/minimap/loose_az_31_31.blp", az31[0]);
            Assert.Contains("textures/minimap/base_az_31_31.blp", az31);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }
}