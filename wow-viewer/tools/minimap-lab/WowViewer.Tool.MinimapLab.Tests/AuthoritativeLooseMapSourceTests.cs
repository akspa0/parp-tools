using System.Text;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Files;
using WowViewer.Tool.MinimapLab;
using Xunit;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class AuthoritativeLooseMapSourceTests
{
    private sealed class StubCatalog : IArchiveCatalog
    {
        public List<string> Reads { get; } = [];
        public bool FileExists(string virtualPath) => true;
        public byte[]? ReadFile(string virtualPath)
        {
            Reads.Add(virtualPath);
            return Encoding.UTF8.GetBytes("MPQ_BLP");
        }
        public void LoadArchives(IEnumerable<string> searchPaths) { }
        public void LoadListfile(string path) { }
        public void LoadListfileEntries(IEnumerable<string> entries) { }
        public IReadOnlyList<string> ExtractInternalListfiles() => [];
        public IReadOnlyList<string> GetAllKnownFiles() => [];
        public void Dispose() { }
    }

    [Fact]
    public void MapFiles_ReadOnlyFromAuthoritativeDirectory_NeverClientRoot()
    {
        string root = Path.Combine(Path.GetTempPath(), "v325-auth-" + Guid.NewGuid().ToString("N"));
        string maps = Path.Combine(root, "maps");
        string minimaps = Path.Combine(root, "minimaps");
        Directory.CreateDirectory(maps);
        Directory.CreateDirectory(minimaps);
        try
        {
            File.WriteAllBytes(Path.Combine(maps, "development_16_33.adt"), [1, 2, 3]);
            using Image<Rgba32> png = new(256, 256);
            png.SaveAsPng(Path.Combine(minimaps, "development_16_33.png"));

            StubCatalog catalog = new();
            TileFactorSourceOverrides o = AuthoritativeLooseMapSource.Create(maps, minimaps, "development", catalog);
            Assert.NotNull(o.MapFileReader);
            Assert.NotNull(o.MinimapReader);
            Assert.NotNull(o.GroundTextureReader);

            Assert.Equal([1, 2, 3], o.MapFileReader(@"World\Maps\development\development_16_33.adt"));
            Assert.Null(o.MapFileReader(@"World\Maps\development\development_99_99.adt"));
            Assert.Null(o.MapFileReader(@"World\Maps\Azeroth\Azeroth_1_1.adt"));
            Assert.Null(o.MapFileReader(@"World\Maps\development\..\..\other.adt"));

            using Image<Rgba32>? mini = o.MinimapReader(16, 33);
            Assert.NotNull(mini);
            Assert.Equal(256, mini.Width);
            Assert.Null(o.MinimapReader(99, 99));

            Assert.Equal("MPQ_BLP", Encoding.UTF8.GetString(o.GroundTextureReader(@"Texture\Rock.blp")!));
            Assert.Equal(["Texture/Rock.blp"], catalog.Reads);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
