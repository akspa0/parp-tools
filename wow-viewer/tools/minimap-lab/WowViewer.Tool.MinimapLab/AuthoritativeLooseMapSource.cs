using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Files;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Strict authoritative source for canonical loose map corpora (e.g.
/// <c>test_data/original_development</c>). Map ADTs/WDTs and minimaps are read ONLY from the
/// supplied loose directories; ground BLP textures are read ONLY from client MPQs via
/// the supplied <see cref="IArchiveCatalog"/>. Loose <c>development</c> files inside a client root
/// are never consulted.
/// </summary>
public static class AuthoritativeLooseMapSource
{
    public static TileFactorSourceOverrides Create(
        string mapsDir,
        string minimapsDir,
        string mapName,
        IArchiveCatalog catalog)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapsDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(minimapsDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentNullException.ThrowIfNull(catalog);

        string fullMapsDir = Path.GetFullPath(mapsDir);
        string fullMinimapsDir = Path.GetFullPath(minimapsDir);
        string prefix = $@"World\Maps\{mapName}\";

        return new TileFactorSourceOverrides(
            MapFileReader: virtualPath =>
            {
                if (!virtualPath.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    return null;
                string fileName = virtualPath[prefix.Length..].Replace('\\', Path.DirectorySeparatorChar);
                if (fileName.Contains("..", StringComparison.Ordinal))
                    return null;
                string path = Path.Combine(fullMapsDir, fileName);
                return File.Exists(path) ? File.ReadAllBytes(path) : null;
            },
            MinimapReader: (x, y) =>
            {
                string stem = $"{mapName}_{x}_{y}";
                string png = Path.Combine(fullMinimapsDir, stem + ".png");
                if (File.Exists(png))
                {
                    Image<Rgba32> image = Image.Load<Rgba32>(png);
                    if (image.Width != 256 || image.Height != 256)
                        image.Mutate(ctx => ctx.Resize(256, 256));
                    return image;
                }

                string blp = Path.Combine(fullMinimapsDir, stem + ".blp");
                if (File.Exists(blp))
                {
                    using MemoryStream stream = new(File.ReadAllBytes(blp), writable: false);
                    using BlpFile file = new(stream);
                    Image<Rgba32> image = file.GetImage(0);
                    if (image.Width != 256 || image.Height != 256)
                        image.Mutate(ctx => ctx.Resize(256, 256));
                    return image;
                }

                return null;
            },
            GroundTextureReader: normalized =>
            {
                // MPQ catalog only: never resolve loose files from the client root.
                return catalog.ReadFile(normalized.Replace('\\', '/'));
            });
    }
}
