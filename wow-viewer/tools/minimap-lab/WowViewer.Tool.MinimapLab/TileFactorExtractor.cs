using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

public sealed record ExtractedTileFactors(
    TerrainTileTensorPack Pack,
    IReadOnlyDictionary<int, byte[,,]> TexturesById,
    ClientMapFormat Format,
    Image<Rgba32>? RealMinimap,
    string? RealMinimapSource,
    int DecodedTextureCount,
    int MissingTextureCount,
    uint WdtMphdFlags = 0u,
    bool UseWeightedAlpha = false) : IDisposable
{
    public void Dispose() => RealMinimap?.Dispose();
}

/// <summary>
/// Extracts a <see cref="TerrainTileTensorPack"/> and decodes all referenced ground BLP textures
/// (with per-session caching) plus the optional authored minimap BLP for both Standard LK and Alpha 0.5.3 clients.
/// </summary>
public sealed class TileFactorExtractor
{
    private readonly ViewerClientSession _session;
    private readonly Dictionary<string, byte[,,]?> _textureCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, byte[]?> _wdtCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, uint> _mphdCache = new(StringComparer.OrdinalIgnoreCase);

    public int CachedUniqueTextureCount => _textureCache.Count;

    public TileFactorExtractor(ViewerClientSession session)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
    }

    public ExtractedTileFactors? ExtractTile(
        string mapDirectory,
        ClientMapFormat format,
        int tileX,
        int tileY,
        string? buildVersion = null,
        bool requireMinimap = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapDirectory);

        byte[]? minimapBytes = _session.TryReadMinimapBlp(mapDirectory, tileX, tileY, out string? minimapSource);
        if (requireMinimap && minimapBytes is null)
            return null;

        uint mphdFlags = format == ClientMapFormat.Alpha053 ? 0u : GetWdtMphdFlags(mapDirectory);
        bool useWeightedAlpha = (mphdFlags & 0x4u) != 0;

        TerrainTileTensorPack? pack = format == ClientMapFormat.Alpha053
            ? ExtractAlphaPack(mapDirectory, tileX, tileY)
            : ExtractStandardPack(mapDirectory, tileX, tileY, buildVersion, useBigAlpha: useWeightedAlpha);

        if (pack is null)
            return null;

        Dictionary<int, byte[,,]> texturesById = [];
        int decodedCount = 0;
        int missingCount = 0;

        for (int i = 0; i < pack.MclyTextureNames.Count; i++)
        {
            string texName = pack.MclyTextureNames[i];
            if (string.IsNullOrWhiteSpace(texName))
                continue;

            byte[,,]? rgb = GetOrDecodeGroundTexture(texName);
            if (rgb is not null)
            {
                texturesById[i] = rgb;
                decodedCount++;
            }
            else
            {
                missingCount++;
            }
        }

        Image<Rgba32>? realMinimap = minimapBytes is not null
            ? DecodeBlpToImage256(minimapBytes)
            : null;

        if (requireMinimap && realMinimap is null)
            return null;

        return new ExtractedTileFactors(
            pack,
            texturesById,
            format,
            realMinimap,
            minimapSource,
            decodedCount,
            missingCount,
            mphdFlags,
            useWeightedAlpha);
    }

    private TerrainTileTensorPack? ExtractAlphaPack(string mapDirectory, int tileX, int tileY)
    {
        string wdtPath = $"World\\Maps\\{mapDirectory}\\{mapDirectory}.wdt";
        if (!_wdtCache.TryGetValue(wdtPath, out byte[]? wdtBytes))
        {
            wdtBytes = _session.ReadFile(wdtPath);
            _wdtCache[wdtPath] = wdtBytes;
        }

        if (wdtBytes is not { Length: > 0 })
            return null;

        if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtPath, out AlphaTileData? tileData) || tileData is null)
            return null;

        return AlphaTensorPackBuilder.Build(tileData, tileX, tileY);
    }

    private TerrainTileTensorPack? ExtractStandardPack(
        string mapDirectory,
        int tileX,
        int tileY,
        string? buildVersion,
        bool useBigAlpha)
    {
        string basePath = $"World\\Maps\\{mapDirectory}\\{mapDirectory}_{tileX}_{tileY}";
        string adtPath = $"{basePath}.adt";
        byte[]? adtBytes = _session.ReadFile(adtPath);
        if (adtBytes is not { Length: > 0 })
            return null;

        string tex0Path = $"{basePath}_tex0.adt";
        byte[]? tex0Bytes = _session.ReadFile(tex0Path);

        string obj0Path = $"{basePath}_obj0.adt";
        byte[]? obj0Bytes = _session.ReadFile(obj0Path);

        TerrainTileTensorPack pack = AdtTensorPackBuilder.BuildFromBytes(
            adtPath,
            adtBytes,
            textureSourceBytes: tex0Bytes,
            placementSourceBytes: obj0Bytes,
            buildVersion: buildVersion,
            textureSourcePath: tex0Bytes is not null ? tex0Path : null,
            placementSourcePath: obj0Bytes is not null ? obj0Path : null,
            assetReader: _session.ReadFile,
            useBigAlpha: useBigAlpha);

        // BuildFromBytes does not populate LiquidBasicType257; derive it through the shared Core.IO builder.
        pack.LiquidBasicType257 ??= LiquidBasicTypePackBuilder.Build(
            pack.Mh2oPresenceMask,
            pack.Mh2oTypeMask,
            pack.MclqPresenceMask,
            pack.MclqTypeMask,
            pack.McnkFlags16);

        return pack;
    }

    private uint GetWdtMphdFlags(string mapDirectory)
    {
        if (_mphdCache.TryGetValue(mapDirectory, out uint cached))
            return cached;

        string wdtPath = $"World\\Maps\\{mapDirectory}\\{mapDirectory}.wdt";
        if (!_wdtCache.TryGetValue(wdtPath, out byte[]? wdtBytes))
        {
            wdtBytes = _session.ReadFile(wdtPath);
            _wdtCache[wdtPath] = wdtBytes;
        }

        uint flags = wdtBytes is { Length: >= 12 } ? ReadWdtMphdFlags(wdtBytes) : 0u;
        _mphdCache[mapDirectory] = flags;
        return flags;
    }

    internal static uint ReadWdtMphdFlags(byte[] wdtBytes)
    {
        int pos = 0;
        while (pos + 8 <= wdtBytes.Length)
        {
            uint magic = BitConverter.ToUInt32(wdtBytes, pos);
            uint size = BitConverter.ToUInt32(wdtBytes, pos + 4);
            int dataStart = pos + 8;
            if (magic is 0x4D504844u or 0x4448504Du) // "MPHD" or "DHPM"
            {
                if (size >= 4 && dataStart + 4 <= wdtBytes.Length)
                    return BitConverter.ToUInt32(wdtBytes, dataStart);
                return 0u;
            }

            long next = dataStart + (long)size;
            if (next <= pos || next > wdtBytes.Length)
                break;
            pos = (int)next;
        }

        return 0u;
    }

    private byte[,,]? GetOrDecodeGroundTexture(string texturePath)
    {
        string normalized = texturePath.Replace('/', '\\').TrimStart('\\');
        if (_textureCache.TryGetValue(normalized, out byte[,,]? cached))
            return cached;

        byte[]? blpBytes = _session.ReadFile(normalized);
        byte[,,]? decoded = blpBytes is { Length: > 0 } ? DecodeBlpToRgbArray(blpBytes) : null;
        _textureCache[normalized] = decoded;
        return decoded;
    }

    private static byte[,,]? DecodeBlpToRgbArray(byte[] blpBytes)
    {
        try
        {
            using MemoryStream stream = new(blpBytes, writable: false);
            using BlpFile blp = new(stream);
            using Image<Rgba32> image = blp.GetImage(0);

            int width = image.Width;
            int height = image.Height;
            if (width <= 0 || height <= 0)
                return null;

            byte[] rgba = new byte[width * height * 4];
            image.CopyPixelDataTo(rgba);

            byte[,,] rgb = new byte[height, width, 3];
            for (int y = 0; y < height; y++)
            {
                int rowOffset = y * width * 4;
                for (int x = 0; x < width; x++)
                {
                    int px = rowOffset + x * 4;
                    rgb[y, x, 0] = rgba[px];
                    rgb[y, x, 1] = rgba[px + 1];
                    rgb[y, x, 2] = rgba[px + 2];
                }
            }

            return rgb;
        }
        catch
        {
            return null;
        }
    }

    private static Image<Rgba32>? DecodeBlpToImage256(byte[] blpBytes)
    {
        try
        {
            using MemoryStream stream = new(blpBytes, writable: false);
            using BlpFile blp = new(stream);
            Image<Rgba32> image = blp.GetImage(0);
            if (image.Width != 256 || image.Height != 256)
                image.Mutate(ctx => ctx.Resize(256, 256));

            return image;
        }
        catch
        {
            return null;
        }
    }
}
