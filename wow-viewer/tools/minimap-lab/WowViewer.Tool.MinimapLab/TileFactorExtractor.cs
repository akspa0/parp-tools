using System.Collections.Concurrent;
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
/// Optional authoritative source overrides. When set, map ADT/WDT reads, minimap reads, and/or
/// ground BLP texture reads bypass <see cref="ViewerClientSession"/>'s loose-file overlay so a
/// caller can bind an explicit canonical corpus (e.g. <c>original_development</c>) while still
/// resolving textures from client MPQs only.
/// </summary>
public sealed record TileFactorSourceOverrides(
    Func<string, byte[]?>? MapFileReader = null,
    Func<int, int, Image<Rgba32>?>? MinimapReader = null,
    Func<string, byte[]?>? GroundTextureReader = null);

/// <summary>
/// Extracts a <see cref="TerrainTileTensorPack"/> and decodes all referenced ground BLP textures
/// (with per-session caching) plus the optional authored minimap BLP for both Standard LK and Alpha 0.5.3 clients.
/// </summary>
public sealed class TileFactorExtractor
{
    private readonly ViewerClientSession _session;
    private readonly TileFactorSourceOverrides _overrides;
    private readonly object _sessionLock = new();
    private readonly ConcurrentDictionary<string, byte[,,]?> _textureCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, byte[]?> _wdtCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, uint> _mphdCache = new(StringComparer.OrdinalIgnoreCase);

    public int CachedUniqueTextureCount => _textureCache.Count;

    public TileFactorExtractor(ViewerClientSession session, TileFactorSourceOverrides? overrides = null)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _overrides = overrides ?? new TileFactorSourceOverrides();
    }

    private byte[]? ReadMapFile(string virtualPath)
        => _overrides.MapFileReader is not null
            ? _overrides.MapFileReader(virtualPath)
            : _session.ReadFile(virtualPath);

    public ExtractedTileFactors? ExtractTile(
        string mapDirectory,
        ClientMapFormat format,
        int tileX,
        int tileY,
        string? buildVersion = null,
        bool requireMinimap = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapDirectory);

        byte[]? minimapBytes = null;
        string? minimapSource = null;
        Image<Rgba32>? overrideMinimap = null;
        if (_overrides.MinimapReader is not null)
        {
            overrideMinimap = _overrides.MinimapReader(tileX, tileY);
            minimapSource = overrideMinimap is not null ? "authoritative-loose-minimap" : null;
        }
        else
        {
            lock (_sessionLock)
            {
                minimapBytes = _session.TryReadMinimapBlp(mapDirectory, tileX, tileY, out minimapSource);
            }
        }
        if (requireMinimap && overrideMinimap is null && minimapBytes is null)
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

        Image<Rgba32>? realMinimap = overrideMinimap ?? (minimapBytes is not null
            ? DecodeBlpToImage256(minimapBytes)
            : null);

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
        byte[]? wdtBytes = GetOrReadWdtBytes(wdtPath);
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
        string tex0Path = $"{basePath}_tex0.adt";
        string obj0Path = $"{basePath}_obj0.adt";

        byte[]? adtBytes;
        byte[]? tex0Bytes;
        byte[]? obj0Bytes;
        lock (_sessionLock)
        {
            adtBytes = ReadMapFile(adtPath);
            if (adtBytes is { Length: > 0 })
            {
                tex0Bytes = ReadMapFile(tex0Path);
                obj0Bytes = ReadMapFile(obj0Path);
            }
            else
            {
                tex0Bytes = null;
                obj0Bytes = null;
            }
        }

        if (adtBytes is not { Length: > 0 })
            return null;

        TerrainTileTensorPack pack = AdtTensorPackBuilder.BuildFromBytes(
            adtPath,
            adtBytes,
            textureSourceBytes: tex0Bytes,
            placementSourceBytes: obj0Bytes,
            buildVersion: buildVersion,
            textureSourcePath: tex0Bytes is not null ? tex0Path : null,
            placementSourcePath: obj0Bytes is not null ? obj0Path : null,
            assetReader: ReadFileThreadSafe,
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
        return _mphdCache.GetOrAdd(mapDirectory, dir =>
        {
            string wdtPath = $"World\\Maps\\{dir}\\{dir}.wdt";
            byte[]? wdtBytes = GetOrReadWdtBytes(wdtPath);
            return wdtBytes is { Length: >= 12 } ? ReadWdtMphdFlags(wdtBytes) : 0u;
        });
    }

    private byte[]? GetOrReadWdtBytes(string wdtPath)
    {
        if (_wdtCache.TryGetValue(wdtPath, out byte[]? wdtBytes))
            return wdtBytes;

        lock (_sessionLock)
        {
            if (_wdtCache.TryGetValue(wdtPath, out wdtBytes))
                return wdtBytes;

            wdtBytes = ReadMapFile(wdtPath);
            _wdtCache[wdtPath] = wdtBytes;
            return wdtBytes;
        }
    }

    private byte[]? ReadFileThreadSafe(string virtualPath)
    {
        lock (_sessionLock)
        {
            return ReadMapFile(virtualPath);
        }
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

        byte[]? blpBytes;
        lock (_sessionLock)
        {
            if (_textureCache.TryGetValue(normalized, out cached))
                return cached;

            blpBytes = _overrides.GroundTextureReader is not null
                ? _overrides.GroundTextureReader(normalized)
                : _session.ReadFile(normalized);
        }

        byte[,,]? decoded = blpBytes is { Length: > 0 } ? DecodeBlpToRgbArray(blpBytes) : null;
        return _textureCache.GetOrAdd(normalized, decoded);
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
