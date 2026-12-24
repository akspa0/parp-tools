using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Compact serializable descriptor of a single client donor tile's macro terrain shape (17x17 outer WDL heights)
/// and visual minimap signature (32x32 RGB thumbnail, with legacy v1 16x16 read compatibility).
/// </summary>
public sealed record DonorTileDescriptor(
    string ClientRoot,
    string ClientTag,
    string MapName,
    string Format,
    int TileX,
    int TileY,
    float[]? Outer17,
    float HeightStd,
    float HeightMean,
    byte[]? MinimapThumb32Rgb,
    float MinimapLumaStd,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] byte[]? MinimapThumb16Rgb = null);

/// <summary>
/// Serializable donor index spanning one or more WoW client roots.
/// </summary>
public sealed record DonorIndexFile(
    int Version,
    DateTimeOffset CreatedUtc,
    IReadOnlyList<string> ClientRoots,
    IReadOnlyList<DonorTileDescriptor> Tiles);

/// <summary>
/// Multi-client WoW donor tile indexer, disk cache serializer, and 257x257 / sub-tile donor mesh loader.
/// Reads directly from client MPQ archives via <see cref="ViewerClientSession"/> across Alpha 0.5.3,
/// Beta 3.0.1, and Retail 3.3.5 clients without failing on missing WDLs, listfiles, or minimaps.
/// </summary>
public static class DonorClientIndex
{
    public const int CurrentVersion = 2;
    public const int DenseGridSize = 257;
    public const int OuterGridSize = 17;
    public const int OuterHeightCount = OuterGridSize * OuterGridSize;
    public const int ThumbSize = 32;
    public const int ThumbRgbByteCount = ThumbSize * ThumbSize * 3;
    public const int LegacyThumbSize = 16;
    public const int LegacyThumbRgbByteCount = LegacyThumbSize * LegacyThumbSize * 3;

    private const float FlatHeightStdThreshold = 1.5f;
    private const float FlatMinimapLumaStdThreshold = 4.0f;
    private const float FlatZeroEpsilon = 1e-4f;
    private const int BlpDecodeBatchSize = 64;

    private static readonly ConditionalWeakTable<ViewerClientSession, SessionDonorCache> SessionCaches = new();

    private static readonly JsonSerializerOptions IndexJsonOptions = new()
    {
        WriteIndented = false,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    public static DonorIndexFile BuildFromClients(
        IReadOnlyList<string> clientRoots,
        IReadOnlyList<string>? mapFilter = null,
        bool skipFlat = true,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(clientRoots);

        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;

        HashSet<string>? filterSet = BuildMapFilterSet(mapFilter);
        string[]? explicitMaps = filterSet is { Count: > 0 } ? filterSet.ToArray() : null;

        List<string> normalizedRoots = [];
        List<DonorTileDescriptor> allTiles = [];

        foreach (string rawRoot in clientRoots)
        {
            if (string.IsNullOrWhiteSpace(rawRoot))
                continue;

            string fullRoot = Path.GetFullPath(rawRoot.Trim());
            if (!Directory.Exists(fullRoot))
            {
                logErr.WriteLine($"Warning: donor client root not found, skipping: '{fullRoot}'.");
                continue;
            }

            normalizedRoots.Add(fullRoot);
            string clientTag = DeriveClientTag(fullRoot);

            ViewerClientSession? session = null;
            try
            {
                session = new ViewerClientSession(fullRoot);
            }
            catch (Exception ex)
            {
                logErr.WriteLine($"Warning: failed to open client root '{fullRoot}': {ex.Message}");
                continue;
            }

            using (session)
            {
                IReadOnlyList<DiscoveredMapInfo> maps;
                try
                {
                    maps = session.DiscoverMaps(explicitMaps: explicitMaps);
                }
                catch (Exception ex)
                {
                    logErr.WriteLine($"Warning: failed to discover maps in '{fullRoot}': {ex.Message}");
                    continue;
                }

                if (filterSet is { Count: > 0 })
                {
                    maps = maps
                        .Where(m => filterSet.Contains(m.Directory))
                        .ToArray();
                }

                logOut.WriteLine($"Indexing donor client '{clientTag}' ({fullRoot}): {maps.Count} map(s)...");

                foreach (DiscoveredMapInfo mapInfo in maps)
                {
                    try
                    {
                        IndexMap(session, fullRoot, clientTag, mapInfo, skipFlat, allTiles, logOut, logErr);
                    }
                    catch (Exception ex)
                    {
                        logErr.WriteLine($"Warning: skipping map '{mapInfo.Directory}' in '{clientTag}': {ex.Message}");
                    }
                }
            }
        }

        logOut.WriteLine($"Donor index complete: {allTiles.Count} tile(s) from {normalizedRoots.Count} client root(s).");
        return new DonorIndexFile(CurrentVersion, DateTimeOffset.UtcNow, normalizedRoots, allTiles);
    }

    public static void Save(string path, DonorIndexFile index)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(index);

        string fullPath = Path.GetFullPath(path);
        string? dir = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        string json = JsonSerializer.Serialize(index, IndexJsonOptions);
        File.WriteAllText(fullPath, json);
    }

    public static DonorIndexFile Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        string fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"Donor index file not found: '{fullPath}'.", fullPath);

        string json = File.ReadAllText(fullPath);
        DonorIndexFile? loaded = JsonSerializer.Deserialize<DonorIndexFile>(json, IndexJsonOptions);
        if (loaded is null)
            throw new InvalidDataException($"Donor index file '{fullPath}' deserialized to null.");

        return loaded;
    }

    /// <summary>
    /// Reads a donor tile's full 257x257 MCVT heightfield directly from a client MPQ session
    /// (supporting both StandardLK root ADTs and Alpha 0.5.3 WDT-embedded tiles), interpolates
    /// checkerboard mixed-parity cells cleanly, and applies <paramref name="transform"/> into target space.
    /// Per-session Alpha WDT payloads and decoded native 257x257 heightfields are cached in a thread-safe
    /// cache keyed by <see cref="ViewerClientSession"/>; callers always receive a fresh mutable copy.
    /// </summary>
    public static float[,]? LoadDonorHeight257(
        ViewerClientSession session,
        string mapName,
        string format,
        int tileX,
        int tileY,
        DonorDihedralTransform transform = DonorDihedralTransform.Identity)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);

        float[,]? cachedNative = GetOrLoadNativeDonorHeight257(session, mapName, format, tileX, tileY);
        if (cachedNative is null)
            return null;

        return transform == DonorDihedralTransform.Identity
            ? (float[,])cachedNative.Clone()
            : TransformGrid257(cachedNative, transform);
    }

    /// <summary>
    /// Extracts a <c>(sizeChunks * 16 + 1) x (sizeChunks * 16 + 1)</c> dense height sub-grid
    /// (e.g., <c>65x65</c> for <c>sizeChunks = 4</c>) starting at chunk <c>(chunkX, chunkY)</c>.
    /// </summary>
    public static float[,] ExtractSubGrid(float[,] src257, int chunkX, int chunkY, int sizeChunks)
    {
        ArgumentNullException.ThrowIfNull(src257);
        if (src257.GetLength(0) != DenseGridSize || src257.GetLength(1) != DenseGridSize)
            throw new ArgumentException($"Expected a {DenseGridSize}x{DenseGridSize} grid.", nameof(src257));
        if (sizeChunks <= 0 || sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be in 1..{TerrainVertexLattice.ChunksPerAxis}, got {sizeChunks}.");
        if (chunkX < 0 || chunkX + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkX), $"chunkX={chunkX} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");
        if (chunkY < 0 || chunkY + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkY), $"chunkY={chunkY} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");

        int gridSize = (sizeChunks * 16) + 1;
        int startX = chunkX * 16;
        int startY = chunkY * 16;
        float[,] dst = new float[gridSize, gridSize];

        for (int y = 0; y < gridSize; y++)
        {
            for (int x = 0; x < gridSize; x++)
                dst[y, x] = src257[startY + y, startX + x];
        }

        return dst;
    }

    /// <summary>
    /// Extracts a <c>(sizeChunks + 1) x (sizeChunks + 1)</c> row-major height sub-grid
    /// (e.g., <c>5x5</c> = 25 floats for <c>sizeChunks = 4</c>) from a 17x17 outer height array.
    /// </summary>
    public static float[] ExtractOuterSubGrid(float[] outer17, int chunkX, int chunkY, int sizeChunks)
    {
        ArgumentNullException.ThrowIfNull(outer17);
        if (outer17.Length != OuterHeightCount)
            throw new ArgumentException($"Expected {OuterHeightCount} outer heights (17x17).", nameof(outer17));
        if (sizeChunks <= 0 || sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be in 1..{TerrainVertexLattice.ChunksPerAxis}, got {sizeChunks}.");
        if (chunkX < 0 || chunkX + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkX), $"chunkX={chunkX} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");
        if (chunkY < 0 || chunkY + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkY), $"chunkY={chunkY} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");

        int side = sizeChunks + 1;
        float[] dst = new float[side * side];
        for (int r = 0; r < side; r++)
        {
            int srcRow = (chunkY + r) * OuterGridSize;
            int dstRow = r * side;
            for (int c = 0; c < side; c++)
                dst[dstRow + c] = outer17[srcRow + chunkX + c];
        }

        return dst;
    }

    /// <summary>
    /// Extracts an RGB visual sub-patch covering <c>sizeChunks x sizeChunks</c> chunks from a square
    /// thumbnail whose side length is a multiple of 16 (e.g., <c>8x8x3</c> = 192 bytes from a <c>32x32x3</c> thumb for <c>sizeChunks = 4</c>).
    /// </summary>
    public static byte[] ExtractThumbSubPatch(byte[] thumbRgb, int thumbSize, int chunkX, int chunkY, int sizeChunks)
    {
        ArgumentNullException.ThrowIfNull(thumbRgb);
        if (thumbSize <= 0 || (thumbSize % TerrainVertexLattice.ChunksPerAxis) != 0)
            throw new ArgumentOutOfRangeException(nameof(thumbSize), $"thumbSize must be a positive multiple of {TerrainVertexLattice.ChunksPerAxis}, got {thumbSize}.");
        int expectedBytes = thumbSize * thumbSize * 3;
        if (thumbRgb.Length != expectedBytes)
            throw new ArgumentException($"Expected {expectedBytes} bytes ({thumbSize}x{thumbSize}x3 RGB).", nameof(thumbRgb));
        if (sizeChunks <= 0 || sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be in 1..{TerrainVertexLattice.ChunksPerAxis}, got {sizeChunks}.");
        if (chunkX < 0 || chunkX + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkX), $"chunkX={chunkX} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");
        if (chunkY < 0 || chunkY + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkY), $"chunkY={chunkY} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");

        int pxPerChunk = thumbSize / TerrainVertexLattice.ChunksPerAxis;
        int patchSize = sizeChunks * pxPerChunk;
        int startX = chunkX * pxPerChunk;
        int startY = chunkY * pxPerChunk;

        byte[] dst = new byte[patchSize * patchSize * 3];
        int rowBytes = patchSize * 3;
        for (int y = 0; y < patchSize; y++)
        {
            int srcOff = (((startY + y) * thumbSize) + startX) * 3;
            int dstOff = y * rowBytes;
            Buffer.BlockCopy(thumbRgb, srcOff, dst, dstOff, rowBytes);
        }

        return dst;
    }

    /// <summary>
    /// Loads a donor tile's full 257x257 MCVT mesh in native orientation, slices the requested
    /// <c>(donorChunkX, donorChunkY, sizeChunks)</c> patch (<c>65x65</c> for <c>sizeChunks = 4</c>),
    /// and applies <paramref name="transform"/> so it is ready to place into a target tile quadrant.
    /// </summary>
    public static float[,]? LoadDonorChunkPatch(
        ViewerClientSession session,
        string mapName,
        string format,
        int tileX,
        int tileY,
        int donorChunkX,
        int donorChunkY,
        int sizeChunks,
        DonorDihedralTransform transform = DonorDihedralTransform.Identity)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        if (sizeChunks <= 0 || sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be in 1..{TerrainVertexLattice.ChunksPerAxis}, got {sizeChunks}.");
        if (donorChunkX < 0 || donorChunkX + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(donorChunkX), $"donorChunkX={donorChunkX} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");
        if (donorChunkY < 0 || donorChunkY + sizeChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(donorChunkY), $"donorChunkY={donorChunkY} with sizeChunks={sizeChunks} exceeds 0..{TerrainVertexLattice.ChunksPerAxis}.");

        float[,]? dense257 = GetOrLoadNativeDonorHeight257(session, mapName, format, tileX, tileY);
        if (dense257 is null)
            return null;

        float[,] patch = ExtractSubGrid(dense257, donorChunkX, donorChunkY, sizeChunks);
        return transform == DonorDihedralTransform.Identity
            ? patch
            : TransformGrid(patch, transform);
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to any square <c>N x N</c> height grid
    /// (e.g., <c>257x257</c>, <c>65x65</c>, <c>17x17</c>, <c>5x5</c>) using
    /// <see cref="DonorHeight257Sampler.TransformDensePoint"/> so <c>result[y, x] == src[sy, sx]</c>.
    /// </summary>
    public static float[,] TransformGrid(float[,] src, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(src);
        int size = src.GetLength(0);
        if (size <= 0 || src.GetLength(1) != size)
            throw new ArgumentException($"Expected a non-empty square grid, got {src.GetLength(0)}x{src.GetLength(1)}.", nameof(src));

        float[,] dst = new float[size, size];
        if (transform == DonorDihedralTransform.Identity || size == 1)
        {
            Array.Copy(src, dst, src.Length);
            return dst;
        }

        float maxCoord = size - 1;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                (float sx, float sy) = DonorHeight257Sampler.TransformDensePoint(x, y, transform, maxCoord);
                dst[y, x] = src[(int)MathF.Round(sy), (int)MathF.Round(sx)];
            }
        }

        return dst;
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a 257x257 dense height grid using
    /// <see cref="DonorHeight257Sampler.TransformDensePoint"/> so <c>result[y, x] == src[sy, sx]</c>.
    /// </summary>
    public static float[,] TransformGrid257(float[,] src, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(src);
        if (src.GetLength(0) != DenseGridSize || src.GetLength(1) != DenseGridSize)
            throw new ArgumentException($"Expected a {DenseGridSize}x{DenseGridSize} grid.", nameof(src));

        return TransformGrid(src, transform);
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a row-major <c>size x size</c> height array
    /// (e.g., <c>17x17</c> = 289 floats or <c>5x5</c> = 25 floats).
    /// </summary>
    public static float[] TransformFlatGrid(float[] src, int size, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(src);
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), $"size must be > 0, got {size}.");
        int expectedLen = size * size;
        if (src.Length != expectedLen)
            throw new ArgumentException($"Expected {expectedLen} values ({size}x{size}).", nameof(src));

        float[] dst = new float[expectedLen];
        if (transform == DonorDihedralTransform.Identity || size == 1)
        {
            Array.Copy(src, dst, expectedLen);
            return dst;
        }

        float maxCoord = size - 1;
        for (int r = 0; r < size; r++)
        {
            int dstRow = r * size;
            for (int c = 0; c < size; c++)
            {
                (float sx, float sy) = DonorHeight257Sampler.TransformDensePoint(c, r, transform, maxCoord);
                int sc = (int)MathF.Round(sx);
                int sr = (int)MathF.Round(sy);
                dst[dstRow + c] = src[(sr * size) + sc];
            }
        }

        return dst;
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a 17x17 row-major height array (289 floats).
    /// </summary>
    public static float[] TransformGrid17(float[] src17, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(src17);
        if (src17.Length != OuterHeightCount)
            throw new ArgumentException($"Expected {OuterHeightCount} outer heights (17x17).", nameof(src17));

        return TransformFlatGrid(src17, OuterGridSize, transform);
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a row-major <c>size x size x 3</c> RGB thumbnail
    /// (e.g., <c>32x32x3</c>, <c>16x16x3</c>, or <c>8x8x3</c>).
    /// </summary>
    public static byte[] TransformThumb(byte[] srcRgb, int size, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(srcRgb);
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), $"size must be > 0, got {size}.");
        int byteCount = size * size * 3;
        if (srcRgb.Length != byteCount)
            throw new ArgumentException($"Expected {byteCount} bytes ({size}x{size}x3 RGB).", nameof(srcRgb));

        byte[] dst = new byte[byteCount];
        if (transform == DonorDihedralTransform.Identity || size == 1)
        {
            Buffer.BlockCopy(srcRgb, 0, dst, 0, byteCount);
            return dst;
        }

        float maxCoord = size - 1;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                (float sx, float sy) = DonorHeight257Sampler.TransformDensePoint(x, y, transform, maxCoord);
                int srcOff = (((int)MathF.Round(sy) * size) + (int)MathF.Round(sx)) * 3;
                int dstOff = ((y * size) + x) * 3;
                dst[dstOff + 0] = srcRgb[srcOff + 0];
                dst[dstOff + 1] = srcRgb[srcOff + 1];
                dst[dstOff + 2] = srcRgb[srcOff + 2];
            }
        }

        return dst;
    }

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a 32x32x3 row-major RGB thumbnail (3,072 bytes).
    /// </summary>
    public static byte[] TransformThumb32(byte[] src32Rgb, DonorDihedralTransform transform) =>
        TransformThumb(src32Rgb, ThumbSize, transform);

    /// <summary>
    /// Applies any of the 8 D4 dihedral symmetries to a 16x16x3 row-major RGB thumbnail (768 bytes).
    /// </summary>
    public static byte[] TransformThumb16(byte[] src16Rgb, DonorDihedralTransform transform) =>
        TransformThumb(src16Rgb, LegacyThumbSize, transform);

    /// <summary>
    /// Resolves a donor descriptor's thumbnail as a 32x32x3 RGB buffer, transparently upsampling
    /// legacy 16x16x3 (768-byte) thumbnails from v1 index files when present.
    /// </summary>
    public static byte[]? ResolveThumb32Rgb(DonorTileDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        return NormalizeThumbTo32Rgb(descriptor.MinimapThumb32Rgb)
            ?? NormalizeThumbTo32Rgb(descriptor.MinimapThumb16Rgb);
    }

    /// <summary>
    /// Normalizes a 32x32x3 (3,072-byte) or legacy 16x16x3 (768-byte) RGB thumbnail to 32x32x3.
    /// </summary>
    public static byte[]? NormalizeThumbTo32Rgb(byte[]? thumbRgb)
    {
        if (thumbRgb is null)
            return null;
        if (thumbRgb.Length == ThumbRgbByteCount)
            return thumbRgb;
        if (thumbRgb.Length == LegacyThumbRgbByteCount)
            return UpsampleThumb16To32(thumbRgb);
        return null;
    }

    /// <summary>
    /// Exact 2x nearest upsample of a 16x16x3 RGB thumbnail to 32x32x3 (preserving D4 equivariance).
    /// </summary>
    public static byte[] UpsampleThumb16To32(byte[] thumb16Rgb)
    {
        ArgumentNullException.ThrowIfNull(thumb16Rgb);
        if (thumb16Rgb.Length != LegacyThumbRgbByteCount)
            throw new ArgumentException($"Expected {LegacyThumbRgbByteCount} bytes (16x16x3 RGB).", nameof(thumb16Rgb));

        byte[] dst = new byte[ThumbRgbByteCount];
        for (int y = 0; y < LegacyThumbSize; y++)
        {
            for (int x = 0; x < LegacyThumbSize; x++)
            {
                int srcOff = ((y * LegacyThumbSize) + x) * 3;
                byte r = thumb16Rgb[srcOff + 0];
                byte g = thumb16Rgb[srcOff + 1];
                byte b = thumb16Rgb[srcOff + 2];

                int y2 = y * 2;
                int x2 = x * 2;
                for (int dy = 0; dy < 2; dy++)
                {
                    for (int dx = 0; dx < 2; dx++)
                    {
                        int dstOff = (((y2 + dy) * ThumbSize) + (x2 + dx)) * 3;
                        dst[dstOff + 0] = r;
                        dst[dstOff + 1] = g;
                        dst[dstOff + 2] = b;
                    }
                }
            }
        }

        return dst;
    }

    /// <summary>
    /// Returns the group-theoretic inverse of a D4 dihedral transform.
    /// </summary>
    public static DonorDihedralTransform GetInverseTransform(DonorDihedralTransform transform) => transform switch
    {
        DonorDihedralTransform.Identity => DonorDihedralTransform.Identity,
        DonorDihedralTransform.Rot90 => DonorDihedralTransform.Rot270,
        DonorDihedralTransform.Rot180 => DonorDihedralTransform.Rot180,
        DonorDihedralTransform.Rot270 => DonorDihedralTransform.Rot90,
        DonorDihedralTransform.FlipX => DonorDihedralTransform.FlipX,
        DonorDihedralTransform.FlipY => DonorDihedralTransform.FlipY,
        DonorDihedralTransform.Transpose => DonorDihedralTransform.Transpose,
        DonorDihedralTransform.AntiTranspose => DonorDihedralTransform.AntiTranspose,
        _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, null),
    };

    /// <summary>
    /// Extracts the 17x17 outer height lattice from a 257x257 dense height grid at step 16.
    /// </summary>
    public static float[] DownsampleHeight257ToOuter17(float[,] height257)
    {
        ArgumentNullException.ThrowIfNull(height257);
        if (height257.GetLength(0) != DenseGridSize || height257.GetLength(1) != DenseGridSize)
            throw new ArgumentException($"Expected a {DenseGridSize}x{DenseGridSize} grid.", nameof(height257));

        float[] outer17 = new float[OuterHeightCount];
        for (int r = 0; r < OuterGridSize; r++)
        {
            int sy = r * 16;
            int rowBase = r * OuterGridSize;
            for (int c = 0; c < OuterGridSize; c++)
            {
                float v = height257[sy, c * 16];
                outer17[rowBase + c] = float.IsFinite(v) ? v : 0f;
            }
        }

        return outer17;
    }

    /// <summary>
    /// Decodes a BLP image payload and downsamples it to a <paramref name="thumbSize"/>x<paramref name="thumbSize"/>x3 RGB thumbnail.
    /// </summary>
    public static byte[]? DecodeBlpToThumbRgb(byte[] blpBytes, int thumbSize, out float lumaStd)
    {
        lumaStd = 0f;
        if (blpBytes is not { Length: > 0 } || thumbSize <= 0)
            return null;

        try
        {
            using MemoryStream stream = new(blpBytes, writable: false);
            using BlpFile blp = new(stream);
            using Image<Rgba32> image = blp.GetImage(0);
            return ResizeImageToThumbRgb(image, thumbSize, out lumaStd);
        }
        catch
        {
            lumaStd = 0f;
            return null;
        }
    }

    /// <summary>
    /// Decodes a BLP image payload and downsamples it to a 32x32x3 RGB thumbnail.
    /// </summary>
    public static byte[]? DecodeBlpToThumb32Rgb(byte[] blpBytes, out float lumaStd) =>
        DecodeBlpToThumbRgb(blpBytes, ThumbSize, out lumaStd);

    /// <summary>
    /// Decodes a BLP image payload and downsamples it to a 16x16x3 RGB thumbnail.
    /// </summary>
    public static byte[]? DecodeBlpToThumb16Rgb(byte[] blpBytes, out float lumaStd) =>
        DecodeBlpToThumbRgb(blpBytes, LegacyThumbSize, out lumaStd);

    /// <summary>
    /// Loads a standard image file (PNG/JPG/BMP/etc.) and downsamples it to a <paramref name="thumbSize"/>x<paramref name="thumbSize"/>x3 RGB thumbnail.
    /// </summary>
    public static byte[]? LoadImageToThumbRgb(string imagePath, int thumbSize, out float lumaStd)
    {
        lumaStd = 0f;
        if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath) || thumbSize <= 0)
            return null;

        try
        {
            using Image<Rgba32> image = Image.Load<Rgba32>(imagePath);
            return ResizeImageToThumbRgb(image, thumbSize, out lumaStd);
        }
        catch
        {
            lumaStd = 0f;
            return null;
        }
    }

    /// <summary>
    /// Loads a standard image file (PNG/JPG/BMP/etc.) and downsamples it to a 32x32x3 RGB thumbnail.
    /// </summary>
    public static byte[]? LoadImageToThumb32Rgb(string imagePath, out float lumaStd) =>
        LoadImageToThumbRgb(imagePath, ThumbSize, out lumaStd);

    /// <summary>
    /// Loads a standard image file (PNG/JPG/BMP/etc.) and downsamples it to a 16x16x3 RGB thumbnail.
    /// </summary>
    public static byte[]? LoadImageToThumb16Rgb(string imagePath, out float lumaStd) =>
        LoadImageToThumbRgb(imagePath, LegacyThumbSize, out lumaStd);

    /// <summary>
    /// Computes mean and population standard deviation of a 17x17 outer height array.
    /// </summary>
    public static void ComputeHeightStats(ReadOnlySpan<float> outer17, out float mean, out float std)
    {
        if (outer17.Length == 0)
        {
            mean = 0f;
            std = 0f;
            return;
        }

        double sum = 0.0;
        for (int i = 0; i < outer17.Length; i++)
        {
            float v = outer17[i];
            sum += float.IsFinite(v) ? v : 0.0;
        }

        double mu = sum / outer17.Length;
        double varSum = 0.0;
        for (int i = 0; i < outer17.Length; i++)
        {
            float v = outer17[i];
            double d = (float.IsFinite(v) ? v : 0.0) - mu;
            varSum += d * d;
        }

        mean = (float)mu;
        std = (float)Math.Sqrt(varSum / outer17.Length);
    }

    /// <summary>
    /// Computes the population standard deviation of pixel luminance (0..255) for an RGB thumbnail.
    /// </summary>
    public static float ComputeThumbLumaStd(ReadOnlySpan<byte> thumbRgb)
    {
        if (thumbRgb.Length < 3)
            return 0f;

        int pixelCount = thumbRgb.Length / 3;
        Span<double> luma = pixelCount <= 1024 ? stackalloc double[pixelCount] : new double[pixelCount];
        double sum = 0.0;
        for (int i = 0; i < pixelCount; i++)
        {
            int off = i * 3;
            double y = (0.299 * thumbRgb[off + 0]) + (0.587 * thumbRgb[off + 1]) + (0.114 * thumbRgb[off + 2]);
            luma[i] = y;
            sum += y;
        }

        double mean = sum / pixelCount;
        double varSum = 0.0;
        for (int i = 0; i < pixelCount; i++)
        {
            double d = luma[i] - mean;
            varSum += d * d;
        }

        return (float)Math.Sqrt(varSum / pixelCount);
    }

    private static void IndexMap(
        ViewerClientSession session,
        string fullRoot,
        string clientTag,
        DiscoveredMapInfo mapInfo,
        bool skipFlat,
        List<DonorTileDescriptor> outputTiles,
        TextWriter logOut,
        TextWriter logErr)
    {
        string map = mapInfo.Directory;
        string formatName = mapInfo.Format.ToString();

        WdlSummary? wdl = null;
        byte[]? alphaWdtBytes = null;
        string alphaWdtPath = $"World\\Maps\\{map}\\{map}.wdt";
        SessionDonorCache sessionCache = SessionCaches.GetOrCreateValue(session);

        List<(int X, int Y)> coords;
        if (mapInfo.Format == ClientMapFormat.Alpha053)
        {
            alphaWdtBytes = GetOrReadAlphaWdtBytes(session, sessionCache, alphaWdtPath);
            if (alphaWdtBytes is not { Length: > 0 })
                return;

            coords = mapInfo.OccupiedTiles.OrderBy(static t => t.Y).ThenBy(static t => t.X).ToList();
        }
        else
        {
            string wdlPath = $"World\\Maps\\{map}\\{map}.wdl";
            byte[]? wdlBytes = session.ReadFile(wdlPath);
            if (wdlBytes is { Length: > 0 })
            {
                try
                {
                    using MemoryStream ms = new(wdlBytes, writable: false);
                    wdl = WdlSummaryReader.Read(ms, wdlPath);
                }
                catch (Exception ex)
                {
                    logErr.WriteLine($"Warning: [{clientTag}] unreadable WDL '{wdlPath}': {ex.Message}; falling back to ADTs.");
                    wdl = null;
                }
            }

            HashSet<(int X, int Y)> coordSet = [.. mapInfo.OccupiedTiles];
            if (wdl is not null)
            {
                foreach (WdlTileSummary wdlTile in wdl.Tiles)
                {
                    (int X, int Y) pair = (wdlTile.TileX, wdlTile.TileY);
                    if (!coordSet.Contains(pair) &&
                        session.FileExists($"World\\Maps\\{map}\\{map}_{wdlTile.TileX}_{wdlTile.TileY}.adt"))
                    {
                        coordSet.Add(pair);
                    }
                }
            }

            coords = coordSet.OrderBy(static t => t.Y).ThenBy(static t => t.X).ToList();
        }

        if (coords.Count == 0)
            return;

        int keptCount = 0;
        int wdlCount = 0;
        int adtCount = 0;
        int mmCount = 0;
        int flatSkipped = 0;

        // Read MPQ bytes sequentially (thread-safe for MpqArchiveCatalog) in small batches,
        // and decode BLP thumbnails in parallel per batch.
        for (int batchStart = 0; batchStart < coords.Count; batchStart += BlpDecodeBatchSize)
        {
            int batchLen = Math.Min(BlpDecodeBatchSize, coords.Count - batchStart);
            var batchInputs = new TileRawInput[batchLen];

            for (int i = 0; i < batchLen; i++)
            {
                (int tx, int ty) = coords[batchStart + i];
                float[]? outer17 = null;
                bool fromWdl = false;
                bool fromAdt = false;

                if (mapInfo.Format == ClientMapFormat.Alpha053)
                {
                    try
                    {
                        if (AlphaWdtReader.TryReadTile(alphaWdtBytes!, tx, ty, alphaWdtPath, out AlphaTileData? tileData) &&
                            tileData?.Heightmap is { } h257 &&
                            h257.GetLength(0) == DenseGridSize &&
                            h257.GetLength(1) == DenseGridSize)
                        {
                            outer17 = DownsampleHeight257ToOuter17(h257);
                            fromAdt = true;
                        }
                    }
                    catch
                    {
                        outer17 = null;
                    }
                }
                else
                {
                    if (wdl is not null && wdl.TryGetTile(tx, ty, out WdlTileSummary? wdlTile) && wdlTile is not null)
                    {
                        outer17 = ExtractOuter17FromWdl(wdlTile);
                        fromWdl = true;
                    }
                    else
                    {
                        float[,]? dense = LoadStandardLkHeight257(session, sessionCache, map, tx, ty);
                        if (dense is not null)
                        {
                            outer17 = DownsampleHeight257ToOuter17(dense);
                            fromAdt = true;
                        }
                    }
                }

                byte[]? blpBytes = null;
                try
                {
                    blpBytes = session.TryReadMinimapBlp(map, tx, ty, out _);
                }
                catch
                {
                    blpBytes = null;
                }

                batchInputs[i] = new TileRawInput(tx, ty, outer17, fromWdl, fromAdt, blpBytes);
            }

            byte[]?[] thumbs = new byte[]?[batchLen];
            float[] lumaStds = new float[batchLen];

            Parallel.For(0, batchLen, i =>
            {
                byte[]? blpBytes = batchInputs[i].BlpBytes;
                if (blpBytes is { Length: > 0 })
                {
                    thumbs[i] = DecodeBlpToThumb32Rgb(blpBytes, out float lumaStd);
                    lumaStds[i] = lumaStd;
                }
            });

            for (int i = 0; i < batchLen; i++)
            {
                TileRawInput item = batchInputs[i];
                float[]? outer17 = item.Outer17;
                float heightMean = 0f;
                float heightStd = 0f;
                if (outer17 is not null)
                {
                    ComputeHeightStats(outer17, out heightMean, out heightStd);
                    if (heightStd < FlatZeroEpsilon && MathF.Abs(heightMean) < FlatZeroEpsilon)
                    {
                        outer17 = null;
                        heightMean = 0f;
                        heightStd = 0f;
                    }
                }

                byte[]? thumb32 = thumbs[i];
                float lumaStd = thumb32 is not null ? lumaStds[i] : 0f;

                if (outer17 is null && thumb32 is null)
                    continue;

                if (skipFlat && heightStd < FlatHeightStdThreshold && lumaStd < FlatMinimapLumaStdThreshold)
                {
                    flatSkipped++;
                    continue;
                }

                if (item.FromWdl && outer17 is not null) wdlCount++;
                else if (item.FromAdt && outer17 is not null) adtCount++;
                if (thumb32 is not null) mmCount++;

                outputTiles.Add(new DonorTileDescriptor(
                    ClientRoot: fullRoot,
                    ClientTag: clientTag,
                    MapName: map,
                    Format: formatName,
                    TileX: item.TileX,
                    TileY: item.TileY,
                    Outer17: outer17,
                    HeightStd: heightStd,
                    HeightMean: heightMean,
                    MinimapThumb32Rgb: thumb32,
                    MinimapLumaStd: lumaStd));
                keptCount++;
            }
        }

        if (keptCount > 0 || flatSkipped > 0)
        {
            logOut.WriteLine(
                $"  [{clientTag}] {map} ({formatName}): {keptCount} tiles (wdl={wdlCount}, adt={adtCount}, mm={mmCount}, flatSkipped={flatSkipped})");
        }
    }

    private static float[] ExtractOuter17FromWdl(WdlTileSummary wdlTile)
    {
        float[] outer17 = new float[OuterHeightCount];
        short[] src = wdlTile.OuterHeights;
        for (int i = 0; i < OuterHeightCount; i++)
            outer17[i] = src[i];
        return outer17;
    }

    private static float[,]? GetOrLoadNativeDonorHeight257(
        ViewerClientSession session,
        string mapName,
        string format,
        int tileX,
        int tileY)
    {
        if ((uint)tileX >= 64 || (uint)tileY >= 64)
            return null;

        string trimmedMap = mapName.Trim();
        bool isAlpha = string.Equals(format?.Trim(), nameof(ClientMapFormat.Alpha053), StringComparison.OrdinalIgnoreCase)
            || string.Equals(format?.Trim(), "alpha", StringComparison.OrdinalIgnoreCase);

        SessionDonorCache cache = SessionCaches.GetOrCreateValue(session);
        (string Map, bool IsAlpha, int TileX, int TileY) key = (trimmedMap.ToLowerInvariant(), isAlpha, tileX, tileY);

        return cache.NativeHeights257.GetOrAdd(
            key,
            _ => isAlpha
                ? LoadAlphaHeight257(session, cache, trimmedMap, tileX, tileY)
                : LoadStandardLkHeight257(session, cache, trimmedMap, tileX, tileY));
    }

    private static byte[]? GetOrReadAlphaWdtBytes(ViewerClientSession session, SessionDonorCache cache, string wdtPath)
    {
        if (cache.AlphaWdtBytes.TryGetValue(wdtPath, out byte[]? existing))
            return existing;

        lock (cache.ReadLock)
        {
            if (cache.AlphaWdtBytes.TryGetValue(wdtPath, out existing))
                return existing;

            byte[]? bytes = session.ReadFile(wdtPath);
            cache.AlphaWdtBytes[wdtPath] = bytes;
            return bytes;
        }
    }

    private static float[,]? LoadStandardLkHeight257(
        ViewerClientSession session,
        SessionDonorCache cache,
        string mapName,
        int tileX,
        int tileY)
    {
        string adtPath = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}.adt";
        byte[]? adtBytes;
        lock (cache.ReadLock)
        {
            adtBytes = session.ReadFile(adtPath);
        }

        if (adtBytes is not { Length: > 0 })
            return null;

        try
        {
            LkAdtData adt = LkAdtReader.Read(adtBytes, null, null, tileX, tileY);
            if (adt.Chunks.Count == 0)
                return null;

            return AssembleDenseLkHeight257(adt);
        }
        catch
        {
            return null;
        }
    }

    private static float[,]? LoadAlphaHeight257(
        ViewerClientSession session,
        SessionDonorCache cache,
        string mapName,
        int tileX,
        int tileY)
    {
        string wdtPath = $"World\\Maps\\{mapName}\\{mapName}.wdt";
        byte[]? wdtBytes = GetOrReadAlphaWdtBytes(session, cache, wdtPath);
        if (wdtBytes is not { Length: > 0 })
            return null;

        try
        {
            if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtPath, out AlphaTileData? tileData) || tileData is null)
                return null;

            TerrainTileTensorPack pack = AlphaTensorPackBuilder.Build(tileData, tileX, tileY);
            float[,]? raw = pack.Height257 ?? tileData.Heightmap;
            if (raw is null || raw.GetLength(0) != DenseGridSize || raw.GetLength(1) != DenseGridSize)
                return null;

            return CleanMixedParityHeight257(raw);
        }
        catch
        {
            return null;
        }
    }

    private sealed class SessionDonorCache
    {
        public object ReadLock { get; } = new();
        public ConcurrentDictionary<string, byte[]?> AlphaWdtBytes { get; } = new(StringComparer.OrdinalIgnoreCase);
        public ConcurrentDictionary<(string Map, bool IsAlpha, int TileX, int TileY), float[,]?> NativeHeights257 { get; } = new();
    }

    internal static float[,] AssembleDenseLkHeight257(LkAdtData adt)
    {
        float[,] dense = new float[DenseGridSize, DenseGridSize];
        bool[,] filled = new bool[DenseGridSize, DenseGridSize];

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= TerrainVertexLattice.ChunksPerAxis ||
                (uint)chunk.IndexY >= TerrainVertexLattice.ChunksPerAxis ||
                chunk.Heights is not { Length: > 0 })
            {
                continue;
            }

            float baseZ = float.IsFinite(chunk.BaseHeight) ? chunk.BaseHeight : 0f;
            int count = Math.Min(chunk.Heights.Length, TerrainVertexLattice.SamplesPerChunk);
            for (int i = 0; i < count; i++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                dense[sy, sx] = float.IsFinite(chunk.Heights[i]) ? baseZ + chunk.Heights[i] : baseZ;
                filled[sy, sx] = true;
            }
        }

        // Fill mixed-parity checkerboard entries cleanly along outer edges.
        for (int y = 0; y < DenseGridSize; y++)
        {
            for (int x = 0; x < DenseGridSize; x++)
            {
                if (filled[y, x])
                    continue;

                bool yEven = (y & 1) == 0;
                bool xEven = (x & 1) == 0;
                if (yEven && !xEven && x > 0 && x < DenseGridSize - 1 && filled[y, x - 1] && filled[y, x + 1])
                {
                    dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]);
                    filled[y, x] = true;
                }
                else if (!yEven && xEven && y > 0 && y < DenseGridSize - 1 && filled[y - 1, x] && filled[y + 1, x])
                {
                    dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]);
                    filled[y, x] = true;
                }
            }
        }

        // Fallback iterative neighbor fill for any sparse/missing chunks.
        for (int pass = 0; pass < 4; pass++)
        {
            bool anyMissing = false;
            for (int y = 0; y < DenseGridSize; y++)
            {
                for (int x = 0; x < DenseGridSize; x++)
                {
                    if (filled[y, x])
                        continue;

                    float sum = 0f;
                    int cnt = 0;
                    if (x > 0 && filled[y, x - 1]) { sum += dense[y, x - 1]; cnt++; }
                    if (x < DenseGridSize - 1 && filled[y, x + 1]) { sum += dense[y, x + 1]; cnt++; }
                    if (y > 0 && filled[y - 1, x]) { sum += dense[y - 1, x]; cnt++; }
                    if (y < DenseGridSize - 1 && filled[y + 1, x]) { sum += dense[y + 1, x]; cnt++; }
                    if (cnt > 0)
                    {
                        dense[y, x] = sum / cnt;
                        filled[y, x] = true;
                    }
                    else
                    {
                        anyMissing = true;
                    }
                }
            }

            if (!anyMissing)
                break;
        }

        return dense;
    }

    private static float[,] CleanMixedParityHeight257(float[,] raw)
    {
        float[,] clean = new float[DenseGridSize, DenseGridSize];
        for (int y = 0; y < DenseGridSize; y++)
        {
            for (int x = 0; x < DenseGridSize; x++)
            {
                float v = raw[y, x];
                clean[y, x] = float.IsFinite(v) ? v : 0f;
            }
        }

        // Replace nearest-neighbor mixed-parity fill with exact outer-edge midpoint averages.
        for (int y = 0; y < DenseGridSize; y += 2)
        {
            for (int x = 1; x < DenseGridSize; x += 2)
                clean[y, x] = 0.5f * (clean[y, x - 1] + clean[y, x + 1]);
        }

        for (int y = 1; y < DenseGridSize; y += 2)
        {
            for (int x = 0; x < DenseGridSize; x += 2)
                clean[y, x] = 0.5f * (clean[y - 1, x] + clean[y + 1, x]);
        }

        return clean;
    }

    private static byte[]? ResizeImageToThumbRgb(Image<Rgba32> image, int thumbSize, out float lumaStd)
    {
        lumaStd = 0f;
        if (image.Width <= 0 || image.Height <= 0 || thumbSize <= 0)
            return null;

        // Exact D4-equivariant box average when source dimensions are exact multiples of thumbSize (standard 256x256 / 512x512).
        byte[] rgb = new byte[thumbSize * thumbSize * 3];
        if (image.Width >= thumbSize && image.Height >= thumbSize &&
            (image.Width % thumbSize) == 0 && (image.Height % thumbSize) == 0)
        {
            int blockW = image.Width / thumbSize;
            int blockH = image.Height / thumbSize;
            float invCount = 1f / (blockW * blockH);

            image.ProcessPixelRows(accessor =>
            {
                for (int ty = 0; ty < thumbSize; ty++)
                {
                    int yStart = ty * blockH;
                    for (int tx = 0; tx < thumbSize; tx++)
                    {
                        int xStart = tx * blockW;
                        int sumR = 0, sumG = 0, sumB = 0;
                        for (int dy = 0; dy < blockH; dy++)
                        {
                            Span<Rgba32> row = accessor.GetRowSpan(yStart + dy);
                            for (int dx = 0; dx < blockW; dx++)
                            {
                                Rgba32 px = row[xStart + dx];
                                sumR += px.R;
                                sumG += px.G;
                                sumB += px.B;
                            }
                        }

                        int dstOff = ((ty * thumbSize) + tx) * 3;
                        rgb[dstOff + 0] = (byte)Math.Clamp((int)MathF.Round(sumR * invCount), 0, 255);
                        rgb[dstOff + 1] = (byte)Math.Clamp((int)MathF.Round(sumG * invCount), 0, 255);
                        rgb[dstOff + 2] = (byte)Math.Clamp((int)MathF.Round(sumB * invCount), 0, 255);
                    }
                }
            });
        }
        else
        {
            using Image<Rgba32> resized = image.Clone(ctx => ctx.Resize(
                thumbSize,
                thumbSize,
                image.Width >= thumbSize && image.Height >= thumbSize
                    ? KnownResamplers.Box
                    : KnownResamplers.Bicubic));

            resized.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < thumbSize; y++)
                {
                    Span<Rgba32> row = accessor.GetRowSpan(y);
                    for (int x = 0; x < thumbSize; x++)
                    {
                        Rgba32 px = row[x];
                        int dstOff = ((y * thumbSize) + x) * 3;
                        rgb[dstOff + 0] = px.R;
                        rgb[dstOff + 1] = px.G;
                        rgb[dstOff + 2] = px.B;
                    }
                }
            });
        }

        lumaStd = ComputeThumbLumaStd(rgb);
        return rgb;
    }

    private static HashSet<string>? BuildMapFilterSet(IReadOnlyList<string>? mapFilter)
    {
        if (mapFilter is null || mapFilter.Count == 0)
            return null;

        HashSet<string> set = new(StringComparer.OrdinalIgnoreCase);
        foreach (string item in mapFilter)
        {
            if (!string.IsNullOrWhiteSpace(item))
                set.Add(item.Trim());
        }

        return set.Count > 0 ? set : null;
    }

    private static string DeriveClientTag(string fullRoot)
    {
        string trimmed = fullRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string name = Path.GetFileName(trimmed);
        return string.IsNullOrWhiteSpace(name) ? trimmed : name;
    }

    private readonly record struct TileRawInput(
        int TileX,
        int TileY,
        float[]? Outer17,
        bool FromWdl,
        bool FromAdt,
        byte[]? BlpBytes);
}
