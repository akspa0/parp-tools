using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;
using ZstdSharp;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Read-only plain-file Zarr v3 reader for the Spec 316 donor archive. This is the
/// C# mirror of the Python <c>plainfile.py</c>; it never imports TensorStore (FR09).
/// Supported codecs: a little-endian <c>bytes</c> codec followed by an optional
/// <c>zstd</c> (default) or <c>gzip</c> compression codec; no compression is also
/// accepted.
/// Contract: <c>wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md</c>
/// (the zarr v3 layout; the Python mirror is <c>harvester/v316/plainfile.py</c>).
/// </summary>
public sealed class DonorZarrArray
{
    private readonly string _path;
    private readonly string _separator;
    private readonly string? _compression;

    private DonorZarrArray(
        string path, long[] shape, int[] chunkShape, string dataType, string separator,
        string? compression)
    {
        _path = path;
        Shape = shape;
        ChunkShape = chunkShape;
        DataType = dataType;
        _separator = separator;
        _compression = compression;
    }

    public long[] Shape { get; }

    public int[] ChunkShape { get; }

    public string DataType { get; }

    public static DonorZarrArray Open(string path)
    {
        string metadataPath = Path.Combine(path, "zarr.json");
        if (!File.Exists(metadataPath))
            throw new FileNotFoundException($"missing Zarr metadata at {metadataPath}", metadataPath);
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(metadataPath));
        JsonElement root = document.RootElement;
        if (root.GetProperty("zarr_format").GetInt32() != 3)
            throw new InvalidDataException($"{path}: zarr_format != 3");
        if (root.GetProperty("node_type").GetString() != "array")
            throw new InvalidDataException($"{path}: node_type != array");
        long[] shape = root.GetProperty("shape").EnumerateArray().Select(v => v.GetInt64()).ToArray();
        JsonElement grid = root.GetProperty("chunk_grid");
        if (grid.GetProperty("name").GetString() != "regular")
            throw new InvalidDataException($"{path}: chunk_grid is not regular");
        int[] chunkShape = grid.GetProperty("configuration").GetProperty("chunk_shape")
            .EnumerateArray().Select(v => v.GetInt32()).ToArray();
        string dataType = root.GetProperty("data_type").GetString() ?? "";
        string separator = "/";
        if (root.TryGetProperty("chunk_key_encoding", out JsonElement encoding) &&
            encoding.TryGetProperty("configuration", out JsonElement configuration) &&
            configuration.TryGetProperty("separator", out JsonElement separatorElement))
            separator = separatorElement.GetString() ?? "/";
        string? compression = null;
        if (root.TryGetProperty("codecs", out JsonElement codecs))
        {
            JsonElement[] list = codecs.EnumerateArray().ToArray();
            if (list.Length == 0 || list[0].GetProperty("name").GetString() != "bytes")
                throw new InvalidDataException($"{path}: the first codec must be 'bytes'");
            foreach (JsonElement codec in list.Skip(1))
            {
                string? name = codec.GetProperty("name").GetString();
                if (name is not ("gzip" or "zstd"))
                    throw new InvalidDataException($"{path}: unsupported compression codec {name}");
                compression = name;
            }
        }
        return new DonorZarrArray(path, shape, chunkShape, dataType, separator, compression);
    }

    public Array ReadPrefix(int[] prefix)
    {
        if (prefix.Length > Shape.Length)
            throw new ArgumentException("prefix rank exceeds array rank", nameof(prefix));
        int rank = Shape.Length;
        var coords = new int[rank];
        for (int axis = 0; axis < prefix.Length; axis++)
        {
            if (prefix[axis] < 0 || prefix[axis] >= Shape[axis])
                throw new ArgumentOutOfRangeException(nameof(prefix), $"prefix {prefix[axis]} outside shape {Shape[axis]}");
            coords[axis] = prefix[axis] / ChunkShape[axis];
        }
        return ReadChunk(coords);
    }

    private Array ReadChunk(int[] coords)
    {
        string key = "c" + _separator + string.Join(_separator, coords);
        string chunkPath = Path.Combine(_path, key.Replace('/', Path.DirectorySeparatorChar));
        int count = ChunkShape.Aggregate(1, (a, b) => a * b);
        if (!File.Exists(chunkPath))
            return CreateFilled(count);
        byte[] data = File.ReadAllBytes(chunkPath);
        if (_compression == "gzip")
        {
            using var input = new MemoryStream(data);
            using var gzip = new GZipStream(input, CompressionMode.Decompress);
            using var output = new MemoryStream();
            gzip.CopyTo(output);
            data = output.ToArray();
        }
        else if (_compression == "zstd")
        {
            using var decompressor = new Decompressor();
            data = decompressor.Unwrap(data).ToArray();
        }
        int itemsize = Itemsize(DataType);
        if (data.Length != count * itemsize)
            throw new InvalidDataException(
                $"{chunkPath}: {data.Length} bytes != {count * itemsize} for {DataType}");
        return Decode(data, count);
    }

    private Array CreateFilled(int count) => DataType switch
    {
        "float32" => new float[count],
        "uint8" => new byte[count],
        "int32" => new int[count],
        "uint16" => new ushort[count],
        "int64" => new long[count],
        "bool" => new bool[count],
        _ => throw new InvalidDataException($"unsupported data_type {DataType}"),
    };

    private Array Decode(byte[] data, int count)
    {
        switch (DataType)
        {
            case "float32":
            {
                var values = new float[count];
                for (int i = 0; i < count; i++)
                    values[i] = BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(i * 4, 4));
                return values;
            }
            case "uint8":
                return data;
            case "int32":
            {
                var values = new int[count];
                for (int i = 0; i < count; i++)
                    values[i] = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i * 4, 4));
                return values;
            }
            case "uint16":
            {
                var values = new ushort[count];
                for (int i = 0; i < count; i++)
                    values[i] = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(i * 2, 2));
                return values;
            }
            case "int64":
            {
                var values = new long[count];
                for (int i = 0; i < count; i++)
                    values[i] = BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan(i * 8, 8));
                return values;
            }
            case "bool":
            {
                var values = new bool[count];
                for (int i = 0; i < count; i++)
                    values[i] = data[i] != 0;
                return values;
            }
            default:
                throw new InvalidDataException($"unsupported data_type {DataType}");
        }
    }

    private static int Itemsize(string dataType) => dataType switch
    {
        "float32" or "int32" => 4,
        "uint8" or "bool" => 1,
        "uint16" => 2,
        "int64" => 8,
        _ => throw new InvalidDataException($"unsupported data_type {dataType}"),
    };
}

/// <summary>A8 ragged payload: fixed-size rows or length-prefixed variable rows.</summary>
public sealed record DonorRaggedPayload(int RowCount, int RowBytes, byte[] Rows);

/// <summary>Address-based reads over one donor-archive revision.</summary>
public static class DonorArchiveReader
{
    public static DonorZarrArray OpenSignal(
        string archiveRoot, string revId, string map, string kind)
    {
        string path = Path.Combine(archiveRoot, "revisions", revId, "signals", map, kind);
        return DonorZarrArray.Open(path);
    }

    public static Array? ReadSignal(
        string archiveRoot, string revId, string map, string kind,
        int tileX, int tileY, int chunk = -1)
    {
        string path = Path.Combine(archiveRoot, "revisions", revId, "signals", map, kind);
        if (!Directory.Exists(path))
            return null;
        DonorZarrArray array = DonorZarrArray.Open(path);
        int[] prefix = chunk >= 0 ? [tileY, tileX, chunk] : [tileY, tileX];
        return array.ReadPrefix(prefix);
    }

    /// <summary>
    /// Read one chunk's payload from a chunkgrid signal. A Zarr chunk holds the whole
    /// tile (256 chunks), so <see cref="ReadSignal"/> with a chunk index returns the
    /// entire tile; this slices the requested chunk out of it. Returns null when the
    /// kind is absent or the chunk index is out of range.
    /// </summary>
    public static Array? ReadChunkSignal(
        string archiveRoot, string revId, string map, string kind,
        int tileX, int tileY, int chunk)
    {
        string path = Path.Combine(archiveRoot, "revisions", revId, "signals", map, kind);
        if (!Directory.Exists(path))
            return null;
        DonorZarrArray array = DonorZarrArray.Open(path);
        if (array.Shape.Length < 4)
            return null;

        Array tile = array.ReadPrefix([tileY, tileX]);
        int perChunk = 1;
        for (int axis = 3; axis < array.Shape.Length; axis++)
            perChunk *= (int)array.Shape[axis];
        if (perChunk <= 0)
            return null;

        int chunks = tile.Length / perChunk;
        if (chunk < 0 || chunk >= chunks)
            return null;

        Type element = tile.GetType().GetElementType()!;
        Array slice = Array.CreateInstance(element, perChunk);
        Array.Copy(tile, chunk * perChunk, slice, 0, perChunk);
        return slice;
    }

    public static bool HasSignal(
        string archiveRoot, string revId, string map, string kind,
        int tileX, int tileY, int chunk = -1)
    {
        try
        {
            return ReadSignal(archiveRoot, revId, map, kind, tileX, tileY, chunk) is not null;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return false;
        }
    }

    /// <summary>
    /// A8: read a ragged per-tile payload (``mddf``/``modf``/``mtex_texture_paths``).
    /// Returns null when the tile has no ragged file.
    /// </summary>
    public static DonorRaggedPayload? ReadRagged(
        string archiveRoot, string revId, string map, string kind, int tileX, int tileY)
    {
        string path = Path.Combine(
            archiveRoot, "revisions", revId, "signals", map, kind, "tiles",
            $"{tileY}_{tileX}.bin");
        if (!File.Exists(path))
            return null;
        byte[] data = File.ReadAllBytes(path);
        if (data.Length < 8)
            return null;
        int rowCount = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(0, 4));
        int rowBytes = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(4, 4));
        return new DonorRaggedPayload(rowCount, rowBytes, data.AsSpan(8).ToArray());
    }
}
