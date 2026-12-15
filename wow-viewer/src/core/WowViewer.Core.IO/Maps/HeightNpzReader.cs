using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Reads the <c>height_257</c> array from a Spec 317 height NPZ
/// (<c>height/<x>_<y>.npz</c>, written by <c>harvester.v317.heightio</c>).
///
/// The NPZ is a ZIP archive holding a single <c>.npy</c> entry. The reader accepts only the
/// canonical little-endian float32, C-order, <c>(257, 257)</c> payload the Python writer emits, so a
/// malformed or foreign array fails closed instead of being silently reinterpreted.
/// </summary>
public static class HeightNpzReader
{
    public const int Grid = 257;
    private const string EntryName = "height_257.npy";

    public static float[,] ReadHeight257(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using ZipArchive archive = ZipFile.OpenRead(path);
        ZipArchiveEntry entry = archive.GetEntry(EntryName)
            ?? throw new InvalidDataException($"{path}: no {EntryName} entry");
        using Stream stream = entry.Open();
        using var buffer = new MemoryStream();
        stream.CopyTo(buffer);
        return ParseNpy(buffer.ToArray(), path);
    }

    private static float[,] ParseNpy(byte[] bytes, string path)
    {
        if (bytes.Length < 10 || bytes[0] != 0x93 ||
            Encoding.ASCII.GetString(bytes, 1, 5) != "NUMPY")
        {
            throw new InvalidDataException($"{path}: not an NPY payload");
        }

        byte major = bytes[6];
        int headerLength;
        int headerOffset;
        if (major == 1)
        {
            headerLength = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
            headerOffset = 10;
        }
        else
        {
            headerLength = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(8, 4));
            headerOffset = 12;
        }

        if (headerLength <= 0 || headerOffset + headerLength > bytes.Length)
            throw new InvalidDataException($"{path}: NPY header is truncated");

        string header = Encoding.ASCII.GetString(bytes, headerOffset, headerLength);
        if (!header.Contains("'<f4'", StringComparison.Ordinal) &&
            !header.Contains("\"<f4\"", StringComparison.Ordinal))
        {
            throw new InvalidDataException($"{path}: height_257 must be little-endian float32 ({header})");
        }
        if (!header.Contains("(257, 257)", StringComparison.Ordinal))
            throw new InvalidDataException($"{path}: height_257 must be (257, 257) ({header})");
        if (header.Contains("True", StringComparison.Ordinal))
            throw new InvalidDataException($"{path}: fortran_order is not supported");

        int dataOffset = headerOffset + headerLength;
        int expected = Grid * Grid * sizeof(float);
        if (bytes.Length - dataOffset < expected)
            throw new InvalidDataException($"{path}: height_257 payload is truncated");

        var result = new float[Grid, Grid];
        for (int y = 0; y < Grid; y++)
        {
            for (int x = 0; x < Grid; x++)
            {
                int offset = dataOffset + (((y * Grid) + x) * sizeof(float));
                result[y, x] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(offset, sizeof(float)));
            }
        }
        return result;
    }
}
