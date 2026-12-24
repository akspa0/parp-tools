using System.Buffers.Binary;
using System.Text;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Minimal standards-compliant NumPy v1.0 (.npy) writer for C-contiguous little-endian float32 arrays.
/// </summary>
public static class NpyWriter
{
    private static readonly byte[] Magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
    private const byte MajorVersion = 1;
    private const byte MinorVersion = 0;
    private const int PreambleLength = 10; // 6 magic + 2 version + 2 uint16 header length
    private const int HeaderAlignment = 64;

    public static void Write(string path, float[,] array)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(array);

        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        using FileStream stream = File.Create(path);
        Write(stream, array);
    }

    public static void Write(string path, float[,,] array)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(array);

        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        using FileStream stream = File.Create(path);
        Write(stream, array);
    }

    public static void Write(Stream stream, float[,] array)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(array);

        int dim0 = array.GetLength(0);
        int dim1 = array.GetLength(1);
        WriteHeader(stream, dim0, dim1);

        byte[] rowBuffer = new byte[dim1 * sizeof(float)];
        for (int y = 0; y < dim0; y++)
        {
            for (int x = 0; x < dim1; x++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(
                    rowBuffer.AsSpan(x * sizeof(float), sizeof(float)),
                    array[y, x]);
            }

            stream.Write(rowBuffer);
        }
    }

    public static void Write(Stream stream, float[,,] array)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(array);

        int dim0 = array.GetLength(0);
        int dim1 = array.GetLength(1);
        int dim2 = array.GetLength(2);
        WriteHeader(stream, dim0, dim1, dim2);

        byte[] rowBuffer = new byte[dim1 * dim2 * sizeof(float)];
        for (int y = 0; y < dim0; y++)
        {
            int offset = 0;
            for (int x = 0; x < dim1; x++)
            {
                for (int c = 0; c < dim2; c++)
                {
                    BinaryPrimitives.WriteSingleLittleEndian(
                        rowBuffer.AsSpan(offset, sizeof(float)),
                        array[y, x, c]);
                    offset += sizeof(float);
                }
            }

            stream.Write(rowBuffer);
        }
    }

    private static void WriteHeader(Stream stream, params int[] shape)
    {
        string shapeLiteral = shape.Length == 1
            ? $"({shape[0]},)"
            : $"({string.Join(", ", shape)})";

        string dict = $"{{'descr': '<f4', 'fortran_order': False, 'shape': {shapeLiteral}, }}";
        int unpaddedTotal = PreambleLength + Encoding.ASCII.GetByteCount(dict) + 1; // +1 for '\n'
        int remainder = unpaddedTotal % HeaderAlignment;
        int padSpaces = remainder == 0 ? 0 : HeaderAlignment - remainder;

        string paddedHeader = dict + new string(' ', padSpaces) + "\n";
        byte[] headerBytes = Encoding.ASCII.GetBytes(paddedHeader);
        if (headerBytes.Length > ushort.MaxValue)
            throw new InvalidOperationException($"NPY v1.0 header exceeds {ushort.MaxValue} bytes.");

        Span<byte> preamble = stackalloc byte[PreambleLength];
        Magic.CopyTo(preamble);
        preamble[6] = MajorVersion;
        preamble[7] = MinorVersion;
        BinaryPrimitives.WriteUInt16LittleEndian(preamble.Slice(8, 2), (ushort)headerBytes.Length);

        stream.Write(preamble);
        stream.Write(headerBytes);
    }
}
