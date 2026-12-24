using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Minimal standards-compliant NumPy v1.0 / v2.0 (.npy) reader for C-contiguous little-endian 2D float32 arrays.
/// </summary>
public static partial class NpyReader
{
    private static readonly byte[] Magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
    private const int MaxHeaderBytes = 16 * 1024 * 1024;

    public static float[,] Read2DFloat32(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        using FileStream stream = File.OpenRead(path);
        return Read2DFloat32(stream, path);
    }

    public static float[,] Read2DFloat32(Stream stream, string sourceName = "<stream>")
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceName);

        Span<byte> prefix = stackalloc byte[8];
        ReadExactOrThrow(stream, prefix, sourceName, "NPY magic and version preamble");

        if (!prefix[..6].SequenceEqual(Magic))
            throw new InvalidDataException($"Invalid NPY magic header in '{sourceName}'.");

        byte major = prefix[6];
        byte minor = prefix[7];

        uint headerLength;
        Encoding headerEncoding;
        if (major == 1)
        {
            Span<byte> lenBytes = stackalloc byte[2];
            ReadExactOrThrow(stream, lenBytes, sourceName, "NPY v1.0 header length");
            headerLength = BinaryPrimitives.ReadUInt16LittleEndian(lenBytes);
            headerEncoding = Encoding.Latin1;
        }
        else if (major == 2)
        {
            Span<byte> lenBytes = stackalloc byte[4];
            ReadExactOrThrow(stream, lenBytes, sourceName, "NPY v2.0 header length");
            headerLength = BinaryPrimitives.ReadUInt32LittleEndian(lenBytes);
            headerEncoding = Encoding.Latin1;
        }
        else if (major == 3)
        {
            Span<byte> lenBytes = stackalloc byte[4];
            ReadExactOrThrow(stream, lenBytes, sourceName, "NPY v3.0 header length");
            headerLength = BinaryPrimitives.ReadUInt32LittleEndian(lenBytes);
            headerEncoding = Encoding.UTF8;
        }
        else
        {
            throw new InvalidDataException($"Unsupported NPY format version {major}.{minor} in '{sourceName}'. Expected v1.0 or v2.0.");
        }

        if (headerLength == 0 || headerLength > MaxHeaderBytes)
            throw new InvalidDataException($"Invalid NPY header length ({headerLength} bytes) in '{sourceName}'.");

        byte[] headerBytes = new byte[headerLength];
        ReadExactOrThrow(stream, headerBytes, sourceName, "NPY header dictionary");
        string headerText = headerEncoding.GetString(headerBytes);

        (int rows, int cols) = ParseHeader(headerText, sourceName);

        float[,] result = new float[rows, cols];
        if (rows == 0 || cols == 0)
            return result;

        int rowByteCount = checked(cols * sizeof(float));
        byte[] rowBuffer = new byte[rowByteCount];
        for (int y = 0; y < rows; y++)
        {
            ReadExactOrThrow(stream, rowBuffer, sourceName, $"float32 payload row {y}/{rows}");
            for (int x = 0; x < cols; x++)
            {
                result[y, x] = BinaryPrimitives.ReadSingleLittleEndian(
                    rowBuffer.AsSpan(x * sizeof(float), sizeof(float)));
            }
        }

        return result;
    }

    private static (int Rows, int Cols) ParseHeader(string headerText, string sourceName)
    {
        Match descrMatch = DescrRegex().Match(headerText);
        if (!descrMatch.Success)
            throw new InvalidDataException($"Missing 'descr' field in NPY header for '{sourceName}'.");

        string descr = descrMatch.Groups[1].Value.Trim();
        bool supportedDtype = descr == "<f4" || (descr == "=f4" && BitConverter.IsLittleEndian);
        if (!supportedDtype)
        {
            throw new InvalidDataException(
                $"Unsupported NPY dtype '{descr}' in '{sourceName}'. Expected little-endian float32 ('<f4').");
        }

        Match fortranMatch = FortranOrderRegex().Match(headerText);
        if (!fortranMatch.Success)
            throw new InvalidDataException($"Missing 'fortran_order' field in NPY header for '{sourceName}'.");

        string fortranValue = fortranMatch.Groups[1].Value;
        if (!string.Equals(fortranValue, "False", StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"Unsupported Fortran-order (column-major) NPY array in '{sourceName}'. Expected 'fortran_order': False.");
        }

        Match shapeMatch = ShapeRegex().Match(headerText);
        if (!shapeMatch.Success)
            throw new InvalidDataException($"Missing 'shape' field in NPY header for '{sourceName}'.");

        string rawShape = shapeMatch.Groups[1].Value;
        string[] tokens = rawShape.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        List<int> dims = new(tokens.Length);
        foreach (string token in tokens)
        {
            if (!int.TryParse(token, NumberStyles.Integer, CultureInfo.InvariantCulture, out int dim) || dim < 0)
            {
                throw new InvalidDataException(
                    $"Invalid dimension '{token}' in NPY shape '({rawShape})' for '{sourceName}'.");
            }

            dims.Add(dim);
        }

        if (dims.Count != 2)
        {
            throw new InvalidDataException(
                $"Unsupported NPY array rank {dims.Count} in '{sourceName}' with shape ({string.Join(", ", dims)}). Expected a 2D array.");
        }

        return (dims[0], dims[1]);
    }

    private static void ReadExactOrThrow(Stream stream, Span<byte> buffer, string sourceName, string section)
    {
        try
        {
            stream.ReadExactly(buffer);
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException($"Unexpected end of stream while reading {section} from '{sourceName}'.", ex);
        }
    }

    [GeneratedRegex(@"['""]descr['""]\s*:\s*['""]([^'""]+)['""]", RegexOptions.CultureInvariant)]
    private static partial Regex DescrRegex();

    [GeneratedRegex(@"['""]fortran_order['""]\s*:\s*(True|False)\b", RegexOptions.CultureInvariant)]
    private static partial Regex FortranOrderRegex();

    [GeneratedRegex(@"['""]shape['""]\s*:\s*\(([^)]*)\)", RegexOptions.CultureInvariant)]
    private static partial Regex ShapeRegex();
}
