using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>One PM4 file discovered by a Spec 324 audit probe.</summary>
internal sealed record Pm4AuditFile(string Path, string FileName, int TileX, int TileY)
{
    public string TileLabel => Pm4AuditProbeCommon.TileLabel(TileX, TileY);
}

/// <summary>
/// Shared read-only helpers for the Spec 324 PM4 slack/window/MPRR-Z audit probes.
/// </summary>
/// <remarks>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Every helper is deterministic; permutation controls use <see cref="ShuffleSeed"/>.
/// </remarks>
internal static class Pm4AuditProbeCommon
{
    public const int ShuffleSeed = 20261206;
    public const int GridSize = 512;
    public const int CellCount = GridSize * GridSize;
    public const float TileSize = 533.33333f;
    public const float MapOrigin = 17066.666f;
    public const float SteepNormalZThreshold = 0.6018f;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };

    public static string TileLabel(int tileX, int tileY)
        => string.Create(CultureInfo.InvariantCulture, $"{tileX:D2}_{tileY:D2}");

    public static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (names.Any(n => string.Equals(args[i], n, StringComparison.OrdinalIgnoreCase)))
                return args[i + 1];
        }
        return null;
    }

    public static bool HasFlag(string[] args, string name)
        => args.Any(a => string.Equals(a, name, StringComparison.OrdinalIgnoreCase));

    /// <summary>Enumerates the PM4 corpus (one file or a directory), sorted by file name.</summary>
    public static IReadOnlyList<Pm4AuditFile> EnumerateFiles(string input)
    {
        var paths = new List<string>();
        if (Directory.Exists(input))
        {
            paths.AddRange(Directory
                .EnumerateFiles(input, "*.pm4", SearchOption.TopDirectoryOnly)
                .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase));
        }
        else if (File.Exists(input))
        {
            paths.Add(input);
        }

        var files = new List<Pm4AuditFile>(paths.Count);
        foreach (string path in paths)
        {
            string fileName = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileName, out int tileX, out int tileY))
                continue;
            files.Add(new Pm4AuditFile(path, fileName, tileX, tileY));
        }
        return files;
    }

    /// <summary>Resolves the companion root ADT for a PM4 tile (unpadded name first, then padded).</summary>
    public static string? ResolveRootAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileName)
    {
        string stem = pm4FileName;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string unpadded = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}.adt");
        if (File.Exists(unpadded))
            return unpadded;

        string padded = Path.Combine(adtDirectory, $"{stem}_{tileX:D2}_{tileY:D2}.adt");
        return File.Exists(padded) ? padded : null;
    }

    /// <summary>Resolves the companion minimap PNG for a PM4 tile (unpadded name first, then padded).</summary>
    public static string? ResolveMinimapPath(string minimapDirectory, int tileX, int tileY, string pm4FileName)
    {
        string stem = pm4FileName;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string unpadded = Path.Combine(minimapDirectory, $"{stem}_{tileX}_{tileY}.png");
        if (File.Exists(unpadded))
            return unpadded;

        string padded = Path.Combine(minimapDirectory, $"{stem}_{tileX:D2}_{tileY:D2}.png");
        return File.Exists(padded) ? padded : null;
    }

    public static void WriteJson<T>(string? output, T report)
    {
        if (string.IsNullOrWhiteSpace(output))
            return;

        string outputPath = Path.GetFullPath(output);
        string? directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        File.WriteAllText(outputPath, JsonSerializer.Serialize(report, JsonOptions));
        Console.WriteLine();
        Console.WriteLine($"Wrote {outputPath}");
    }

    public static void Shuffle<T>(T[] values, int seed)
    {
        var rng = new Random(seed);
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    public static double? Pearson(IReadOnlyList<double> x, IReadOnlyList<double> y)
    {
        int n = Math.Min(x.Count, y.Count);
        if (n < 2)
            return null;

        double sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumXY = 0;
        for (int i = 0; i < n; i++)
        {
            double a = x[i], b = y[i];
            sumX += a;
            sumY += b;
            sumXX += a * a;
            sumYY += b * b;
            sumXY += a * b;
        }

        double cov = sumXY - (sumX * sumY / n);
        double varX = sumXX - (sumX * sumX / n);
        double varY = sumYY - (sumY * sumY / n);
        double denom = Math.Sqrt(varX * varY);
        return denom <= 1e-12 ? null : cov / denom;
    }

    public static double? Pearson(float[] x, float[] y)
    {
        int n = Math.Min(x.Length, y.Length);
        if (n < 2)
            return null;

        double sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumXY = 0;
        for (int i = 0; i < n; i++)
        {
            double a = x[i], b = y[i];
            sumX += a;
            sumY += b;
            sumXX += a * a;
            sumYY += b * b;
            sumXY += a * b;
        }

        double cov = sumXY - (sumX * sumY / n);
        double varX = sumXX - (sumX * sumX / n);
        double varY = sumYY - (sumY * sumY / n);
        double denom = Math.Sqrt(varX * varY);
        return denom <= 1e-12 ? null : cov / denom;
    }

    public static string ReadFourCc(byte[] data, int offset)
        => new([(char)data[offset + 3], (char)data[offset + 2], (char)data[offset + 1], (char)data[offset]]);

    /// <summary>
    /// Maps an MPRR cell (x along world -Y, y along world -X, origin at the largest world X/Y corner)
    /// to the companion ADT 512x512 grid index used by the MCNR/MCVT parsers (a 180-degree rotation).
    /// </summary>
    public static (int Gx, int Gy) MprrCellToAdtGrid(int cellX, int cellY)
        => (GridSize - 1 - cellX, GridSize - 1 - cellY);

    /// <summary>Maps an MPRR cell centre to ADT placement space for the given tile.</summary>
    public static (float PlacementX, float PlacementY) MprrCellToPlacement(int cellX, int cellY, int tileFirst, int tileSecond)
    {
        float cellSize = TileSize / GridSize;
        float worldX = ((tileSecond + 1) * TileSize) - ((cellY + 0.5f) * cellSize);
        float worldY = ((tileFirst + 1) * TileSize) - ((cellX + 0.5f) * cellSize);
        return (MapOrigin - worldX, MapOrigin - worldY);
    }

    /// <summary>Parsed companion-ADT 512x512 grids used by the MPRR terrain-signal probe.</summary>
    internal sealed class AdtGrids
    {
        public float[] NormalZ { get; } = new float[CellCount];
        public float[] Height { get; } = new float[CellCount];
        public byte[] LayerCount { get; } = new byte[CellCount];
        public byte[] Alpha1 { get; } = new byte[CellCount];
        public int McnkWithMcnr { get; set; }
        public int McnkWithMcvt { get; set; }
        public int McnkWithMcly { get; set; }
        public int McnkWithMcal { get; set; }
        public int UpByte { get; set; }

        public AdtGrids()
        {
            Array.Fill(NormalZ, float.NaN);
            Array.Fill(Height, float.NaN);
        }
    }

    /// <summary>
    /// Parses a companion root ADT for MCNR normal Z, MCVT ground height, MCLY layer count and MCAL
    /// layer-1 alpha. Handles both reversed-tag alpha ADTs and standard ADTs. Never throws.
    /// </summary>
    public static AdtGrids? ParseAdtGrids(byte[] data)
    {
        if (data.Length < 12)
            return null;

        try
        {
            bool alpha = Encoding.ASCII.GetString(data, 0, 4) is "REVM" or "RDHM";
            var chunks = new List<McnkRef>();
            int pos = 0;
            while (pos + 8 <= data.Length)
            {
                string sig = ReadFourCc(data, pos);
                uint size = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 4, 4));
                if (size > (uint)(data.Length - pos - 8))
                    break;

                if (sig == "MCNK" && size >= 128)
                {
                    int payload = pos + 8;
                    int end = payload + (int)size;
                    int chunkX = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 4, 4));
                    int chunkY = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 8, 4));
                    if (chunkX is >= 0 and < 16 && chunkY is >= 0 and < 16)
                        chunks.Add(new McnkRef(payload, end, chunkX, chunkY));
                }

                pos += 8 + (int)size;
            }

            if (chunks.Count == 0)
                return null;

            var grids = new AdtGrids();

            // Dominant MCNR byte (alpha stores X,Z,Y non-interleaved; LK stores X,Y,Z interleaved).
            var absSums = new double[3];
            long absSamples = 0;
            foreach (McnkRef chunk in chunks)
            {
                if (!TryFindSubchunk(data, chunk, "MCNR", out int mcnrOffset, out int mcnrSize) || mcnrSize < 145 * 3)
                    continue;
                for (int i = 0; i < 145; i++)
                {
                    int src = mcnrOffset + (i * 3);
                    for (int b = 0; b < 3; b++)
                        absSums[b] += Math.Abs((int)(sbyte)data[src + b]);
                }
                absSamples += 145;
            }

            int upByte = 0;
            if (absSums[1] > absSums[upByte]) upByte = 1;
            if (absSums[2] > absSums[upByte]) upByte = 2;
            bool alphaLayout = upByte == 1;
            grids.UpByte = upByte;

            foreach (McnkRef chunk in chunks)
            {
                if (TryFindSubchunk(data, chunk, "MCNR", out int mcnrOffset, out int mcnrSize) && mcnrSize >= 145 * 3)
                {
                    grids.McnkWithMcnr++;
                    FillChunkNormals(grids.NormalZ, data, mcnrOffset, mcnrSize, chunk.X, chunk.Y, upByte, alphaLayout);
                }

                if (TryFindSubchunk(data, chunk, "MCVT", out int mcvtOffset, out int mcvtSize) && mcvtSize >= 145 * 4)
                {
                    grids.McnkWithMcvt++;
                    FillChunkHeights(grids.Height, data, mcvtOffset, chunk.X, chunk.Y, alpha);
                }

                if (TryFindSubchunk(data, chunk, "MCLY", out int mclyOffset, out int mclySize) && mclySize >= 16)
                {
                    grids.McnkWithMcly++;
                    int layerCount = Math.Min(255, mclySize / 16);
                    FillChunkConstant(grids.LayerCount, (byte)layerCount, chunk.X, chunk.Y);

                    if (TryFindSubchunk(data, chunk, "MCAL", out int mcalOffset, out int mcalSize) && mcalSize > 0)
                    {
                        grids.McnkWithMcal++;
                        // Layer 1 alpha map offset is the third u32 of the second MCLY entry.
                        if (layerCount >= 2 && mclySize >= 32)
                        {
                            uint alphaOffset = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(mclyOffset + 16 + 8, 4));
                            if (alphaOffset < (uint)mcalSize)
                                FillChunkAlpha(grids.Alpha1, data, mcalOffset + (int)alphaOffset, mcalSize - (int)alphaOffset, chunk.X, chunk.Y);
                        }
                    }
                }
            }

            return grids;
        }
        catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
        {
            return null;
        }
    }

    private readonly record struct McnkRef(int Payload, int End, int X, int Y);

    private static bool TryFindSubchunk(byte[] data, McnkRef chunk, string tag, out int offset, out int size)
    {
        offset = -1;
        size = 0;
        int sub = chunk.Payload + 128;
        while (sub + 8 <= chunk.End)
        {
            string subSig = ReadFourCc(data, sub);
            uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(sub + 4, 4));
            if (subSize > (uint)(chunk.End - sub - 8))
                break;
            if (subSig == tag)
            {
                offset = sub + 8;
                size = (int)subSize;
                return true;
            }
            sub += 8 + (int)subSize;
        }

        // Sparse chunks can omit padding; scan inside the MCNK for the tag.
        int scan = chunk.Payload + 128;
        while (scan + 8 <= chunk.End)
        {
            if (ReadFourCc(data, scan) == tag)
            {
                uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(scan + 4, 4));
                if (scan + 8 + subSize <= chunk.End)
                {
                    offset = scan + 8;
                    size = (int)subSize;
                    return true;
                }
            }
            scan++;
        }

        return false;
    }

    private static void FillChunkNormals(
        float[] field, byte[] data, int mcnrOffset, int mcnrSize, int chunkX, int chunkY, int upByte, bool alphaLayout)
    {
        Span<float> z = stackalloc float[145];
        int end = mcnrOffset + mcnrSize;

        if (alphaLayout)
        {
            int dest = 0;
            for (int row = 0; row < 17; row++)
            {
                if ((row & 1) == 0)
                {
                    int outerRow = row / 2;
                    for (int col = 0; col < 9; col++)
                    {
                        int src = mcnrOffset + ((outerRow * 9) + col) * 3;
                        z[dest++] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
                    }
                }
                else
                {
                    int innerRow = row / 2;
                    for (int col = 0; col < 8; col++)
                    {
                        int src = mcnrOffset + (81 * 3) + ((innerRow * 8) + col) * 3;
                        z[dest++] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < 145; i++)
            {
                int src = mcnrOffset + (i * 3);
                z[i] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
            }
        }

        for (int localY = 0; localY < 32; localY++)
        {
            int row = Math.Clamp((localY + 1) / 2, 0, 16);
            for (int localX = 0; localX < 32; localX++)
            {
                int sample;
                if ((row & 1) == 0)
                {
                    int col = Math.Clamp((localX + 2) / 4, 0, 8);
                    sample = (row / 2 * 9) + col;
                }
                else
                {
                    int col = Math.Clamp(localX / 4, 0, 7);
                    sample = 81 + (row / 2 * 8) + col;
                }

                int globalX = (chunkX * 32) + localX;
                int globalY = (chunkY * 32) + localY;
                field[(globalY * GridSize) + globalX] = z[sample];
            }
        }
    }

    private static void FillChunkHeights(
        float[] field, byte[] data, int mcvtOffset, int chunkX, int chunkY, bool alpha)
    {
        // Use the 9x9 outer heights (row-major) and bilinear-sample at each cell centre.
        var outer = new float[81];
        for (int i = 0; i < 81; i++)
            outer[i] = BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(mcvtOffset + (i * 4), 4));

        for (int localY = 0; localY < 32; localY++)
        {
            float rowOuter = (localY + 0.5f) / 4f;
            int r0 = Math.Clamp((int)MathF.Floor(rowOuter), 0, 8);
            int r1 = Math.Min(r0 + 1, 8);
            float fr = rowOuter - r0;
            for (int localX = 0; localX < 32; localX++)
            {
                float col = (localX + 0.5f) / 4f;
                int c0 = Math.Clamp((int)MathF.Floor(col), 0, 8);
                int c1 = Math.Min(c0 + 1, 8);
                float fc = col - c0;

                float h00 = outer[(r0 * 9) + c0];
                float h01 = outer[(r0 * 9) + c1];
                float h10 = outer[(r1 * 9) + c0];
                float h11 = outer[(r1 * 9) + c1];
                float h = (1f - fr) * (1f - fc) * h00 + (1f - fr) * fc * h01 + fr * (1f - fc) * h10 + fr * fc * h11;

                int globalX = (chunkX * 32) + localX;
                int globalY = (chunkY * 32) + localY;
                field[(globalY * GridSize) + globalX] = h;
            }
        }
    }

    private static void FillChunkConstant(byte[] field, byte value, int chunkX, int chunkY)
    {
        for (int localY = 0; localY < 32; localY++)
        {
            int globalY = (chunkY * 32) + localY;
            for (int localX = 0; localX < 32; localX++)
            {
                int globalX = (chunkX * 32) + localX;
                field[(globalY * GridSize) + globalX] = value;
            }
        }
    }

    private static void FillChunkAlpha(byte[] field, byte[] data, int alphaOffset, int available, int chunkX, int chunkY)
    {
        // Alpha maps are 64x64 (2x2 per cell) or 32x32 (1 per cell). Sample nearest.
        int side = available >= 64 * 64 ? 64 : available >= 32 * 32 ? 32 : 0;
        if (side == 0)
            return;

        int scale = side / 32;
        for (int localY = 0; localY < 32; localY++)
        {
            int globalY = (chunkY * 32) + localY;
            for (int localX = 0; localX < 32; localX++)
            {
                int ax = Math.Min(side - 1, localX * scale);
                int ay = Math.Min(side - 1, localY * scale);
                int globalX = (chunkX * 32) + localX;
                field[(globalY * GridSize) + globalX] = data[alphaOffset + (ay * side) + ax];
            }
        }
    }

    /// <summary>Builds a 512x512 WDL-derived steep mask (normal Z < 0.6018) for one tile.</summary>
    public static bool[]? BuildWdlSteepMask(short[] outerHeights, int tileFirst, int tileSecond)
    {
        if (outerHeights.Length != 17 * 17)
            return null;

        // WDL outer grid: 17x17 at TileSize/16 spacing. Row index = worldX axis, col = worldY axis.
        var mask = new bool[CellCount];
        float spacing = TileSize / 16f;
        for (int cellY = 0; cellY < GridSize; cellY++)
        {
            for (int cellX = 0; cellX < GridSize; cellX++)
            {
                // Cell centre in tile-local world coordinates (0..TileSize), matching the ADT grid.
                float localX = TileSize - ((cellY + 0.5f) * (TileSize / GridSize));
                float localY = TileSize - ((cellX + 0.5f) * (TileSize / GridSize));
                int row = Math.Clamp((int)(localX / spacing), 0, 15);
                int col = Math.Clamp((int)(localY / spacing), 0, 15);

                float h00 = outerHeights[(row * 17) + col];
                float h01 = outerHeights[(row * 17) + col + 1];
                float h10 = outerHeights[((row + 1) * 17) + col];
                float h11 = outerHeights[((row + 1) * 17) + col + 1];
                float gx = ((h10 + h11) - (h00 + h01)) / (2f * spacing);
                float gy = ((h01 + h11) - (h00 + h10)) / (2f * spacing);
                float normalZ = 1f / MathF.Sqrt(1f + gx * gx + gy * gy);
                mask[(cellY * GridSize) + cellX] = normalZ < SteepNormalZThreshold;
            }
        }

        return mask;
    }
}
