using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Blp;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Tool.Converter;

/// <summary>
/// Wayfinder T1: extract the 64x64 raw DXT1 endpoint-pair field for every paired tile in the
/// frozen no-wdl-v1 benchmark, writing one NPZ per tile to the manifest's canonical paths.
/// Reads authored BLP2 bytes from client MPQs via MpqArchiveCatalog + Md5TranslateResolver,
/// or from a local --blp-dir for synthetic verification.
/// </summary>
internal static class ExtractDxt1EndpointsCommand
{
    private static readonly byte[] NpyMagic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
    private static readonly DateTimeOffset FixedZipTime = new(1980, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public static void Run(string[] args)
    {
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string? blpDir = GetOption(args, "--blp-dir");
        string? benchmarkPath = GetOption(args, "--benchmark", "-b");
        string? outDir = GetOption(args, "--out-dir", "-o");
        string map = GetOption(args, "--map", "-m") ?? "development";

        if (string.IsNullOrWhiteSpace(benchmarkPath) || (string.IsNullOrWhiteSpace(clientRoot) && string.IsNullOrWhiteSpace(blpDir)))
        {
            Console.Error.WriteLine("Error: extract-dxt1-endpoints requires --benchmark <manifest.json> and --client-root <dir> (or --blp-dir <dir>).");
            Environment.ExitCode = 1;
            return;
        }

        string benchmarkDir = Path.GetDirectoryName(Path.GetFullPath(benchmarkPath))!;
        string dxt1ManifestPath = Path.Combine(benchmarkDir, "dxt1_endpoints.manifest.json");
        if (!File.Exists(dxt1ManifestPath))
        {
            Console.Error.WriteLine($"Error: missing {dxt1ManifestPath}");
            Environment.ExitCode = 1;
            return;
        }

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(dxt1ManifestPath));
        string[] stems = doc.RootElement.GetProperty("files").EnumerateArray()
            .Select(e => e.GetProperty("stem").GetString()!)
            .Where(s => !string.IsNullOrWhiteSpace(s))
            .ToArray();

        outDir ??= Path.Combine(benchmarkDir, "dxt1_endpoints");
        Directory.CreateDirectory(outDir);

        IArchiveCatalog? catalog = null;
        Md5TranslateIndex? md5Index = null;
        if (!string.IsNullOrWhiteSpace(clientRoot))
        {
            catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([clientRoot]);
            Md5TranslateResolver.TryLoad([clientRoot], catalog.FileExists, catalog.ReadFile, out md5Index);
            Console.WriteLine($"md5translate loaded: {md5Index != null} ({md5Index?.PlainToHash.Count ?? 0} entries)");
        }

        int written = 0;
        var skipped = new List<object>();
        var encodings = new Dictionary<string, int>(StringComparer.Ordinal);
        var firstEncodings = new List<string>();
        foreach (string stem in stems)
        {
            string[] parts = stem.Split('_');
            if (parts.Length != 2 || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int x)
                || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int y))
            {
                skipped.Add(new { stem, reason = "invalid_stem" });
                continue;
            }

            byte[]? blpBytes = blpDir is not null
                ? TryReadLocalBlp(blpDir, stem)
                : ResolveBlp(x, y, map, md5Index, catalog!);
            if (blpBytes is null)
            {
                skipped.Add(new { stem, reason = "blp_not_found" });
                continue;
            }

            string encoding = MinimapEncodingSurvey.DescribeEncoding(blpBytes);
            encodings[encoding] = encodings.GetValueOrDefault(encoding) + 1;
            if (firstEncodings.Count < 5)
                firstEncodings.Add($"{stem}:{encoding}");

            byte[]? blocks = Dxt1TileCodec.ExtractColorEndpointsBlocks(blpBytes);
            if (blocks is null)
            {
                skipped.Add(new { stem, reason = $"unsupported_encoding_{encoding}" });
                continue;
            }

            if (blocks.Length != Dxt1EndpointField.ExpectedBlockBytes)
            {
                skipped.Add(new { stem, reason = $"unexpected_block_bytes_{blocks.Length}" });
                continue;
            }

            Dxt1EndpointField field = Dxt1EndpointField.FromRawBlocks(blocks);
            WriteEndpointNpz(Path.Combine(outDir, stem + ".npz"), field);
            written++;
        }

        var summary = new
        {
            version = "no-wdl-v1",
            source = blpDir is not null ? $"blp-dir:{blpDir}" : $"client-root:{clientRoot}",
            map,
            requested = stems.Length,
            written,
            skipped_count = skipped.Count,
            encodings,
            first_encodings = firstEncodings,
            skipped,
        };
        File.WriteAllText(Path.Combine(outDir, "extraction.json"), JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }) + "\n");
        Console.WriteLine($"DXT1 endpoints: requested={stems.Length} written={written} skipped={skipped.Count} encodings={string.Join(",", encodings.Select(kv => $"{kv.Key}={kv.Value}"))} out={outDir}");
        catalog?.Dispose();
    }

    private static byte[]? TryReadLocalBlp(string blpDir, string stem)
    {
        string path = Path.Combine(blpDir, stem + ".blp");
        return File.Exists(path) ? File.ReadAllBytes(path) : null;
    }

    private static byte[]? ResolveBlp(
        int x,
        int y,
        string map,
        Md5TranslateIndex? md5Index,
        IArchiveCatalog catalog)
    {
        string mapLower = map.ToLowerInvariant();
        string[] candidates =
        [
            $"Textures/Minimap/{map}/map{x:D2}_{y:D2}.blp",
            $"Textures/Minimap/{mapLower}/map{x:D2}_{y:D2}.blp",
            $"Textures/Minimap/{map}/map{x}_{y}.blp",
            $"{map}/map{x:D2}_{y:D2}.blp",
            $"{mapLower}/map{x:D2}_{y:D2}.blp",
        ];

        if (md5Index is not null)
        {
            foreach (string plain in candidates)
            {
                foreach (string hash in md5Index.GetHashCandidates(plain))
                {
                    foreach (string hp in new[] { hash, $"Textures\\Minimap\\{hash}", $"Textures\\Minimap\\{hash}.blp", $"{hash}.blp" })
                    {
                        if (catalog.FileExists(hp))
                        {
                            byte[]? bytes = catalog.ReadFile(hp);
                            if (bytes is { Length: > 0 })
                                return bytes;
                        }
                    }
                }
            }
        }

        foreach (string cand in candidates)
        {
            string diskCand = cand.Replace('/', '\\');
            if (catalog.FileExists(diskCand))
            {
                byte[]? bytes = catalog.ReadFile(diskCand);
                if (bytes is { Length: > 0 })
                    return bytes;
            }
        }

        return null;
    }

    private static void WriteEndpointNpz(string path, Dxt1EndpointField field)
    {
        int n = Dxt1EndpointField.BlocksPerAxis * Dxt1EndpointField.BlocksPerAxis;
        ushort[] c0 = new ushort[n];
        ushort[] c1 = new ushort[n];
        float[] contrast = new float[n];
        float[] entropy = new float[n];
        for (int y = 0; y < Dxt1EndpointField.BlocksPerAxis; y++)
        {
            for (int x = 0; x < Dxt1EndpointField.BlocksPerAxis; x++)
            {
                int i = (y * Dxt1EndpointField.BlocksPerAxis) + x;
                c0[i] = field.C0[y, x];
                c1[i] = field.C1[y, x];
                contrast[i] = field.Contrast[y, x];
                entropy[i] = field.IndexEntropy[y, x];
            }
        }

        using FileStream stream = File.Create(path);
        using ZipArchive archive = new(stream, ZipArchiveMode.Create, leaveOpen: false);
        WriteNpyEntry(archive, "c0", "<u2", [64, 64], ToBytes(c0));
        WriteNpyEntry(archive, "c1", "<u2", [64, 64], ToBytes(c1));
        WriteNpyEntry(archive, "contrast", "<f4", [64, 64], ToBytes(contrast));
        WriteNpyEntry(archive, "index_entropy", "<f4", [64, 64], ToBytes(entropy));
    }

    private static void WriteNpyEntry(ZipArchive archive, string name, string descr, int[] shape, byte[] data)
    {
        ZipArchiveEntry entry = archive.CreateEntry(name + ".npy", CompressionLevel.Fastest);
        entry.LastWriteTime = FixedZipTime;
        using Stream stream = entry.Open();
        byte[] header = BuildNpyHeader(descr, shape);
        stream.Write(header, 0, header.Length);
        stream.Write(data, 0, data.Length);
    }

    private static byte[] BuildNpyHeader(string descr, int[] shape)
    {
        string shapeText = string.Join(", ", shape.Select(v => v.ToString(CultureInfo.InvariantCulture)));
        string headerText = $"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shapeText}),}}";
        int prefixLength = NpyMagic.Length + 2 + 2;
        int padding = (64 - ((prefixLength + headerText.Length + 1) % 64)) % 64;
        headerText += new string(' ', padding) + '\n';
        byte[] headerBytes = Encoding.ASCII.GetBytes(headerText);
        byte[] result = new byte[prefixLength + headerBytes.Length];
        NpyMagic.CopyTo(result.AsSpan(0, NpyMagic.Length));
        result[6] = 1;
        result[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(result.AsSpan(8, 2), (ushort)headerBytes.Length);
        Buffer.BlockCopy(headerBytes, 0, result, 10, headerBytes.Length);
        return result;
    }

    private static byte[] ToBytes(ushort[] values)
    {
        byte[] result = new byte[values.Length * sizeof(ushort)];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(result.AsSpan(i * sizeof(ushort), sizeof(ushort)), values[i]);
        return result;
    }

    private static byte[] ToBytes(float[] values)
    {
        byte[] result = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(result.AsSpan(i * sizeof(float), sizeof(float)), values[i]);
        return result;
    }

    private static string? GetOption(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (names.Contains(args[i], StringComparer.OrdinalIgnoreCase))
                return args[i + 1];
        }

        return null;
    }
}
