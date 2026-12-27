using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// Wayfinder T3: read the *real* 3.0.1 Northrend ADT heights for the donors named by the
/// minimap-similarity lineage ledger, and write one 257x257 float32 NPY per development tile.
/// This separates "the minimap match is valid but the WDL transfer was buggy" from "the match
/// itself is wrong". Reads donor ADTs from client MPQs via MpqArchiveCatalog + Md5TranslateResolver,
/// or from a local --adt-dir for synthetic verification.
/// </summary>
internal static class DonorAdtHeightProbe
{
    private const int Grid = TerrainVertexLattice.DenseGridSize; // 257
    private static readonly byte[] NpyMagic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
    private static readonly DateTimeOffset FixedZipTime = new(1980, 1, 1, 0, 0, 0, TimeSpan.Zero);

    public static void Run(string[] args)
    {
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string? adtDir = GetOption(args, "--adt-dir");
        string? ledgerPath = GetOption(args, "--ledger", "-l");
        string? outDir = GetOption(args, "--out-dir", "-o");
        string map = GetOption(args, "--map", "-m") ?? "Northrend";
        double minSimilarity = double.TryParse(
            GetOption(args, "--min-similarity"), NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed)
            ? parsed
            : 0.85;

        if (string.IsNullOrWhiteSpace(ledgerPath) || string.IsNullOrWhiteSpace(outDir)
            || (string.IsNullOrWhiteSpace(clientRoot) && string.IsNullOrWhiteSpace(adtDir)))
        {
            Console.Error.WriteLine("Error: donor-adt-height-probe requires --ledger <json>, --out-dir <dir>, and --client-root <dir> (or --adt-dir <dir>).");
            Environment.ExitCode = 1;
            return;
        }

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(ledgerPath));
        var entries = new List<(int DevX, int DevY, int NrX, int NrY, double Similarity)>();
        foreach (JsonElement e in doc.RootElement.EnumerateArray())
        {
            double sim = e.TryGetProperty("similarity", out JsonElement s) && s.TryGetDouble(out double v) ? v : 0.0;
            if (sim < minSimilarity)
                continue;
            entries.Add((
                e.GetProperty("dev_x").GetInt32(),
                e.GetProperty("dev_y").GetInt32(),
                e.GetProperty("nr_x").GetInt32(),
                e.GetProperty("nr_y").GetInt32(),
                sim));
        }

        Directory.CreateDirectory(outDir);
        MpqArchiveCatalog? catalog = null;
        Md5TranslateIndex? md5Index = null;
        if (!string.IsNullOrWhiteSpace(clientRoot))
        {
            catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([clientRoot]);
            Md5TranslateResolver.TryLoad([clientRoot], catalog.FileExists, catalog.ReadFile, out md5Index);
            Console.WriteLine($"md5translate loaded: {md5Index != null} ({md5Index?.PlainToHash.Count ?? 0} entries)");
        }

        var donorCache = new Dictionary<(int X, int Y), float[,]>();
        int written = 0;
        var skipped = new List<object>();
        foreach (var entry in entries)
        {
            string stem = $"{entry.DevX}_{entry.DevY}";
            if (!donorCache.TryGetValue((entry.NrX, entry.NrY), out float[,]? height))
            {
                byte[]? adtBytes = adtDir is not null
                    ? TryReadLocalAdt(adtDir, map, entry.NrX, entry.NrY)
                    : ResolveAdt(map, entry.NrX, entry.NrY, md5Index, catalog!);
                if (adtBytes is null)
                {
                    skipped.Add(new { stem, donor = $"{entry.NrX}_{entry.NrY}", reason = "donor_adt_not_found" });
                    continue;
                }

                try
                {
                    LkAdtData adt = LkAdtReader.Read(adtBytes, null, null, entry.NrX, entry.NrY);
                    if (adt.Chunks.Count == 0)
                    {
                        skipped.Add(new { stem, donor = $"{entry.NrX}_{entry.NrY}", reason = "no_mcnk_chunks" });
                        continue;
                    }

                    height = AssembleHeight257(adt);
                    donorCache[(entry.NrX, entry.NrY)] = height;
                }
                catch (Exception ex)
                {
                    skipped.Add(new { stem, donor = $"{entry.NrX}_{entry.NrY}", reason = $"parse_error:{ex.Message}" });
                    continue;
                }
            }

            WriteNpy(Path.Combine(outDir, stem + ".npy"), height);
            written++;
        }

        var summary = new
        {
            version = "no-wdl-v1",
            source = adtDir is not null ? $"adt-dir:{adtDir}" : $"client-root:{clientRoot}",
            map,
            min_similarity = minSimilarity,
            ledger_entries = entries.Count,
            unique_donors_read = donorCache.Count,
            written,
            skipped_count = skipped.Count,
            skipped,
        };
        File.WriteAllText(
            Path.Combine(outDir, "probe.json"),
            JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }) + "\n");
        Console.WriteLine($"Donor ADT heights: entries={entries.Count} donors={donorCache.Count} written={written} skipped={skipped.Count} out={outDir}");
        catalog?.Dispose();
    }

    /// <summary>
    /// Assemble the canonical 257x257 absolute-Z height lattice from an LK ADT's MCNK/MCVT chunks,
    /// matching DonorClientIndex.AssembleDenseLkHeight257 (mixed-parity fill + 4 neighbour passes).
    /// </summary>
    public static float[,] AssembleHeight257(LkAdtData adt)
    {
        var dense = new float[Grid, Grid];
        var filled = new bool[Grid, Grid];

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= TerrainVertexLattice.ChunksPerAxis ||
                (uint)chunk.IndexY >= TerrainVertexLattice.ChunksPerAxis ||
                chunk.Heights is not { Length: > 0 })
                continue;

            float baseZ = float.IsFinite(chunk.BaseHeight) ? chunk.BaseHeight : 0f;
            int count = Math.Min(chunk.Heights.Length, TerrainVertexLattice.SamplesPerChunk);
            for (int i = 0; i < count; i++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                dense[sy, sx] = float.IsFinite(chunk.Heights[i]) ? baseZ + chunk.Heights[i] : baseZ;
                filled[sy, sx] = true;
            }
        }

        for (int y = 0; y < Grid; y++)
        {
            for (int x = 0; x < Grid; x++)
            {
                if (filled[y, x])
                    continue;
                bool yEven = (y & 1) == 0;
                bool xEven = (x & 1) == 0;
                if (yEven && !xEven && x > 0 && x < Grid - 1 && filled[y, x - 1] && filled[y, x + 1])
                {
                    dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]);
                    filled[y, x] = true;
                }
                else if (!yEven && xEven && y > 0 && y < Grid - 1 && filled[y - 1, x] && filled[y + 1, x])
                {
                    dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]);
                    filled[y, x] = true;
                }
            }
        }

        for (int pass = 0; pass < 4; pass++)
        {
            for (int y = 0; y < Grid; y++)
            {
                for (int x = 0; x < Grid; x++)
                {
                    if (filled[y, x])
                        continue;
                    float sum = 0f;
                    int cnt = 0;
                    if (x > 0 && filled[y, x - 1]) { sum += dense[y, x - 1]; cnt++; }
                    if (x < Grid - 1 && filled[y, x + 1]) { sum += dense[y, x + 1]; cnt++; }
                    if (y > 0 && filled[y - 1, x]) { sum += dense[y - 1, x]; cnt++; }
                    if (y < Grid - 1 && filled[y + 1, x]) { sum += dense[y + 1, x]; cnt++; }
                    if (cnt > 0)
                    {
                        dense[y, x] = sum / cnt;
                        filled[y, x] = true;
                    }
                }
            }
        }

        return dense;
    }

    private static byte[]? TryReadLocalAdt(string adtDir, string map, int x, int y)
    {
        string path = Path.Combine(adtDir, $"{map}_{x}_{y}.adt");
        return File.Exists(path) ? File.ReadAllBytes(path) : null;
    }

    private static byte[]? ResolveAdt(
        string map, int x, int y, Md5TranslateIndex? md5Index, IArchiveCatalog catalog)
    {
        string plain = $"World\\Maps\\{map}\\{map}_{x}_{y}.adt";
        if (md5Index is not null)
        {
            foreach (string hash in md5Index.GetHashCandidates(plain.Replace('\\', '/')))
            {
                foreach (string hp in new[] { hash, $"World\\Maps\\{map}\\{hash}", $"{hash}.adt" })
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

        if (catalog.FileExists(plain))
        {
            byte[]? bytes = catalog.ReadFile(plain);
            if (bytes is { Length: > 0 })
                return bytes;
        }

        return null;
    }

    private static void WriteNpy(string path, float[,] grid)
    {
        int h = grid.GetLength(0), w = grid.GetLength(1);
        string shape = $"({h}, {w})";
        string headerText = $"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape},}}";
        int prefixLength = NpyMagic.Length + 2 + 2;
        int padding = (64 - ((prefixLength + headerText.Length + 1) % 64)) % 64;
        headerText += new string(' ', padding) + '\n';
        byte[] headerBytes = Encoding.ASCII.GetBytes(headerText);

        using FileStream stream = File.Create(path);
        Span<byte> preamble = stackalloc byte[prefixLength];
        NpyMagic.CopyTo(preamble);
        preamble[6] = 1;
        preamble[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(preamble.Slice(8, 2), (ushort)headerBytes.Length);
        stream.Write(preamble);
        stream.Write(headerBytes);

        byte[] row = new byte[w * sizeof(float)];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
                BinaryPrimitives.WriteSingleLittleEndian(row.AsSpan(x * sizeof(float), sizeof(float)), grid[y, x]);
            stream.Write(row);
        }
    }

    private static string? GetOption(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (names.Contains(args[i], StringComparer.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }
}
