using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T015 CLI: emits per-tile candidate terrain data (257x257 lattice + 114,688 MCNR bytes
/// + provenance) through <see cref="TerrainHarvestLane"/>. Writes only .bin candidate files and a
/// manifest under --out; it never writes an .adt and never calls a merge or patch writer.
/// </summary>
public static class TerrainHarvestSupport
{
    private const double DefaultToleranceYd = 133.0;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false,
    };

    private sealed record EvidenceEntry(
        [property: JsonPropertyName("ssd")] double Ssd,
        [property: JsonPropertyName("wdlDeltaYd")] double WdlDeltaYd,
        [property: JsonPropertyName("transform")] string Transform,
        [property: JsonPropertyName("windowX")] int WindowX,
        [property: JsonPropertyName("windowY")] int WindowY,
        [property: JsonPropertyName("virtualPath")] string VirtualPath,
        [property: JsonPropertyName("archivePath")] string ArchivePath,
        [property: JsonPropertyName("donorMap")] string DonorMap,
        [property: JsonPropertyName("donorBuild")] string DonorBuild,
        [property: JsonPropertyName("exact")] bool Exact);

    private sealed record CandidateEntry(
        [property: JsonPropertyName("tile")] string Tile,
        [property: JsonPropertyName("source")] string Source,
        [property: JsonPropertyName("evidence")] EvidenceEntry Evidence,
        [property: JsonPropertyName("latticeSha256")] string LatticeSha256,
        [property: JsonPropertyName("mcnrSha256")] string McnrSha256,
        [property: JsonPropertyName("warnings")] IReadOnlyList<string> Warnings);

    private sealed record SummaryEntry(
        [property: JsonPropertyName("tiles")] int Tiles,
        [property: JsonPropertyName("originalDevelopment")] int OriginalDevelopment,
        [property: JsonPropertyName("donor")] int Donor,
        [property: JsonPropertyName("ghostLowRes")] int GhostLowRes,
        [property: JsonPropertyName("generatedWdlMprr")] int GeneratedWdlMprr,
        [property: JsonPropertyName("failed")] int Failed);

    private sealed record HarvestManifest(
        [property: JsonPropertyName("summary")] SummaryEntry Summary,
        [property: JsonPropertyName("candidates")] IReadOnlyList<CandidateEntry> Candidates);

    public static void RunTerrainHarvest(string[] args)
    {
        string? ledger = null, clientRoot = null, baseDir = null, output = null;
        string? ghostDir = null, generatedDir = null;
        double toleranceYd = DefaultToleranceYd;
        string map = "development";
        var tiles = new List<string>();

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--ledger": ledger = Next(args, ref i); break;
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--ghost-dir": ghostDir = Next(args, ref i); break;
                case "--generated-dir": generatedDir = Next(args, ref i); break;
                case "--tolerance":
                    if (!double.TryParse(Next(args, ref i), out toleranceYd) || toleranceYd < 0)
                    {
                        Console.Error.WriteLine("harvest-terrain: --tolerance requires a non-negative number (yards).");
                        Environment.ExitCode = 1;
                        return;
                    }
                    break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile)) tiles.Add(tile);
                    break;
                default:
                    Console.Error.WriteLine($"harvest-terrain: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(ledger) || string.IsNullOrWhiteSpace(clientRoot)
            || string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("harvest-terrain: --ledger, --client-root, --base and --out are required.");
            Environment.ExitCode = 1;
            return;
        }
        if (!File.Exists(ledger))
        {
            Console.Error.WriteLine($"harvest-terrain: ledger not found: {ledger}");
            Environment.ExitCode = 1;
            return;
        }
        if (!Directory.Exists(clientRoot))
        {
            Console.Error.WriteLine($"harvest-terrain: client root not found: {clientRoot}");
            Environment.ExitCode = 1;
            return;
        }
        if (!Directory.Exists(baseDir))
        {
            Console.Error.WriteLine($"harvest-terrain: base root not found: {baseDir}");
            Environment.ExitCode = 1;
            return;
        }

        if (tiles.Count == 0)
        {
            try
            {
                tiles = ApprovedClientAdtAdapter.ReadLedgerRows(ledger)
                    .Select(static r => r.DevelopmentTile)
                    .Distinct(StringComparer.Ordinal)
                    .OrderBy(static t => t, StringComparer.Ordinal)
                    .ToList();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"harvest-terrain: ledger read failed: {ex.Message}");
                Environment.ExitCode = 1;
                return;
            }
        }

        Directory.CreateDirectory(output);
        string candidatesDir = Path.Combine(output, "candidates");
        Directory.CreateDirectory(candidatesDir);

        var candidates = new List<CandidateEntry>();
        int original = 0, donor = 0, ghost = 0, generated = 0, failed = 0;

        foreach (string tile in tiles)
        {
            try
            {
                TerrainHarvestCandidate candidate = TerrainHarvestLane.Harvest(
                    tile, ledger, clientRoot, baseDir, ghostDir, generatedDir, toleranceYd, map);

                WriteLattice(Path.Combine(candidatesDir, $"{tile}.lattice.bin"), candidate.Height257);
                File.WriteAllBytes(Path.Combine(candidatesDir, $"{tile}.mcnr.bin"), candidate.McnrBytes);

                candidates.Add(new CandidateEntry(
                    candidate.Tile,
                    candidate.Source.ToString(),
                    new EvidenceEntry(
                        candidate.Evidence.Ssd,
                        candidate.Evidence.WdlDeltaYd,
                        candidate.Evidence.Transform,
                        candidate.Evidence.WindowX,
                        candidate.Evidence.WindowY,
                        candidate.Evidence.VirtualPath,
                        candidate.Evidence.ArchivePath,
                        candidate.Evidence.DonorMap,
                        candidate.Evidence.DonorBuild,
                        candidate.Evidence.Exact),
                    candidate.LatticeSha256,
                    candidate.McnrSha256,
                    candidate.Warnings));

                switch (candidate.Source)
                {
                    case TerrainHarvestSource.OriginalDevelopment: original++; break;
                    case TerrainHarvestSource.Donor: donor++; break;
                    case TerrainHarvestSource.GhostLowRes: ghost++; break;
                    case TerrainHarvestSource.GeneratedWdlMprr: generated++; break;
                }

                Console.WriteLine($"tile={tile} source={candidate.Source} "
                                  + $"lattice={candidate.LatticeSha256} mcnr={candidate.McnrSha256}");
            }
            catch (Exception ex)
            {
                failed++;
                Console.Error.WriteLine($"tile={tile} source=failed error={ex.Message}");
            }
        }

        var manifest = new HarvestManifest(
            new SummaryEntry(tiles.Count, original, donor, ghost, generated, failed),
            candidates);
        try
        {
            File.WriteAllText(
                Path.Combine(output, "terrain-harvest-manifest.json"),
                JsonSerializer.Serialize(manifest, JsonOptions),
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"harvest-terrain: manifest write failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine($"tiles={tiles.Count} original={original} donor={donor} "
                          + $"ghost={ghost} generated={generated} failed={failed}");
        Environment.ExitCode = failed > 0 ? 1 : 0;
    }

    /// <summary>257x257 float32 row-major, little-endian bit patterns (matches the lattice hash).</summary>
    private static void WriteLattice(string path, float[,] height257)
    {
        var bytes = new byte[TerrainHarvestLane.LatticeFloatCount * sizeof(float)];
        int offset = 0;
        for (int y = 0; y < DonorHeight257Sampler.DenseSize; y++)
        {
            for (int x = 0; x < DonorHeight257Sampler.DenseSize; x++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(
                    bytes.AsSpan(offset, sizeof(float)),
                    BitConverter.SingleToInt32Bits(height257[y, x]));
                offset += sizeof(float);
            }
        }
        File.WriteAllBytes(path, bytes);
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
