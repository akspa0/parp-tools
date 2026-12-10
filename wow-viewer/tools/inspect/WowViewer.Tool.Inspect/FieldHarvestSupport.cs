using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T016–T019 CLI: emits per-tile candidate payloads for texture/alpha, MCCV, objects and
/// liquids plus per-field provenance. Writes only .bin candidate files and a manifest under --out;
/// it never writes an .adt and never calls a merge or patch writer.
/// </summary>
public static class FieldHarvestSupport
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
        [property: JsonPropertyName("sourcePath")] string SourcePath,
        [property: JsonPropertyName("virtualPath")] string VirtualPath,
        [property: JsonPropertyName("archivePath")] string ArchivePath,
        [property: JsonPropertyName("donorMap")] string DonorMap,
        [property: JsonPropertyName("donorBuild")] string DonorBuild,
        [property: JsonPropertyName("transform")] string Transform,
        [property: JsonPropertyName("windowX")] int WindowX,
        [property: JsonPropertyName("windowY")] int WindowY,
        [property: JsonPropertyName("ssd")] double Ssd,
        [property: JsonPropertyName("wdlDeltaYd")] double WdlDeltaYd,
        [property: JsonPropertyName("exact")] bool Exact,
        [property: JsonPropertyName("reason")] string Reason);

    private sealed record FieldEntry(
        [property: JsonPropertyName("field")] string Field,
        [property: JsonPropertyName("source")] string Source,
        [property: JsonPropertyName("decision")] string Decision,
        [property: JsonPropertyName("evidence")] EvidenceEntry Evidence,
        [property: JsonPropertyName("donorEvidence")] EvidenceEntry DonorEvidence,
        [property: JsonPropertyName("payloadSha256")] string PayloadSha256,
        [property: JsonPropertyName("payloadBytes")] int PayloadBytes,
        [property: JsonPropertyName("counts")] IReadOnlyDictionary<string, int> Counts,
        [property: JsonPropertyName("warnings")] IReadOnlyList<string> Warnings);

    private sealed record CandidateEntry(
        [property: JsonPropertyName("tile")] string Tile,
        [property: JsonPropertyName("fields")] IReadOnlyList<FieldEntry> Fields);

    private sealed record SummaryEntry(
        [property: JsonPropertyName("tiles")] int Tiles,
        [property: JsonPropertyName("failed")] int Failed,
        [property: JsonPropertyName("textureSources")] IReadOnlyDictionary<string, int> TextureSources,
        [property: JsonPropertyName("mccvSources")] IReadOnlyDictionary<string, int> MccvSources,
        [property: JsonPropertyName("objectSources")] IReadOnlyDictionary<string, int> ObjectSources,
        [property: JsonPropertyName("liquidSources")] IReadOnlyDictionary<string, int> LiquidSources);

    private sealed record HarvestManifest(
        [property: JsonPropertyName("summary")] SummaryEntry Summary,
        [property: JsonPropertyName("candidates")] IReadOnlyList<CandidateEntry> Candidates);

    public static void RunFieldHarvest(string[] args)
    {
        string? ledger = null, clientRoot = null, baseDir = null, output = null;
        string? minimapDir = null, museumDir = null, guideDir = null;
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
                case "--minimap-dir": minimapDir = Next(args, ref i); break;
                case "--museum-dir": museumDir = Next(args, ref i); break;
                case "--guide-dir": guideDir = Next(args, ref i); break;
                case "--tolerance":
                    if (!double.TryParse(Next(args, ref i), out toleranceYd) || toleranceYd < 0)
                    {
                        Console.Error.WriteLine("harvest-fields: --tolerance requires a non-negative number (yards).");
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
                    Console.Error.WriteLine($"harvest-fields: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(ledger) || string.IsNullOrWhiteSpace(clientRoot)
            || string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("harvest-fields: --ledger, --client-root, --base and --out are required.");
            Environment.ExitCode = 1;
            return;
        }
        if (!File.Exists(ledger) || !Directory.Exists(clientRoot) || !Directory.Exists(baseDir))
        {
            Console.Error.WriteLine($"harvest-fields: input missing (ledger={File.Exists(ledger)}, "
                                    + $"clientRoot={Directory.Exists(clientRoot)}, base={Directory.Exists(baseDir)}).");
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
                Console.Error.WriteLine($"harvest-fields: ledger read failed: {ex.Message}");
                Environment.ExitCode = 1;
                return;
            }
        }

        Directory.CreateDirectory(output);
        string candidatesDir = Path.Combine(output, "candidates");
        Directory.CreateDirectory(candidatesDir);
        string cacheDir = Path.Combine(output, "cache");

        var candidates = new List<CandidateEntry>();
        var textureSources = new Dictionary<string, int>(StringComparer.Ordinal);
        var mccvSources = new Dictionary<string, int>(StringComparer.Ordinal);
        var objectSources = new Dictionary<string, int>(StringComparer.Ordinal);
        var liquidSources = new Dictionary<string, int>(StringComparer.Ordinal);
        int failed = 0;

        foreach (string tile in tiles)
        {
            try
            {
                FieldHarvestResolution resolution = FieldHarvestSourceResolver.Resolve(
                    tile, ledger, clientRoot, baseDir, map, toleranceYd, cacheDir);

                TextureHarvestCandidate texture = TextureHarvestLane.Harvest(resolution);
                MccvHarvestCandidate mccv = MccvHarvestLane.Harvest(
                    resolution, FindMinimap(minimapDir, map, tile), FindMuseumAdt(museumDir, map, tile));
                ObjectHarvestCandidate objects = ObjectHarvestLane.Harvest(resolution);
                LiquidHarvestCandidate liquid = LiquidHarvestLane.Harvest(
                    resolution, FindMuseumAdt(museumDir, map, tile), guideDir);

                File.WriteAllBytes(Path.Combine(candidatesDir, $"{tile}.texture.bin"), texture.Payload);
                File.WriteAllBytes(Path.Combine(candidatesDir, $"{tile}.mccv.bin"), mccv.Payload);
                File.WriteAllBytes(Path.Combine(candidatesDir, $"{tile}.objects.bin"), objects.Payload);
                File.WriteAllBytes(Path.Combine(candidatesDir, $"{tile}.liquid.bin"), liquid.Payload);

                var fields = new List<FieldEntry>
                {
                    ToEntry("texture", texture.Source.ToString(), texture.Decision, texture.Evidence, resolution.DonorEvidence,
                        texture.Payload, new Dictionary<string, int>
                        {
                            ["textures"] = texture.TextureCount,
                            ["layers"] = texture.LayerCount,
                            ["alphaBytes"] = texture.AlphaBytes,
                            ["shadowBytes"] = texture.ShadowBytes,
                            ["originalScore"] = texture.OriginalScore,
                            ["donorScore"] = texture.DonorScore,
                        }, texture.Warnings),
                    ToEntry("mccv", mccv.Source.ToString(), mccv.Decision, mccv.Evidence, resolution.DonorEvidence,
                        mccv.Payload, new Dictionary<string, int>
                        {
                            ["chunks"] = mccv.ChunkCount,
                            ["bytesPerChunk"] = MccvHarvestLane.BytesPerChunk,
                        }, mccv.Warnings),
                    ToEntry("objects", objects.Source.ToString(), objects.Decision, objects.Evidence, resolution.DonorEvidence,
                        objects.Payload, new Dictionary<string, int>
                        {
                            ["modelNames"] = objects.ModelNameCount,
                            ["wmoNames"] = objects.WorldModelNameCount,
                            ["mddf"] = objects.ModelPlacementCount,
                            ["modf"] = objects.WorldModelPlacementCount,
                            ["originalScore"] = objects.OriginalScore,
                            ["donorScore"] = objects.DonorScore,
                        }, objects.Warnings),
                    ToEntry("liquid", liquid.Source.ToString(), liquid.Decision, liquid.Evidence, resolution.DonorEvidence,
                        liquid.Payload, new Dictionary<string, int>
                        {
                            ["instances"] = liquid.InstanceCount,
                            ["convertibleMclq"] = liquid.ConvertibleMclqInstances,
                            ["originalScore"] = liquid.OriginalScore,
                            ["donorScore"] = liquid.DonorScore,
                        }, liquid.Warnings),
                };
                candidates.Add(new CandidateEntry(tile, fields));

                Bump(textureSources, texture.Source.ToString());
                Bump(mccvSources, mccv.Source.ToString());
                Bump(objectSources, objects.Source.ToString());
                Bump(liquidSources, liquid.Source.ToString());

                foreach (FieldEntry field in fields)
                    Console.WriteLine($"tile={tile} field={field.Field} source={field.Source} "
                                      + $"decision={field.Decision} sha256={field.PayloadSha256} "
                                      + $"bytes={field.PayloadBytes}");
            }
            catch (Exception ex)
            {
                failed++;
                Console.Error.WriteLine($"tile={tile} source=failed error={ex.Message}");
            }
        }

        var manifest = new HarvestManifest(
            new SummaryEntry(tiles.Count, failed, textureSources, mccvSources, objectSources, liquidSources),
            candidates);
        try
        {
            File.WriteAllText(
                Path.Combine(output, "field-harvest-manifest.json"),
                JsonSerializer.Serialize(manifest, JsonOptions),
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"harvest-fields: manifest write failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine($"tiles={tiles.Count} failed={failed} "
                          + $"texture=[{Summary(textureSources)}] mccv=[{Summary(mccvSources)}] "
                          + $"objects=[{Summary(objectSources)}] liquid=[{Summary(liquidSources)}]");
        Environment.ExitCode = failed > 0 ? 1 : 0;
    }

    private static FieldEntry ToEntry(string field, string source, string decision,
        FieldHarvestEvidence e, FieldHarvestEvidence donor, byte[] payload,
        IReadOnlyDictionary<string, int> counts, IReadOnlyList<string> warnings)
        => new(field, source, decision,
            ToEvidence(e), ToEvidence(donor),
            FieldHarvestPayload.Sha256(payload), payload.Length, counts, warnings);

    private static EvidenceEntry ToEvidence(FieldHarvestEvidence e)
        => new(e.SourcePath, e.VirtualPath, e.ArchivePath, e.DonorMap, e.DonorBuild,
            e.Transform, e.WindowX, e.WindowY, e.Ssd, e.WdlDeltaYd, e.Exact, e.Reason);

    private static string? FindMinimap(string? directory, string map, string tile)
    {
        if (string.IsNullOrWhiteSpace(directory)) return null;
        string name = $"{map}_{tile}.png";
        string nested = Path.Combine(directory, "World", "Textures", "Minimap", name);
        if (File.Exists(nested)) return nested;
        string flat = Path.Combine(directory, name);
        return File.Exists(flat) ? flat : null;
    }

    private static string? FindMuseumAdt(string? directory, string map, string tile)
    {
        if (string.IsNullOrWhiteSpace(directory)) return null;
        string name = $"{map}_{tile}.adt";
        string nested = Path.Combine(directory, "World", "Maps", map, name);
        if (File.Exists(nested)) return nested;
        string flat = Path.Combine(directory, name);
        return File.Exists(flat) ? flat : null;
    }

    private static void Bump(Dictionary<string, int> counts, string key)
        => counts[key] = counts.TryGetValue(key, out int value) ? value + 1 : 1;

    private static string Summary(Dictionary<string, int> counts)
        => string.Join(", ", counts.OrderBy(static kv => kv.Key, StringComparer.Ordinal)
            .Select(static kv => $"{kv.Key}={kv.Value}"));

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
