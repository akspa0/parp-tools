using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-fractal</c>: the P7 opt-in research lane. Emits <c>fractal-candidates.json</c>
/// only — no ADT, WDT or WDL is written, and candidates above the threshold are recorded as
/// <c>rejected</c> rather than dropped.
/// </summary>
internal static class DonorBrushFractalSupport
{
    private const string DefaultOut = "wow-viewer/output/exports/donor-brush-matcher/us3-fractal";
    private const string Map = "development";
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private const string Usage =
        "inspect brush-fractal --region <tx_ty[,tx_ty...]> --original-root <dir> " +
        "[--out <dir>] [--threshold-mae <yd>] [--generators fbm,ridged,domainwarp-fbm] [--seed <n>]";

    private sealed record Options(
        IReadOnlyList<(int X, int Y)> Regions,
        string OriginalRoot,
        string Out,
        float ThresholdMaeYd,
        IReadOnlyList<FractalGenerator> Generators,
        int Seed);

    private sealed record RegionInput(
        FractalRegion Region,
        string BaseAdtPath,
        string BaseAdtSha256,
        string? MinimapPath,
        bool MinimapAvailable);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out Options? options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            var summary = LoadWdl(options!.OriginalRoot);
            var inputs = new List<RegionInput>();
            var candidates = new List<FractalCandidate>();

            foreach (var (tileX, tileY) in options.Regions)
            {
                if (!summary.TryGetTile(tileX, tileY, out WdlTileSummary? tile) || tile is null)
                {
                    Console.Error.WriteLine($"brush-fractal: tile {tileX}_{tileY} has no WDL entry");
                    return 1;
                }

                string adtPath = Path.Combine(options.OriginalRoot, "World", "Maps", Map,
                    $"{Map}_{tileX}_{tileY}.adt");
                if (!File.Exists(adtPath))
                {
                    Console.Error.WriteLine($"brush-fractal: tile {tileX}_{tileY} has no base ADT at '{adtPath}'");
                    return 1;
                }

                string minimapPath = Path.Combine(options.OriginalRoot, "World", "Textures", "Minimap",
                    $"{Map}_{tileX}_{tileY}.png");
                float[]? luminance = DonorFractalFitter.TryLoadMinimapLuminance(minimapPath);
                if (luminance is null)
                    Console.WriteLine($"brush-fractal: tile {tileX}_{tileY} has no minimap PNG; scoring on WDL anchors only");

                var region = FractalRegion.SingleTile(Map, tileX, tileY);
                float[] target = OriginalWdlTerrain.Expand(tile);
                candidates.AddRange(DonorFractalFitter.Fit(region, target, luminance, options.Seed,
                    options.Generators, options.ThresholdMaeYd));

                inputs.Add(new RegionInput(region, adtPath, Sha256(adtPath),
                    luminance is null ? null : minimapPath, luminance is not null));
            }

            Directory.CreateDirectory(options.Out);
            File.WriteAllBytes(Path.Combine(options.Out, "fractal-candidates.json"),
                Serialize(options, inputs, candidates));

            int accepted = candidates.Count(candidate => candidate.Status == "candidate");
            Console.WriteLine($"brush-fractal: regions={inputs.Count} candidates={candidates.Count} " +
                $"accepted={accepted} rejected={candidates.Count - accepted} " +
                $"thresholdMaeYd={options.ThresholdMaeYd.ToString(CultureInfo.InvariantCulture)} seed={options.Seed}");
            foreach (var group in candidates.GroupBy(candidate => candidate.Region))
            {
                var best = DonorFractalFitter.Best(group.ToArray());
                if (best is null)
                    continue;
                Console.WriteLine($"  {group.Key.Tile0X}_{group.Key.Tile0Y}: best={best.Generator} " +
                    $"octaves={best.Params.Octaves} mae={best.ReconstructionMaeYd.ToString("0.###", CultureInfo.InvariantCulture)} yd " +
                    $"status={best.Status} minimap={best.MinimapAvailable.ToString().ToLowerInvariant()}");
            }

            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"brush-fractal: {e.Message}");
            return 2;
        }
    }

    private static byte[] Serialize(
        Options options,
        IReadOnlyList<RegionInput> inputs,
        IReadOnlyList<FractalCandidate> candidates)
    {
        int accepted = candidates.Count(candidate => candidate.Status == "candidate");
        var payload = new
        {
            thresholdMaeYd = options.ThresholdMaeYd,
            seed = options.Seed,
            generators = options.Generators.Select(DonorFractalFitter.Name).ToArray(),
            inputs = inputs.Select(input => new
            {
                region = Region(input.Region),
                baseAdt = input.BaseAdtPath,
                baseAdtSha256 = input.BaseAdtSha256,
                wdlTile = true,
                minimap = input.MinimapPath,
                minimapAvailable = input.MinimapAvailable,
            }).ToArray(),
            summary = new
            {
                regions = inputs.Count,
                candidates = candidates.Count,
                accepted,
                rejected = candidates.Count - accepted,
            },
            candidates = candidates.Select(candidate => new
            {
                region = Region(candidate.Region),
                generator = candidate.Generator,
                seed = candidate.Seed,
                @params = new
                {
                    octaves = candidate.Params.Octaves,
                    lacunarity = candidate.Params.Lacunarity,
                    gain = candidate.Params.Gain,
                    warpStrength = candidate.Params.WarpStrength,
                    warpScale = candidate.Params.WarpScale,
                },
                reconstructionMaeYd = candidate.ReconstructionMaeYd,
                wdlMaeYd = candidate.WdlMaeYd,
                minimapMaeYd = candidate.MinimapMaeYd,
                minimapAvailable = candidate.MinimapAvailable,
                status = candidate.Status,
            }).ToArray(),
        };

        return JsonSerializer.SerializeToUtf8Bytes(payload, Json);
    }

    private static object Region(FractalRegion region) => new
    {
        map = region.Map,
        tile0x = region.Tile0X,
        tile0y = region.Tile0Y,
        tile1x = region.Tile1X,
        tile1y = region.Tile1Y,
    };

    private static WdlSummary LoadWdl(string originalRoot)
    {
        if (!string.Equals(new DirectoryInfo(originalRoot).Name, "original_development",
                StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("The source must be the original_development directory.");

        string source = Path.GetFullPath(Path.Combine(originalRoot, "World", "Maps", Map, $"{Map}.wdl"));
        if (!File.Exists(source))
            throw new FileNotFoundException($"Missing development WDL at '{source}'.", source);

        byte[] bytes = File.ReadAllBytes(source);
        var summary = WdlSummaryReader.Read(new MemoryStream(bytes), source);
        if (summary.TileCount == 0)
            throw new InvalidDataException("Empty original WDL.");
        return summary;
    }

    private static string Sha256(string path) =>
        Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? regionValue = null, originalRoot = null, outDir = null, generatorsValue = null;
        float thresholdMaeYd = DonorFractalFitter.DefaultThresholdMaeYd;
        int seed = 0;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--region":
                    if (!Next(args, ref i, out regionValue)) { error = "--region needs a value"; return false; }
                    break;
                case "--original-root":
                    if (!Next(args, ref i, out originalRoot)) { error = "--original-root needs a value"; return false; }
                    break;
                case "--out":
                    if (!Next(args, ref i, out outDir)) { error = "--out needs a value"; return false; }
                    break;
                case "--threshold-mae":
                    if (!Next(args, ref i, out var threshold) ||
                        !float.TryParse(threshold, NumberStyles.Float, CultureInfo.InvariantCulture, out thresholdMaeYd) ||
                        thresholdMaeYd < 0f)
                    { error = "--threshold-mae must be a non-negative number of yards"; return false; }
                    break;
                case "--generators":
                    if (!Next(args, ref i, out generatorsValue)) { error = "--generators needs a value"; return false; }
                    break;
                case "--seed":
                    if (!Next(args, ref i, out var seedValue) ||
                        !int.TryParse(seedValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out seed))
                    { error = "--seed must be an integer"; return false; }
                    break;
                default:
                    error = $"Unknown option '{args[i]}'";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(regionValue) || string.IsNullOrWhiteSpace(originalRoot))
        {
            error = "--region and --original-root are required";
            return false;
        }

        if (!DonorBrushMatchSupport.TryParseTiles(regionValue, out var regions, out string? tileError))
        {
            error = tileError;
            return false;
        }

        if (!TryParseGenerators(generatorsValue, out var generators, out string? generatorError))
        {
            error = generatorError;
            return false;
        }

        options = new Options(regions, originalRoot!, outDir ?? DefaultOut, thresholdMaeYd, generators, seed);
        return true;
    }

    private static bool TryParseGenerators(string? value, out IReadOnlyList<FractalGenerator> generators,
        out string? error)
    {
        error = null;
        if (string.IsNullOrWhiteSpace(value))
        {
            generators = [FractalGenerator.Fbm, FractalGenerator.Ridged, FractalGenerator.DomainWarpFbm];
            return true;
        }

        var parsed = new List<FractalGenerator>();
        foreach (string part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!DonorFractalFitter.TryParseGenerator(part, out FractalGenerator generator))
            {
                generators = Array.Empty<FractalGenerator>();
                error = $"unknown generator '{part}' (expected fbm|ridged|domainwarp-fbm)";
                return false;
            }

            if (!parsed.Contains(generator))
                parsed.Add(generator);
        }

        if (parsed.Count == 0)
        {
            generators = Array.Empty<FractalGenerator>();
            error = "--generators needs at least one family";
            return false;
        }

        generators = parsed;
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }
}
