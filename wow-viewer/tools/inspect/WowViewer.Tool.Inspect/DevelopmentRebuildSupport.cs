using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect development-rebuild</c>: Spec 317 chunk writer entry point. Loads the chunk-assignment
/// plan, validates the coverage and patch rules, and (with <c>--apply</c>) writes every chunk of every
/// tile through <see cref="ContiguousRegionWriter"/>.
///
/// This slice (T005) lands argument parsing, plan loading and validation; the write path lands in T025.
/// </summary>
internal static class DevelopmentRebuildSupport
{
    private const string Usage =
        "development-rebuild --plan-json <region-plan.json> --base-dir <development-adt-dir> " +
        "--minimap-dir <dir> --height-dir <height-dir> --out <output-dir> " +
        "[--manifest <manifest.parquet>] [--model-key <key>] [--donors <donors.json>] " +
        "[--museum-dir <museum-adt-dir>] [--residual-sigma <cells>] [--residual-sigma-low <cells>] " +
        "[--residual-weight <w>] [--residual-halo <cells>] [--tiles x_y,...] [--apply]";

    internal sealed record Options(
        string PlanJson,
        string BaseDir,
        string MinimapDir,
        string OutDir,
        string? Manifest,
        string? HeightDir,
        string ModelKey,
        string? Donors,
        string? MuseumDir,
        float ResidualSigma,
        float ResidualSigmaLow,
        float ResidualWeight,
        int ResidualHalo,
        IReadOnlyList<(int X, int Y)>? Tiles,
        bool Apply);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out Options? options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        DateTime startedUtc = DateTime.UtcNow;
        try
        {
            RegionPlan plan = RegionPlan.Load(options!.PlanJson);
            IReadOnlyList<string> failures = ContiguousRegionWriter.ValidatePlan(plan);

            var tiles = plan.Assignments
                .Select(a => (a.TileX, a.TileY))
                .Distinct()
                .OrderBy(t => t.TileY)
                .ThenBy(t => t.TileX)
                .ToList();
            if (options.Tiles is not null)
            {
                var wanted = new HashSet<(int X, int Y)>(options.Tiles);
                tiles = tiles.Where(t => wanted.Contains(t)).ToList();
            }

            int donorChunks = plan.Assignments.Count(a => a.Source == ChunkSource.Donor);
            int estimateChunks = plan.Assignments.Count(a => a.Source == ChunkSource.Estimate);
            int priorChunks = plan.Assignments.Count(a => a.Source == ChunkSource.Prior);
            int preservedChunks = plan.Assignments.Count(a => a.Source == ChunkSource.Preserved);

            Console.WriteLine(
                $"development-rebuild: tiles={tiles.Count} assignments={plan.Assignments.Count} " +
                $"patches={plan.Patches.Count} donor={donorChunks} estimate={estimateChunks} " +
                $"prior={priorChunks} preserved={preservedChunks} failures={failures.Count} " +
                $"apply={options.Apply}");
            foreach (string failure in failures.Take(20))
                Console.WriteLine($"  failure: {failure}");

            if (failures.Count > 0)
                return 1;

            if (!options.Apply)
            {
                Console.WriteLine("  dry run: pass --apply to write");
                return 0;
            }

            MuseumResidualContext? residual = null;
            if (!string.IsNullOrWhiteSpace(options.MuseumDir) && !string.IsNullOrWhiteSpace(options.HeightDir))
            {
                residual = new MuseumResidualContext(
                    options.HeightDir!,
                    options.MuseumDir!,
                    new MuseumResidualOptions(
                        options.ResidualSigma, options.ResidualSigmaLow, options.ResidualWeight,
                        options.ResidualHalo));
            }

            var writeOptions = new RebuildWriteOptions(
                options.BaseDir, options.MinimapDir, options.OutDir, options.Manifest, options.HeightDir,
                LoadDonorProvider(options.Donors), residual);
            var results = new List<TileWriteResult>();
            foreach ((int x, int y) in tiles)
            {
                TileWriteResult result = ContiguousRegionWriter.WriteTile(plan, x, y, writeOptions);
                results.Add(result);
                Console.WriteLine(
                    $"  {x}_{y}: {result.Action} chunks={result.ChunksWritten} " +
                    $"missing={result.MissingChunks} mccv={result.Mccv}");
            }

            CopyMapContainers(options.BaseDir, options.OutDir, results);
            WriteManifest(plan, results, options, startedUtc);

            Console.WriteLine($"development-rebuild: written={results.Count}");
            return 0;
        }
        catch (NotSupportedException ex)
        {
            Console.Error.WriteLine($"development-rebuild: {ex.Message}");
            return 2;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-rebuild: {ex.Message}");
            Console.Error.WriteLine(ex.StackTrace);
            return 3;
        }
    }

    private static void CopyMapContainers(string baseDir, string outDir, IReadOnlyList<TileWriteResult> results)
    {
        // The WDL is the real overview (it is not regenerated). The WDT is written fresh so it marks
        // exactly the tiles this run produced: the base WDT only lists the tiles the source had.
        string wdl = Path.Combine(baseDir, "development.wdl");
        if (File.Exists(wdl))
            File.Copy(wdl, Path.Combine(outDir, "development.wdl"), overwrite: true);

        var tileKeys = results.Select(static r => (r.TileX, r.TileY)).ToHashSet();
        LkWdtWriter.Write(
            Path.Combine(outDir, "development.wdt"),
            tileKeys,
            new LkWdtWriteOptions { HasMccv = true, HasBigAlpha = true });
    }

    private static void WriteManifest(
        RegionPlan plan,
        IReadOnlyList<TileWriteResult> results,
        Options options,
        DateTime startedUtc)
    {
        var rows = new List<RebuildManifestRow>(results.Count);
        foreach (TileWriteResult result in results)
        {
            List<ChunkAssignment> assignments = plan.Assignments
                .Where(a => a.TileX == result.TileX && a.TileY == result.TileY)
                .ToList();
            float confidence = assignments.Count == 0
                ? 0f
                : assignments.Average(a => a.Confidence);
            string source = result.Action == "preserved"
                ? "base"
                : result.DonorChunks > 0 ? "donor"
                : result.EstimateChunks > 0 ? "depth"
                : "prior";
            rows.Add(new RebuildManifestRow(
                result.TileX, result.TileY, result.Action, null, source,
                options.ModelKey, confidence, "accepted", "", "unavailable",
                result.ChunksWritten, result.MissingChunks, result.DonorChunks,
                result.EstimateChunks, result.PriorChunks, result.SeamMaxErrorYd, result.Mccv,
                result.Textures, result.AdtSha256, result.BaseSha256));
        }

        string manifestPath = string.IsNullOrWhiteSpace(options.Manifest)
            ? Path.Combine(options.OutDir, "manifest.parquet")
            : options.Manifest!;
        DevelopmentRebuildManifest.WriteManifestParquet(manifestPath, rows);

        var counts = new Dictionary<string, int>
        {
            ["paired"] = results.Count,
            ["estimated"] = results.Count,
            ["curated"] = results.Count,
            ["regions"] = 0,
            ["written"] = results.Count(r => r.Action == "rebuilt"),
            ["preserved"] = results.Count(r => r.Action == "preserved"),
            ["skipped"] = results.Count(r => r.Action == "skipped"),
            ["rejected"] = 0,
        };
        var header = new RebuildRunHeader(
            DevelopmentRebuildManifest.NewRunId(),
            startedUtc.ToString("O"),
            DateTime.UtcNow.ToString("O"),
            DevelopmentRebuildManifest.DirectoryFingerprint(options.MinimapDir),
            DevelopmentRebuildManifest.DirectoryFingerprint(options.BaseDir),
            "",
            options.ModelKey,
            null,
            typeof(DevelopmentRebuildSupport).Assembly.GetName().Version?.ToString() ?? "unknown",
            new Dictionary<string, string>
            {
                ["plan_json"] = options.PlanJson,
                ["base_dir"] = options.BaseDir,
                ["minimap_dir"] = options.MinimapDir,
                ["height_dir"] = options.HeightDir ?? "",
                ["out"] = options.OutDir,
                ["tiles"] = options.Tiles is null
                    ? ""
                    : string.Join(",", options.Tiles.Select(t => $"{t.X}_{t.Y}")),
            },
            counts);
        DevelopmentRebuildManifest.WriteRunJson(Path.Combine(options.OutDir, "run.json"), header);
    }

    internal static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? planJson = null;
        string? baseDir = null;
        string? minimapDir = null;
        string? outDir = null;
        string? manifest = null;
        string? heightDir = null;
        string? donors = null;
        string? museumDir = null;
        string modelKey = "depthanything-v2-comfyui@depth_anything_v2_vitl";
        float residualSigma = 12f;
        float residualSigmaLow = 8f;
        float residualWeight = 1f;
        int residualHalo = 48;
        List<(int X, int Y)>? tiles = null;
        bool apply = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--plan-json":
                    planJson = Next(args, ref i);
                    break;
                case "--base-dir":
                    baseDir = Next(args, ref i);
                    break;
                case "--minimap-dir":
                    minimapDir = Next(args, ref i);
                    break;
                case "--out":
                    outDir = Next(args, ref i);
                    break;
                case "--manifest":
                    manifest = Next(args, ref i);
                    break;
                case "--height-dir":
                    heightDir = Next(args, ref i);
                    break;
                case "--donors":
                    donors = Next(args, ref i);
                    break;
                case "--museum-dir":
                    museumDir = Next(args, ref i);
                    break;
                case "--residual-sigma":
                    if (!float.TryParse(Next(args, ref i), NumberStyles.Float, CultureInfo.InvariantCulture, out residualSigma))
                    {
                        error = "invalid --residual-sigma";
                        return false;
                    }
                    break;
                case "--residual-sigma-low":
                    if (!float.TryParse(Next(args, ref i), NumberStyles.Float, CultureInfo.InvariantCulture, out residualSigmaLow))
                    {
                        error = "invalid --residual-sigma-low";
                        return false;
                    }
                    break;
                case "--residual-weight":
                    if (!float.TryParse(Next(args, ref i), NumberStyles.Float, CultureInfo.InvariantCulture, out residualWeight))
                    {
                        error = "invalid --residual-weight";
                        return false;
                    }
                    break;
                case "--residual-halo":
                    if (!int.TryParse(Next(args, ref i), NumberStyles.Integer, CultureInfo.InvariantCulture, out residualHalo))
                    {
                        error = "invalid --residual-halo";
                        return false;
                    }
                    break;
                case "--model-key":
                    modelKey = Next(args, ref i) ?? modelKey;
                    break;
                case "--tiles":
                    tiles = ParseTiles(Next(args, ref i));
                    break;
                case "--apply":
                    apply = true;
                    break;
                default:
                    error = $"unknown argument: {arg}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(planJson) || string.IsNullOrWhiteSpace(baseDir) ||
            string.IsNullOrWhiteSpace(minimapDir) || string.IsNullOrWhiteSpace(outDir))
        {
            error = "missing required argument (--plan-json, --base-dir, --minimap-dir, --out)";
            return false;
        }

        options = new Options(
            planJson!, baseDir!, minimapDir!, outDir!, manifest, heightDir, modelKey, donors, museumDir,
            residualSigma, residualSigmaLow, residualWeight, residualHalo, tiles, apply);
        return true;
    }

    private sealed record DonorLedgerDto(
        [property: JsonPropertyName("donors")] List<DonorDto> Donors);

    private sealed record DonorDto(
        [property: JsonPropertyName("build")] string Build,
        [property: JsonPropertyName("map")] string Map,
        [property: JsonPropertyName("tile_x")] int TileX,
        [property: JsonPropertyName("tile_y")] int TileY,
        [property: JsonPropertyName("height")] List<List<float>>? Height);

    /// <summary>
    /// Load the donor ledger JSON and return a provider that maps a donor assignment's tile ref
    /// (<c>build/map/x_y</c>) to its 257x257 height field. A missing ledger or field returns null,
    /// so the writer falls back to the target estimate for that chunk.
    /// </summary>
    private static DonorHeightProvider? LoadDonorProvider(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return null;
        DonorLedgerDto? ledger = JsonSerializer.Deserialize<DonorLedgerDto>(File.ReadAllText(path));
        if (ledger?.Donors is null)
            return null;
        var fields = new Dictionary<string, float[,]>(StringComparer.Ordinal);
        foreach (DonorDto donor in ledger.Donors)
        {
            if (donor.Height is null || donor.Height.Count != 257)
                continue;
            var field = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                List<float> row = donor.Height[y];
                if (row.Count != 257)
                    continue;
                for (int x = 0; x < 257; x++)
                    field[y, x] = row[x];
            }
            fields[$"{donor.Build}/{donor.Map}/{donor.TileX}_{donor.TileY}"] = field;
        }
        return assignment =>
        {
            string? donorRef = assignment.DonorRef;
            if (string.IsNullOrWhiteSpace(donorRef))
                return null;
            int slash = donorRef.LastIndexOf('/');
            string tileRef = slash < 0 ? donorRef : donorRef[..slash];
            return fields.TryGetValue(tileRef, out float[,]? field) ? field : null;
        };
    }

    private static string? Next(string[] args, ref int index)
    {
        if (index + 1 >= args.Length)
            return null;
        index++;
        return args[index];
    }

    private static List<(int X, int Y)> ParseTiles(string? text)
    {
        var tiles = new List<(int X, int Y)>();
        if (string.IsNullOrWhiteSpace(text))
            return tiles;
        foreach (string part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] pieces = part.Split('_');
            if (pieces.Length != 2 ||
                !int.TryParse(pieces[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) ||
                !int.TryParse(pieces[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int y))
            {
                throw new FormatException($"bad tile id: {part}");
            }
            tiles.Add((x, y));
        }
        return tiles;
    }
}
