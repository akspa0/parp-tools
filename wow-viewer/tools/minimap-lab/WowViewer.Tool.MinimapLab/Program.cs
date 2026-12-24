using System.Globalization;
using System.Text.Json;

namespace WowViewer.Tool.MinimapLab;

public static class Program
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    public static int Main(string[] args)
    {
        if (args.Length == 0 || IsHelpFlag(args[0]))
        {
            PrintUsage();
            return 0;
        }

        string command = args[0].Trim().ToLowerInvariant();
        string[] subArgs = args[1..];

        if (subArgs.Any(IsHelpFlag))
        {
            PrintUsage();
            return 0;
        }

        try
        {
            return command switch
            {
                "probe" => RunProbe(subArgs),
                "export-factors" => RunExportFactors(subArgs),
                "build-wdl" => RunBuildWdl(subArgs),
                _ => UnknownCommand(command),
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    public static IReadOnlyList<(int X, int Y)> ParseTileList(string spec)
    {
        if (string.IsNullOrWhiteSpace(spec))
            throw new ArgumentException("Tile list cannot be empty.", nameof(spec));

        List<(int X, int Y)> tiles = [];
        HashSet<(int X, int Y)> seen = [];

        string[] tokens = spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (tokens.Length == 0)
            throw new ArgumentException("Tile list contains no valid coordinates.", nameof(spec));

        foreach (string token in tokens)
        {
            string[] parts = token.Split('_', StringSplitOptions.TrimEntries);
            if (parts.Length != 2 ||
                !int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) ||
                !int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int y))
            {
                throw new ArgumentException($"Invalid tile coordinate '{token}'. Expected 'x_y' (e.g. 32_32).", nameof(spec));
            }

            if (x < 0 || x > 63 || y < 0 || y > 63)
                throw new ArgumentOutOfRangeException(nameof(spec), $"Tile coordinate '{token}' is out of range 0..63.");

            if (seen.Add((x, y)))
                tiles.Add((x, y));
        }

        return tiles;
    }

    private static int RunProbe(string[] args)
    {
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string? build = GetOption(args, "--build", "-b");
        string? mapFilter = GetOption(args, "--map", "-m");
        string? jsonPath = GetOption(args, "--json");

        if (string.IsNullOrWhiteSpace(clientRoot))
        {
            Console.Error.WriteLine("Error: 'probe' requires --client-root <dir>.");
            return 2;
        }

        using ViewerClientSession session = new(clientRoot);
        string[]? explicitMaps = string.IsNullOrWhiteSpace(mapFilter) ? null : [mapFilter];
        IReadOnlyList<DiscoveredMapInfo> maps = session.DiscoverMaps(build, explicitMaps);

        if (!string.IsNullOrWhiteSpace(mapFilter))
        {
            maps = maps
                .Where(m => string.Equals(m.Directory, mapFilter, StringComparison.OrdinalIgnoreCase))
                .ToArray();
        }

        Console.WriteLine($"Client root:        {session.ClientRoot}");
        Console.WriteLine($"Internal listfiles: {session.InternalListfileCount}");
        Console.WriteLine($"Known files:        {session.KnownFileCount}");
        Console.WriteLine($"md5translate:       {session.Md5TranslateEntryCount} entries across {session.Md5TranslateLayerCount} layer(s)");
        foreach (string layer in session.LayeredMd5Index.LoadedLayerSummaries)
            Console.WriteLine($"  - {layer}");

        Console.WriteLine($"Loadable maps:      {maps.Count}");
        Console.WriteLine();
        Console.WriteLine($"{"Map",-26} {"Format",-11} {"Tiles",5} {"WDT",5} {"Hidden",6} {"TileMM/AllMM",13}  Sources");
        Console.WriteLine(new string('-', 94));

        foreach (DiscoveredMapInfo map in maps)
        {
            string mmColumn = $"{map.ResolvableMinimapCount}/{map.TotalMapMinimapCount}";
            Console.WriteLine(
                $"{map.Directory,-26} {map.Format,-11} {map.OccupiedTileCount,5} {map.WdtTileCount,5} {map.HiddenAdtTileCount,6} {mmColumn,13}  {string.Join(", ", map.DiscoverySources)}");
        }

        if (!string.IsNullOrWhiteSpace(jsonPath))
        {
            string? dir = Path.GetDirectoryName(Path.GetFullPath(jsonPath));
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);

            var report = new
            {
                client_root = session.ClientRoot,
                build_version = build,
                internal_listfile_count = session.InternalListfileCount,
                known_file_count = session.KnownFileCount,
                md5translate_layer_count = session.Md5TranslateLayerCount,
                md5translate_entry_count = session.Md5TranslateEntryCount,
                md5translate_layers = session.LayeredMd5Index.LoadedLayerSummaries,
                maps = maps.Select(static m => new
                {
                    directory = m.Directory,
                    display_name = m.DisplayName,
                    map_id = m.MapId,
                    format = m.Format.ToString(),
                    occupied_tile_count = m.OccupiedTileCount,
                    wdt_tile_count = m.WdtTileCount,
                    hidden_adt_tile_count = m.HiddenAdtTileCount,
                    resolvable_minimap_count = m.ResolvableMinimapCount,
                    total_map_minimap_count = m.TotalMapMinimapCount,
                    discovery_sources = m.DiscoverySources,
                }).ToArray(),
            };

            File.WriteAllText(jsonPath, JsonSerializer.Serialize(report, JsonOptions));
            Console.WriteLine();
            Console.WriteLine($"Wrote JSON report: {Path.GetFullPath(jsonPath)}");
        }

        return 0;
    }

    private static int RunExportFactors(string[] args)
    {
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string? mapName = GetOption(args, "--map", "-m");
        string? outDir = GetOption(args, "--out", "-o");
        string? build = GetOption(args, "--build", "-b");
        string? tilesSpec = GetOption(args, "--tiles");
        string? limitText = GetOption(args, "--limit");
        bool detailTexels = HasFlag(args, "--detail-texels");
        bool requireMinimap = HasFlag(args, "--require-minimap");
        bool curate = HasFlag(args, "--curate");
        bool skipExisting = HasFlag(args, "--skip-existing");
        bool realSun = HasFlag(args, "--real-sun");
        float? sunAzimuth = ParseNullableFloatOption(args, "--sun-azimuth");
        float? sunElevation = ParseNullableFloatOption(args, "--sun-elevation");
        if (realSun)
        {
            sunAzimuth ??= 225f;
            sunElevation ??= 45f;
        }
        float maxWater = ParseFloatOption(args, "--max-water", TileCurationOptions.Default.MaxWaterFraction);
        float minHeightRange = ParseFloatOption(args, "--min-height-range", TileCurationOptions.Default.MinHeightRange);
        float minShadeStd = ParseFloatOption(args, "--min-shade-std", TileCurationOptions.Default.MinShadeStd);
        float maxUntexturedChunks = ParseFloatOption(args, "--max-untextured-chunks", TileCurationOptions.Default.MaxUntexturedChunkFraction);
        float maxFlatChunks = ParseFloatOption(args, "--max-flat-chunks", TileCurationOptions.Default.MaxFlatChunkFraction);

        if (string.IsNullOrWhiteSpace(clientRoot) ||
            string.IsNullOrWhiteSpace(mapName) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine("Error: 'export-factors' requires --client-root <dir>, --map <name|list|all>, and --out <dir>.");
            return 2;
        }

        int? limit = null;
        if (!string.IsNullOrWhiteSpace(limitText))
        {
            if (!int.TryParse(limitText, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsedLimit) || parsedLimit <= 0)
            {
                Console.Error.WriteLine($"Error: --limit must be a positive integer, got '{limitText}'.");
                return 2;
            }

            limit = parsedLimit;
        }

        IReadOnlyList<(int X, int Y)>? requestedTiles = null;
        if (!string.IsNullOrWhiteSpace(tilesSpec))
            requestedTiles = ParseTileList(tilesSpec);

        TileCurationOptions curationOptions = new(
            MaxWaterFraction: maxWater,
            MinHeightRange: minHeightRange,
            MinShadeStd: minShadeStd,
            MaxUntexturedChunkFraction: maxUntexturedChunks,
            MaxFlatChunkFraction: maxFlatChunks);

        using ViewerClientSession session = new(clientRoot);
        List<DiscoveredMapInfo> targetMaps = ResolveTargetMaps(session, mapName, build);
        if (targetMaps.Count == 0)
        {
            Console.Error.WriteLine($"Error: Could not find any loadable map(s) matching '{mapName}' in '{session.ClientRoot}'.");
            return 1;
        }

        if (requestedTiles is not null && targetMaps.Count > 1)
        {
            Console.Error.WriteLine("Error: --tiles can only be used with a single --map.");
            return 2;
        }

        TileFactorExtractor extractor = new(session);
        int exported = 0;
        int skipped = 0;
        int skippedExisting = 0;
        int rejectedTotal = 0;
        int rejectedOcean = 0;
        int rejectedWhiteplate = 0;
        int rejectedFlat = 0;
        int withRealMinimap = 0;

        string fullOutRoot = Path.GetFullPath(outDir);
        Directory.CreateDirectory(fullOutRoot);

        foreach (DiscoveredMapInfo mapInfo in targetMaps)
        {
            if (limit.HasValue && exported >= limit.Value)
                break;

            IReadOnlyList<(int X, int Y)> targetTiles = requestedTiles ?? mapInfo.OccupiedTiles;
            if (targetTiles.Count == 0)
                continue;

            string mapOutRoot = Path.Combine(fullOutRoot, mapInfo.Directory);
            Console.WriteLine(
                $"Exporting factors for '{mapInfo.Directory}' ({mapInfo.Format}, {mapInfo.OccupiedTileCount} tiles, {mapInfo.WdtTileCount} WDT, {mapInfo.HiddenAdtTileCount} hidden ADTs, {mapInfo.ResolvableMinimapCount}/{mapInfo.TotalMapMinimapCount} minimaps, curate={curate}) -> {mapOutRoot}");

            foreach ((int x, int y) in targetTiles)
            {
                if (limit.HasValue && exported >= limit.Value)
                    break;

                string tileDir = Path.Combine(mapOutRoot, $"{x:D2}_{y:D2}");
                if (skipExisting && File.Exists(Path.Combine(tileDir, "meta.json")))
                {
                    skippedExisting++;
                    continue;
                }

                using ExtractedTileFactors? extracted = extractor.ExtractTile(
                    mapInfo.Directory,
                    mapInfo.Format,
                    x,
                    y,
                    build,
                    requireMinimap);

                if (extracted is null)
                {
                    skipped++;
                    continue;
                }

                if (curate && TileCurationEvaluator.TryQuickReject(extracted.Pack, extracted.TexturesById, curationOptions, out IReadOnlyList<string> quickReasons))
                {
                    rejectedTotal++;
                    TallyRejectReasons(quickReasons, ref rejectedOcean, ref rejectedWhiteplate, ref rejectedFlat);
                    continue;
                }

                FactorExportOptions exportOptions = new(
                    BuildVersion: build,
                    DetailTexels: detailTexels,
                    Format: extracted.Format,
                    DecodedTextureCount: extracted.DecodedTextureCount,
                    WdtMphdFlags: extracted.WdtMphdFlags,
                    UseWeightedAlpha: extracted.UseWeightedAlpha,
                    EnforceCuration: curate,
                    Curation: curationOptions,
                    SunAzimuthDegrees: sunAzimuth,
                    SunElevationDegrees: sunElevation);

                FactorExportResult result = FactorExportWriter.WriteTile(
                    extracted.Pack,
                    extracted.TexturesById,
                    tileDir,
                    exportOptions,
                    extracted.RealMinimap,
                    extracted.RealMinimapSource);

                if (!result.Written)
                {
                    rejectedTotal++;
                    if (result.Curation is not null)
                        TallyRejectReasons(result.Curation.RejectReasons, ref rejectedOcean, ref rejectedWhiteplate, ref rejectedFlat);
                    continue;
                }

                exported++;
                if (result.HasRealMinimap)
                    withRealMinimap++;

                Console.WriteLine(
                    $"  [{exported}] {mapInfo.Directory}/{x:D2}_{y:D2} real={result.HasRealMinimap} liquidPx={result.LiquidPixelCount} objPx={result.ObjectPixelCount} tex={extracted.DecodedTextureCount}/{extracted.DecodedTextureCount + extracted.MissingTextureCount}");
            }
        }

        Console.WriteLine(
            $"Done: exported {exported} tile(s) ({withRealMinimap} with i_real), existing_skipped={skippedExisting}, unreadable_skipped={skipped}, curated_out={rejectedTotal} (ocean={rejectedOcean}, whiteplate={rejectedWhiteplate}, flat={rejectedFlat}), cached ground BLPs={extractor.CachedUniqueTextureCount}.");

        return (exported > 0 || skippedExisting > 0) ? 0 : 1;
    }

    private static int RunBuildWdl(string[] args)
    {
        string? heightsDir = GetOption(args, "--heights-dir");
        string? outPath = GetOption(args, "--out", "-o");
        string? mapFilter = GetOption(args, "--map", "-m");
        string? filePattern = GetOption(args, "--file") ?? GetOption(args, "--pattern");
        bool preferGt = HasFlag(args, "--prefer-gt");

        if (string.IsNullOrWhiteSpace(heightsDir) || string.IsNullOrWhiteSpace(outPath))
        {
            Console.Error.WriteLine("Error: 'build-wdl' requires --heights-dir <dir> and --out <file.wdl>.");
            return 2;
        }

        WdlBuilderOptions options = new(
            HeightsDir: heightsDir,
            OutputPath: outPath,
            MapFilter: mapFilter,
            FilePattern: filePattern,
            PreferGroundTruth: preferGt);

        WdlBuilderCommand.Build(options);
        return 0;
    }

    private static List<DiscoveredMapInfo> ResolveTargetMaps(ViewerClientSession session, string mapSpec, string? build)
    {
        if (string.Equals(mapSpec.Trim(), "all", StringComparison.OrdinalIgnoreCase))
        {
            return session.DiscoverMaps(build)
                .Where(static m => m.OccupiedTileCount > 0)
                .ToList();
        }

        string[] requestedNames = mapSpec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        List<DiscoveredMapInfo> maps = [];
        HashSet<string> seen = new(StringComparer.OrdinalIgnoreCase);

        foreach (string name in requestedNames)
        {
            DiscoveredMapInfo? info = session.TryInspectMap(name, build);
            if (info is not null && seen.Add(info.Directory))
                maps.Add(info);
        }

        return maps;
    }

    private static void TallyRejectReasons(IReadOnlyList<string> reasons, ref int ocean, ref int whiteplate, ref int flat)
    {
        foreach (string reason in reasons)
        {
            if (string.Equals(reason, "ocean", StringComparison.OrdinalIgnoreCase))
                ocean++;
            else if (string.Equals(reason, "whiteplate", StringComparison.OrdinalIgnoreCase))
                whiteplate++;
            else if (string.Equals(reason, "flat", StringComparison.OrdinalIgnoreCase))
                flat++;
        }
    }

    private static float? ParseNullableFloatOption(string[] args, string name)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return null;
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed) || !float.IsFinite(parsed))
            throw new ArgumentException($"Option '{name}' requires a valid finite number, got '{raw}'.");
        return parsed;
    }

    private static float ParseFloatOption(string[] args, string name, float defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed) || !float.IsFinite(parsed))
            throw new ArgumentException($"Option '{name}' requires a valid finite number, got '{raw}'.");
        return parsed;
    }

    private static int UnknownCommand(string command)
    {
        Console.Error.WriteLine($"Error: Unknown command '{command}'.");
        PrintUsage();
        return 2;
    }

    private static bool IsHelpFlag(string arg) =>
        arg is "-h" or "--help" or "/?";

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static string? GetOption(string[] args, string longName, string? shortName = null)
    {
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                return args[i + 1];
        }

        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("WowViewer.Tool.MinimapLab — Minimap-to-ADT Intrinsic Factor Workbench");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  probe --client-root <dir> [--build <ver>] [--map <name>] [--json <path>]");
        Console.WriteLine("      Inspect archives, internal listfiles, layered md5translate, WDT/ADT tiles, and maps.");
        Console.WriteLine();
        Console.WriteLine("  export-factors --client-root <dir> --map <name|list|all> --out <dir>");
        Console.WriteLine("                 [--build <ver>] [--tiles x_y,...] [--limit N]");
        Console.WriteLine("                 [--detail-texels] [--require-minimap] [--skip-existing]");
        Console.WriteLine("                 [--real-sun] [--sun-azimuth <deg>] [--sun-elevation <deg>]");
        Console.WriteLine("                 [--curate] [--max-water 0.90] [--min-height-range 1.0]");
        Console.WriteLine("                 [--min-shade-std 0.008] [--max-untextured-chunks 0.25] [--max-flat-chunks 0.90]");
        Console.WriteLine("      Export per-tile PNG + NumPy v1.0 (.npy) factor packs and preview strips.");
        Console.WriteLine();
        Console.WriteLine("  build-wdl --heights-dir <dir> --out <file.wdl> [--map <name>]");
        Console.WriteLine("            [--file <name> | --pattern <glob>] [--prefer-gt]");
        Console.WriteLine("      Assemble an authentic binary WoW .wdl file from 257x257 float32 .npy heightmaps.");
    }
}
