using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using WowViewer.Core.Maps;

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
                "export-loose-factors" => RunExportLooseFactors(subArgs),
                "build-wdl" => RunBuildWdl(subArgs),
                "build-map" => RunBuildMap(subArgs),
                "match-donors" => RunMatchDonors(subArgs),
                "macro-restore" => MacroRestoreCommand.Run(subArgs),
                "match-pm4-objects" => RunMatchPm4Objects(subArgs),
                "master-pm4" => Pm4MasterCommand.Run(subArgs),
                "match-mprr-donors" => MprrDonorMatchCommand.Run(subArgs),
                "decode-pm4-objects" => Pm4ProvenanceMatchCommand.Run(subArgs),
                "restore-development" => DevelopmentDeterministicRestoreCommand.Run(subArgs),
                "curate-coreset" => RunCurateCoreSet(subArgs),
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
        string? authoritativeMapDir = GetOption(args, "--map-dir");
        string? authoritativeMinimapDir = GetOption(args, "--minimap-dir");
        string? build = GetOption(args, "--build", "-b");
        string? tilesSpec = GetOption(args, "--tiles");
        string? excludeMapsRaw = GetOption(args, "--exclude-maps");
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

        if (!string.IsNullOrWhiteSpace(authoritativeMapDir))
        {
            return RunExportAuthoritativeFactors(
                session, authoritativeMapDir, authoritativeMinimapDir, mapName!, outDir!, build,
                requestedTiles, limit, curate, curationOptions, detailTexels, requireMinimap,
                sunAzimuth, sunElevation);
        }

        List<DiscoveredMapInfo> targetMaps = ResolveTargetMaps(session, mapName, build);
        if (!string.IsNullOrWhiteSpace(excludeMapsRaw))
        {
            HashSet<string> excluded = new(
                excludeMapsRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                StringComparer.OrdinalIgnoreCase);
            targetMaps = targetMaps.Where(m => !excluded.Contains(m.Directory)).ToList();
        }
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
        int rejectedStepCliff = 0;
        int withRealMinimap = 0;

        string fullOutRoot = Path.GetFullPath(outDir);
        Directory.CreateDirectory(fullOutRoot);
        Stopwatch totalSw = Stopwatch.StartNew();
        object consoleLock = new();

        void ProcessTile(DiscoveredMapInfo mapInfo, string mapOutRoot, int totalMapTiles, int x, int y, bool parallelMode)
        {
            string tileDir = Path.Combine(mapOutRoot, $"{x:D2}_{y:D2}");
            if (skipExisting && File.Exists(Path.Combine(tileDir, "meta.json")))
            {
                Interlocked.Increment(ref skippedExisting);
                return;
            }

            try
            {
                using ExtractedTileFactors? extracted = extractor.ExtractTile(
                    mapInfo.Directory,
                    mapInfo.Format,
                    x,
                    y,
                    build,
                    requireMinimap);

                if (extracted is null)
                {
                    Interlocked.Increment(ref skipped);
                    return;
                }

                if (curate && TileCurationEvaluator.TryQuickReject(extracted.Pack, extracted.TexturesById, curationOptions, out IReadOnlyList<string> quickReasons))
                {
                    Interlocked.Increment(ref rejectedTotal);
                    TallyRejectReasonsConcurrent(quickReasons, ref rejectedOcean, ref rejectedWhiteplate, ref rejectedFlat, ref rejectedStepCliff);
                    return;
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
                    Interlocked.Increment(ref rejectedTotal);
                    if (result.Curation is not null)
                        TallyRejectReasonsConcurrent(result.Curation.RejectReasons, ref rejectedOcean, ref rejectedWhiteplate, ref rejectedFlat, ref rejectedStepCliff);
                    return;
                }

                int newExported = Interlocked.Increment(ref exported);
                if (result.HasRealMinimap)
                    Interlocked.Increment(ref withRealMinimap);

                if (!parallelMode || totalMapTiles <= 25 || newExported % 25 == 0)
                {
                    double elapsedSec = Math.Max(1e-3, totalSw.Elapsed.TotalSeconds);
                    double rate = newExported / elapsedSec;
                    lock (consoleLock)
                    {
                        Console.WriteLine(
                            $"  [{newExported}] {mapInfo.Directory}/{x:D2}_{y:D2} real={result.HasRealMinimap} liquidPx={result.LiquidPixelCount} objPx={result.ObjectPixelCount} tex={extracted.DecodedTextureCount}/{extracted.DecodedTextureCount + extracted.MissingTextureCount} ({rate:F1} tiles/s | elapsed {elapsedSec:F1}s)");
                    }
                }
            }
            catch (Exception ex)
            {
                Interlocked.Increment(ref skipped);
                lock (consoleLock)
                {
                    Console.Error.WriteLine($"  [WARN] skipping {mapInfo.Directory}/{x:D2}_{y:D2}: {ex.Message}");
                }
            }
        }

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

            if (limit.HasValue)
            {
                foreach ((int x, int y) in targetTiles)
                {
                    if (exported >= limit.Value)
                        break;

                    ProcessTile(mapInfo, mapOutRoot, targetTiles.Count, x, y, parallelMode: false);
                }
            }
            else
            {
                Parallel.ForEach(
                    targetTiles,
                    new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                    tile => ProcessTile(mapInfo, mapOutRoot, targetTiles.Count, tile.X, tile.Y, parallelMode: true));
            }
        }

        double totalElapsed = Math.Max(1e-3, totalSw.Elapsed.TotalSeconds);
        Console.WriteLine(
            $"Done: exported {exported} tile(s) ({withRealMinimap} with i_real) in {totalElapsed:F1}s ({exported / totalElapsed:F1} tiles/s), existing_skipped={skippedExisting}, unreadable_skipped={skipped}, curated_out={rejectedTotal} (ocean={rejectedOcean}, whiteplate={rejectedWhiteplate}, flat={rejectedFlat}, step_cliff={rejectedStepCliff}), cached ground BLPs={extractor.CachedUniqueTextureCount}.");

        return (exported > 0 || skippedExisting > 0) ? 0 : 1;
    }

    /// <summary>
    /// Export factors from an explicit canonical loose map corpus (e.g. original_development),
    /// resolving ground BLP textures from client MPQs only. Never reads loose map files from the client root.
    /// </summary>
    private static int RunExportAuthoritativeFactors(
        ViewerClientSession session,
        string mapsDir,
        string? minimapsDir,
        string mapName,
        string outDir,
        string? build,
        IReadOnlyList<(int X, int Y)>? requestedTiles,
        int? limit,
        bool curate,
        TileCurationOptions curationOptions,
        bool detailTexels,
        bool requireMinimap,
        float? sunAzimuth,
        float? sunElevation)
    {
        if (mapName.Contains(',', StringComparison.Ordinal))
        {
            Console.Error.WriteLine("Error: --map-dir requires a single --map name.");
            return 2;
        }

        string fullMapsDir = Path.GetFullPath(mapsDir);
        string fullMinimapsDir = Path.GetFullPath(
            minimapsDir ?? Path.Combine(fullMapsDir, "..", "..", "Textures", "Minimap"));
        if (!Directory.Exists(fullMapsDir))
        {
            Console.Error.WriteLine($"Error: authoritative map directory not found: {fullMapsDir}");
            return 2;
        }

        TileFactorSourceOverrides overrides = AuthoritativeLooseMapSource.Create(
            fullMapsDir, fullMinimapsDir, mapName, session.Catalog);
        TileFactorExtractor extractor = new(session, overrides);

        List<(int X, int Y)> tiles = requestedTiles is not null
            ? [.. requestedTiles]
            : Directory.EnumerateFiles(fullMapsDir, $"{mapName}_*.adt")
                .Select(Path.GetFileNameWithoutExtension)
                .Select(name => name?.Split('_'))
                .Where(parts => parts is { Length: 3 } &&
                                int.TryParse(parts[1], out _) && int.TryParse(parts[2], out _))
                .Select(parts => (X: int.Parse(parts![1]), Y: int.Parse(parts[2])))
                .Where(t => new FileInfo(Path.Combine(fullMapsDir, $"{mapName}_{t.X}_{t.Y}.adt")).Length > 0)
                .OrderBy(t => t.Y).ThenBy(t => t.X)
                .ToList();
        if (limit.HasValue)
            tiles = [.. tiles.Take(limit.Value)];

        string mapOutRoot = Path.GetFullPath(Path.Combine(outDir, mapName));
        Directory.CreateDirectory(mapOutRoot);
        Console.WriteLine(
            $"Authoritative export: map={mapName} mapsDir={fullMapsDir} minimapsDir={fullMinimapsDir} tiles={tiles.Count} (MPQ textures only)");

        int exported = 0, skipped = 0, curatedOut = 0;
        foreach ((int x, int y) in tiles)
        {
            string tileDir = Path.Combine(mapOutRoot, $"{x:D2}_{y:D2}");
            using ExtractedTileFactors? extracted = extractor.ExtractTile(
                mapName, ClientMapFormat.StandardLK, x, y, build, requireMinimap);
            if (extracted is null)
            {
                skipped++;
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
                extracted.Pack, extracted.TexturesById, tileDir, exportOptions,
                extracted.RealMinimap, extracted.RealMinimapSource);
            if (!result.Written)
                curatedOut++;
            else
                exported++;
        }

        Console.WriteLine(
            $"Done: authoritative exported {exported} tile(s), unreadable_skipped={skipped}, curated_out={curatedOut}, cached ground BLPs={extractor.CachedUniqueTextureCount}.");
        return exported > 0 ? 0 : 1;
    }

    private static int RunExportLooseFactors(string[] args)
    {
        string? mapDir = GetOption(args, "--map-dir");
        string? minimapDir = GetOption(args, "--minimap-dir") ?? string.Empty;
        string? mapName = GetOption(args, "--map", "-m");
        string? outDir = GetOption(args, "--out", "-o");
        bool includeNonAdt = HasFlag(args, "--include-non-adt") || HasFlag(args, "--guide-packs");
        bool requireMinimap = !HasFlag(args, "--no-require-minimap");
        bool skipWhiteplates = !HasFlag(args, "--keep-whiteplates");
        bool skipFlat = !HasFlag(args, "--keep-flat");
        float minHeightRange = ParseFloatOption(args, "--min-height-range", 1.0f);
        bool skipExisting = HasFlag(args, "--skip-existing");
        string? donorManifestPath = GetOption(args, "--donor-manifest");
        float donorMinScore = ParseFloatOption(args, "--donor-min-score", 0.65f);
        float donorVerbatimScore = ParseFloatOption(args, "--donor-verbatim-score", 0.82f);

        if (string.IsNullOrWhiteSpace(mapDir) ||
            string.IsNullOrWhiteSpace(mapName) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine("Error: 'export-loose-factors' requires --map-dir <dir>, --map <name>, and --out <dir>.");
            return 2;
        }

        LooseFactorExportOptions options = new(
            MapDir: mapDir,
            MinimapDir: minimapDir,
            MapName: mapName,
            OutputDir: outDir,
            RequireRealAdt: !includeNonAdt,
            RequireMinimap: requireMinimap,
            SkipWhiteplates: skipWhiteplates,
            SkipFlatAdts: skipFlat,
            MinHeightRangeYd: minHeightRange,
            SkipExisting: skipExisting,
            DonorManifestPath: donorManifestPath,
            DonorMinScore: donorMinScore,
            DonorVerbatimScore: donorVerbatimScore);

        LooseFactorExportResult result = LooseFactorExportCommand.Export(options);
        return (result.ExportedTiles > 0 || result.SkippedExisting > 0) ? 0 : 1;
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

    private static int RunBuildMap(string[] args)
    {
        string? predDir = GetOption(args, "--pred-dir");
        string? mapName = GetOption(args, "--map", "-m");
        string? outDir = GetOption(args, "--out", "-o");
        string? baseTexture = GetOption(args, "--base-texture");
        string? mccvSourceRaw = GetOption(args, "--mccv-source");
        float mccvGain = ParseFloatOption(args, "--mccv-gain", 1.0f);
        float mccvSharpen = ParseFloatOption(args, "--mccv-sharpen", 0.35f);
        float? explicitHeightScale = ParseNullableFloatOption(args, "--height-scale");
        float heightScale = explicitHeightScale ?? 1.0f;
        bool noWdl = HasFlag(args, "--no-wdl");
        string? heightFile = GetOption(args, "--height-file");
        string? guideMapDir = GetOption(args, "--guide-map-dir");
        bool preserveRealAdts = !HasFlag(args, "--no-preserve-real-adts");
        bool includeGuideOnlyTiles = !HasFlag(args, "--pred-tiles-only");
        float detailWeight = ParseFloatOption(args, "--detail-weight", 1.0f);
        float steepBoost = ParseFloatOption(args, "--steep-boost", 0.35f);
        float wdlTrust = ParseFloatOption(args, "--wdl-trust", 1.0f);
        if (wdlTrust < 0f)
            throw new ArgumentException($"Option '--wdl-trust' must be >= 0, got '{wdlTrust}'.");
        string? guideReportPath = GetOption(args, "--guide-report");
        string? donorManifestPath = GetOption(args, "--donor-manifest");
        float donorMinScore = ParseFloatOption(args, "--donor-min-score", 0.82f);
        float alpha053WholeTileMinScore = ParseFloatOption(args, "--alpha053-whole-tile-min-score", WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore);
        float donorDetailMinScore = ParseFloatOption(args, "--donor-detail-min-score", 0.68f);
        float donorDetailStrength = ParseFloatOption(args, "--donor-detail-strength", 0.75f);
        bool copyGuideOverlays = !HasFlag(args, "--no-copy-guide-overlays");
        bool transferObjects = !HasFlag(args, "--no-transfer-objects");
        float donorObjectMinScore = ParseFloatOption(args, "--donor-object-min-score", 0.85f);
        string? pm4PlacementsPath = GetOption(args, "--pm4-placements");
        bool transferSurfaces = !HasFlag(args, "--no-transfer-surfaces");
        bool transferTextures = !HasFlag(args, "--no-transfer-textures");
        float donorSurfaceMinScore = ParseFloatOption(args, "--donor-surface-min-score", 0.82f);
        string? donorLockManifestPath = GetOption(args, "--donor-lock-manifest");
        bool detectMinimapHoles = HasFlag(args, "--detect-minimap-holes");
        bool masterPm4 = HasFlag(args, "--master-pm4");
        bool masterPm4MprrOnly = HasFlag(args, "--master-pm4-mprr-only");
        bool masterPm4Pd4 = HasFlag(args, "--master-pm4-pd4");

        if (string.IsNullOrWhiteSpace(predDir) ||
            string.IsNullOrWhiteSpace(mapName) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine("Error: 'build-map' requires --pred-dir <dir>, --map <name>, and --out <dir>.");
            return 2;
        }

        MccvSourceMode mccvSource = ParseMccvSourceMode(mccvSourceRaw);

        if (!string.IsNullOrWhiteSpace(donorLockManifestPath))
        {
            try
            {
                DonorLockManifest.Load(donorLockManifestPath);
            }
            catch (DonorLockManifestException ex)
            {
                Console.Error.WriteLine($"Error: [{ex.Code}] {ex.Message}");
                return 2;
            }
        }

        MapBuilderOptions options = new(
            PredDir: predDir,
            MapName: mapName,
            OutputDir: outDir,
            BaseTexture: baseTexture,
            MccvSource: mccvSource,
            MccvGain: mccvGain,
            MccvSharpen: mccvSharpen,
            HeightScale: heightScale,
            BuildWdl: !noWdl,
            HeightFileName: heightFile,
            GuideMapDir: guideMapDir,
            PreserveRealAdts: preserveRealAdts,
            IncludeGuideOnlyTiles: includeGuideOnlyTiles,
            DetailWeight: detailWeight,
            SteepBoost: steepBoost,
            ExplicitHeightScale: explicitHeightScale,
            GuideReportPath: guideReportPath,
            DonorManifestPath: donorManifestPath,
            DonorMinScore: donorMinScore,
            CopyGuideOverlays: copyGuideOverlays,
            DonorDetailMinScore: donorDetailMinScore,
            DonorDetailStrength: donorDetailStrength,
            TransferObjects: transferObjects,
            DonorObjectMinScore: donorObjectMinScore,
            Pm4PlacementsPath: pm4PlacementsPath,
            WdlTrust: wdlTrust,
            TransferSurfaces: transferSurfaces,
            TransferTextures: transferTextures,
            DonorSurfaceMinScore: donorSurfaceMinScore,
            DonorLockManifestPath: donorLockManifestPath,
            Alpha053WholeTileMinScore: alpha053WholeTileMinScore,
            DetectMinimapHoles: detectMinimapHoles,
            MasterPm4: masterPm4 || masterPm4MprrOnly || masterPm4Pd4,
            MasterPm4MprrOnly: masterPm4MprrOnly,
            MasterPm4GeneratePd4: masterPm4Pd4);

        try
        {
            MapBuilderCommand.Build(options);
        }
        catch (DonorLockManifestException ex)
        {
            Console.Error.WriteLine($"Error: [{ex.Code}] {ex.Message}");
            return 2;
        }
        return 0;
    }

    private static int RunMatchPm4Objects(string[] args)
    {
        string? mapName = GetOption(args, "--map", "-m");
        string? guideMapDir = GetOption(args, "--guide-map-dir");
        string? outManifest = GetOption(args, "--out", "-o");
        IReadOnlyList<string> clientRoots = GetOptions(args, "--client-root", "-c");
        string? loadWmoIndex = GetOption(args, "--load-wmo-index");
        string? saveWmoIndex = GetOption(args, "--save-wmo-index");
        float minScore = ParseFloatOption(args, "--min-score", 0.58f);
        int topK = ParseIntOption(args, "--top-k", 5);
        bool includeAuthored = HasFlag(args, "--include-authored");
        bool verifyAgainstObj0 = HasFlag(args, "--verify-against-obj0");
        bool includeM2 = HasFlag(args, "--include-m2");
        bool usePd4 = HasFlag(args, "--use-pd4");
        string? savePd4Dir = GetOption(args, "--save-pd4-dir");
        string? loadPd4Dir = GetOption(args, "--load-pd4-dir");

        if (string.IsNullOrWhiteSpace(mapName) ||
            string.IsNullOrWhiteSpace(guideMapDir) ||
            string.IsNullOrWhiteSpace(outManifest))
        {
            Console.Error.WriteLine("Error: 'match-pm4-objects' requires --map <name>, --guide-map-dir <dir>, and --out <manifest.json>.");
            return 2;
        }

        if (clientRoots.Count == 0 && string.IsNullOrWhiteSpace(loadWmoIndex) && string.IsNullOrWhiteSpace(loadPd4Dir))
        {
            Console.Error.WriteLine("Error: 'match-pm4-objects' requires at least one --client-root <dir>, --load-wmo-index <index.json>, or --load-pd4-dir <dir>.");
            return 2;
        }

        Pm4ModelMatchOptions options = new(
            MapName: mapName,
            GuideMapDir: guideMapDir,
            ClientRoots: clientRoots,
            OutputManifestPath: outManifest,
            LoadWmoIndexPath: loadWmoIndex,
            SaveWmoIndexPath: saveWmoIndex,
            MinScore: minScore,
            TopK: topK,
            IncludeAuthoredTiles: includeAuthored,
            VerifyAgainstObj0: verifyAgainstObj0,
            IncludeM2: includeM2,
            UsePd4: usePd4,
            SavePd4Dir: savePd4Dir,
            LoadPd4Dir: loadPd4Dir);

        Pm4ModelMatcherCommand.Run(options);
        return 0;
    }

    private static int RunMatchDonors(string[] args)
    {
        string? mapName = GetOption(args, "--map", "-m");
        string? outManifest = GetOption(args, "--out", "-o");
        IReadOnlyList<string> clientRoots = GetOptions(args, "--client-root", "-c");
        string? loadIndexPath = GetOption(args, "--load-index");
        string? saveIndexPath = GetOption(args, "--save-index");
        string? guideMapDir = GetOption(args, "--guide-map-dir");
        string? predDir = GetOption(args, "--pred-dir");
        string? minimapDir = GetOption(args, "--minimap-dir");
        string? donorMapsRaw = GetOption(args, "--donor-maps");
        string? excludeMapsRaw = GetOption(args, "--exclude-maps");
        bool allowSelfMap = HasFlag(args, "--allow-self-map");
        bool includeFlatDonors = HasFlag(args, "--include-flat-donors");
        int topK = ParseIntOption(args, "--top-k", 3);
        float minScore = ParseFloatOption(args, "--min-score", 0.72f);
        bool allowD4 = !HasFlag(args, "--no-d4");
        bool skipRealAdts = !HasFlag(args, "--include-real-adts");
        DonorMatchGranularity granularity = DonorMatcherCommand.ParseGranularity(GetOption(args, "--granularity"));
        int chunkStride = ParseIntOption(args, "--chunk-stride", 4);

        if (string.IsNullOrWhiteSpace(mapName) || string.IsNullOrWhiteSpace(outManifest))
        {
            Console.Error.WriteLine("Error: 'match-donors' requires --map <name> and --out <manifest.json>.");
            return 2;
        }

        if (clientRoots.Count == 0 && string.IsNullOrWhiteSpace(loadIndexPath))
        {
            Console.Error.WriteLine("Error: 'match-donors' requires at least one --client-root <dir> or --load-index <index.json>.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(guideMapDir) && string.IsNullOrWhiteSpace(predDir) && string.IsNullOrWhiteSpace(minimapDir))
        {
            Console.Error.WriteLine("Error: 'match-donors' requires at least one target source (--guide-map-dir, --pred-dir, or --minimap-dir).");
            return 2;
        }

        IReadOnlyList<string>? donorMapFilter = string.IsNullOrWhiteSpace(donorMapsRaw)
            ? null
            : donorMapsRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        IReadOnlyList<string>? excludeMaps = string.IsNullOrWhiteSpace(excludeMapsRaw)
            ? null
            : excludeMapsRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        DonorMatchOptions options = new(
            MapName: mapName,
            ClientRoots: clientRoots,
            IndexPath: loadIndexPath,
            SaveIndexPath: saveIndexPath,
            GuideMapDir: guideMapDir,
            PredDir: predDir,
            MinimapDir: minimapDir,
            OutputManifestPath: outManifest,
            DonorMapFilter: donorMapFilter,
            TopK: topK,
            MinCombinedScore: minScore,
            AllowD4Rotations: allowD4,
            SkipRealAdts: skipRealAdts,
            Granularity: granularity,
            ChunkStride: chunkStride,
            ExcludeMaps: excludeMaps,
            AllowSelfMap: allowSelfMap,
            IncludeFlatDonors: includeFlatDonors);

        DonorMatcherCommand.Match(options);
        return 0;
    }

    private static int RunCurateCoreSet(string[] args)
    {
        IReadOnlyList<string> roots = GetOptions(args, "--root", "-r");
        string? outManifest = GetOption(args, "--out", "-o");
        int brushClusters = ParseNonNegativeIntOption(args, "--brush-clusters", 144);
        int objectQuota = ParseNonNegativeIntOption(args, "--object-quota", 144);
        int biomeQuota = ParseNonNegativeIntOption(args, "--biome-quota", 144);
        float valFraction = ParseFloatOption(args, "--val-fraction", 0.12f);
        int blockSize = ParseIntOption(args, "--block-size", 4);
        int seed = ParseAnyIntOption(args, "--seed", 42);

        if (roots.Count == 0 || string.IsNullOrWhiteSpace(outManifest))
        {
            Console.Error.WriteLine("Error: 'curate-coreset' requires at least one --root <dir> and --out <manifest.json>.");
            return 2;
        }

        if (valFraction < 0f || valFraction > 0.5f)
        {
            Console.Error.WriteLine($"Error: --val-fraction must be in [0.0, 0.5], got '{valFraction}'.");
            return 2;
        }

        Stopwatch sw = Stopwatch.StartNew();
        CoreSetCurationOptions options = new(
            Roots: roots,
            OutputManifestPath: outManifest,
            BrushClusters: brushClusters,
            ObjectQuota: objectQuota,
            BiomeQuota: biomeQuota,
            ValFraction: valFraction,
            BlockSize: blockSize,
            Seed: seed);

        CoreSetManifest manifest = CoreSetCuratorService.Curate(options);
        CoreSetManifestStats s = manifest.Stats;

        Console.WriteLine($"Core-set curation completed in {sw.Elapsed.TotalSeconds:F2}s:");
        Console.WriteLine($"  Scanned:          {s.ScannedTiles} tile(s) across {manifest.Roots.Count} root(s)");
        Console.WriteLine($"  Rejected:         step_cliff={s.RejectedStepCliff}, visual_or_flat={s.RejectedVisualOrFlat}");
        Console.WriteLine($"  Rescued:          compressed_rich={s.RescuedCompressedRich}");
        Console.WriteLine($"  Deduped:          cross_build={s.DeduplicatedCrossBuild} -> eligible={s.EligibleTiles}");
        Console.WriteLine($"  Selected:         total={s.SelectedTotal} (terrain_medoid={s.SelectedTerrainMedoids}, object_rich={s.SelectedObjectRich}, biome_edge={s.SelectedBiomeEdge})");
        Console.WriteLine($"  Brush clusters:   K={s.BrushClusterCount}, R^2={s.BrushExplainedVarianceR2:F4}, tight_paste={s.TightPasteClusterCount}");
        Console.WriteLine($"  Leak-free split:  train={s.TrainCount}, val={s.ValCount} (block_size={manifest.BlockSize}, val_fraction={manifest.ValFraction:F2}, seed={manifest.Seed})");
        Console.WriteLine($"  Wrote manifest:   {Path.GetFullPath(outManifest)}");

        return s.SelectedTotal > 0 ? 0 : 1;
    }

    private static MccvSourceMode ParseMccvSourceMode(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return MccvSourceMode.Albedo;

        return raw.Trim().ToLowerInvariant() switch
        {
            "albedo" => MccvSourceMode.Albedo,
            "minimap" => MccvSourceMode.Minimap,
            "none" => MccvSourceMode.None,
            _ => throw new ArgumentException(
                $"Invalid --mccv-source '{raw}'. Expected 'albedo', 'minimap', or 'none'."),
        };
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

    private static void TallyRejectReasonsConcurrent(IReadOnlyList<string> reasons, ref int ocean, ref int whiteplate, ref int flat, ref int stepCliff)
    {
        foreach (string reason in reasons)
        {
            if (string.Equals(reason, "ocean", StringComparison.OrdinalIgnoreCase))
                Interlocked.Increment(ref ocean);
            else if (string.Equals(reason, "whiteplate", StringComparison.OrdinalIgnoreCase))
                Interlocked.Increment(ref whiteplate);
            else if (string.Equals(reason, "flat", StringComparison.OrdinalIgnoreCase))
                Interlocked.Increment(ref flat);
            else if (string.Equals(reason, "step_cliff", StringComparison.OrdinalIgnoreCase))
                Interlocked.Increment(ref stepCliff);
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

    private static int ParseIntOption(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed) || parsed <= 0)
            throw new ArgumentException($"Option '{name}' requires a positive integer, got '{raw}'.");
        return parsed;
    }

    private static int ParseNonNegativeIntOption(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed) || parsed < 0)
            throw new ArgumentException($"Option '{name}' requires a non-negative integer, got '{raw}'.");
        return parsed;
    }

    private static int ParseAnyIntOption(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed))
            throw new ArgumentException($"Option '{name}' requires an integer, got '{raw}'.");
        return parsed;
    }

    private static IReadOnlyList<string> GetOptions(string[] args, string longName, string? shortName = null)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                values.Add(args[++i]);
        }

        return values;
    }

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
        Console.WriteLine("                 [--map-dir <loose-maps> --minimap-dir <loose-minimaps>]");
        Console.WriteLine("                 [--build <ver>] [--tiles x_y,...] [--exclude-maps <list>] [--limit N]");
        Console.WriteLine("                 [--detail-texels] [--require-minimap] [--skip-existing]");
        Console.WriteLine("                 [--real-sun] [--sun-azimuth <deg>] [--sun-elevation <deg>]");
        Console.WriteLine("                 [--curate] [--max-water 0.90] [--min-height-range 1.0]");
        Console.WriteLine("                 [--min-shade-std 0.008] [--max-untextured-chunks 0.25] [--max-flat-chunks 0.90]");
        Console.WriteLine("      Export per-tile PNG + NumPy v1.0 (.npy) factor packs and preview strips.");
        Console.WriteLine("      With --map-dir, ADTs/minimaps come ONLY from those loose dirs and ground BLPs ONLY from client MPQs.");
        Console.WriteLine();
        Console.WriteLine("  export-loose-factors --map-dir <dir> --map <name> --out <dir>");
        Console.WriteLine("                       [--minimap-dir <dir>] [--include-non-adt | --guide-packs]");
        Console.WriteLine("                       [--no-require-minimap] [--keep-whiteplates] [--keep-flat]");
        Console.WriteLine("                       [--min-height-range 1.0] [--skip-existing]");
        Console.WriteLine("                       [--donor-manifest <manifest.json>] [--donor-min-score 0.65]");
        Console.WriteLine("                       [--donor-verbatim-score 0.82]");
        Console.WriteLine("      Export loose WoW map directories (root ADTs, WDL, PM4 MPRR masks, WL* liquid, minimap PNGs, matched donor guides)");
        Console.WriteLine("      into Stage 3C training packs (default) or full-map inference guide packs (--guide-packs).");
        Console.WriteLine();
        Console.WriteLine("  build-wdl --heights-dir <dir> --out <file.wdl> [--map <name>]");
        Console.WriteLine("            [--file <name> | --pattern <glob>] [--prefer-gt]");
        Console.WriteLine("      Assemble an authentic binary WoW .wdl file from 257x257 float32 .npy heightmaps.");
        Console.WriteLine();
        Console.WriteLine("  build-map --pred-dir <dir> --map <name> --out <dir>");
        Console.WriteLine("            [--base-texture <blp>] [--mccv-source albedo|minimap|none]");
        Console.WriteLine("            [--mccv-gain 1.0] [--mccv-sharpen 0.35] [--height-scale <f>]");
        Console.WriteLine("            [--no-wdl] [--height-file <name>]");
        Console.WriteLine("            [--guide-map-dir <dir>] [--no-preserve-real-adts] [--pred-tiles-only]");
        Console.WriteLine("            [--detail-weight 1.0] [--steep-boost 0.35] [--wdl-trust 1.0] [--guide-report <path>]");
        Console.WriteLine("            [--donor-manifest <manifest.json>] [--donor-min-score 0.82] [--alpha053-whole-tile-min-score 0.70]");
        Console.WriteLine("            [--donor-detail-min-score 0.68] [--donor-detail-strength 0.75] [--no-copy-guide-overlays]");
        Console.WriteLine("            [--no-transfer-objects] [--donor-object-min-score 0.85] [--pm4-placements <manifest.json>]");
        Console.WriteLine("            [--no-transfer-surfaces] [--no-transfer-textures] [--donor-surface-min-score 0.82]");
        Console.WriteLine("            [--donor-lock-manifest <locked-donors.json>] [--detect-minimap-holes]");
        Console.WriteLine("            [--master-pm4] [--master-pm4-mprr-only] [--master-pm4-pd4]");
        Console.WriteLine("      Build an LK v18 loose WoW map folder (<map>.wdt, <map>.wdl, <map>_<x>_<y>.adt) with seamless cross-tile MCCV.");
        Console.WriteLine("      When --guide-map-dir is set, runs unified continent-wide multigrid Screened Poisson fusion with Real ADT/WDL/WL*/PM4/Donor guides");
        Console.WriteLine("      and transfers authentic _obj0.adt, matched donor MDDF/MODF, and optional PM4-matched placements with per-chunk MCRF refs.");
        Console.WriteLine();
        Console.WriteLine("  match-donors --map <name> --out <manifest.json>");
        Console.WriteLine("               [--client-root <dir> ...] [--load-index <idx.json>] [--save-index <idx.json>]");
        Console.WriteLine("               [--guide-map-dir <dir>] [--pred-dir <dir>] [--minimap-dir <dir>]");
        Console.WriteLine("               [--donor-maps <list>] [--exclude-maps <list>] [--allow-self-map]");
        Console.WriteLine("               [--granularity tile|chunk4|chunk2|both|multi] [--chunk-stride 2|4]");
        Console.WriteLine("               [--top-k 3] [--min-score 0.72] [--no-d4] [--include-real-adts] [--include-flat-donors]");
        Console.WriteLine("      Match target map tiles, 4x4/8x2/2x2-chunk patches (all-or-nothing agreement) against ALL maps in real WoW client MPQs (0.5.3/3.0.1/3.3.5, zero zarr store).");
        Console.WriteLine();
        Console.WriteLine("  macro-restore --development-minimaps <dir> --donor-minimaps-root <dir> --out <dir>");
        Console.WriteLine("               [--min-r <float>] [--window-tiles <list>] [--max-regions <n>] [--apply]");
        Console.WriteLine("               [--donor-adt-root <dir> ...]");
        Console.WriteLine("      Match 3.0.1/0.5.3 donor minimaps at macro sub-tile offsets and select non-overlapping congealed regions.");
        Console.WriteLine("      Match-only by default (macro-matches.json + overlay PNG); --apply writes congealed ADT/minimap output.");
        Console.WriteLine();
        Console.WriteLine("  match-pm4-objects --map <name> --guide-map-dir <dir> --out <manifest.json>");
        Console.WriteLine("                    [--client-root <dir> ...] [--load-wmo-index <idx.json>] [--save-wmo-index <idx.json>]");
        Console.WriteLine("                    [--use-pd4] [--save-pd4-dir <dir>] [--load-pd4-dir <dir>]");
        Console.WriteLine("                    [--min-score 0.58] [--top-k 5] [--include-authored] [--verify-against-obj0] [--include-m2]");
        Console.WriteLine("      Index real 3D WMO (or Stage-1 PD4) and optional M2 collision geometry from client MPQs and match PM4 MSUR/MSVT hulls via 3D Chamfer + yaw/ICP solver.");
        Console.WriteLine();
        Console.WriteLine("  master-pm4 (--map-dir <dir> --map <name> | --root-adt <file> | --client-root <dir> (--map <name> | --all-maps)) --out <dir>");
        Console.WriteLine("             [--client-root <dir>] [--tiles x_y,...] [--mprr-only] [--pd4] [--resume] [--jobs <n>]");
        Console.WriteLine("             [--no-m2] [--write-provenance] [--pm4-version 1.0|3.3.5] [--release-1x]");
        Console.WriteLine("             [--cache-budget-mb <n>]  (default 512; 0 disables the bounded asset cache)");
        Console.WriteLine("      Master Titi-faithful .pm4 (and optional per-WMO .pd4) files from loose ADT terrain or MPQ archives.");
        Console.WriteLine("      --pm4-version selects the WMO Stage-1 floor cutoff (1.0 = 50 deg, 3.3.5 = 53 deg; default 3.3.5); terrain and M2s stay at 53 deg.");
        Console.WriteLine();
        Console.WriteLine("  match-mprr-donors --target-pm4-dir <dir> [--donor-pm4-dir <[name=]dir> | --donor-root <dir>] [...] --out <dir>");
        Console.WriteLine("                    [--include-self-authored] [--donor-require-adt] [--macro-block-size 3] [--fine-res 64]");
        Console.WriteLine("                    [--top-k 5] [--min-score 0.15] [--no-reflections] [--allow-any-era]");
        Console.WriteLine("      Match 4-channel MPRR footprints (Steep/Liquid/ObjectCover/Walkable) with D4 alignment; writes JSON + contact sheet PNG.");
        Console.WriteLine("      --include-self-authored includes authentic ADT-backed tiles from --target-pm4-dir (excluding exact self-matches).");
        Console.WriteLine("      Enforces Amendment A4 era guard (rejects 3.3.5 donor roots unless --allow-any-era is passed).");
        Console.WriteLine();
        Console.WriteLine("  decode-pm4-objects --target-pm4-dir <dir> (--donor-map-dir <dir> | --donor-pm4-dir <dir> | --donor-root <dir> [...] | --client-root <dir> [...]) --out <manifest.json>");
        Console.WriteLine("                     [--donor-matches <mprr-donor-matches.json>] [--donor-root <complete-pm4-dir> [...]] [--donor-map <name>] [--target-map development]");
        Console.WriteLine("                     [--top-k <n>] [--min-donor-score <f>] [--jobs <n>] [--no-refine-7dof] [--allow-wmo-scale]");
        Console.WriteLine("                     [--patch-adt-dir <dir> --patch-out-dir <dir> [--guide-map-dir <dir>] [--placements-json <manifest.json>]]");
        Console.WriteLine("                     [--apply-to-map-dir <dir>] [--no-wmos] [--no-m2s] [--min-score 0.25] [--max-chamfer 12.0]");
        Console.WriteLine("                     [--yaw-steps 24] [--allow-any-era]");
        Console.WriteLine("      Match provenance-tagged donor WMO/M2 templates rigidly onto target PM4 tiles and emit Pm4MatchedPlacementManifest JSON.");
        Console.WriteLine("      With --patch-adt-dir + --patch-out-dir, directly writes patched LK v18 ADTs (preserving Tier 1 ADTs when --guide-map-dir is set).");
        Console.WriteLine("      Enforces Amendment A4 era guard and skips authentic Tier 1 ADTs when --apply-to-map-dir is specified.");
        Console.WriteLine();
        Console.WriteLine("  restore-development --original-dev-dir <dir> --out <dir>");
        Console.WriteLine("                      [--minimap-dir <dir>] [--wdl <file>] [--client-root <dir>] [...]");
        Console.WriteLine("                      [--mprr-matches <json>] [--donor-mprr-root <dir>] [...] [--macro-matches <json>]");
        Console.WriteLine("                      [--pm4-placements <json>] [...] [--ghost-inference <manifest.json>] [--tiles <x_y,...>]");
        Console.WriteLine("                      [--min-mprr-score 0.45] [--min-minimap-corr 0.55] [--min-geometry-score 0.55]");
        Console.WriteLine("                      [--min-macro-r 0.60] [--donor-max-relief-no-wdl 75] [--skip-wdl-only] [--donor-only] [--allow-any-era]");
        Console.WriteLine("      100% deterministic Amendment A4 restoration (zero ML): authentic split ADTs -> joint");
        Console.WriteLine("      geometry+MPRR real donors -> PM4 WDL+MPRL+MCCV+decoded objects -> ghost portal tiles -> WDL+MCCV.");
        Console.WriteLine("      --donor-only writes ONLY authentic Tier 1 + matched real donor ADTs (no MPRR/WDL terrain synthesis).");
        Console.WriteLine("      --ghost-inference applies recovered border/portal/MPRL/liquid/shared-model constraints to ghost tiles.");
        Console.WriteLine("      3.0.1 and 4.0.x donors rank above 0.5.3 on close ties (0.85 rank weight for 0.5.3).");
        Console.WriteLine();
        Console.WriteLine("  curate-coreset --root <dir> [--root <dir> ...] --out <manifest.json>");
        Console.WriteLine("                 [--brush-clusters 144] [--object-quota 144] [--biome-quota 144]");
        Console.WriteLine("                 [--val-fraction 0.12] [--block-size 4] [--seed 42]");
        Console.WriteLine("      Deduplicate multi-era factor packs, reject step-cliffs, rescue compressed-rich terrain, cluster D4-invariant");
        Console.WriteLine("      terrain brush medoids + object-rich + biome-edge prototypes, and emit a leak-free coreset-manifest.json.");
    }
}
