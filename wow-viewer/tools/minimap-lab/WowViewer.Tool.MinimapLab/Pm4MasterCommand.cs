using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// <c>master-pm4</c>: masters Titi-faithful <c>.pm4</c> (and optional per-WMO <c>.pd4</c>)
/// files from loose ADT map directories or a single root ADT, optionally backed by MPQ
/// assets via <see cref="ViewerClientSession"/>.
/// </summary>
public static partial class Pm4MasterCommand
{
    private const string ReportFileName = "pm4-master-report.json";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    [GeneratedRegex(@"_(\d+)_(\d+)\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    public static int Run(string[] args)
    {
        string? mapDir = GetOption(args, "--map-dir");
        string? rootAdt = GetOption(args, "--root-adt");
        string? mapName = GetOption(args, "--map", "-m");
        string? outDir = GetOption(args, "--out", "-o");
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string? tilesSpec = GetOption(args, "--tiles");
        string? excludeMapsSpec = GetOption(args, "--exclude-maps");
        bool allMaps = HasFlag(args, "--all-maps")
            || string.Equals(mapName?.Trim(), "ALL", StringComparison.OrdinalIgnoreCase)
            || string.Equals(mapName?.Trim(), "*", StringComparison.OrdinalIgnoreCase);
        bool mprrOnly = HasFlag(args, "--mprr-only");
        bool generatePd4 = HasFlag(args, "--pd4");
        bool noM2 = HasFlag(args, "--no-m2");
        bool writeProvenance = HasFlag(args, "--write-provenance");
        bool release1x = HasFlag(args, "--release-1x");
        string? pm4VersionRaw = GetOption(args, "--pm4-version");
        if (!TryParsePm4Version(pm4VersionRaw, out Pm4MasteringVersion.Release parsedVersion, out string? versionError))
        {
            Console.Error.WriteLine($"Error: {versionError}");
            return 2;
        }

        Pm4MasteringVersion.Release version = pm4VersionRaw is not null
            ? parsedVersion
            : release1x
                ? Pm4MasteringVersion.Vanilla10
                : Pm4MasteringVersion.Wrath335;
        bool resume = HasFlag(args, "--resume");
        int defaultJobs = Math.Clamp(Environment.ProcessorCount, 1, 8);
        int jobs = ParsePositiveInt(args, "--jobs", defaultJobs);
        long cacheBudgetBytes = ParseCacheBudgetBytes(args);
        object consoleLock = new();

        Action<Pm4TileMasteringProgress> progressHandler = p =>
        {
            if (p.ElapsedMs < 250 && p.CompletedCount != p.TotalCount && p.CompletedCount % 5 != 0)
                return;

            lock (consoleLock)
            {
                if (p.Skipped)
                    Console.WriteLine($"  [{p.MapName}] {p.CompletedCount}/{p.TotalCount} ({p.TileX}, {p.TileY}) skipped (resume)");
                else
                    Console.WriteLine($"  [{p.MapName}] {p.CompletedCount}/{p.TotalCount} ({p.TileX}, {p.TileY}) saved nodes={p.MprrNodeCount} wmos={p.WmoCount} m2s={p.M2Count} {p.ElapsedMs}ms");
                Console.Out.Flush();
            }
        };

        if (string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine("Error: 'master-pm4' requires --out <dir>.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(mapDir) && string.IsNullOrWhiteSpace(rootAdt))
        {
            if (string.IsNullOrWhiteSpace(clientRoot) || (!allMaps && string.IsNullOrWhiteSpace(mapName)))
            {
                Console.Error.WriteLine(
                    "Error: 'master-pm4' requires --map-dir <dir>, --root-adt <file>, (--client-root <dir> and --map <name>), or (--client-root <dir> and --all-maps).");
                return 2;
            }
        }

        if (!string.IsNullOrWhiteSpace(mapDir) && string.IsNullOrWhiteSpace(mapName))
        {
            Console.Error.WriteLine("Error: 'master-pm4' requires --map <name> when using --map-dir.");
            return 2;
        }

        IReadOnlyList<(int X, int Y)>? tileFilter = null;
        if (!string.IsNullOrWhiteSpace(tilesSpec))
            tileFilter = Program.ParseTileList(tilesSpec);

        Pm4MasteringOptions options = new(
            MprrOnly: mprrOnly,
            GeneratePd4: generatePd4,
            IncludeM2Hulls: !noM2,
            WalkableNormalZ: Pm4TitiPlacementMath.WalkableNormalZ,
            Version: version,
            AssetCacheBudgetBytes: cacheBudgetBytes);

        string fullOutDir = Path.GetFullPath(outDir);
        Directory.CreateDirectory(fullOutDir);

        using ViewerClientSession? session = !string.IsNullOrWhiteSpace(clientRoot)
            ? new ViewerClientSession(clientRoot)
            : null;
        IArchiveCatalog? catalog = session?.Catalog;

        Pm4MapMasteringReport report;
        if (!string.IsNullOrWhiteSpace(rootAdt))
        {
            string fullRootAdt = Path.GetFullPath(rootAdt);
            if (!File.Exists(fullRootAdt))
            {
                Console.Error.WriteLine($"Error: root ADT file not found: '{fullRootAdt}'.");
                return 2;
            }

            if (!TryParseAdtCoords(fullRootAdt, out int tileX, out int tileY, out string inferredMap))
            {
                Console.Error.WriteLine(
                    $"Error: could not parse tile coordinates from root ADT filename '{Path.GetFileName(fullRootAdt)}'. Expected '<map>_<x>_<y>.adt'.");
                return 2;
            }

            string resolvedMap = string.IsNullOrWhiteSpace(mapName) ? inferredMap : mapName.Trim();
            string outPm4Path = Path.Combine(fullOutDir, $"{resolvedMap}_{tileX:D2}_{tileY:D2}.pm4");
            string? pd4Dir = generatePd4 ? Path.Combine(fullOutDir, "pd4") : null;

            Pm4TileMasteringResult tileResult = Pm4MapMasteringService.MasterTileFromAdt(
                fullRootAdt,
                tileX,
                tileY,
                options,
                outPm4Path,
                catalog,
                pd4Dir,
                destructibles: null,
                writeProvenanceJson: writeProvenance);

            report = new Pm4MapMasteringReport(
                MapName: resolvedMap,
                OutputDirectory: fullOutDir,
                MprrOnly: options.MprrOnly,
                TilesMastered: 1,
                TilesSkipped: 0,
                Pd4Written: tileResult.WrittenPd4Paths.Count,
                Tiles: [tileResult],
                Warnings: []);
        }
        else if (!string.IsNullOrWhiteSpace(mapDir))
        {
            string fullMapDir = Path.GetFullPath(mapDir);
            if (!Directory.Exists(fullMapDir))
            {
                Console.Error.WriteLine($"Error: map directory not found: '{fullMapDir}'.");
                return 2;
            }

            report = Pm4MapMasteringService.MasterMapDirectory(
                fullMapDir,
                mapName!.Trim(),
                fullOutDir,
                options,
                catalog,
                tileFilter,
                writeProvenance,
                skipExisting: resume,
                maxDegreeOfParallelism: jobs,
                onTileProgress: progressHandler);
        }
        else if (allMaps && string.IsNullOrWhiteSpace(mapDir) && string.IsNullOrWhiteSpace(rootAdt))
        {
            HashSet<string> excluded = new(StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrWhiteSpace(excludeMapsSpec))
            {
                foreach (string token in excludeMapsSpec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                    excluded.Add(token);
            }

            IReadOnlyList<DiscoveredMapInfo> discovered = session!.DiscoverMaps()
                .Where(m => m.OccupiedTileCount > 0 && !excluded.Contains(m.Directory))
                .OrderBy(static m => m.Directory, StringComparer.OrdinalIgnoreCase)
                .ToList();

            Console.WriteLine($"Mastering {discovered.Count} map(s) from client archives into '{fullOutDir}' (mprrOnly={options.MprrOnly}, jobs={jobs}, resume={resume})...");
            Console.Out.Flush();
            int totalMastered = 0;
            int totalSkipped = 0;
            int totalPd4 = 0;
            int totalWarnings = 0;
            List<object> mapSummaries = [];

            foreach (DiscoveredMapInfo map in discovered)
            {
                string mapOutDir = Path.Combine(fullOutDir, map.Directory);
                IReadOnlyCollection<(int X, int Y)>? effectiveFilter = tileFilter
                    ?? (map.OccupiedTiles.Count > 0 ? map.OccupiedTiles : null);

                Console.WriteLine($"[{map.Directory}] starting {effectiveFilter?.Count ?? 0} tile(s)...");
                Console.Out.Flush();

                Pm4MapMasteringReport mapReport;
                if (map.Format == ClientMapFormat.Alpha053)
                {
                    string wdtVirtual = $"World\\Maps\\{map.Directory}\\{map.Directory}.wdt";
                    byte[]? wdtBytes = session!.ReadFile(wdtVirtual);
                    mapReport = wdtBytes is { Length: > 0 }
                        ? Pm4MapMasteringService.MasterMapFromAlphaWdt(
                            wdtBytes,
                            map.Directory,
                            mapOutDir,
                            options,
                            effectiveFilter,
                            writeProvenance,
                            skipExisting: resume,
                            maxDegreeOfParallelism: jobs,
                            onTileProgress: progressHandler,
                            archiveCatalog: catalog)
                        : new Pm4MapMasteringReport(
                            MapName: map.Directory,
                            OutputDirectory: mapOutDir,
                            MprrOnly: options.MprrOnly,
                            TilesMastered: 0,
                            TilesSkipped: 0,
                            Pd4Written: 0,
                            Tiles: [],
                            Warnings: [$"Alpha WDT not found in archive: '{wdtVirtual}'."]);
                }
                else
                {
                    mapReport = Pm4MapMasteringService.MasterMapFromArchive(
                        catalog!,
                        map.Directory,
                        mapOutDir,
                        options,
                        effectiveFilter,
                        writeProvenance,
                        skipExisting: resume,
                        maxDegreeOfParallelism: jobs,
                        onTileProgress: progressHandler);
                }

                string mapReportPath = WriteReport(mapOutDir, mapReport, options, clientRoot, writeProvenance, release1x, version);
                Console.WriteLine(
                    $"  [{map.Directory}] tiles={mapReport.TilesMastered}, skipped={mapReport.TilesSkipped}, " +
                    $"pd4={mapReport.Pd4Written}, warnings={mapReport.Warnings.Count}");
                Console.Out.Flush();

                totalMastered += mapReport.TilesMastered;
                totalSkipped += mapReport.TilesSkipped;
                totalPd4 += mapReport.Pd4Written;
                totalWarnings += mapReport.Warnings.Count;
                mapSummaries.Add(new
                {
                    map = map.Directory,
                    output_dir = mapOutDir,
                    report = mapReportPath,
                    tiles_mastered = mapReport.TilesMastered,
                    tiles_skipped = mapReport.TilesSkipped,
                    pd4_written = mapReport.Pd4Written,
                    warning_count = mapReport.Warnings.Count,
                });
            }

            string allReportPath = Path.Combine(fullOutDir, "pm4-master-all-report.json");
            File.WriteAllText(allReportPath, JsonSerializer.Serialize(new
            {
                generated_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                client_root = Path.GetFullPath(clientRoot!),
                output_directory = fullOutDir,
                mprr_only = options.MprrOnly,
                generate_pd4 = options.GeneratePd4,
                write_provenance = writeProvenance,
                release_1x = release1x,
                pm4_version = FormatPm4Version(version),
                maps_processed = discovered.Count,
                total_tiles_mastered = totalMastered,
                total_tiles_skipped = totalSkipped,
                total_pd4_written = totalPd4,
                total_warnings = totalWarnings,
                maps = mapSummaries,
            }, JsonOptions));

            Console.WriteLine(
                $"All-maps PM4 mastering complete: maps={discovered.Count}, tiles={totalMastered}, " +
                $"skipped={totalSkipped}, pd4={totalPd4}, warnings={totalWarnings}, report={allReportPath}");
            return (totalMastered > 0 || (resume && totalSkipped > 0)) ? 0 : 1;
        }
        else
        {
            string resolvedMap = mapName!.Trim();
            DiscoveredMapInfo? info = session!.TryInspectMap(resolvedMap);
            IReadOnlyCollection<(int X, int Y)>? effectiveFilter = tileFilter
                ?? (info?.OccupiedTiles is { Count: > 0 } occupied ? occupied : null);

            Console.WriteLine($"[{resolvedMap}] starting {effectiveFilter?.Count ?? 0} tile(s) (mprrOnly={options.MprrOnly}, jobs={jobs}, resume={resume})...");
            Console.Out.Flush();

            if (info?.Format == ClientMapFormat.Alpha053)
            {
                string wdtVirtual = $"World\\Maps\\{resolvedMap}\\{resolvedMap}.wdt";
                byte[]? wdtBytes = session!.ReadFile(wdtVirtual);
                report = wdtBytes is { Length: > 0 }
                    ? Pm4MapMasteringService.MasterMapFromAlphaWdt(
                        wdtBytes,
                        resolvedMap,
                        fullOutDir,
                        options,
                        effectiveFilter,
                        writeProvenance,
                        skipExisting: resume,
                        maxDegreeOfParallelism: jobs,
                        onTileProgress: progressHandler,
                        archiveCatalog: catalog)
                    : new Pm4MapMasteringReport(
                        MapName: resolvedMap,
                        OutputDirectory: fullOutDir,
                        MprrOnly: options.MprrOnly,
                        TilesMastered: 0,
                        TilesSkipped: 0,
                        Pd4Written: 0,
                        Tiles: [],
                        Warnings: [$"Alpha WDT not found in archive: '{wdtVirtual}'."]);
            }
            else
            {
                report = Pm4MapMasteringService.MasterMapFromArchive(
                    catalog!,
                    resolvedMap,
                    fullOutDir,
                    options,
                    effectiveFilter,
                    writeProvenance,
                    skipExisting: resume,
                    maxDegreeOfParallelism: jobs,
                    onTileProgress: progressHandler);
            }
        }

        string reportPath = WriteReport(fullOutDir, report, options, clientRoot, writeProvenance, release1x, version);
        LogSummary(report, reportPath, Console.Out, Console.Error);
        return (report.TilesMastered > 0 || (resume && report.TilesSkipped > 0)) ? 0 : 1;
    }

    /// <summary>
    /// Post-build PM4 mastering hook invoked by <see cref="MapBuilderCommand"/> when
    /// <c>--master-pm4</c> is enabled. Returns the number of mastered tiles written.
    /// </summary>
    public static int RunPostBuildMaster(
        string mapDir,
        string mapName,
        string outDir,
        bool mprrOnly,
        bool generatePd4,
        string? clientRoot,
        TextWriter logOut,
        TextWriter logErr)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(outDir);

        string fullOutDir = Path.GetFullPath(outDir);
        Directory.CreateDirectory(fullOutDir);

        Pm4MasteringOptions options = new(
            MprrOnly: mprrOnly,
            GeneratePd4: generatePd4,
            IncludeM2Hulls: true,
            WalkableNormalZ: Pm4TitiPlacementMath.WalkableNormalZ,
            Version: Pm4MasteringVersion.Wrath335);

        using ViewerClientSession? session = !string.IsNullOrWhiteSpace(clientRoot)
            ? new ViewerClientSession(clientRoot)
            : null;

        Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapDirectory(
            Path.GetFullPath(mapDir),
            mapName.Trim(),
            fullOutDir,
            options,
            session?.Catalog,
            tileFilter: null,
            writeProvenanceJson: false);

        string reportPath = WriteReport(fullOutDir, report, options, clientRoot, writeProvenance: false, release1x: false, version: Pm4MasteringVersion.Wrath335);
        LogSummary(report, reportPath, logOut, logErr);
        return report.TilesMastered;
    }

    private static string WriteReport(
        string outDir,
        Pm4MapMasteringReport report,
        Pm4MasteringOptions options,
        string? clientRoot,
        bool writeProvenance,
        bool release1x,
        Pm4MasteringVersion.Release version)
    {
        string reportPath = Path.Combine(outDir, ReportFileName);
        var payload = new
        {
            generated_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            map_name = report.MapName,
            output_directory = report.OutputDirectory,
            mprr_only = report.MprrOnly,
            generate_pd4 = options.GeneratePd4,
            include_m2_hulls = options.IncludeM2Hulls,
            walkable_normal_z = options.WalkableNormalZ,
            wmo_walkable_normal_z = options.WmoWalkableNormalZ,
            release_1x = release1x,
            pm4_version = FormatPm4Version(version),
            write_provenance = writeProvenance,
            client_root_provided = !string.IsNullOrWhiteSpace(clientRoot),
            tiles_mastered = report.TilesMastered,
            tiles_skipped = report.TilesSkipped,
            pd4_written = report.Pd4Written,
            warning_count = report.Warnings.Count,
            warnings = report.Warnings,
            tiles = report.Tiles.Select(static t => new
            {
                tile_x = t.TileFileX,
                tile_y = t.TileFileY,
                output_pm4 = t.OutputPm4Path,
                mprr_nodes = t.MprrNodeCount,
                msur_count = t.MsurCount,
                mslk_count = t.MslkCount,
                mprl_count = t.MprlCount,
                wmo_count = t.WmoCount,
                m2_count = t.M2Count,
                provenance_count = t.ProvenanceCount,
                pd4_paths = t.WrittenPd4Paths,
            }).ToArray(),
        };

        File.WriteAllText(reportPath, JsonSerializer.Serialize(payload, JsonOptions));
        return reportPath;
    }

    private static void LogSummary(
        Pm4MapMasteringReport report,
        string reportPath,
        TextWriter logOut,
        TextWriter logErr)
    {
        logOut.WriteLine(
            $"PM4 mastered: map={report.MapName}, tiles={report.TilesMastered}, skipped={report.TilesSkipped}, " +
            $"pd4={report.Pd4Written}, mprrOnly={report.MprrOnly}, warnings={report.Warnings.Count}, report={reportPath}");

        int maxWarningsToPrint = Math.Min(report.Warnings.Count, 12);
        for (int i = 0; i < maxWarningsToPrint; i++)
            logErr.WriteLine($"  [WARN] {report.Warnings[i]}");
        if (report.Warnings.Count > maxWarningsToPrint)
            logErr.WriteLine($"  [WARN] ... ({report.Warnings.Count - maxWarningsToPrint} additional warning(s) in {ReportFileName})");
    }

    private static bool TryParseAdtCoords(string path, out int tileX, out int tileY, out string mapName)
    {
        string fileName = Path.GetFileName(path);
        Match match = AdtTileCoordsRegex().Match(fileName);
        if (match.Success &&
            int.TryParse(match.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(match.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            (uint)tileX < 64u && (uint)tileY < 64u)
        {
            mapName = fileName[..match.Index];
            if (string.IsNullOrWhiteSpace(mapName))
                mapName = "map";
            return true;
        }

        tileX = 0;
        tileY = 0;
        mapName = string.Empty;
        return false;
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Parses <c>--pm4-version 1.0|3.3.5</c> (case-insensitive, default <c>3.3.5</c>).
    /// </summary>
    private static bool TryParsePm4Version(
        string? raw,
        out Pm4MasteringVersion.Release version,
        out string? error)
    {
        version = Pm4MasteringVersion.Wrath335;
        error = null;
        if (string.IsNullOrWhiteSpace(raw))
            return true;

        string value = raw.Trim();
        if (string.Equals(value, "1.0", StringComparison.OrdinalIgnoreCase))
            version = Pm4MasteringVersion.Vanilla10;
        else if (string.Equals(value, "3.3.5", StringComparison.OrdinalIgnoreCase))
            version = Pm4MasteringVersion.Wrath335;
        else
        {
            error = $"invalid --pm4-version '{raw}'; expected '1.0' or '3.3.5'.";
            return false;
        }

        return true;
    }

    private static string FormatPm4Version(Pm4MasteringVersion.Release version)
        => version == Pm4MasteringVersion.Vanilla10 ? "1.0" : "3.3.5";

    private static int ParsePositiveInt(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value <= 0)
            throw new ArgumentException($"Option '{name}' requires a positive integer, got '{raw}'.");
        return value;
    }

    /// <summary>
    /// Parses <c>--cache-budget-mb</c> (default 512 MiB, <c>0</c> disables the asset cache).
    /// The cache is an LRU over WMO/M2 collision geometry and Stage-1 WMO results; bounding it
    /// is what keeps a whole-map run from growing without limit.
    /// </summary>
    private static long ParseCacheBudgetBytes(string[] args)
    {
        string? raw = GetOption(args, "--cache-budget-mb");
        if (string.IsNullOrWhiteSpace(raw))
            return Pm4MasteringOptions.DefaultAssetCacheBudgetBytes;
        if (!long.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out long megabytes) || megabytes < 0)
            throw new ArgumentException($"Option '--cache-budget-mb' requires a non-negative integer, got '{raw}'.");
        return megabytes * 1024L * 1024L;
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
}
