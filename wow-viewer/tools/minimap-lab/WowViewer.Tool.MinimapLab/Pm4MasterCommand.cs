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
        bool mprrOnly = HasFlag(args, "--mprr-only");
        bool generatePd4 = HasFlag(args, "--pd4");
        bool noM2 = HasFlag(args, "--no-m2");
        bool writeProvenance = HasFlag(args, "--write-provenance");
        bool release1x = HasFlag(args, "--release-1x");

        if (string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine("Error: 'master-pm4' requires --out <dir>.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(mapDir) && string.IsNullOrWhiteSpace(rootAdt))
        {
            Console.Error.WriteLine("Error: 'master-pm4' requires --map-dir <dir> or --root-adt <file>.");
            return 2;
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
            WalkableNormalZ: release1x
                ? Pm4TitiPlacementMath.WalkableNormalZRelease1x
                : Pm4TitiPlacementMath.WalkableNormalZ);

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
        else
        {
            string fullMapDir = Path.GetFullPath(mapDir!);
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
                writeProvenance);
        }

        string reportPath = WriteReport(fullOutDir, report, options, clientRoot, writeProvenance, release1x);
        LogSummary(report, reportPath, Console.Out, Console.Error);
        return report.TilesMastered > 0 ? 0 : 1;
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
            WalkableNormalZ: Pm4TitiPlacementMath.WalkableNormalZ);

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

        string reportPath = WriteReport(fullOutDir, report, options, clientRoot, writeProvenance: false, release1x: false);
        LogSummary(report, reportPath, logOut, logErr);
        return report.TilesMastered;
    }

    private static string WriteReport(
        string outDir,
        Pm4MapMasteringReport report,
        Pm4MasteringOptions options,
        string? clientRoot,
        bool writeProvenance,
        bool release1x)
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
            release_1x = release1x,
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
                provenance_count = t.Provenance.Count,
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
