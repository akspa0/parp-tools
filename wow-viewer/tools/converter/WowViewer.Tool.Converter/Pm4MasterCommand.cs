using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Converter;

internal static partial class Pm4MasterCommand
{
    private const int ExitSuccess = 0;
    private const int ExitRuntimeError = 1;
    private const int ExitBadArgs = 2;
    private const string ReportFileName = "pm4-master-report.json";

    private static readonly JsonSerializerOptions ReportJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
    };

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out ParsedOptions? options, out bool showHelp, out string? error))
        {
            Console.Error.WriteLine($"Error: {error}");
            PrintUsage();
            return ExitBadArgs;
        }

        if (showHelp)
        {
            PrintUsage();
            return ExitSuccess;
        }

        ParsedOptions opts = options!;
        string outDir = Path.GetFullPath(opts.OutDir);
        Directory.CreateDirectory(outDir);

        Pm4MasteringVersion.Release version = opts.Pm4Version is not null
            ? ParsePm4Version(opts.Pm4Version)
            : opts.Release1x
                ? Pm4MasteringVersion.Vanilla10
                : Pm4MasteringVersion.Wrath335;
        float walkableNormalZ = Pm4TitiPlacementMath.WalkableNormalZ;

        Pm4MasteringOptions masteringOptions = new(
            MprrOnly: opts.MprrOnly,
            GeneratePd4: opts.GeneratePd4,
            IncludeM2Hulls: !opts.NoM2,
            WalkableNormalZ: walkableNormalZ,
            Version: version);

        using MpqArchiveCatalog? catalog = OpenClientCatalog(opts.ClientRoot);

        try
        {
            Pm4MapMasteringReport report;
            if (opts.MapDir is not null)
            {
                report = Pm4MapMasteringService.MasterMapDirectory(
                    mapDirectory: Path.GetFullPath(opts.MapDir),
                    mapName: opts.MapName!,
                    outputDirectory: outDir,
                    options: masteringOptions,
                    archiveCatalog: catalog,
                    tileFilter: opts.TileFilter,
                    writeProvenanceJson: opts.WriteProvenance);
            }
            else if (opts.RootAdt is not null)
            {
                string rootAdtPath = Path.GetFullPath(opts.RootAdt);
                if (!TryParseAdtTileCoordinates(rootAdtPath, out int tileX, out int tileY, out string inferredMapName))
                {
                    Console.Error.WriteLine($"Error: could not parse tile coordinates from ADT filename '{Path.GetFileName(rootAdtPath)}'.");
                    return ExitBadArgs;
                }

                string mapName = opts.MapName ?? inferredMapName;
                string outputPm4Path = Path.Combine(outDir, $"{mapName}_{tileX:D2}_{tileY:D2}.pm4");
                string? pd4OutputDir = masteringOptions.GeneratePd4 ? Path.Combine(outDir, "pd4") : null;

                Pm4TileMasteringResult tileResult = Pm4MapMasteringService.MasterTileFromAdt(
                    rootAdtPath: rootAdtPath,
                    tileFileX: tileX,
                    tileFileY: tileY,
                    options: masteringOptions,
                    outputPm4Path: outputPm4Path,
                    archiveCatalog: catalog,
                    pd4OutputDir: pd4OutputDir,
                    destructibles: null,
                    writeProvenanceJson: opts.WriteProvenance);

                report = new Pm4MapMasteringReport(
                    MapName: mapName,
                    OutputDirectory: outDir,
                    MprrOnly: masteringOptions.MprrOnly,
                    TilesMastered: 1,
                    TilesSkipped: 0,
                    Pd4Written: tileResult.WrittenPd4Paths.Count,
                    Tiles: [tileResult],
                    Warnings: []);
            }
            else
            {
                report = Pm4MapMasteringService.MasterMapFromArchive(
                    archiveCatalog: catalog!,
                    mapName: opts.MapName!,
                    outputDirectory: outDir,
                    options: masteringOptions,
                    tileFilter: opts.TileFilter,
                    writeProvenanceJson: opts.WriteProvenance);
            }

            string reportPath = Path.Combine(outDir, ReportFileName);
            WriteReport(reportPath, report, opts, walkableNormalZ, version);

            Console.WriteLine(
                $"Mastered {report.MapName}: tiles={report.TilesMastered} skipped={report.TilesSkipped} " +
                $"pd4={report.Pd4Written} warnings={report.Warnings.Count} mprrOnly={report.MprrOnly} " +
                $"pm4Version={FormatPm4Version(version)} release1x={opts.Release1x} m2={masteringOptions.IncludeM2Hulls} report={reportPath}");

            for (int i = 0; i < Math.Min(report.Warnings.Count, 10); i++)
                Console.Error.WriteLine($"  warning: {report.Warnings[i]}");

            if (report.Warnings.Count > 10)
                Console.Error.WriteLine($"  ... ({report.Warnings.Count - 10} more warnings in {ReportFileName})");

            return ExitSuccess;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return ExitRuntimeError;
        }
    }

    private static MpqArchiveCatalog? OpenClientCatalog(string? clientRoot)
    {
        if (string.IsNullOrWhiteSpace(clientRoot))
            return null;

        MpqArchiveCatalog catalog = new();
        catalog.LoadArchives([Path.GetFullPath(clientRoot)]);
        return catalog;
    }

    private static void WriteReport(
        string reportPath,
        Pm4MapMasteringReport report,
        ParsedOptions opts,
        float walkableNormalZ,
        Pm4MasteringVersion.Release version)
    {
        CliReport cliReport = new(
            MapName: report.MapName,
            OutputDirectory: report.OutputDirectory,
            SourceMode: opts.MapDir is not null ? "map-dir" : opts.RootAdt is not null ? "root-adt" : "archive",
            SourcePath: opts.MapDir is not null ? Path.GetFullPath(opts.MapDir) : opts.RootAdt is not null ? Path.GetFullPath(opts.RootAdt) : $"archive:{opts.MapName}",
            ClientRoot: opts.ClientRoot is not null ? Path.GetFullPath(opts.ClientRoot) : null,
            MprrOnly: report.MprrOnly,
            GeneratePd4: opts.GeneratePd4,
            IncludeM2Hulls: !opts.NoM2,
            WriteProvenance: opts.WriteProvenance,
            Release1x: opts.Release1x,
            Pm4Version: FormatPm4Version(version),
            WalkableNormalZ: walkableNormalZ,
            WmoWalkableNormalZ: masteringWmoWalkableNormalZ(version),
            TilesMastered: report.TilesMastered,
            TilesSkipped: report.TilesSkipped,
            Pd4Written: report.Pd4Written,
            Tiles: report.Tiles.Select(static t => new CliTileSummary(
                TileFileX: t.TileFileX,
                TileFileY: t.TileFileY,
                OutputPm4Path: t.OutputPm4Path,
                MprrNodeCount: t.MprrNodeCount,
                MsurCount: t.MsurCount,
                MslkCount: t.MslkCount,
                MprlCount: t.MprlCount,
                WmoCount: t.WmoCount,
                M2Count: t.M2Count,
                ProvenanceCount: t.Provenance.Count,
                WrittenPd4Paths: t.WrittenPd4Paths)).ToArray(),
            Warnings: report.Warnings);

        string json = JsonSerializer.Serialize(cliReport, ReportJsonOptions);
        File.WriteAllText(reportPath, json);
    }

    private static bool TryParseArgs(
        string[] args,
        out ParsedOptions? options,
        out bool showHelp,
        out string? error)
    {
        options = null;
        showHelp = false;
        error = null;

        string? mapDir = null;
        string? rootAdt = null;
        string? mapName = null;
        string? outDir = null;
        string? clientRoot = null;
        string? tilesArg = null;
        string? pm4Version = null;
        bool mprrOnly = false;
        bool generatePd4 = false;
        bool noM2 = false;
        bool writeProvenance = false;
        bool release1x = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--help":
                case "-h":
                    showHelp = true;
                    return true;
                case "--map-dir":
                    if (!TryReadValue(args, ref i, arg, out mapDir, out error))
                        return false;
                    break;
                case "--root-adt":
                    if (!TryReadValue(args, ref i, arg, out rootAdt, out error))
                        return false;
                    break;
                case "--map":
                    if (!TryReadValue(args, ref i, arg, out mapName, out error))
                        return false;
                    break;
                case "--out":
                    if (!TryReadValue(args, ref i, arg, out outDir, out error))
                        return false;
                    break;
                case "--client-root":
                    if (!TryReadValue(args, ref i, arg, out clientRoot, out error))
                        return false;
                    break;
                case "--tiles":
                    if (!TryReadValue(args, ref i, arg, out tilesArg, out error))
                        return false;
                    break;
                case "--mprr-only":
                    mprrOnly = true;
                    break;
                case "--pd4":
                    generatePd4 = true;
                    break;
                case "--no-m2":
                    noM2 = true;
                    break;
                case "--write-provenance":
                    writeProvenance = true;
                    break;
                case "--release-1x":
                    release1x = true;
                    break;
                case "--pm4-version":
                    if (!TryReadValue(args, ref i, arg, out pm4Version, out error))
                        return false;
                    break;
                default:
                    error = $"unknown argument '{arg}'.";
                    return false;
            }
        }

        if (pm4Version is not null && !TryParsePm4Version(pm4Version, out _, out error))
            return false;

        if (mapDir is not null && rootAdt is not null)
        {
            error = "specify either --map-dir <dir> or --root-adt <file>, not both.";
            return false;
        }

        if (mapDir is null && rootAdt is null && (clientRoot is null || string.IsNullOrWhiteSpace(mapName)))
        {
            error = "one of --map-dir <dir>, --root-adt <file>, or (--client-root <dir> and --map <name>) is required.";
            return false;
        }

        if (string.IsNullOrWhiteSpace(outDir))
        {
            error = "--out <dir> is required.";
            return false;
        }

        if (mapDir is not null)
        {
            if (!Directory.Exists(mapDir))
            {
                error = $"map directory not found: '{mapDir}'.";
                return false;
            }

            if (string.IsNullOrWhiteSpace(mapName))
            {
                error = "--map <name> is required with --map-dir.";
                return false;
            }
        }
        else if (rootAdt is not null && !File.Exists(rootAdt))
        {
            error = $"root ADT file not found: '{rootAdt}'.";
            return false;
        }

        if (clientRoot is not null && !Directory.Exists(clientRoot))
        {
            error = $"client root directory not found: '{clientRoot}'.";
            return false;
        }

        HashSet<(int X, int Y)>? tileFilter = null;
        if (tilesArg is not null && !TryParseTileFilter(tilesArg, out tileFilter, out error))
            return false;

        options = new ParsedOptions(
            MapDir: mapDir,
            RootAdt: rootAdt,
            MapName: string.IsNullOrWhiteSpace(mapName) ? null : mapName.Trim(),
            OutDir: outDir,
            ClientRoot: clientRoot,
            TileFilter: tileFilter,
            MprrOnly: mprrOnly,
            GeneratePd4: generatePd4,
            NoM2: noM2,
            WriteProvenance: writeProvenance,
            Release1x: release1x,
            Pm4Version: pm4Version);

        return true;
    }

    /// <summary>Parses <c>--pm4-version 1.0|3.3.5</c> (case-insensitive, default <c>3.3.5</c>).</summary>
    private static bool TryParsePm4Version(
        string raw,
        out Pm4MasteringVersion.Release version,
        out string? error)
    {
        version = Pm4MasteringVersion.Wrath335;
        error = null;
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

    private static Pm4MasteringVersion.Release ParsePm4Version(string raw)
        => TryParsePm4Version(raw, out Pm4MasteringVersion.Release version, out _)
            ? version
            : Pm4MasteringVersion.Wrath335;

    private static string FormatPm4Version(Pm4MasteringVersion.Release version)
        => version == Pm4MasteringVersion.Vanilla10 ? "1.0" : "3.3.5";

    private static float masteringWmoWalkableNormalZ(Pm4MasteringVersion.Release version)
        => version == Pm4MasteringVersion.Vanilla10
            ? Pm4MasteringOptions.Vanilla10WmoWalkableNormalZ
            : Pm4MasteringOptions.Wrath335WmoWalkableNormalZ;

    private static bool TryReadValue(string[] args, ref int index, string flag, out string? value, out string? error)
    {
        if (index + 1 >= args.Length || string.IsNullOrWhiteSpace(args[index + 1]))
        {
            value = null;
            error = $"missing value for '{flag}'.";
            return false;
        }

        value = args[++index];
        error = null;
        return true;
    }

    private static bool TryParseTileFilter(
        string raw,
        out HashSet<(int X, int Y)>? tiles,
        out string? error)
    {
        tiles = new HashSet<(int X, int Y)>();
        error = null;

        string[] parts = raw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length == 0)
        {
            error = "--tiles requires at least one <x_y> entry.";
            tiles = null;
            return false;
        }

        foreach (string part in parts)
        {
            string[] coords = part.Split('_');
            if (coords.Length != 2
                || !int.TryParse(coords[0], NumberStyles.None, CultureInfo.InvariantCulture, out int x)
                || !int.TryParse(coords[1], NumberStyles.None, CultureInfo.InvariantCulture, out int y)
                || (uint)x >= 64u
                || (uint)y >= 64u)
            {
                error = $"invalid tile entry '{part}' in --tiles (expected x_y with 0 <= x,y < 64).";
                tiles = null;
                return false;
            }

            tiles.Add((x, y));
        }

        return true;
    }

    private static bool TryParseAdtTileCoordinates(
        string path,
        out int tileX,
        out int tileY,
        out string mapName)
    {
        string fileName = Path.GetFileName(path);
        Match match = AdtTileCoordsRegex().Match(fileName);
        if (match.Success
            && int.TryParse(match.Groups[2].Value, NumberStyles.None, CultureInfo.InvariantCulture, out tileX)
            && int.TryParse(match.Groups[3].Value, NumberStyles.None, CultureInfo.InvariantCulture, out tileY)
            && (uint)tileX < 64u
            && (uint)tileY < 64u)
        {
            string stem = match.Groups[1].Value;
            mapName = string.IsNullOrWhiteSpace(stem) ? "map" : stem;
            return true;
        }

        tileX = 0;
        tileY = 0;
        mapName = string.Empty;
        return false;
    }

    private static void PrintUsage()
    {
        Console.WriteLine(
            "Usage: wowviewer-converter master-pm4 " +
            "(--map-dir <dir> --map <name> | --root-adt <file> [--map <name>]) " +
            "--out <dir> [--client-root <dir>] [--tiles <x_y,...>] " +
            "[--mprr-only] [--pd4] [--no-m2] [--write-provenance] [--pm4-version 1.0|3.3.5] [--release-1x]");
    }

    [GeneratedRegex(@"^(.+)_(\d+)_(\d+)\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    private sealed record ParsedOptions(
        string? MapDir,
        string? RootAdt,
        string? MapName,
        string OutDir,
        string? ClientRoot,
        HashSet<(int X, int Y)>? TileFilter,
        bool MprrOnly,
        bool GeneratePd4,
        bool NoM2,
        bool WriteProvenance,
        bool Release1x,
        string? Pm4Version);

    private sealed record CliReport(
        string MapName,
        string OutputDirectory,
        string SourceMode,
        string SourcePath,
        string? ClientRoot,
        bool MprrOnly,
        bool GeneratePd4,
        bool IncludeM2Hulls,
        bool WriteProvenance,
        bool Release1x,
        string Pm4Version,
        float WalkableNormalZ,
        float WmoWalkableNormalZ,
        int TilesMastered,
        int TilesSkipped,
        int Pd4Written,
        IReadOnlyList<CliTileSummary> Tiles,
        IReadOnlyList<string> Warnings);

    private sealed record CliTileSummary(
        int TileFileX,
        int TileFileY,
        string OutputPm4Path,
        int MprrNodeCount,
        int MsurCount,
        int MslkCount,
        int MprlCount,
        int WmoCount,
        int M2Count,
        int ProvenanceCount,
        IReadOnlyList<string> WrittenPd4Paths);
}
