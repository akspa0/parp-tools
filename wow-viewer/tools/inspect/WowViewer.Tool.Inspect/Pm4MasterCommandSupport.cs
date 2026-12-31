using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Services;

/// <summary>
/// Thin CLI wrapper for Spec 329 T011 (<c>inspect pm4 master</c>). Delegates all mastering work to
/// <see cref="Pm4MapMasteringService"/> without duplicating mastering logic.
/// </summary>
internal static partial class Pm4MasterCommandSupport
{
    private const string ReportFileName = "pm4-master-report.json";

    private static readonly JsonSerializerOptions ReportJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
    };

    public static int Run(string[] args)
    {
        if (args.Length == 0 || args.Any(static a => a is "--help" or "-h"))
        {
            PrintUsage();
            return 0;
        }

        if (!TryParseArgs(args, out ParsedOptions parsed, out string? error))
        {
            Console.Error.WriteLine($"pm4 master: {error}");
            PrintUsage();
            return 2;
        }

        Pm4MasteringVersion.Release version = parsed.Pm4Version is not null
            ? ParsePm4Version(parsed.Pm4Version)
            : parsed.Release1x
                ? Pm4MasteringVersion.Vanilla10
                : Pm4MasteringVersion.Wrath335;

        Pm4MasteringOptions options = new(
            MprrOnly: parsed.MprrOnly,
            GeneratePd4: parsed.GeneratePd4,
            IncludeM2Hulls: !parsed.NoM2,
            WalkableNormalZ: Pm4TitiPlacementMath.WalkableNormalZ,
            Version: version);

        string outDir = Path.GetFullPath(parsed.OutDir);
        Directory.CreateDirectory(outDir);

        MpqArchiveCatalog? catalog = null;
        try
        {
            if (parsed.ClientRoot is not null)
            {
                string fullClientRoot = Path.GetFullPath(parsed.ClientRoot);
                catalog = new MpqArchiveCatalog();
                catalog.LoadArchives([fullClientRoot]);
            }

            Pm4MapMasteringReport report;
            if (parsed.MapDir is not null)
            {
                string fullMapDir = Path.GetFullPath(parsed.MapDir);
                report = Pm4MapMasteringService.MasterMapDirectory(
                    mapDirectory: fullMapDir,
                    mapName: parsed.MapName,
                    outputDirectory: outDir,
                    options: options,
                    archiveCatalog: catalog,
                    tileFilter: parsed.Tiles,
                    writeProvenanceJson: parsed.WriteProvenance);
            }
            else if (parsed.RootAdt is not null)
            {
                string fullRootAdt = Path.GetFullPath(parsed.RootAdt);
                if (!TryParseAdtTileCoords(fullRootAdt, out int tileX, out int tileY))
                {
                    Console.Error.WriteLine($"pm4 master: could not parse tile coordinates from ADT filename '{Path.GetFileName(fullRootAdt)}'.");
                    return 2;
                }

                if (parsed.Tiles is not null && !parsed.Tiles.Contains((tileX, tileY)))
                {
                    report = new Pm4MapMasteringReport(
                        MapName: parsed.MapName,
                        OutputDirectory: outDir,
                        MprrOnly: options.MprrOnly,
                        TilesMastered: 0,
                        TilesSkipped: 1,
                        Pd4Written: 0,
                        Tiles: [],
                        Warnings: [$"Skipped tile ({tileX}, {tileY}) because it was excluded by --tiles."]);
                }
                else
                {
                    string outputPm4Path = Path.Combine(outDir, $"{parsed.MapName}_{tileX:D2}_{tileY:D2}.pm4");
                    string? pd4Dir = options.GeneratePd4 ? Path.Combine(outDir, "pd4") : null;
                    Pm4TileMasteringResult tile = Pm4MapMasteringService.MasterTileFromAdt(
                        rootAdtPath: fullRootAdt,
                        tileFileX: tileX,
                        tileFileY: tileY,
                        options: options,
                        outputPm4Path: outputPm4Path,
                        archiveCatalog: catalog,
                        pd4OutputDir: pd4Dir,
                        destructibles: null,
                        writeProvenanceJson: parsed.WriteProvenance);

                    report = new Pm4MapMasteringReport(
                        MapName: parsed.MapName,
                        OutputDirectory: outDir,
                        MprrOnly: options.MprrOnly,
                        TilesMastered: 1,
                        TilesSkipped: 0,
                        Pd4Written: tile.WrittenPd4Paths.Count,
                        Tiles: [tile],
                        Warnings: []);
                }
            }
            else
            {
                report = Pm4MapMasteringService.MasterMapFromArchive(
                    archiveCatalog: catalog!,
                    mapName: parsed.MapName,
                    outputDirectory: outDir,
                    options: options,
                    tileFilter: parsed.Tiles,
                    writeProvenanceJson: parsed.WriteProvenance);
            }

            string reportPath = Path.Combine(outDir, ReportFileName);
            MasterReportDto dto = BuildReportDto(report, parsed, options);
            File.WriteAllText(reportPath, JsonSerializer.Serialize(dto, ReportJsonOptions));

            Console.WriteLine($"PM4 master complete: map={report.MapName}, mastered={report.TilesMastered}, skipped={report.TilesSkipped}, pd4={report.Pd4Written}, warnings={report.Warnings.Count}");
            Console.WriteLine($"Report: {reportPath}");
            foreach (string warning in report.Warnings)
                Console.Error.WriteLine($"Warning: {warning}");

            return 0;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
        {
            Console.Error.WriteLine($"pm4 master failed: {ex.Message}");
            return 1;
        }
        finally
        {
            catalog?.Dispose();
        }
    }

    private static MasterReportDto BuildReportDto(
        Pm4MapMasteringReport report,
        ParsedOptions parsed,
        Pm4MasteringOptions options)
    {
        TileReportDto[] tiles = report.Tiles
            .Select(static t => new TileReportDto(
                t.TileFileX,
                t.TileFileY,
                t.OutputPm4Path,
                t.MprrNodeCount,
                t.MsurCount,
                t.MslkCount,
                t.MprlCount,
                t.WmoCount,
                t.M2Count,
                t.Provenance.Count,
                t.WrittenPd4Paths))
            .ToArray();

        return new MasterReportDto(
            report.MapName,
            report.OutputDirectory,
            report.MprrOnly,
            parsed.Release1x,
            FormatPm4Version(options.Version),
            options.GeneratePd4,
            options.IncludeM2Hulls,
            parsed.WriteProvenance,
            options.WalkableNormalZ,
            options.WmoWalkableNormalZ,
            report.TilesMastered,
            report.TilesSkipped,
            report.Pd4Written,
            tiles,
            report.Warnings);
    }

    private static bool TryParseArgs(string[] args, out ParsedOptions parsed, out string? error)
    {
        parsed = default!;
        error = null;

        string? mapDir = null;
        string? rootAdt = null;
        string? mapName = null;
        string? outDir = null;
        string? clientRoot = null;
        string? tilesRaw = null;
        string? pm4Version = null;
        bool mprrOnly = false;
        bool generatePd4 = false;
        bool noM2 = false;
        bool writeProvenance = false;
        bool release1x = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg.ToLowerInvariant())
            {
                case "--map-dir":
                    if (!TryReadValue(args, ref i, "--map-dir", out mapDir, out error))
                        return false;
                    break;
                case "--root-adt":
                    if (!TryReadValue(args, ref i, "--root-adt", out rootAdt, out error))
                        return false;
                    break;
                case "--map":
                    if (!TryReadValue(args, ref i, "--map", out mapName, out error))
                        return false;
                    break;
                case "--out":
                    if (!TryReadValue(args, ref i, "--out", out outDir, out error))
                        return false;
                    break;
                case "--client-root":
                    if (!TryReadValue(args, ref i, "--client-root", out clientRoot, out error))
                        return false;
                    break;
                case "--tiles":
                    if (!TryReadValue(args, ref i, "--tiles", out tilesRaw, out error))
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
                    if (!TryReadValue(args, ref i, "--pm4-version", out string versionValue, out error))
                        return false;
                    pm4Version = versionValue;
                    break;
                default:
                    error = $"unknown option '{arg}'.";
                    return false;
            }
        }

        if (pm4Version is not null && !TryParsePm4Version(pm4Version, out _, out error))
            return false;

        if (mapDir is not null && rootAdt is not null)
        {
            error = "specify either --map-dir or --root-adt, not both.";
            return false;
        }

        if (mapDir is null && rootAdt is null && (clientRoot is null || string.IsNullOrWhiteSpace(mapName)))
        {
            error = "one of --map-dir, --root-adt, or (--client-root and --map) is required.";
            return false;
        }

        if (string.IsNullOrWhiteSpace(outDir))
        {
            error = "--out is required.";
            return false;
        }

        if (mapDir is not null && !Directory.Exists(mapDir))
        {
            error = $"--map-dir directory not found: '{mapDir}'.";
            return false;
        }

        if (rootAdt is not null && !File.Exists(rootAdt))
        {
            error = $"--root-adt file not found: '{rootAdt}'.";
            return false;
        }

        if (clientRoot is not null && !Directory.Exists(clientRoot))
        {
            error = $"--client-root directory not found: '{clientRoot}'.";
            return false;
        }

        HashSet<(int X, int Y)>? tiles = null;
        if (tilesRaw is not null && !TryParseTileFilter(tilesRaw, out tiles, out error))
            return false;

        if (string.IsNullOrWhiteSpace(mapName))
        {
            mapName = mapDir is not null
                ? Path.GetFileName(Path.GetFullPath(mapDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))
                : rootAdt is not null
                    ? ExtractMapNameFromAdt(rootAdt)
                    : null;
        }

        if (string.IsNullOrWhiteSpace(mapName))
        {
            error = "--map could not be inferred; please provide --map <name>.";
            return false;
        }

        parsed = new ParsedOptions(
            mapDir,
            rootAdt,
            mapName,
            outDir,
            clientRoot,
            tiles,
            mprrOnly,
            generatePd4,
            noM2,
            writeProvenance,
            release1x,
            pm4Version);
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

    private static bool TryReadValue(string[] args, ref int index, string optionName, out string value, out string? error)
    {
        if (index + 1 >= args.Length || string.IsNullOrWhiteSpace(args[index + 1]))
        {
            value = string.Empty;
            error = $"{optionName} requires a value.";
            return false;
        }

        value = args[++index];
        error = null;
        return true;
    }

    private static bool TryParseTileFilter(string raw, out HashSet<(int X, int Y)>? tiles, out string? error)
    {
        tiles = [];
        error = null;

        string[] tokens = raw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (tokens.Length == 0)
        {
            error = "--tiles must contain at least one <x_y> entry.";
            return false;
        }

        foreach (string token in tokens)
        {
            string[] parts = token.Split('_', StringSplitOptions.TrimEntries);
            if (parts.Length != 2
                || !int.TryParse(parts[0], out int x)
                || !int.TryParse(parts[1], out int y)
                || (uint)x >= 64u
                || (uint)y >= 64u)
            {
                error = $"invalid --tiles entry '{token}'; expected <x_y> with coordinates 0..63.";
                tiles = null;
                return false;
            }

            tiles.Add((x, y));
        }

        return true;
    }

    private static bool TryParseAdtTileCoords(string path, out int tileX, out int tileY)
    {
        Match match = AdtTileCoordsRegex().Match(Path.GetFileName(path));
        if (match.Success
            && int.TryParse(match.Groups[1].Value, out tileX)
            && int.TryParse(match.Groups[2].Value, out tileY)
            && (uint)tileX < 64u
            && (uint)tileY < 64u)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static string ExtractMapNameFromAdt(string rootAdtPath)
    {
        string fileName = Path.GetFileName(rootAdtPath);
        Match match = AdtTileCoordsRegex().Match(fileName);
        return match.Success ? fileName[..match.Index] : Path.GetFileNameWithoutExtension(fileName);
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: inspect pm4 master (--map-dir <dir> | --root-adt <file>) --out <dir> [--map <name>] [--client-root <dir>] [--tiles <x_y,...>] [--mprr-only] [--pd4] [--no-m2] [--write-provenance] [--pm4-version 1.0|3.3.5] [--release-1x]");
    }

    [GeneratedRegex(@"_(\d+)_(\d+)\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    private sealed record ParsedOptions(
        string? MapDir,
        string? RootAdt,
        string MapName,
        string OutDir,
        string? ClientRoot,
        HashSet<(int X, int Y)>? Tiles,
        bool MprrOnly,
        bool GeneratePd4,
        bool NoM2,
        bool WriteProvenance,
        bool Release1x,
        string? Pm4Version);

    private sealed record TileReportDto(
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

    private sealed record MasterReportDto(
        string MapName,
        string OutputDirectory,
        bool MprrOnly,
        bool Release1x,
        string Pm4Version,
        bool GeneratePd4,
        bool IncludeM2Hulls,
        bool WriteProvenance,
        float WalkableNormalZ,
        float WmoWalkableNormalZ,
        int TilesMastered,
        int TilesSkipped,
        int Pd4Written,
        IReadOnlyList<TileReportDto> Tiles,
        IReadOnlyList<string> Warnings);
}
