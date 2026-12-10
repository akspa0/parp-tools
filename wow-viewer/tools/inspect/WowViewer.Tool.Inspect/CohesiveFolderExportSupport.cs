using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T028 CLI for <c>export-unified-map</c>. All policy lives in
/// <see cref="CohesiveFolderExporter"/>; this file only parses arguments and prints results.
/// Every path is a runtime argument and all writes stay under <c>--out</c>.
/// </summary>
public static class CohesiveFolderExportSupport
{
    /// <summary>Parsed, validated command line. Exposed so the parser can be tested without touching
    /// <see cref="Environment.ExitCode"/> or the console.</summary>
    public sealed record CohesiveFolderExportArguments(
        string MergedDirectory,
        string BaseDirectory,
        string OutputDirectory,
        string Map,
        string? WdlPath,
        string? WdtPath,
        string? AssetsDirectory,
        IReadOnlyList<string> Tiles);

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Any(static arg => arg is "--help" or "-h"))
        {
            ShowUsage();
            return;
        }

        if (!TryParse(args, out CohesiveFolderExportArguments parsed, out string? error))
        {
            Console.Error.WriteLine(error);
            ShowUsage();
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            var options = new CohesiveFolderExportOptions(
                parsed.MergedDirectory,
                parsed.BaseDirectory,
                parsed.OutputDirectory,
                parsed.Map,
                parsed.WdlPath,
                parsed.WdtPath,
                parsed.AssetsDirectory,
                parsed.Tiles.Count > 0 ? parsed.Tiles : null);

            CohesiveFolderExportResult result = new CohesiveFolderExporter().Export(options);
            Console.WriteLine($"export-unified-map: adtFiles={result.AdtCount} "
                              + $"wdtTileCount={result.WdtTileCount} wdlCopied={result.WdlCopied} "
                              + $"assetFiles={result.AssetCount} warnings={result.Warnings.Count} "
                              + $"manifest={result.ManifestPath}");
            foreach (string warning in result.Warnings)
                Console.WriteLine($"warning: {warning}");
            Environment.ExitCode = 0;
        }
        catch (Exception ex) when (ex is IOException
                                   or UnauthorizedAccessException
                                   or InvalidDataException
                                   or ArgumentException
                                   or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"export-unified-map: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    /// <summary>
    /// Parses the command line. A leading non-option token (the command name, when the array comes
    /// from a dispatcher that keeps it) is ignored; all other tokens must be known options.
    /// </summary>
    public static bool TryParse(string[] args, out CohesiveFolderExportArguments parsed, out string? error)
    {
        parsed = null!;
        error = null;

        string? merged = null, baseDir = null, output = null, map = null;
        string? wdl = null, wdt = null, assets = null;
        var tiles = new List<string>();

        int start = args.Length > 0 && !args[0].StartsWith('-') ? 1 : 0;
        for (int i = start; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--merged": merged = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--wdt": wdt = Next(args, ref i); break;
                case "--assets": assets = Next(args, ref i); break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile))
                        tiles.Add(tile);
                    break;
                default:
                    error = $"export-unified-map: unknown option {args[i]}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(merged) || string.IsNullOrWhiteSpace(baseDir)
            || string.IsNullOrWhiteSpace(output) || string.IsNullOrWhiteSpace(map))
        {
            error = "export-unified-map: --merged, --base, --out and --map are required.";
            return false;
        }

        parsed = new CohesiveFolderExportArguments(merged!, baseDir!, output!, map!, wdl, wdt, assets, tiles);
        return true;
    }

    private static void ShowUsage()
    {
        Console.Error.WriteLine("Usage: inspect export-unified-map --merged <dir> --base <dir> --out <dir> --map <name> [--wdl <file>] [--wdt <file>] [--assets <dir>] [--tile <x_y> ...]");
        Console.Error.WriteLine("  --merged is the unified-merge output root; --base supplies the WDL when --wdl is absent.");
        Console.Error.WriteLine("  --wdl and --wdt are optional verbatim overrides; without --wdt the WDT is generated from the ADT tile union.");
        Console.Error.WriteLine("  --assets optionally copies .blp/.m2/.mdx/.wmo files; terrain BLPs are otherwise resolved from the client archive.");
        Console.Error.WriteLine("  --tile is repeatable; all writes stay under --out.");
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
