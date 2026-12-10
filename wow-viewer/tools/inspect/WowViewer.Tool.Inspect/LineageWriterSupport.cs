using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T029 CLI for the per-tile/per-field lineage writer. Drives
/// <see cref="PerFieldLineageWriter.Write"/> and writes the lineage JSON plus its companion
/// <c>.atlas.json</c> under <c>--out</c>. Every path is a runtime argument; there are no source
/// defaults for client roots or output locations.
/// </summary>
public static class LineageWriterSupport
{
    /// <summary>Parsed, validated command line. Exposed so the parser can be tested without touching
    /// <see cref="Environment.ExitCode"/> or the console.</summary>
    public sealed record LineageWriterArguments(
        string TerrainManifest,
        string FieldManifest,
        string ReviewsDirectory,
        string MergedDirectory,
        string BaseDirectory,
        string OutputPath,
        string Map,
        IReadOnlyList<string> Tiles);

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Any(static arg => arg is "--help" or "-h"))
        {
            ShowUsage();
            return;
        }

        if (!TryParse(args, out LineageWriterArguments parsed, out string? error))
        {
            Console.Error.WriteLine(error);
            ShowUsage();
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            var options = new LineageWriteOptions(
                parsed.TerrainManifest,
                parsed.FieldManifest,
                parsed.ReviewsDirectory,
                parsed.MergedDirectory,
                parsed.BaseDirectory,
                parsed.OutputPath,
                parsed.Map,
                parsed.Tiles.Count > 0 ? parsed.Tiles : null);

            LineageWriteResult result = PerFieldLineageWriter.Write(options);
            Console.WriteLine($"write-lineage: tiles={result.Tiles} rows={result.Rows} "
                              + $"sources={FormatCounts(result.BySource)} "
                              + $"decisions={FormatCounts(result.ByDecision)} "
                              + $"gates={FormatCounts(result.ByGate)} "
                              + $"warnings={result.Warnings.Count}");
            Console.WriteLine($"write-lineage: output={result.OutputPath}");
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
            Console.Error.WriteLine($"write-lineage: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    /// <summary>
    /// Parses the command line. A leading non-option token (the command name, when the array comes
    /// from a dispatcher that keeps it) is ignored; all other tokens must be known options.
    /// </summary>
    public static bool TryParse(string[] args, out LineageWriterArguments parsed, out string? error)
    {
        parsed = null!;
        error = null;

        string? terrain = null, field = null, reviews = null, merged = null, baseDir = null, output = null, map = null;
        var tiles = new List<string>();

        int start = args.Length > 0 && !args[0].StartsWith('-') ? 1 : 0;
        for (int i = start; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--terrain-manifest": terrain = Next(args, ref i); break;
                case "--field-manifest": field = Next(args, ref i); break;
                case "--reviews": reviews = Next(args, ref i); break;
                case "--merged": merged = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile))
                        tiles.Add(tile);
                    break;
                default:
                    error = $"write-lineage: unknown option {args[i]}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(terrain) || string.IsNullOrWhiteSpace(field)
            || string.IsNullOrWhiteSpace(reviews) || string.IsNullOrWhiteSpace(merged)
            || string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output)
            || string.IsNullOrWhiteSpace(map))
        {
            error = "write-lineage: --terrain-manifest, --field-manifest, --reviews, --merged, --base, --out and --map are required.";
            return false;
        }

        parsed = new LineageWriterArguments(
            terrain!, field!, reviews!, merged!, baseDir!, output!, map!, tiles);
        return true;
    }

    private static string FormatCounts(IReadOnlyDictionary<string, int> counts)
        => string.Join(",", counts.OrderBy(kv => kv.Key, StringComparer.Ordinal)
            .Select(kv => $"{kv.Key}={kv.Value}"));

    private static void ShowUsage()
    {
        Console.Error.WriteLine("Usage: inspect write-lineage --terrain-manifest <json> --field-manifest <json> --reviews <dir> --merged <dir> --base <dir> --out <json> --map <name> [--tile <x_y> ...]");
        Console.Error.WriteLine("  --reviews is the accepted-subset review directory (decision:accept on winning fields).");
        Console.Error.WriteLine("  --merged is the merged-final ADT root; --base is the original_development ADT root.");
        Console.Error.WriteLine("  --out is the lineage JSON path; a companion <out>.atlas.json is written alongside it.");
        Console.Error.WriteLine("  --tile filters which review files are read; all paths are runtime arguments.");
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}