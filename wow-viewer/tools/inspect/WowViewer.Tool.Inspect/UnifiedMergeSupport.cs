using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T024 CLI for the unified merge. <c>--propose</c> drives
/// <see cref="ThreeWayMergeEngine.ProposeUnified"/> and writes only review JSON under <c>--out</c>;
/// <c>--apply</c> drives <see cref="UnifiedMergeService.Apply"/> and writes only accepted review
/// items as ADTs under <c>--out</c>. Every path is a runtime argument; there are no source defaults
/// for client roots or output locations.
/// </summary>
public static class UnifiedMergeSupport
{
    /// <summary>Parsed, validated command line. Exposed so the parser can be tested without touching
    /// <see cref="Environment.ExitCode"/> or the console.</summary>
    public sealed record UnifiedMergeArguments(
        bool Propose,
        bool Apply,
        string TerrainManifest,
        string FieldManifest,
        string Candidates,
        string BaseDirectory,
        string OutputDirectory,
        string Map,
        string? Pm4Directory,
        string? MinimapDirectory,
        string? MuseumDirectory,
        string? ProposalsDirectory,
        IReadOnlyList<string> Tiles);

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Any(static arg => arg is "--help" or "-h"))
        {
            ShowUsage();
            return;
        }

        if (!TryParse(args, out UnifiedMergeArguments parsed, out string? error))
        {
            Console.Error.WriteLine(error);
            ShowUsage();
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            bool ok = parsed.Propose ? RunPropose(parsed) : RunApply(parsed);
            Environment.ExitCode = ok ? 0 : 1;
        }
        catch (Exception ex) when (ex is IOException
                                   or UnauthorizedAccessException
                                   or InvalidDataException
                                   or ArgumentException
                                   or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"merge-unified: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    /// <summary>
    /// Parses the command line. A leading non-option token (the command name, when the array comes
    /// from a dispatcher that keeps it) is ignored; all other tokens must be known options.
    /// </summary>
    public static bool TryParse(string[] args, out UnifiedMergeArguments parsed, out string? error)
    {
        parsed = null!;
        error = null;

        bool propose = false, apply = false;
        string? terrain = null, field = null, candidates = null, baseDir = null, output = null, map = null;
        string? pm4 = null, minimap = null, museum = null, proposals = null;
        var tiles = new List<string>();

        int start = args.Length > 0 && !args[0].StartsWith('-') ? 1 : 0;
        for (int i = start; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--propose": propose = true; break;
                case "--apply": apply = true; break;
                case "--terrain-manifest": terrain = Next(args, ref i); break;
                case "--field-manifest": field = Next(args, ref i); break;
                case "--candidates": candidates = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--pm4": pm4 = Next(args, ref i); break;
                case "--minimap": minimap = Next(args, ref i); break;
                case "--museum": museum = Next(args, ref i); break;
                case "--proposals": proposals = Next(args, ref i); break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile))
                        tiles.Add(tile);
                    break;
                default:
                    error = $"merge-unified: unknown option {args[i]}";
                    return false;
            }
        }

        if (propose == apply)
        {
            error = "merge-unified: exactly one of --propose or --apply is required.";
            return false;
        }

        if (string.IsNullOrWhiteSpace(terrain) || string.IsNullOrWhiteSpace(field)
            || string.IsNullOrWhiteSpace(candidates) || string.IsNullOrWhiteSpace(baseDir)
            || string.IsNullOrWhiteSpace(output) || string.IsNullOrWhiteSpace(map))
        {
            error = "merge-unified: --terrain-manifest, --field-manifest, --candidates, --base, --out and --map are required.";
            return false;
        }

        parsed = new UnifiedMergeArguments(
            propose, apply, terrain!, field!, candidates!, baseDir!, output!, map!,
            pm4, minimap, museum, proposals, tiles);
        return true;
    }

    private static bool RunPropose(UnifiedMergeArguments arguments)
    {
        var options = new UnifiedProposeOptions(
            arguments.TerrainManifest,
            arguments.FieldManifest,
            arguments.BaseDirectory,
            arguments.OutputDirectory,
            arguments.Map,
            arguments.Tiles.Count > 0 ? arguments.Tiles : null);

        ThreeWayProposeResult result = ThreeWayMergeEngine.ProposeUnified(options);
        Console.WriteLine($"merge-unified propose: reviewFiles={result.ReviewFilesWritten} "
                          + $"adtFiles={result.AdtFilesWritten} tiles={result.Tiles.Count} "
                          + $"warnings={result.Warnings.Count}");
        PrintWarnings(result.Warnings);

        if (result.AdtFilesWritten != 0)
        {
            Console.Error.WriteLine("merge-unified: propose wrote ADTs; the contract requires zero.");
            return false;
        }
        return true;
    }

    private static bool RunApply(UnifiedMergeArguments arguments)
    {
        string proposalsDirectory = arguments.ProposalsDirectory ?? arguments.OutputDirectory;
        if (arguments.Tiles.Count > 0)
            proposalsDirectory = StageFilteredProposals(proposalsDirectory, arguments.OutputDirectory, arguments.Tiles);

        var options = new UnifiedApplyOptions(
            proposalsDirectory,
            arguments.BaseDirectory,
            arguments.OutputDirectory,
            arguments.Map,
            arguments.TerrainManifest,
            arguments.FieldManifest,
            arguments.Candidates,
            arguments.Pm4Directory,
            arguments.MinimapDirectory,
            arguments.MuseumDirectory);

        UnifiedApplyResult result = UnifiedMergeService.Apply(options);
        Console.WriteLine($"merge-unified apply: accepted={result.ProposalsAccepted} "
                          + $"skipped={result.ProposalsSkipped} written={result.AdtFilesWritten} "
                          + $"tiles={result.TilesApplied} warnings={result.Warnings.Count}");
        foreach (UnifiedFieldWinner winner in result.Winners)
        {
            Console.WriteLine($"winner: tile={winner.Tile} field={winner.Field} source={winner.Source} "
                              + $"decision={winner.Decision} before={winner.BeforeSha256 ?? "n/a"} "
                              + $"after={winner.AfterSha256 ?? "n/a"}");
        }
        PrintWarnings(result.Warnings);

        IReadOnlyList<string> violations = result.StructuralViolations ?? [];
        foreach (string violation in violations)
            Console.Error.WriteLine($"G3s FAIL: {violation}");
        Console.WriteLine($"G3s VERDICT: {(violations.Count == 0 ? "PASS" : "FAIL")} "
                          + $"tilesChecked={result.TilesApplied} violations={violations.Count}");
        return violations.Count == 0;
    }

    /// <summary>
    /// The landed <see cref="UnifiedApplyOptions"/> has no tile filter, so an apply-time
    /// <c>--tile</c> is honoured by staging only the named review files under <c>--out</c>.
    /// </summary>
    private static string StageFilteredProposals(string source, string output, IReadOnlyList<string> tiles)
    {
        string staged = Path.Combine(output, ".unified-proposals-filtered");
        Directory.CreateDirectory(staged);
        foreach (string previous in Directory.EnumerateFiles(staged, "*.json", SearchOption.TopDirectoryOnly))
            File.Delete(previous);

        var wanted = new HashSet<string>(tiles, StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(source, "*.json", SearchOption.TopDirectoryOnly))
        {
            if (wanted.Contains(Path.GetFileNameWithoutExtension(path)))
                File.Copy(path, Path.Combine(staged, Path.GetFileName(path)), overwrite: true);
        }
        return staged;
    }

    private static void PrintWarnings(IReadOnlyList<string> warnings)
    {
        foreach (string warning in warnings)
            Console.WriteLine($"warning: {warning}");
    }

    private static void ShowUsage()
    {
        Console.Error.WriteLine("Usage: inspect merge-unified --propose --terrain-manifest <json> --field-manifest <json> --candidates <dir> --base <dir> --out <dir> --map <name> [--tile <x_y> ...]");
        Console.Error.WriteLine("       inspect merge-unified --apply --terrain-manifest <json> --field-manifest <json> --candidates <dir> --base <dir> --out <dir> --map <name> [--proposals <dir>] [--pm4 <dir>] [--minimap <dir>] [--tile <x_y> ...]");
        Console.Error.WriteLine("  --propose and --apply are mutually exclusive; exactly one is required.");
        Console.Error.WriteLine("  --proposals defaults to --out; only decision:accept review items may produce ADTs.");
        Console.Error.WriteLine("  --tile filters propose review files and, for apply, which review files are read.");
        Console.Error.WriteLine("  --pm4 and --minimap are apply-only; all paths are runtime arguments and writes stay under --out.");
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
