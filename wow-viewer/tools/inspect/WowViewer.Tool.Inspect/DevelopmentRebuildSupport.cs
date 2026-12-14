using System.Globalization;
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
        "--minimap-dir <dir> --out <output-dir> [--manifest <manifest.parquet>] " +
        "[--tiles x_y,...] [--apply]";

    internal sealed record Options(
        string PlanJson,
        string BaseDir,
        string MinimapDir,
        string OutDir,
        string? Manifest,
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

            var writeOptions = new RebuildWriteOptions(
                options.BaseDir, options.MinimapDir, options.OutDir, options.Manifest);
            int written = 0;
            foreach ((int x, int y) in tiles)
            {
                TileWriteResult result = ContiguousRegionWriter.WriteTile(plan, x, y, writeOptions);
                written++;
                Console.WriteLine(
                    $"  {x}_{y}: {result.Action} chunks={result.ChunksWritten} " +
                    $"missing={result.MissingChunks} mccv={result.Mccv}");
            }

            Console.WriteLine($"development-rebuild: written={written}");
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

    internal static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? planJson = null;
        string? baseDir = null;
        string? minimapDir = null;
        string? outDir = null;
        string? manifest = null;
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

        options = new Options(planJson!, baseDir!, minimapDir!, outDir!, manifest, tiles, apply);
        return true;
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
