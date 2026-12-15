using System.Globalization;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect development-merge</c>: Spec 317 Amendment A6. Merges the A5 Museum-anchored terrain
/// output with the objects (base + Museum placements), the PM4 data (MPRL/MPRR, MH2O liquid, PM4
/// files copied alongside) and the WL* liquid files, and verifies the low-res data (WDL 17x17,
/// PM4 MPRR 512 grid, minimap 256x256, MCCV 256 chunks).
/// </summary>
internal static class DevelopmentMergeSupport
{
    private const string Usage =
        "development-merge --rebuilt-dir <adt-dir> --museum-dir <adt-dir> --pm4-dir <map-dir> " +
        "--out <output-dir> [--map development] [--minimap-dir <dir>] [--manifest <manifest.parquet>] " +
        "[--tiles x_y,...] [--no-pm4-copy] [--no-wl-copy]";

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out MinimapMergeOptions? options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            MinimapMergeResult result = MinimapMergeService.MergeDirectory(options!);
            Console.WriteLine(
                $"development-merge: tiles={result.TilesMerged} failed={result.TilesFailed} " +
                $"pm4_copied={result.Pm4FilesCopied} wl_copied={result.WlFilesCopied} " +
                $"model_placements={result.TotalModelPlacements} " +
                $"world_model_placements={result.TotalWorldModelPlacements} " +
                $"pm4_mprl={result.TotalPm4Mprl} pm4_mprr={result.TotalPm4Mprr}");
            foreach (MinimapMergeTileResult tile in result.Tiles.Where(static t => t.Failures.Count > 0).Take(20))
                Console.WriteLine($"  {tile.TileX}_{tile.TileY}: {string.Join(", ", tile.Failures)}");
            foreach (string warning in result.Warnings.Take(10))
                Console.WriteLine($"  warn: {warning}");
            return result.TilesFailed == 0 ? 0 : 1;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-merge: {ex.Message}");
            Console.Error.WriteLine(ex.StackTrace);
            return 3;
        }
    }

    private static bool TryParseArgs(string[] args, out MinimapMergeOptions? options, out string? error)
    {
        options = null;
        error = null;
        string? rebuiltDir = null, museumDir = null, pm4Dir = null, outDir = null, minimapDir = null;
        string? manifest = null;
        string map = "development";
        List<(int X, int Y)>? tiles = null;
        bool copyPm4 = true, copyWl = true;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--rebuilt-dir":
                    rebuiltDir = Next(args, ref i);
                    break;
                case "--museum-dir":
                    museumDir = Next(args, ref i);
                    break;
                case "--pm4-dir":
                    pm4Dir = Next(args, ref i);
                    break;
                case "--out":
                    outDir = Next(args, ref i);
                    break;
                case "--map":
                    map = Next(args, ref i) ?? map;
                    break;
                case "--minimap-dir":
                    minimapDir = Next(args, ref i);
                    break;
                case "--manifest":
                    manifest = Next(args, ref i);
                    break;
                case "--tiles":
                    tiles = ParseTiles(Next(args, ref i));
                    break;
                case "--no-pm4-copy":
                    copyPm4 = false;
                    break;
                case "--no-wl-copy":
                    copyWl = false;
                    break;
                default:
                    error = $"unknown argument: {args[i]}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(rebuiltDir) || string.IsNullOrWhiteSpace(museumDir) ||
            string.IsNullOrWhiteSpace(pm4Dir) || string.IsNullOrWhiteSpace(outDir))
        {
            error = "missing required argument (--rebuilt-dir, --museum-dir, --pm4-dir, --out)";
            return false;
        }

        options = new MinimapMergeOptions(
            rebuiltDir!, museumDir!, pm4Dir!, outDir!, map, minimapDir, manifest, tiles, copyPm4, copyWl);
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
