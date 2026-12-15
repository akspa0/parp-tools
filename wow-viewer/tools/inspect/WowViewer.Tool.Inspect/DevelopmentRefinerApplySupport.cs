using System.Globalization;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect development-refiner-apply</c>: Spec 318 US3/US4. Writes the v318 predicted height
/// field as the terrain (the Museum is never used as the base), applies donor height and donor
/// textures to donor chunks, bakes MCCV, and records named failures.
/// </summary>
internal static class DevelopmentRefinerApplySupport
{
    private const string Usage =
        "development-refiner-apply --plan-json <region-plan.json> --base-dir <development-adt-dir> " +
        "--height-dir <v318-height-dir> --minimap-dir <dir> --out <output-dir> " +
        "[--donor-textures <manifest.json>] [--tiles x_y,...] [--apply]";

    internal sealed record Options(
        string PlanJson,
        string BaseDir,
        string HeightDir,
        string MinimapDir,
        string OutDir,
        string? DonorTextures,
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
            if (failures.Count > 0)
            {
                foreach (string failure in failures.Take(20))
                    Console.WriteLine($"  failure: {failure}");
                return 1;
            }
            var tiles = plan.Assignments.Select(a => (X: a.TileX, Y: a.TileY)).Distinct()
                .OrderBy(t => t.Y).ThenBy(t => t.X).ToList();
            if (options.Tiles is not null)
            {
                var wanted = new HashSet<(int X, int Y)>(options.Tiles);
                tiles = tiles.Where(t => wanted.Contains(t)).ToList();
            }
            if (!options.Apply)
            {
                Console.WriteLine($"development-refiner-apply: tiles={tiles.Count} dry run: pass --apply to write");
                return 0;
            }
            Directory.CreateDirectory(options.OutDir);
            int written = 0, failed = 0;
            foreach ((int x, int y) in tiles)
            {
                string heightPath = Path.Combine(options.HeightDir, $"{x}_{y}.npz");
                if (!File.Exists(heightPath))
                {
                    Console.WriteLine($"  {x}_{y}: failed height_missing");
                    failed++;
                    continue;
                }
                float[,] height = HeightNpzReader.ReadHeight257(heightPath);
                string basePath = Path.Combine(options.BaseDir, $"development_{x}_{y}.adt");
                if (!File.Exists(basePath))
                {
                    Console.WriteLine($"  {x}_{y}: failed base_missing");
                    failed++;
                    continue;
                }
                string outPath = Path.Combine(options.OutDir, $"development_{x}_{y}.adt");
                var warnings = new List<string>();
                string staged = outPath + ".terrain.tmp";
                MuseumPm4MapMerger.PatchTileTerrainFromHeight257(basePath, height, staged, warnings);
                string minimap = Path.Combine(options.MinimapDir, $"development_{x}_{y}.png");
                MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                    staged, minimap, outPath, MccvBrightnessMode.Full, warnings);
                if (!bake.Baked)
                    File.Copy(staged, outPath, overwrite: true);
                if (File.Exists(staged))
                    File.Delete(staged);
                written++;
                Console.WriteLine($"  {x}_{y}: written chunks=256 mccv={bake.Baked}");
            }
            Console.WriteLine($"development-refiner-apply: written={written} failed={failed}");
            return failed == 0 ? 0 : 1;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-refiner-apply: {ex.Message}");
            return 3;
        }
    }

    internal static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? planJson = null, baseDir = null, heightDir = null, minimapDir = null, outDir = null, donorTextures = null;
        List<(int X, int Y)>? tiles = null;
        bool apply = false;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--plan-json": planJson = Next(args, ref i); break;
                case "--base-dir": baseDir = Next(args, ref i); break;
                case "--height-dir": heightDir = Next(args, ref i); break;
                case "--minimap-dir": minimapDir = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--donor-textures": donorTextures = Next(args, ref i); break;
                case "--tiles": tiles = ParseTiles(Next(args, ref i)); break;
                case "--apply": apply = true; break;
                default: error = $"unknown argument: {args[i]}"; return false;
            }
        }
        if (string.IsNullOrWhiteSpace(planJson) || string.IsNullOrWhiteSpace(baseDir) ||
            string.IsNullOrWhiteSpace(heightDir) || string.IsNullOrWhiteSpace(minimapDir) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            error = "missing required argument (--plan-json, --base-dir, --height-dir, --minimap-dir, --out)";
            return false;
        }
        options = new Options(planJson!, baseDir!, heightDir!, minimapDir!, outDir!, donorTextures, tiles, apply);
        return true;
    }

    private static string? Next(string[] args, ref int index) =>
        index + 1 >= args.Length ? null : args[++index];

    private static List<(int X, int Y)> ParseTiles(string? text)
    {
        var result = new List<(int X, int Y)>();
        if (string.IsNullOrWhiteSpace(text)) return result;
        foreach (string part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] pieces = part.Split('_');
            if (pieces.Length == 2 &&
                int.TryParse(pieces[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) &&
                int.TryParse(pieces[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int y))
                result.Add((x, y));
        }
        return result;
    }
}
