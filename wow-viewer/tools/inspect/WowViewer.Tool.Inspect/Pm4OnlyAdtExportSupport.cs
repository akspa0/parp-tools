using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Thin CLI wrapper for Epic 311 Slice F (PM4-only ADT coverage). All policy lives in
/// <see cref="Pm4OnlyAdtCoverageExporter"/> (which reuses <see cref="Pm4AdtTerrainExporter"/> and
/// <see cref="MccvMinimapBaker"/>); this file only parses arguments and prints results.
/// </summary>
internal static class Pm4OnlyAdtExportSupport
{
    public static void Run(string[] args)
    {
        string? pm4Src = null, baseDir = null, output = null, minimapDir = null, wdl = null;
        string? museumDir = null;
        string map = "development";
        bool writeWdt = false, mccvSharpen = false, museumMccv = false;
        var bakeTiles = new List<string>();

        // args[0] is the subcommand name ("export-pm4-only-adts"); options start at 1.
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--bake-minimap": minimapDir = Next(args, ref i); break;
                case "--museum-textures": museumDir = Next(args, ref i); break;
                case "--museum-mccv": museumMccv = true; break;
                case "--mccv-sharpen": mccvSharpen = true; break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--wdt": writeWdt = true; break;
                case "--bake-tiles":
                    // Consume tile ids until the next option.
                    while (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                    {
                        i++;
                        if (!string.IsNullOrWhiteSpace(args[i])) bakeTiles.Add(args[i]);
                    }
                    break;
                default:
                    Console.Error.WriteLine($"export-pm4-only-adts: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(pm4Src) || string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("export-pm4-only-adts: --pm4-src, --base and --out are required.");
            Console.Error.WriteLine("  usage: export-pm4-only-adts --pm4-src <dir> --base <dir> --out <dir> [--map development]");
            Console.Error.WriteLine("         [--bake-minimap <dir>] [--bake-tiles x_y ...] [--wdl <file>] [--wdt]");
            Console.Error.WriteLine("         [--museum-textures <dir>] [--museum-mccv] [--mccv-sharpen]");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            var exporter = new Pm4OnlyAdtCoverageExporter();
            Pm4OnlyCoverageResult r = exporter.Export(
                pm4Src!, baseDir!, output!, map,
                minimapDirectory: minimapDir,
                bakeTileFilter: bakeTiles.Count > 0 ? bakeTiles : null,
                wdlPath: wdl,
                writeWdt: writeWdt,
                museumAdtDirectory: museumDir,
                mccvFilter: mccvSharpen ? MccvBakeFilters.MuseumStyle : null,
                copyMuseumMccv: museumMccv);

            Console.WriteLine($"pm4 tiles: {r.Pm4Tiles}  base-covered: {r.BaseCoveredTiles}  generated: {r.GeneratedTiles}");
            Console.WriteLine($"baked: {r.BakedTiles}  texture-overlay: {r.TextureOverlayTiles}  missing minimap PNGs: {r.MissingMinimapTileIds.Count}");
            if (r.WdtPath is not null)
                Console.WriteLine($"WDT: {r.WdtPath} (tiles declared: {r.WdtTileCount})");
            Console.WriteLine($"Manifest: {r.ManifestPath}");
            foreach (string tile in r.BakedTileIds)
                Console.WriteLine($"  baked: {tile}");
            foreach (string tile in r.MissingMinimapTileIds)
                Console.WriteLine($"  no minimap PNG (no MCCV, not fabricated): {tile}");
            foreach (string warning in r.Warnings)
                Console.WriteLine($"  warning: {warning}");
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                       or ArgumentException or DirectoryNotFoundException
                                       or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"export-pm4-only-adts failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static string? Next(string[] args, ref int i)
        => i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal) ? args[++i] : null;
}
