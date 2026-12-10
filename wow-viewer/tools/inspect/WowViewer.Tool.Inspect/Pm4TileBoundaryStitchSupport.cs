using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>Thin CLI wrapper for the Slice H across-tile MCVT stitcher. Dry-run by default.</summary>
public static class Pm4TileBoundaryStitchSupport
{
    public static void Run(string[] args)
    {
        string? dir = null, map = "development", manifest = null;
        bool apply = false;

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dir": dir = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--manifest": manifest = Next(args, ref i); break;
                case "--apply": apply = true; break;
                default:
                    Console.Error.WriteLine($"stitch-tile-boundaries: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(dir) || string.IsNullOrWhiteSpace(manifest))
        {
            Console.Error.WriteLine("stitch-tile-boundaries: --dir and --manifest are required.");
            Console.Error.WriteLine("  usage: inspect pm4-investigation stitch-tile-boundaries --dir <adt-dir> --map <name> --manifest <json> [--apply]");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            HashSet<string> generated = LoadGeneratedTileIds(manifest!);
            Pm4TileBoundaryStitchResult result =
                Pm4TileBoundaryStitcher.StitchDirectory(dir!, map!, generated, apply);

            Console.WriteLine($"Tile-boundary stitch ({(apply ? "APPLIED" : "DRY RUN")}): " +
                              $"dir={result.TilesLoaded} tiles map={map} generated={result.GeneratedTiles} " +
                              $"manifestGenerated={generated.Count}");
            Console.WriteLine($"Edges stitched={result.EdgesStitched} corners stitched={result.CornersStitched} " +
                              $"vertices changed={result.VerticesChanged}");
            foreach (string warning in result.Warnings.Take(10))
                Console.WriteLine($"WARN {warning}");
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"stitch-tile-boundaries failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static HashSet<string> LoadGeneratedTileIds(string manifestPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var ids = new HashSet<string>(StringComparer.Ordinal);
        if (doc.RootElement.TryGetProperty("tiles", out JsonElement tiles) &&
            tiles.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement tile in tiles.EnumerateArray())
            {
                string? id = null;
                if (tile.TryGetProperty("Tile", out JsonElement property) ||
                    tile.TryGetProperty("tile", out property))
                    id = property.GetString();
                if (!string.IsNullOrWhiteSpace(id))
                    ids.Add(id!);
            }
        }
        return ids;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
