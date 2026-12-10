using System.Globalization;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>Thin CLI wrapper for the Slice H ADT edge-continuity verifier.</summary>
public static class Pm4AdtEdgeContinuitySupport
{
    public static void Run(string[] args)
    {
        string? dir = null, map = "development", manifest = null;
        double tolerance = 0.01;

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dir": dir = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--manifest": manifest = Next(args, ref i); break;
                case "--tolerance":
                    string? value = Next(args, ref i);
                    if (value is not null &&
                        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
                        tolerance = parsed;
                    break;
                default:
                    Console.Error.WriteLine($"verify-adt-edge-continuity: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(dir) || string.IsNullOrWhiteSpace(manifest))
        {
            Console.Error.WriteLine("verify-adt-edge-continuity: --dir and --manifest are required.");
            Console.Error.WriteLine("  usage: inspect pm4-investigation verify-adt-edge-continuity --dir <adt-dir> --map <name> --manifest <json> [--tolerance <yd>]");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            HashSet<string> generated = LoadGeneratedTileIds(manifest!);
            Pm4AdtEdgeContinuityReport report =
                Pm4AdtEdgeContinuityVerifier.Verify(dir!, map!, generated, tolerance);

            Console.WriteLine($"ADT edge continuity: dir={report.Directory} map={report.MapName} " +
                              $"generated={report.GeneratedTiles} tolerance={report.Tolerance.ToString("F4", CultureInfo.InvariantCulture)}");
            Print("Within-tile X", report.WithinXTotal);
            Print("Within-tile Y", report.WithinYTotal);
            Print("Across-tile  ", report.AcrossTotal);
            Console.WriteLine($"Tiles: passed={report.TilesPassed} failed={report.TilesFailed} " +
                              $"loaded={report.TilesLoaded} manifestGenerated={generated.Count}");

            foreach (Pm4TileEdgeContinuity tile in report.Tiles.Where(static t => !t.Passed).Take(20))
                Console.WriteLine($"FAIL {tile.TileId}: X(exact={tile.WithinX.Exact}/{tile.WithinX.Edges}, max={tile.WithinX.MaxAbsDz:F6}) " +
                                  $"Y(exact={tile.WithinY.Exact}/{tile.WithinY.Edges}, max={tile.WithinY.MaxAbsDz:F6}) " +
                                  $"Across(exact={tile.Across.Exact}/{tile.Across.Edges}, max={tile.Across.MaxAbsDz:F6}, worst={tile.Across.WorstEdge})");

            foreach (string warning in report.Warnings.Take(10))
                Console.WriteLine($"WARN {warning}");

            if (report.TilesFailed > 0)
                Environment.ExitCode = 1;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"verify-adt-edge-continuity failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static void Print(string label, Pm4EdgeAxisCounts counts)
        => Console.WriteLine($"{label}: edges={counts.Edges} exact={counts.Exact} " +
                             $"max|dZ|={counts.MaxAbsDz.ToString("F6", CultureInfo.InvariantCulture)} " +
                             $"failMax|dZ|={counts.MaxFailDz.ToString("F6", CultureInfo.InvariantCulture)}");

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
