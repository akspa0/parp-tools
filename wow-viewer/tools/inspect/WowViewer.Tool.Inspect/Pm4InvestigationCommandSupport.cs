using WowViewer.Core.IO.PM4Investigation;

namespace WowViewer.Tool.Inspect;

/// <summary>Thin CLI wrapper for Spec 305 source/topology receipts.</summary>
public static class Pm4InvestigationCommandSupport
{
    public static void Run(string[] args)
    {
        if (args.Length == 0 || args[0] != "source-topology")
        {
            Console.Error.WriteLine("Usage: inspect pm4-investigation source-topology --root <dir> [--map development] --tile <y_x> [--out <dir>] [--camera <state>] [--layers <state>]");
            Environment.ExitCode = 1;
            return;
        }

        string? root = null, map = "development", output = null;
        string camera = "fixed", layers = "base+pm4";
        var tiles = new List<string>();
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--root": root = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile":
                    string? value = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(value))
                        tiles.Add(value);
                    break;
                case "--out": output = Next(args, ref i); break;
                case "--camera": camera = Next(args, ref i) ?? camera; break;
                case "--layers": layers = Next(args, ref i) ?? layers; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(root) || tiles.Count == 0)
        {
            Console.Error.WriteLine("--root and at least one --tile are required.");
            Environment.ExitCode = 1;
            return;
        }

        var resolver = new SourceResolver(root, map ?? "development");
        var capture = new PassCaptureService(resolver);
        var witnesses = new List<TileWitness>();
        foreach (string tile in tiles)
        {
            TileWitness witness = capture.Capture(tile, camera, layers);
            witnesses.Add(witness);
            Console.WriteLine($"{witness.TileLabel} -> viewer ({witness.ViewerTileX},{witness.ViewerTileY}) " +
                              $"{witness.Topology} triangles={witness.TriangleCount} cells={witness.ClassificationCoverage} " +
                              $"native={witness.NativeSampleCount} fallback={witness.FallbackSampleCount}");
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            ReceiptWriter.Write(output, "phase0-source-topology-receipt", witnesses);
            Console.WriteLine($"Receipt written to {output}");
        }
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
