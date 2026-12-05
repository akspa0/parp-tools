using WowViewer.Core.IO.PM4Terrain;

/// <summary>Thin CLI wrapper for Spec 304 Amendment A1 terrain-mesh export. No business logic.</summary>
internal static class Pm4AdtTerrainCommandSupport
{
    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            Console.WriteLine("Usage: inspect pm4 export-adt-terrain <pm4-file> --output <dir> --map <name> --tile-x <0..63> --tile-y <0..63> [--donor <adt>] [--wdl <wdl>]");
            Console.WriteLine("  Exports a complete LK v18 ADT terrain mesh from PM4 MPRR classification.");
            Console.WriteLine("  Z source: donor ADT MCVT when usable, otherwise WDL + MPRL ground contacts.");
            return;
        }

        string pm4 = args[0];
        string output = Option(args, "--output") ?? ".";
        string map = Option(args, "--map") ?? Path.GetFileNameWithoutExtension(pm4);
        if (!int.TryParse(Option(args, "--tile-x"), out int tileX) || !int.TryParse(Option(args, "--tile-y"), out int tileY))
        {
            Console.Error.WriteLine("--tile-x and --tile-y are required integers.");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            var exporter = new Pm4AdtTerrainExporter();
            Pm4AdtExportResult result = exporter.Export(
                pm4, output, map, tileX, tileY,
                donorAdtPath: Option(args, "--donor"),
                wdlPath: Option(args, "--wdl"));

            Console.WriteLine($"ADT: {result.AdtPath}");
            Console.WriteLine($"Manifest: {result.ManifestPath}");
            Console.WriteLine($"Chunks: {result.ChunksWritten} (donor {result.DonorChunks}, fallback {result.FallbackChunks})");
            Console.WriteLine($"MPRR leaves: {result.MprrLeafCount}, covered cells: {result.CoveredCells}, liquid chunks: {result.LiquidChunks}");
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ADT terrain export failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static string? Option(string[] args, string name)
    {
        for (int i = 0; i + 1 < args.Length; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        }

        return null;
    }
}
