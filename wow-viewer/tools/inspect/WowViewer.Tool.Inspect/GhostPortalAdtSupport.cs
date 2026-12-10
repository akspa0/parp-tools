using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>Thin CLI wrapper for Slice G: ghost portal mesh → ADT terrain (44 tiles).</summary>
public static class GhostPortalAdtSupport
{
    public static void Run(string[] args)
    {
        bool verify = false;
        string? pm4Src = null, baseDir = null, output = null, wdl = null, map = "development";
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--verify": verify = true; break;
                default:
                    Console.Error.WriteLine($"ghost-portal-adt: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("ghost-portal-adt: --base and --out are required.");
            Console.Error.WriteLine("  usage: inspect pm4-investigation ghost-portal-adt --pm4-src <dir> --base <dir> --out <dir> [--wdl <file>] [--map development]");
            Console.Error.WriteLine("         inspect pm4-investigation ghost-portal-adt --verify --base <dir> --out <dir> [--map development]");
            Environment.ExitCode = 1;
            return;
        }

        if (verify)
        {
            string manifest = Path.Combine(output!, GhostPortalAdtWriter.ManifestFileName);
            IReadOnlyList<string> failures = GhostPortalAdtWriter.VerifyNonMeshIdentity(output!, baseDir!, manifest);
            Console.WriteLine($"non-mesh identity: tiles=44 failures={failures.Count} base={baseDir} out={output}");
            foreach (string failure in failures) Console.WriteLine($"FAIL {failure}");
            if (failures.Count > 0) Environment.ExitCode = 1;
            return;
        }

        if (string.IsNullOrWhiteSpace(pm4Src))
        {
            Console.Error.WriteLine("ghost-portal-adt: --pm4-src is required unless --verify is used.");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            GhostPortalAdtResult result = GhostPortalAdtWriter.Run(
                baseDir!, pm4Src!, wdl, output!, map ?? "development");

            Console.WriteLine($"output: {result.OutputDirectory}");
            Console.WriteLine($"  PM4 tiles: {result.Pm4Tiles}");
            Console.WriteLine($"  referenced absent tiles: {result.ReferencedAbsentTiles}");
            Console.WriteLine($"  rebuilt ghost tiles: {result.RebuiltTiles}");
            Console.WriteLine($"  no-geometry ghost tiles: {result.NoGeometryTiles}");
            Console.WriteLine($"  problem tiles: {result.ProblemTiles}");
            Console.WriteLine($"  authored neighbour anchors: {result.ContextTiles}");
            Console.WriteLine($"  manifest: {result.ManifestPath}");
            Console.WriteLine($"  WDT: {result.WdtPath}");
            Console.WriteLine($"  WDL: {result.WdlPath ?? "(none)"}");
            foreach (string warning in result.Warnings)
                Console.WriteLine($"  warning: {warning}");

            if (result.ProblemTiles > 0 || result.RebuiltTiles == 0)
                Environment.ExitCode = 1;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ghost-portal-adt failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
