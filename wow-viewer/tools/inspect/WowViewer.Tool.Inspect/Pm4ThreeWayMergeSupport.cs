using WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Thin CLI wrapper for Epic 311 E-05 review-gated three-way merge. All policy lives in
/// <see cref="ThreeWayMergeEngine"/>; this file only parses arguments and prints results.
/// </summary>
internal static class Pm4ThreeWayMergeSupport
{
    public static void Run(string[] args)
    {
        bool propose = args.Contains("--propose", StringComparer.Ordinal);
        bool apply = args.Contains("--apply", StringComparer.Ordinal);
        if (propose == apply)
        {
            Console.Error.WriteLine("merge-three-way: exactly one of --propose or --apply is required.");
            Environment.ExitCode = 1;
            return;
        }

        string? baseDir = null, pm4Src = null, ledger = null, donorAdt = null, output = null, proposals = null;
        string map = "development";
        string donorBuild = "unspecified", donorMap = "unspecified", donorArchive = "unspecified", donorWdl = "unspecified";
        double toleranceYd = 133.0;
        var tiles = new List<string>();

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--propose":
                case "--apply":
                    break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--cell-ledger": ledger = Next(args, ref i); break;
                case "--donor-adt": donorAdt = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--proposals": proposals = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--donor-build": donorBuild = Next(args, ref i) ?? donorBuild; break;
                case "--donor-map": donorMap = Next(args, ref i) ?? donorMap; break;
                case "--donor-archive": donorArchive = Next(args, ref i) ?? donorArchive; break;
                case "--donor-wdl": donorWdl = Next(args, ref i) ?? donorWdl; break;
                case "--tolerance":
                    if (!double.TryParse(Next(args, ref i), out toleranceYd) || toleranceYd < 0)
                    {
                        Console.Error.WriteLine("merge-three-way: --tolerance requires a non-negative number (yards).");
                        Environment.ExitCode = 1;
                        return;
                    }
                    break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile)) tiles.Add(tile);
                    break;
                default:
                    Console.Error.WriteLine($"merge-three-way: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("merge-three-way: --base and --out are required.");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            if (propose)
            {
                if (string.IsNullOrWhiteSpace(pm4Src) || string.IsNullOrWhiteSpace(ledger)
                    || string.IsNullOrWhiteSpace(donorAdt))
                {
                    Console.Error.WriteLine("merge-three-way --propose: --pm4-src, --cell-ledger and --donor-adt are required.");
                    Environment.ExitCode = 1;
                    return;
                }

                var result = ThreeWayMergeEngine.Propose(new ThreeWayProposeOptions(
                    baseDir!, pm4Src!, ledger!, donorAdt!, output!, map,
                    donorBuild, donorMap, donorArchive, donorWdl, tiles, toleranceYd));
                Console.WriteLine($"propose: review files={result.ReviewFilesWritten} adt files={result.AdtFilesWritten}");
                foreach (string tile in result.Tiles)
                    Console.WriteLine($"  review: {tile}.json");
                foreach (string warning in result.Warnings)
                    Console.WriteLine($"  warning: {warning}");
                if (result.AdtFilesWritten != 0)
                {
                    Console.Error.WriteLine("merge-three-way --propose wrote ADT files; contract violation.");
                    Environment.ExitCode = 1;
                }
            }
            else
            {
                if (string.IsNullOrWhiteSpace(proposals))
                {
                    Console.Error.WriteLine("merge-three-way --apply: --proposals is required.");
                    Environment.ExitCode = 1;
                    return;
                }

                var result = ThreeWayMergeEngine.Apply(new ThreeWayApplyOptions(
                    proposals!, baseDir!, output!, map, donorAdt, pm4Src));
                Console.WriteLine($"apply: adt files={result.AdtFilesWritten} terrain proposals={result.AcceptedTerrainProposals} " +
                                  $"deferred pm4={result.DeferredPm4Proposals} skipped={result.SkippedProposals}");
                foreach (string tile in result.Tiles)
                    Console.WriteLine($"  written: {map}_{tile}.adt");
                foreach (string warning in result.Warnings)
                    Console.WriteLine($"  warning: {warning}");
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException
                                       or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"merge-three-way failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
