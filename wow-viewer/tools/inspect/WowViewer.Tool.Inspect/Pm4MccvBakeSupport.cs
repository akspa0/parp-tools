using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Thin CLI wrapper for Epic 311 Slice E (minimap→MCCV bake). All policy lives in
/// <see cref="MccvMinimapBaker"/> and <see cref="ThreeWayMergeEngine"/>; this file only parses
/// arguments and prints results.
/// </summary>
internal static class Pm4MccvBakeSupport
{
    public static void Run(string[] args)
    {
        bool probe = args.Contains("--probe", StringComparer.Ordinal);
        bool propose = args.Contains("--propose", StringComparer.Ordinal);
        bool apply = args.Contains("--apply", StringComparer.Ordinal);
        bool verify = args.Contains("--verify", StringComparer.Ordinal);
        int modes = (probe ? 1 : 0) + (propose ? 1 : 0) + (apply ? 1 : 0) + (verify ? 1 : 0);
        if (modes > 1)
        {
            Console.Error.WriteLine("bake-minimap-mccv: --probe, --propose, --apply and --verify are mutually exclusive.");
            Environment.ExitCode = 1;
            return;
        }

        string? baseDir = null, minimapDir = null, output = null, proposals = null, original = null;
        string map = "development";
        var tiles = new List<string>();

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--probe":
                case "--propose":
                case "--apply":
                case "--verify":
                    break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--minimap": minimapDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--proposals": proposals = Next(args, ref i); break;
                case "--original": original = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--tiles":
                    // Consume tile ids until the next option.
                    while (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                    {
                        i++;
                        if (!string.IsNullOrWhiteSpace(args[i])) tiles.Add(args[i]);
                    }
                    break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile)) tiles.Add(tile);
                    break;
                default:
                    Console.Error.WriteLine($"bake-minimap-mccv: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        try
        {
            if (probe) { RunProbe(baseDir, map, tiles); return; }
            if (propose) { RunPropose(baseDir, minimapDir, output, map, tiles); return; }
            if (apply) { RunApply(baseDir, minimapDir, output, proposals, map); return; }
            if (verify) { RunVerify(original, output, map, tiles); return; }
            RunBake(baseDir, minimapDir, output, map, tiles);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                       or ArgumentException or DirectoryNotFoundException
                                       or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"bake-minimap-mccv failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static void RunProbe(string? baseDir, string map, List<string> tiles)
    {
        if (string.IsNullOrWhiteSpace(baseDir))
        {
            Console.Error.WriteLine("bake-minimap-mccv --probe: --base is required.");
            Environment.ExitCode = 1;
            return;
        }

        MccvProbeResult r = MccvMinimapBaker.ProbeDirectory(baseDir!, map, tiles);
        Console.WriteLine($"probe: files={r.FilesProbed} ok={r.FilesOk} chunks={r.ChunksTotal} " +
                          $"mccvPayload={r.ChunksWithMccvPayload} flag0x40={r.ChunksWithFlag} adtsWithMccv={r.AdtsWithAnyMccvPayload}");
        foreach (string line in r.PerFileSummary)
            Console.WriteLine($"  {line}");
        foreach (string warning in r.Warnings)
            Console.WriteLine($"  warning: {warning}");
    }

    private static void RunPropose(string? baseDir, string? minimapDir, string? output, string map, List<string> tiles)
    {
        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(minimapDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("bake-minimap-mccv --propose: --base, --minimap and --out are required.");
            Environment.ExitCode = 1;
            return;
        }

        ThreeWayProposeResult r = ThreeWayMergeEngine.ProposeMccv(new ThreeWayMccvProposeOptions(
            baseDir!, minimapDir!, output!, map, tiles));
        Console.WriteLine($"propose: review files={r.ReviewFilesWritten} adt files={r.AdtFilesWritten}");
        foreach (string tile in r.Tiles)
            Console.WriteLine($"  review: {tile}.json");
        foreach (string warning in r.Warnings)
            Console.WriteLine($"  warning: {warning}");
        if (r.AdtFilesWritten != 0)
        {
            Console.Error.WriteLine("bake-minimap-mccv --propose wrote ADT files; contract violation.");
            Environment.ExitCode = 1;
        }
    }

    private static void RunApply(string? baseDir, string? minimapDir, string? output, string? proposals, string map)
    {
        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output) || string.IsNullOrWhiteSpace(proposals))
        {
            Console.Error.WriteLine("bake-minimap-mccv --apply: --base, --out and --proposals are required.");
            Environment.ExitCode = 1;
            return;
        }

        ThreeWayApplyResult r = ThreeWayMergeEngine.Apply(new ThreeWayApplyOptions(
            proposals!, baseDir!, output!, map, MinimapDirectory: minimapDir));
        Console.WriteLine($"apply: adt files={r.AdtFilesWritten} terrain proposals={r.AcceptedTerrainProposals} " +
                          $"deferred pm4={r.DeferredPm4Proposals} mccv bakes={r.MccvBakesApplied} skipped={r.SkippedProposals}");
        foreach (string tile in r.Tiles)
            Console.WriteLine($"  written: {map}_{tile}.adt");
        foreach (string warning in r.Warnings)
            Console.WriteLine($"  warning: {warning}");
    }

    private static void RunBake(string? baseDir, string? minimapDir, string? output, string map, List<string> tiles)
    {
        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(minimapDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("bake-minimap-mccv: --base, --minimap and --out are required.");
            Environment.ExitCode = 1;
            return;
        }

        var warnings = new List<string>();
        int baked = 0, skipped = 0;
        foreach (string tile in ResolveTiles(baseDir!, minimapDir!, map, tiles, warnings).OrderBy(static t => t, StringComparer.Ordinal))
        {
            string baseAdt = Path.Combine(baseDir!, $"{map}_{tile}.adt");
            string png = Path.Combine(minimapDir!, $"{map}_{tile}.png");
            string outAdt = Path.Combine(output!, $"{map}_{tile}.adt");
            // Operator directive 2026-12-11: output MCCV must be full brightness
            // (the viewer renders MCCV without a 2x multiply; Halved baked dark).
            MccvBakeTileResult r = MccvMinimapBaker.BakeTileFile(
                baseAdt, png, outAdt, MccvBrightnessMode.Full, warnings);
            if (r.Baked)
            {
                baked++;
                Console.WriteLine($"  baked: {tile} overwrite={r.OverwrittenChunks} insert={r.InsertedChunks} sha256={r.Sha256}");
            }
            else
            {
                skipped++;
            }
        }

        Console.WriteLine($"bake: baked={baked} skipped={skipped}");
        foreach (string warning in warnings)
            Console.WriteLine($"  warning: {warning}");
        if (baked == 0)
            Environment.ExitCode = 1;
    }

    private static void RunVerify(string? original, string? output, string map, List<string> tiles)
    {
        if (string.IsNullOrWhiteSpace(original) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("bake-minimap-mccv --verify: --original and --out are required.");
            Environment.ExitCode = 1;
            return;
        }

        var targets = tiles.Count > 0 ? tiles : [];
        if (targets.Count == 0)
        {
            Console.Error.WriteLine("bake-minimap-mccv --verify: --tiles x_y ... is required.");
            Environment.ExitCode = 1;
            return;
        }

        int ok = 0, failed = 0;
        foreach (string tile in targets.OrderBy(static t => t, StringComparer.Ordinal))
        {
            string baseAdt = Path.Combine(original!, $"{map}_{tile}.adt");
            string bakedAdt = Path.Combine(output!, $"{map}_{tile}.adt");
            if (!File.Exists(baseAdt) || !File.Exists(bakedAdt))
            {
                Console.WriteLine($"  FAIL  {tile}: missing file (base={File.Exists(baseAdt)} baked={File.Exists(bakedAdt)})");
                failed++;
                continue;
            }

            MccvMaskedIdentityResult r = MccvMinimapBaker.VerifyNonMccvIdentity(baseAdt, bakedAdt);
            if (r.Ok)
            {
                ok++;
                Console.WriteLine($"  ok    {tile}  base={r.BaseSha256[..12]} baked={r.BakedSha256[..12]} (non-MCCV bytes identical)");
            }
            else
            {
                failed++;
                Console.WriteLine($"  FAIL  {tile}  base={r.BaseSha256[..12]} baked={r.BakedSha256[..12]}");
                foreach (string diff in r.Differences)
                    Console.WriteLine($"          {diff}");
            }
        }

        Console.WriteLine($"verify: ok={ok} failed={failed}");
        if (failed > 0)
            Environment.ExitCode = 1;
    }

    private static IEnumerable<string> ResolveTiles(string baseDir, string minimapDir, string map, List<string> tiles, List<string> warnings)
    {
        if (tiles.Count > 0)
            return tiles.Distinct(StringComparer.Ordinal);

        var result = new List<string>();
        foreach (string png in Directory.EnumerateFiles(minimapDir, $"{map}_*_*.png", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(png);
            string[] parts = stem.Split('_');
            if (parts.Length != 3) continue;
            if (!int.TryParse(parts[1], out int x) || !int.TryParse(parts[2], out int y)) continue;
            string tile = $"{x}_{y}";
            if (File.Exists(Path.Combine(baseDir, $"{map}_{tile}.adt")))
                result.Add(tile);
            else
                warnings.Add($"{tile}: base ADT missing, skipped");
        }
        return result;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
