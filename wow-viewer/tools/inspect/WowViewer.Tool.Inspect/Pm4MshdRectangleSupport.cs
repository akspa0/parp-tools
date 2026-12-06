using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q02 MSHD multi-tile-rectangle probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MshdRectangleProbe"/>. The upstream authority is
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (MSHD L488–504),
/// diffed locally in <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// No client roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MshdRectangleSupport
{
    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        string? output = Option(args, "--output", "-o");
        Pm4MshdRectangleReport report = Pm4MshdRectangleProbe.AnalyzeDirectory(input);

        Console.WriteLine("MSHD multi-tile-rectangle probe (read-only; Spec 279 Q02 rank 2)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"tile span: {Pm4MshdRectangleProbe.TileSpan}; shuffle seed: {Pm4MshdRectangleProbe.ShuffleSeed}");
        Console.WriteLine($"files: {report.FilesTotal} (nonzero {report.FilesNonZero}, zero-byte {report.FilesZeroByte}, with MSHD {report.FilesWithMshd})");
        Console.WriteLine();

        Console.WriteLine("=== FIT (shared rectangle overlap)");
        PrintFit(report.ObservedFit);
        PrintFit(report.ObservedFitNoB1);
        PrintFit(report.ShuffledLabelFit);
        PrintFit(report.RandomRectangleFit);
        Console.WriteLine();

        Console.WriteLine("=== POSITIVE GROUPS (upstream claim)");
        foreach (Pm4MshdPositiveGroupCheck g in report.PositiveGroups)
        {
            Console.WriteLine(Invariant(
                $"{g.Name}: present {g.FoundTiles}/{g.ExpectedTiles}; B expected {F(g.ExpectedB)} match={g.BMatches}; A expected [{g.ExpectedA}] found [{g.FoundA}] match={g.AMatches}; C expected [{g.ExpectedC}] found [{g.FoundC}] match={g.CMatches}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== NO-GEOMETRY ARM (b = 1)");
        Console.WriteLine(Invariant(
            $"B=1 tiles: {report.NoGeometryArm.B1Tiles}; with zero surfaces: {report.NoGeometryArm.B1WithZeroSurfaces}; zero-surface tiles: {report.NoGeometryArm.ZeroSurfaceTiles}; zero-surface with B=1: {report.NoGeometryArm.ZeroSurfaceWithB1}; B=1 with A/C nonzero: {report.NoGeometryArm.B1WithNonZeroAOrC}"));
        Console.WriteLine();

        Console.WriteLine("=== TOP CORRELATIONS (Pearson r)");
        foreach (Pm4MshdCorrelation c in report.Correlations.Take(12))
        {
            Console.WriteLine(Invariant($"{c.Field} ~ {c.Metric} [{c.Scope}]: r={c.Pearson:0.0000} (n={c.Samples})"));
        }
        Console.WriteLine();

        Console.WriteLine("=== GROUPS (top 10 by tile count)");
        foreach (Pm4MshdRectangleGroup g in report.Groups
                     .OrderByDescending(static g => g.TileCount).ThenBy(static g => g.B).Take(10))
        {
            string a = g.AFit is null ? "unfittable" : Invariant($"exact {g.AFit.ExactMatches}/{g.AFit.TileCount} mae {g.AFit.MeanAbsError:0.00}");
            string c = g.CFit is null ? "unfittable" : Invariant($"exact {g.CFit.ExactMatches}/{g.CFit.TileCount} mae {g.CFit.MeanAbsError:0.00}");
            Console.WriteLine($"B={g.B}: tiles={g.TileCount} components={g.ConnectedComponents} A[{a}] C[{c}]");
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);

            File.WriteAllText(outputPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine();
            Console.WriteLine($"Wrote {outputPath}");
        }
    }

    private static void PrintFit(Pm4MshdFitSummary fit)
        => Console.WriteLine(Invariant(
            $"{fit.Name,-18} axes={fit.FittableAxes,4} pairs={fit.TileAxisPairs,6} exact={fit.ExactMatches,6} rate={fit.ExactRate:0.0000} mae={fit.MeanAbsError:0.00} max={fit.MaxAbsError:0.00}"));

    private static string F(uint? value) => value?.ToString(CultureInfo.InvariantCulture) ?? "-";

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (names.Any(n => string.Equals(args[i], n, StringComparison.OrdinalIgnoreCase)))
                return args[i + 1];
        }
        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 mshd-rectangle --input <directory> [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q02 probe: shared multi-tile MSHD rectangle vs span/Mdbh rivals.");
        Console.WriteLine("  Controls: shuffled tile-group labels, random rectangle placement, zero-byte files.");
    }
}
