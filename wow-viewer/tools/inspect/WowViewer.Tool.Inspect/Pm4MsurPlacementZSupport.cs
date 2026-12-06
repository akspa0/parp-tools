using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q05 <c>MSUR._0x1C</c> placement-Z / liquid-height probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MsurPlacementZProbe"/>. The upstream authority is
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (L1056, L1086, L1147,
/// L1150), diffed locally in <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// No client roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MsurPlacementZSupport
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

        string? adtDir = Option(args, "--adt-dir");
        string? output = Option(args, "--output", "-o");
        Pm4MsurZReport report = Pm4MsurPlacementZProbe.AnalyzeDirectory(input, adtDir);

        Console.WriteLine("MSUR._0x1C placement-Z / liquid-height probe (read-only; Spec 279 Q05)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSUR {report.FilesWithMsur}, ADT tiles {report.TilesWithAdt})"));
        Console.WriteLine(Invariant($"nonzero surfaces: {report.NonzeroSurfaces}; distinct (file, raw) objects: {report.DistinctNonzeroValues}; placement rows: {report.PlacementRows}"));
        Console.WriteLine(Invariant($"objects with a 3x3 candidate: {report.ObjectsWithCandidate}; bit-exact {report.BitExactMatches}; within +/-{Pm4MsurPlacementZProbe.ToleranceYards} yd {report.WithinToleranceMatches}"));
        Console.WriteLine(Invariant($"shuffle seed: {Pm4MsurPlacementZProbe.ShuffleSeed}"));
        Console.WriteLine();

        Console.WriteLine("=== CRITERIA (denominator / matches / rate / MAE / verdict)");
        foreach (Pm4MsurZCriterion c in report.Criteria)
        {
            Console.WriteLine(Invariant(
                $"{c.Name,-38} [{c.Rival,-30}] control={c.Control,-28} den={c.Denominator,7} matches={c.Matches,7} rate={F(c.Rate)} mae={F(c.Mae)} verdict={c.Verdict}"));
            Console.WriteLine($"    {c.Detail}");
        }
        Console.WriteLine();

        Console.WriteLine("=== UNMATCHED RESIDUALS (bounded, stable sample)");
        foreach (Pm4MsurZResidual r in report.UnmatchedResiduals)
        {
            Console.WriteLine(Invariant(
                $"  {r.FileId,-28} surf={r.SurfaceIndex,5} class={r.GroupKey,3} raw=0x{r.Raw:X8} z={r.Z,12:F4} best={r.BestPlacementZ,12:F4} |d|={r.AbsDelta,10:F4} tile={r.BestTile,-9} kind={r.Kind} withinTol={r.WithinTolerance}"));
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

    private static string F(double? value)
        => value.HasValue ? value.Value.ToString("0.0000", CultureInfo.InvariantCulture) : "-";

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 msur-placement-z --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q05: does MSUR._0x1C track a WMO MODF height bit-exactly,");
        Console.WriteLine("  including equal-elevation and scaled counterexamples, or a bit-0x04 liquid height?");
        Console.WriteLine("  Controls: shuffled placement rows (seed 20261206), wrong-tile placements, non-bit04 contrast.");
    }
}
