using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q18 stretched <c>MSUR._0x1C == 0</c> vertical-extent probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4StretchedSurfaceVerticalExtentProbe"/>. The probe
/// compares each stretched-surface vertex Z to the companion ADT ground height (MCVT) and the
/// companion MH2O water-surface height, with shuffled-vertex, wrong-tile and missing-companion
/// controls. No client roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4StretchedSurfaceVerticalExtentSupport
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
        Pm4StretchedSurfaceReport report = Pm4StretchedSurfaceVerticalExtentProbe.AnalyzeDirectory(input, adtDir);

        Console.WriteLine("Stretched MSUR._0x1C == 0 vertical-extent probe (read-only; Spec 279 Q18)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSUR {report.FilesWithMsur}, companion ADT tiles {report.TilesWithCompanionAdt}, with MH2O {report.TilesWithWater})"));
        Console.WriteLine(Invariant($"zero-_0x1C surfaces: {report.ZeroSurfaces}; stretched (> {report.ExtentThresholdYards} yd): {report.StretchedSurfaces}; stretched vertices: {report.StretchedVertices}"));
        Console.WriteLine(Invariant($"shuffle seed: {Pm4StretchedSurfaceVerticalExtentProbe.ShuffleSeed}; tolerance: +/-{report.ToleranceYards} yd"));
        Console.WriteLine();

        Console.WriteLine("=== RIVALS (denominator / within-tolerance / rate / median |residual| / mean |residual| / verdict)");
        foreach (Pm4StretchedSurfaceRival rival in report.Rivals)
        {
            Console.WriteLine(Invariant(
                $"{rival.Name,-8} [{rival.Rival,-34}] den={rival.Denominator,7} within={rival.WithinTolerance,7} rate={F(rival.Rate)} median={F(rival.MedianAbsResidual)} mean={F(rival.MeanAbsResidual)} verdict={rival.Verdict}"));
            Console.WriteLine($"    {rival.Detail}");
        }

        Console.WriteLine();
        Console.WriteLine(Invariant($"better rival: {report.BetterRival} ({report.BetterRivalDetail})"));
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS (denominator / within-tolerance / rate / median |residual| / delta / passed)");
        foreach (Pm4StretchedSurfaceControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-34} role={control.Role,-32} den={control.Denominator,7} within={control.WithinTolerance,7} rate={F(control.Rate)} median={F(control.MedianAbsResidual)} delta={control.Delta,10:F4} passed={control.Passed}"));
            Console.WriteLine($"    {control.Criterion}");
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q18-what-sets-the-vertical-extent-of-stretched-0 --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q18: for each stretched MSUR._0x1C == 0 surface vertex, compare Z to");
        Console.WriteLine("  the companion ADT ground height (MCVT) and the companion MH2O water-surface height.");
        Console.WriteLine("  Controls: shuffled vertex Z (seed 20261206), wrong-tile companion ADT, missing/zero-byte companion.");
    }
}
