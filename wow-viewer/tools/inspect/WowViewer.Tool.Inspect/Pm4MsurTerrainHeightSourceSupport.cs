using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q20 MSUR-floor-vertices-as-terrain-height-source probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MsurTerrainHeightSourceProbe"/>. The probe compares
/// each class-0x03 MSUR floor vertex and each MPRL ground contact to the companion ADT MCVT height
/// at its XY, with shuffled-vertex, wrong-tile and missing-companion controls. MPRR is reported as
/// structurally inapplicable (no terrain Z). No client roots, GPU, viewer runtime or production code
/// is touched.
/// </remarks>
internal static class Pm4MsurTerrainHeightSourceSupport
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
        Pm4TerrainHeightSourceReport report = Pm4MsurTerrainHeightSourceProbe.AnalyzeDirectory(input, adtDir);

        Console.WriteLine("MSUR floor vertices as a terrain-height source probe (read-only; Spec 279 Q20)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSUR {report.FilesWithMsur}, companion ADT tiles {report.TilesWithCompanionAdt})"));
        Console.WriteLine(Invariant($"floor surfaces (class 0x03): {report.FloorSurfaces}; distinct floor vertices: {report.FloorVertices}; MPRL contacts: {report.MprlContacts}"));
        Console.WriteLine(Invariant($"shuffle seed: {Pm4MsurTerrainHeightSourceProbe.ShuffleSeed}; tolerance: +/-{report.ToleranceYards} yd"));
        Console.WriteLine();

        Console.WriteLine("=== SOURCES (total / denominator / coverage / within-tolerance / rate / median |residual| / mean |residual| / verdict)");
        foreach (Pm4TerrainHeightSourceStats source in report.Sources)
        {
            Console.WriteLine(Invariant(
                $"{source.Name,-22} [{source.Source,-58}] total={source.TotalSamples,8} den={source.Denominator,8} cov={F(source.Coverage)} within={source.WithinTolerance,8} rate={F(source.Rate)} median={F(source.MedianAbsResidual)} mean={F(source.MeanAbsResidual)} verdict={source.Verdict}"));
            Console.WriteLine($"    {source.Detail}");
        }

        Console.WriteLine();
        Console.WriteLine(Invariant($"better source: {report.BetterSource} ({report.BetterSourceDetail})"));
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS (denominator / within-tolerance / rate / median |residual| / delta / passed)");
        foreach (Pm4TerrainHeightSourceControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-34} role={control.Role,-38} den={control.Denominator,8} within={control.WithinTolerance,8} rate={F(control.Rate)} median={F(control.MedianAbsResidual)} delta={control.Delta,10:F4} passed={control.Passed}"));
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q20-whether-msur-floor-surfaces-are-a-further-te --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q20: compare class-0x03 MSUR floor vertices and MPRL ground contacts");
        Console.WriteLine("  to the companion ADT MCVT height at their XY; report coverage and median error for both,");
        Console.WriteLine("  and report MPRR as structurally inapplicable (no terrain Z).");
        Console.WriteLine("  Controls: shuffled vertex Z (seed 20261206), wrong-tile companion ADT, missing/zero-byte companion.");
    }
}
