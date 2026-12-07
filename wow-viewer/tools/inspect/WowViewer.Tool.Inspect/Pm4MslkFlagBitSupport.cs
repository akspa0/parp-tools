using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q07 MSLK flag-bit probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MslkFlagBitProbe"/>. The probe re-derives the
/// <c>MSLK._0x00</c> bit semantics from geometry (endpoint-on-target, collinearity, edge separation,
/// target height delta) with positive/negative controls. No client roots, GPU, viewer runtime or
/// production code is touched; the companion ADT is a census-only fixture.
/// </remarks>
internal static class Pm4MslkFlagBitSupport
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

        string? adtDirectory = Option(args, "--adt-dir");
        string? output = Option(args, "--output", "-o");
        Pm4MslkFlagBitReport report = Pm4MslkFlagBitProbe.AnalyzeDirectory(input, adtDirectory);

        Console.WriteLine("MSLK flag-bit probe (read-only; Spec 279 Q07)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"seed: {Pm4MslkFlagBitProbe.ShuffleSeed}; tolerance: {report.ToleranceYards:0.###} yd; min denominator: {report.MinGroupDenominator}");
        Console.WriteLine($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with geometry {report.FilesWithGeometry})");
        Console.WriteLine($"companion ADT: present={report.AdtDirectoryPresent}, files={report.AdtFilesTotal}, zero-byte={report.AdtFilesZeroByte} (census only)");
        Console.WriteLine($"MSLK records: {report.MslkRecords:N0}; resolved targets {report.ResolvedTargets:N0}, unresolved {report.UnresolvedTargets:N0}; invalid source ordinals {report.InvalidSourceOrdinal:N0}; invalid source geometry {report.InvalidSourceGeometry:N0}");
        Console.WriteLine();

        Console.WriteLine("=== EXACT FLAG VALUES (0x00)");
        Console.WriteLine("flag   links      valid   onTarget  rate     collinear rate     sepMean  sepMed   gapMean  dZMean   dZMed    higher   rate");
        foreach (Pm4MslkFlagBitGroup group in report.ExactFlagGroups)
            PrintGroup(group);
        Console.WriteLine();

        Console.WriteLine("=== PER-BIT AGGREGATES (set vs clear)");
        foreach (Pm4MslkFlagBitGroup group in report.BitGroups)
            PrintGroup(group);
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MslkFlagBitControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-38} {control.Role,-18} {control.Hits,9:N0}/{control.Denominator,9:N0} = {control.Rate:0.0000} delta={control.Delta:0.0000} pass={control.Passed} :: {control.Criterion}"));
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

    private static void PrintGroup(Pm4MslkFlagBitGroup group)
    {
        string medianSeparation = group.MedianMidpointSeparation?.ToString("0.0000", CultureInfo.InvariantCulture) ?? "-";
        string medianGap = group.MedianGap?.ToString("0.0000", CultureInfo.InvariantCulture) ?? "-";
        string medianHeight = group.MedianHeightDelta?.ToString("0.0000", CultureInfo.InvariantCulture) ?? "-";
        Console.WriteLine(Invariant(
            $"{group.Label,-14} {group.Links,9:N0} {group.ValidGeometry,9:N0} {group.BothEndpointsOnTarget,9:N0} {group.BothEndpointsOnTargetRate:0.0000} {group.Collinear,9:N0} {group.CollinearRate:0.0000} {group.MeanMidpointSeparation,8:0.0000} {medianSeparation,8} {group.MeanGap,8:0.0000} {group.MeanHeightDelta,8:0.0000} {medianHeight,8} {group.TargetHigher,8:N0} {group.TargetHigherRate:0.0000}"));
        if (group.Inconclusive)
            Console.WriteLine($"  note: {group.Note}");
    }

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q07-remaining-mslk-0x00-bits --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q07 probe: re-derive MSLK._0x00 bit semantics from geometry.");
        Console.WriteLine("  Metrics: endpoint-on-target, collinearity (0.1 yd), edge separation, target height delta.");
        Console.WriteLine("  Controls: flag-1 full-share positive; shuffled-label and wrong-target negatives; ADT census fixture.");
    }
}
