using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q08 MSLK upper-half probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MslkUpperHalfProbe"/>. The probe re-derives the
/// upper half of <c>MSLK._0x0c</c> (LinkId) across present-target, absent-target and out-of-range
/// groups with shuffled-address, wrong-target and zero-byte/missing-companion controls. No client
/// roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MslkUpperHalfSupport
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

        string? companionDirectory = Option(args, "--companion-dir");
        string? output = Option(args, "--output", "-o");
        Pm4MslkUpperHalfReport report = Pm4MslkUpperHalfProbe.AnalyzeDirectory(input, companionDirectory);

        Console.WriteLine("MSLK._0x0c upper-half probe (read-only; Spec 279 Q08)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"seed: {report.ShuffleSeed}; min group denominator: {Pm4MslkUpperHalfProbe.MinGroupDenominator}; variation threshold: {Pm4MslkUpperHalfProbe.VariationThreshold:0.000}");
        Console.WriteLine($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSLK {report.FilesWithMslk})");
        Console.WriteLine($"companion: present={report.Companion.Present}, files={report.Companion.FilesTotal}, zero-byte={report.Companion.FilesZeroByte} (census only)");
        Console.WriteLine($"MSLK records: {report.MslkRecords:N0}");
        Console.WriteLine();

        Console.WriteLine("=== TARGET-PRESENCE GROUPS (upper half of MSLK._0x0c)");
        Console.WriteLine("group             links    0xFFFF    other   rate     distinct  inconclusive");
        foreach (Pm4MslkUpperHalfGroup group in report.Groups)
        {
            Console.WriteLine(Invariant(
                $"{group.Label,-16} {group.Links,9:N0} {group.FffffCount,9:N0} {group.NonFffffCount,8:N0} {group.FffffRate:0.0000} {group.DistinctUpperHalves,9} {group.Inconclusive,13}"));
            foreach (Pm4MslkUpperHalfValue value in group.Distribution.Take(6))
                Console.WriteLine(Invariant($"    0x{value.UpperHalf:X4}  {value.Count,9:N0}  rate={value.Rate:0.0000}"));
            if (!string.IsNullOrWhiteSpace(group.Note))
                Console.WriteLine($"    note: {group.Note}");
        }
        Console.WriteLine();

        Pm4MslkUpperHalfContingency contingency = report.Contingency;
        Console.WriteLine("=== CONTINGENCY (3x2: group x {0xFFFF, other})");
        Console.WriteLine(Invariant(
            $"total={contingency.TotalLinks:N0}; 0xFFFF={contingency.FffffTotal:N0}; other={contingency.NonFffffTotal:N0}; rate={contingency.FffffRate:0.0000}"));
        Console.WriteLine(Invariant(
            $"rateSpread={contingency.RateSpread:0.0000}; chiSquare={contingency.ChiSquare:0.0000}; CramersV={contingency.CramersV:0.0000}; variesWithPresence={contingency.VariesWithPresence}"));
        Console.WriteLine($"note: {contingency.Note}");
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MslkUpperHalfControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-34} {control.Role,-12} {control.Hits,9:N0}/{control.Denominator,9:N0} = {control.Rate:0.0000} delta={control.Delta:0.0000} pass={control.Passed} :: {control.Criterion}"));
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q08-mslk-0x0c-upper-half --input <directory> [--companion-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q08 probe: MSLK._0x0c upper half vs target presence.");
        Console.WriteLine("  Groups: present-target, absent-target, out-of-range; 3x2 contingency and per-group distributions.");
        Console.WriteLine("  Controls: present-target positive; shuffled-address and wrong-target negatives; zero-byte/missing companion fixture.");
    }
}
