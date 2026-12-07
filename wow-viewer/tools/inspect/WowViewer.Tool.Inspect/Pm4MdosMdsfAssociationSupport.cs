using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q14 MDOS/MDSF association probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MdosMdsfAssociationProbe"/>. The probe validates
/// MDSF.word0 as an MSUR index and MDSF.word1 as an MDOS index in both directions, with shuffled,
/// wrong-domain, wrong-target and zero-byte/missing-companion controls. No client roots, GPU,
/// viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MdosMdsfAssociationSupport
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

        string? companion = Option(args, "--companion-dir", "--adt-dir");
        string? output = Option(args, "--output", "-o");
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.AnalyzeDirectory(input, companion);

        Console.WriteLine("MDOS/MDSF association probe (read-only; Spec 279 Q14)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"seed: {report.ShuffleSeed}; destructible MSUR classes: 0x{Pm4MdosMdsfAssociationProbe.DestructibleClassMin:X2}-0x{Pm4MdosMdsfAssociationProbe.DestructibleClassMax:X2}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, tiles with MDSF {report.TilesWithMdsf})"));
        Console.WriteLine(Invariant($"records: MDSF {report.MdsfRecords}, MDOS {report.MdosRecords}, MSUR {report.MsurRecords} (destructible {report.DestructibleMsurRecords})"));
        Console.WriteLine(Invariant($"companion: present={report.Companion.Present}, files={report.Companion.FilesTotal}, zero-byte={report.Companion.FilesZeroByte}"));
        Console.WriteLine();

        Console.WriteLine("=== GROUPS (hits / denominator = rate)");
        foreach (Pm4MdosMdsfGroup group in report.Groups)
            Console.WriteLine(Invariant($"  {group.Label,-52} {group.Hits,6:N0}/{group.Denominator,6:N0} = {group.Rate:0.0000}"));
        Console.WriteLine();

        Console.WriteLine("=== BOTH DIRECTIONS");
        PrintDirection(report.MdosDirection);
        PrintDirection(report.MsurDirection);
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MdosMdsfControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-36} {control.Role,-12} {control.Hits,6:N0}/{control.Denominator,6:N0} = {control.Rate:0.0000} delta={control.Delta:0.0000} pass={control.Passed} :: {control.Criterion}"));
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

    private static void PrintDirection(Pm4MdosMdsfDirectionCount direction)
        => Console.WriteLine(Invariant(
            $"  {direction.Label,-48} referenced {direction.Referenced,6:N0}/{direction.Population,6:N0} = {direction.ReferencedRate:0.0000}; unreferenced {direction.Unreferenced,6:N0}; total refs {direction.TotalReferences,6:N0}; max/target {direction.MaxReferencesPerTarget,4:N0}"));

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q14-mdos-mdsf-association-rules --input <directory> [--companion-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q14 probe: MDSF.word0 -> MSUR index and MDSF.word1 -> MDOS index, both directions.");
        Console.WriteLine("  Groups: range, destructible class 0x10-0x15, placement uniqueId, state-enum diagnostic, modal-pair consistency, legacy invalid-index reading.");
        Console.WriteLine("  Controls: positive, shuffled labels (seed 20261206), random MSUR/MDOS index, random state, wrong tile, zero-byte/missing companion fixture.");
    }
}
