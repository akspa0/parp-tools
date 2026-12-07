using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q09 MSPV/MSPI path-kind probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MspvMspiPathKindProbe"/>. The probe classifies each
/// non-empty <c>MSLK</c> MSPI window by length and measures verticality, addressed-target contact,
/// planarity and portal-centre reconstruction, with positive/negative controls. No client roots, GPU,
/// viewer runtime or production code is touched; the companion ADT is a census-only fixture.
/// </remarks>
internal static class Pm4MspvMspiPathKindSupport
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
        Pm4MspvMspiReport report = Pm4MspvMspiPathKindProbe.AnalyzeDirectory(input, adtDirectory);

        Console.WriteLine("MSPV/MSPI path-kind probe (read-only; Spec 279 Q09)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine(
            $"seed: {Pm4MspvMspiPathKindProbe.ShuffleSeed}; contact tolerance: {report.ToleranceYards:0.###} yd; "
            + $"plane tolerance: {report.PlaneToleranceYards:0.###} yd; portal-centre tolerance: "
            + $"{report.PortalCentreToleranceYards:0.###} yd; min denominator: {report.MinGroupDenominator}");
        Console.WriteLine(
            $"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with portal geometry {report.FilesWithPortalGeometry})");
        Console.WriteLine(
            $"companion ADT: present={report.AdtDirectoryPresent}, files={report.AdtFilesTotal}, "
            + $"zero-byte={report.AdtFilesZeroByte} (census only)");
        Console.WriteLine(
            $"MSLK records: {report.MslkRecords:N0}; path-bearing {report.PathBearingRecords:N0}; "
            + $"valid windows {report.ValidPortalWindows:N0}, invalid {report.InvalidPortalWindows:N0}; "
            + $"resolved targets {report.ResolvedTargets:N0}, unresolved {report.UnresolvedTargets:N0}; "
            + $"invalid source ordinals {report.InvalidSourceOrdinal:N0}");
        Console.WriteLine(
            $"portal-centre (phase-0, per connection id): {report.PortalCentre.Matches:N0}/{report.PortalCentre.ConnectionIds:N0} = "
            + $"{report.PortalCentre.Rate:0.0000} (complement {report.PortalCentre.Complement:0.0000}); "
            + $"per-link {report.PortalCentre.PerLinkMatches:N0}/{report.PortalCentre.PerLinkSamples:N0} = {report.PortalCentre.PerLinkRate:0.0000}");
        Console.WriteLine();

        Console.WriteLine("=== PER-KIND METRICS");
        Console.WriteLine(
            "kind       links      valid   vertical rate     |nZ|mean  contact/den  rate     srcAny   tgtAny   bridged  planar   rate     portal/den   rate");
        foreach (Pm4MspvMspiKindGroup group in report.KindGroups)
            PrintGroup(group);
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MspvMspiControl control in report.Controls)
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

    private static void PrintGroup(Pm4MspvMspiKindGroup group)
    {
        Console.WriteLine(Invariant(
            $"{group.Label,-10} {group.Links,9:N0} {group.ValidGeometry,9:N0} {group.Vertical,9:N0} {group.VerticalRate:0.0000} {group.MeanAbsNormalZ,8:0.0000} {group.Contact,8:N0}/{group.ContactDenominator,-8:N0} {group.ContactRate:0.0000} {group.SourceEdgeAnyRate:0.0000} {group.TargetEdgeAnyRate:0.0000} {group.BridgedAnyRate:0.0000} {group.Planar,8:N0} {group.PlanarRate:0.0000} {group.PortalCentreHits,8:N0}/{group.PortalCentreDenominator,-8:N0} {group.PortalCentreRate:0.0000}"));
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
        Console.WriteLine(
            "Usage: wowviewer-inspect pm4 q09-mspv-mspi-path-kinds --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q09 probe: classify MSPV/MSPI portal windows by kind and measure");
        Console.WriteLine("  verticality, addressed-target contact, planarity and portal-centre reconstruction.");
        Console.WriteLine(
            "  Controls: portal-centre positive; shuffled-label and wrong-target negatives; zero-byte/missing-chunk fixture.");
    }
}
