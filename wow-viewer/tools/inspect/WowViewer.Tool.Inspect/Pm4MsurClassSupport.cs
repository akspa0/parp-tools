using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q03 <c>MSUR._0x00</c> finer-class probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MsurClassProbe"/>. No client roots, GPU, viewer
/// runtime or production code is touched. The report is written only when <c>--output</c> is given.
/// </remarks>
internal static class Pm4MsurClassSupport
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
        Pm4MsurClassReport report = Pm4MsurClassProbe.AnalyzeDirectory(input, adtDir);

        Console.WriteLine("MSUR._0x00 finer-class probe (read-only; Spec 279 Q03)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant(
            $"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSUR {report.FilesWithMsur})"));
        Console.WriteLine(Invariant(
            $"companion ADTs: {report.CompanionAdtFiles} (zero-byte {report.CompanionAdtZeroByte}, tiles with data {report.TilesWithCompanionAdt}); placements: {report.PlacementRows} (MODF {report.ModfPlacements}, MDDF {report.MddfPlacements})"));
        Console.WriteLine(Invariant(
            $"surfaces: {report.TotalSurfaces}; links: {report.TotalLinks}; resolved: {report.ResolvedLinks}; invalid link windows: {report.InvalidLinkWindows}"));
        Console.WriteLine(Invariant(
            $"seed: {report.Seed}; thresholds: footprint>={report.MinClassSurfaces}, links>={report.MinLinkDenominator}"));
        Console.WriteLine(Invariant($"rival summary: {report.RivalSummary}"));
        Console.WriteLine();

        Console.WriteLine("=== PER-CLASS");
        Console.WriteLine("  class surf    foot    modf(modfRate)  mddf    any     links   resolved same(sameRate)  shuffled wrong   dSame   dModf  placement / topology / hint");
        foreach (Pm4MsurClassGroup group in report.Classes)
            PrintGroup(group);

        Console.WriteLine();
        Console.WriteLine("=== CLASS 20/21 (explicit; bit-0x04 floors under WMO liquid)");
        foreach (Pm4MsurClassGroup group in report.LiquidFloorClasses)
            PrintGroup(group);

        Console.WriteLine();
        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MsurClassControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-40} [{control.Role,-18}] den={control.Denominator,7} hits={control.Hits,7} rate={F(control.Rate)} delta={F(control.Delta)} passed={control.Passed}"));
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);

            File.WriteAllText(outputPath, JsonSerializer.Serialize(
                report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine();
            Console.WriteLine($"Wrote {outputPath}");
        }
    }

    private static void PrintGroup(Pm4MsurClassGroup group)
    {
        Console.WriteLine(Invariant(
            $"  {group.ClassHex,-5} {group.Surfaces,7} {group.SurfacesWithFootprint,7} {group.ModfKeyed,7}({F(group.ModfKeyedRate)}) {group.MddfKeyed,7} {group.AnyKeyed,7} {group.Links,7} {group.ResolvedLinks,7} {group.SameClassLinks,7}({F(group.SameClassRate)}) {F(group.ShuffledClassSameClassRate),-8} {F(group.WrongTargetSameClassRate),-8} {F(group.DeltaSameClassRate),-8} {F(group.DeltaModfRate),-8} {group.PlacementVerdict} / {group.TopologyVerdict} / {group.RivalHint}"));
        Console.WriteLine(Invariant(
            $"        modfFlagged={group.ModfFlaggedSurfaces} open0x8000={group.ModfOpenFlagSurfaces}"));

        if (group.TargetClasses.Count > 0)
        {
            Console.WriteLine("        target classes: " + string.Join(", ",
                group.TargetClasses.Select(static t => $"{t.ClassHex}={t.Links}")));
        }

        if (group.ModfFlagBits.Count > 0)
        {
            Console.WriteLine("        modf flag bits: " + string.Join(", ",
                group.ModfFlagBits.Select(static b => $"{b.BitHex}={b.Surfaces}")));
        }

        if (group.Note.Length > 0)
            Console.WriteLine($"        {group.Note}");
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1 --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q03: are the finer MSUR._0x00 classes a placement category or an");
        Console.WriteLine("  addressed-topology category? Joins each class to MODF/MDDF placements and addressed");
        Console.WriteLine("  MSLK targets, with shuffled-label, shuffled-placement-origin, wrong-target and");
        Console.WriteLine("  missing/zero-byte companion-ADT controls. Class 20/21 are reported explicitly.");
    }
}
