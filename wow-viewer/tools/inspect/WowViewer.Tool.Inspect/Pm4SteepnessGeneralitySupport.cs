using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 <c>2D residuals</c> probe (whole-map MPRR steepness generality
/// and MCNR up-byte vs MVER conflict resolution).
/// </summary>
internal static class Pm4SteepnessGeneralitySupport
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

        string? adtDir = Option(args, "--adt-dir", "--companion-dir");
        string? output = Option(args, "--output", "-o");

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeDirectory(input, adtDir);
        Pm4SteepnessCorpusTotals c = report.Corpus;

        Console.WriteLine("PM4 2D residuals probe — whole-map steepness generality & MCNR up-byte control (read-only; Spec 279)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant(
            $"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, MPRR tiles {c.TilesWithMprr}, companion ADT {c.TilesWithCompanionAdt}, without ADT {c.TilesWithoutCompanionAdt}, zero-byte ADT {c.TilesZeroByteCompanionAdt})"));
        Console.WriteLine(Invariant(
            $"33_38 companion ADT={c.Tile33_38HasCompanionAdt}; 42_49 companion ADT={c.Tile42_49HasCompanionAdt}"));
        Console.WriteLine(Invariant(
            $"corpus: subdividedSteep={c.SubdividedSteepTiles} (small>large={c.TilesSmallExceedsLarge}, ratio>=2={c.TilesRatioAtLeast2}), flatUnsubdivided={c.FlatUnsubdividedTiles}"));
        Console.WriteLine(Invariant(
            $"cells: covered={c.CoveredCells:N0} steep={c.SteepCells:N0} | small={c.SmallSteep:N0}/{c.SmallCells:N0} ({Fmt(c.SmallSteepRate)}) | large={c.LargeSteep:N0}/{c.LargeCells:N0} ({Fmt(c.LargeSteepRate)}) | ratio={Fmt(c.EnrichmentRatio)}"));
        Console.WriteLine();

        Console.WriteLine("=== MCNR / MVER RESOLUTION (known-normal MCVT control)");
        Console.WriteLine($"  {report.McnrResolution.Finding}");
        foreach (Pm4McnrComponentStats comp in report.McnrResolution.Components)
        {
            Console.WriteLine(Invariant(
                $"  byte +{comp.ByteIndex}: meanAbsByte={comp.MeanAbsByte:0.00} maeVsMcvtNz={Fmt(comp.MaeAgainstMcvtNormalZ)} samples={comp.SampleCount:N0}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4SteepnessControl ctrl in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"  {ctrl.Name,-34} {ctrl.Role,-12} tiles={ctrl.Tiles,3} small={Fmt(ctrl.SmallSteepRate)} large={Fmt(ctrl.LargeSteepRate)} delta={ctrl.DeltaDiff:+0.0000;-0.0000;0.0000} pass={ctrl.Passed} :: {ctrl.Criterion}"));
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? dir = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(dir))
                Directory.CreateDirectory(dir);
            File.WriteAllText(outputPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine();
            Console.WriteLine($"Wrote {outputPath}");
        }
    }

    private static string Fmt(double? value)
        => value.HasValue ? value.Value.ToString("0.0000", CultureInfo.InvariantCulture) : "n/a";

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 2d-residuals-whole-map-steepness-generality-mcnr --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 2D-residuals probe: whole-map MPRR steepness generality + MCNR known-normal MCVT control.");
    }
}
