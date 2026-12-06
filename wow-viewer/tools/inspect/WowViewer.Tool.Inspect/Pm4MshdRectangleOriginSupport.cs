using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q02 stored-vs-computed MSHD rectangle follow-up probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MshdRectangleOriginProbe"/>. The upstream authority is
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (MSHD L488–504),
/// diffed locally in <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// No client roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MshdRectangleOriginSupport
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
        Pm4MshdOriginReport report = Pm4MshdRectangleOriginProbe.AnalyzeDirectory(input, adtDir);

        Console.WriteLine("MSHD rectangle origin probe (read-only; Spec 279 Q02 follow-up)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine($"tile span: {Pm4MshdRectangleOriginProbe.TileSpan}; shuffle seed: {Pm4MshdRectangleOriginProbe.ShuffleSeed}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSHD {report.FilesWithMshd}, with companion ADT {report.TilesWithAdt})"));
        Console.WriteLine(Invariant($"fitted group/axis endpoints: {report.EndpointSamples.Count}"));
        Console.WriteLine();

        Console.WriteLine("=== BASELINE FIT (reused from Pm4MshdRectangleProbe, excluding b=1)");
        Pm4MshdFitSummary fit = report.BaselineFit;
        Console.WriteLine(Invariant($"axes={fit.FittableAxes} pairs={fit.TileAxisPairs} exact={fit.ExactMatches} rate={fit.ExactRate:0.0000} mae={fit.MeanAbsError:0.00}"));
        Console.WriteLine();

        Console.WriteLine("=== POSITIVE GROUPS (upstream claim)");
        foreach (Pm4MshdPositiveGroupCheck g in report.PositiveGroups)
        {
            Console.WriteLine(Invariant(
                $"{g.Name}: present {g.FoundTiles}/{g.ExpectedTiles}; B expected {F(g.ExpectedB)} match={g.BMatches}; A expected [{g.ExpectedA}] found [{g.FoundA}] match={g.AMatches}; C expected [{g.ExpectedC}] found [{g.FoundC}] match={g.CMatches}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== CRITERIA (denominator / matches / rate / MAE / r)");
        foreach (Pm4MshdOriginCriterion c in report.Criteria)
        {
            Console.WriteLine(Invariant(
                $"{c.Name,-34} [{c.Rival,-14}] control={c.Control,-16} den={c.Denominator,6} matches={c.Matches,6} rate={F(c.Rate)} mae={F(c.Mae)} r={F(c.Pearson)} verdict={c.Verdict}"));
            Console.WriteLine($"    {c.Detail}");
        }
        Console.WriteLine();

        Console.WriteLine("=== CROSS-AXIS RECONCILIATION (named pairs first)");
        foreach (Pm4MshdCrossAxisCheck c in report.CrossAxisChecks
                     .OrderByDescending(static c => IsNamed(c.Field, c.Metric)).ThenByDescending(static c => Math.Abs(c.OriginalR)))
        {
            Console.WriteLine(Invariant(
                $"{c.Field} ~ {c.Metric,-12} [{c.Scope,-8}] original={c.OriginalR:0.0000} wrongGroup={c.WrongGroupR:0.0000} withinGroup={c.WithinGroupR:0.0000} n={c.Samples} survivesWrong={c.SurvivesWrongGroup} survivesWithin={c.SurvivesWithinGroup}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== SAME-B COMPONENT CONSTANCY");
        Console.WriteLine(Invariant($"b-values-with-multiple-components: {report.ConstantBChecks.Count}; axes compared: {report.ConstantBChecks.Sum(static c => c.AxesCompared)}; constant: {report.ConstantBChecks.Sum(static c => c.ConstantAxes)}"));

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

    private static bool IsNamed(string field, string metric)
        => (field == "A" && metric == "MprlSpanX")
           || (field == "C" && metric == "MscnSpanY")
           || (field == "C" && metric == "MsvtSpanY");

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 mshd-rectangle-origin --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q02 follow-up: is the shared MSHD rectangle STORED or COMPUTED from geometry?");
        Console.WriteLine("  Rivals: (a) fixed stored rectangle; (b) group geometry extent plus margin, clamped at 534.");
        Console.WriteLine("  Controls: wrong-group geometry, shuffled group labels (seed 20261206), three documented positive groups.");
    }
}
