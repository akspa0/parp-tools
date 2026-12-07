using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 generator-stage probe (Titi PM4.md L313-355, 2026-12-07).
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4GeneratorStageProbe"/>. No client roots, GPU, viewer
/// runtime or production code is touched.
/// </remarks>
internal static class Pm4GeneratorStageSupport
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
        string transformArg = Option(args, "--transform") ?? "generator";
        Pm4GeneratorStageTransform transform = transformArg.ToLowerInvariant() switch
        {
            "no-half-turn" => Pm4GeneratorStageTransform.GeneratorNoHalfTurn,
            "translation-only" => Pm4GeneratorStageTransform.TranslationOnly,
            _ => Pm4GeneratorStageTransform.Generator,
        };

        Pm4GeneratorStageReport report = Pm4GeneratorStageProbe.AnalyzeDirectory(input, adtDir, transform);

        Console.WriteLine("Generator stage-1 per-model ring probe (read-only; Spec 279, Titi L313-355)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with MSUR {report.FilesWithMsur}, ADT tiles {report.TilesWithAdt})"));
        Console.WriteLine(Invariant($"MSUR polygons: {report.MsurPolygons}; WMO placements: {report.WmoPlacements}; distinct models: {report.DistinctModels}"));
        Console.WriteLine(Invariant($"rings: matched={report.RingsMatched} unmatched={report.RingsUnmatched} absent-ADT={report.RingsAbsentAdt} ambiguous={report.AmbiguousMatches}"));
        Console.WriteLine(Invariant($"comparable rings: {report.ComparableRings}; ordered placement pairs: {report.PairComparisons}; transform={transform}; shuffle seed={Pm4GeneratorStageProbe.ShuffleSeed}"));
        Console.WriteLine();

        Console.WriteLine("=== CRITERIA (denominator / matches / rate / verdict)");
        foreach (Pm4GeneratorStageCriterion c in report.Criteria)
        {
            Console.WriteLine(Invariant(
                $"{c.Name,-32} [{c.Claim,-44}] control={c.Control,-34} den={c.Denominator,7} matches={c.Matches,7} rate={F(c.Rate)} verdict={c.Verdict}"));
            Console.WriteLine($"    {c.Detail}");
        }
        Console.WriteLine();

        Console.WriteLine("=== RETAINED UNMATCHED RINGS (bounded, stable sample)");
        foreach (Pm4GeneratorStageResidual r in report.Residuals)
        {
            Console.WriteLine(Invariant(
                $"  {r.FileId,-28} surf={r.SurfaceIndex,5} model={r.ModelPath,-48} uid={r.UniqueId,10} corners={r.CornerCount,3} reason={r.Reason}"));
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 generator-stage --input <directory> [--adt-dir <dir>] [--transform <generator|no-half-turn|translation-only>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279: are MSUR rings shared per WMO model in model coordinates across placements?");
        Console.WriteLine("  Controls: same ring vs itself, different-model pairing, seeded shuffled model labels.");
    }
}
