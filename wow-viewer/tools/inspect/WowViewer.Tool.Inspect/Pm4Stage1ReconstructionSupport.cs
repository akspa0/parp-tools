using System.Globalization;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 stage-1 reconstruction probe (Titi PM4.md L313-355, 2026-12-07).
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4Stage1ReconstructionProbe"/>. The WMO source root is
/// supplied as a CLI argument; no client path is baked into source. No GPU, viewer runtime or
/// production code is touched.
/// </remarks>
internal static class Pm4Stage1ReconstructionSupport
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
        string? wmoDir = Option(args, "--wmo-dir");
        if (string.IsNullOrWhiteSpace(wmoDir))
        {
            Console.Error.WriteLine("Error: --wmo-dir <directory> is required (read-only WMO source root).");
            Environment.ExitCode = 1;
            return;
        }
        string? mpqDir = Option(args, "--mpq-dir");
        string? maxTrianglesText = Option(args, "--max-triangles-per-group");
        int maxTrianglesPerGroup = 0;
        if (!string.IsNullOrWhiteSpace(maxTrianglesText)
            && (!int.TryParse(maxTrianglesText, out maxTrianglesPerGroup) || maxTrianglesPerGroup < 0))
        {
            Console.Error.WriteLine("Error: --max-triangles-per-group must be a non-negative integer (0 = unlimited).");
            Environment.ExitCode = 1;
            return;
        }
        string? output = Option(args, "--output", "-o");

        // Method-scoped using keeps the catalog alive for the whole analysis and disposes on every
        // return path. The client root is an operator argument; nothing is written to it.
        using IArchiveCatalog? catalog = string.IsNullOrWhiteSpace(mpqDir)
            ? null
            : new MpqArchiveCatalogFactory().Create();
        Pm4WmoArchiveSource? archive = null;
        if (catalog is not null)
        {
            ArchiveCatalogBootstrapResult bootstrap = ArchiveCatalogBootstrapper.Bootstrap(
                catalog, [mpqDir!],
                new ArchiveCatalogBootstrapOptions(LoadCachedEntries: false, PersistListfileCache: false));
            Console.WriteLine(Invariant(
                $"mpq: root={mpqDir}; internal listfile entries={bootstrap.InternalFiles.Count}; known files={bootstrap.KnownFiles.Count}"));
            if (bootstrap.AllFiles.Count == 0)
            {
                Console.Error.WriteLine(
                    $"Error: MPQ catalog at '{mpqDir}' exposed 0 known files (no readable archives or missing listfile). Stopping; no coverage claim is made.");
                Environment.ExitCode = 1;
                return;
            }
            archive = new Pm4WmoArchiveSource(catalog.FileExists, catalog.ReadFile, catalog.GetAllKnownFiles);
        }

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.AnalyzeDirectory(
            input, adtDir, wmoDir!, archive, maxTrianglesPerGroup);

        Console.WriteLine("Stage-1 direct reconstruction probe (read-only; Spec 279, Titi L313-355)");
        Console.WriteLine($"input:   {report.InputDirectory}");
        Console.WriteLine($"adt:     {report.AdtDirectory}");
        Console.WriteLine($"wmo:     {report.WmoDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (with MSUR {report.FilesWithMsur}); MSUR polygons: {report.MsurPolygons}"));
        Console.WriteLine(Invariant($"models: distinct={report.DistinctModels} source-available={report.ModelsWithSource} missing-source={report.ModelsMissingSource}"));
        Console.WriteLine(Invariant($"sources: loose={report.SourcesLoose} mpq={report.SourcesMpq} missing={report.SourcesMissing}"));
        Console.WriteLine(Invariant($"stage1: triangles-in={report.TrianglesIn} groups-in={report.GroupsIn} after-merge={report.PolygonsAfterMerge} after-cut={report.PolygonsAfterCut} step-groups-removed={report.GroupsRemoved}"));
        Console.WriteLine(Invariant($"rings: reconstructed={report.ReconstructedRings} pm4-compared={report.Pm4RingsCompared} exact={report.ExactMatches} near={report.NearMatches} unmerged-baseline={report.UnmergedBaselineMatches}"));
        Console.WriteLine(Invariant($"diagnostics: merge-pair-checks={report.MergePairChecks} cutter-tests={report.CutterTests} match-comparisons={report.MatchComparisons} degenerate-rings={report.DegenerateRings}"));
        Console.WriteLine(Invariant($"controls: shuffle seed={Pm4Stage1ReconstructionProbe.ShuffleSeed}; near tolerance=+/-{Pm4Stage1ReconstructionProbe.NearToleranceYards} yd; exact tolerance=+/-{Pm4Stage1ReconstructionProbe.ExactToleranceYards} yd"));
        Console.WriteLine();

        Console.WriteLine("=== CRITERIA (denominator / matches / rate / verdict)");
        foreach (Pm4Stage1Criterion c in report.Criteria)
        {
            Console.WriteLine(Invariant(
                $"{c.Name,-36} den={c.Denominator,7} matches={c.Matches,7} rate={F(c.Rate)} verdict={c.Verdict}"));
            Console.WriteLine($"    {c.Detail}");
        }
        Console.WriteLine();

        Console.WriteLine("=== PER-MODEL (bounded to models with source and PM4 rings)");
        foreach (Pm4Stage1ModelComparison m in report.Models)
        {
            Console.WriteLine(Invariant(
                $"  {m.ModelPath,-64} tri={m.TrianglesIn,6} merge={m.PolygonsAfterMerge,5} cut={m.PolygonsAfterCut,5} rings={m.ReconstructedRings,5}/{m.Pm4Rings,5} exact={m.ExactMatches,4} near={m.NearMatches,4}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== NOTES");
        foreach (string note in report.Notes)
            Console.WriteLine($"  {note}");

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
            if (names.Any(n => string.Equals(args[i], n, StringComparison.OrdinalIgnoreCase)))
                return args[i + 1];
        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 stage1-reconstruct --input <directory> --wmo-dir <directory> [--mpq-dir <directory>] [--adt-dir <dir>] [--max-triangles-per-group <n>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279: do stage-1 reconstructed WMO model-space rings match PM4 rings mapped back to model coordinates?");
        Console.WriteLine("  --wmo-dir is a read-only loose WMO source root; --mpq-dir is an optional read-only MPQ archive root (Data dir or client root).");
        Console.WriteLine("  Loose files are tried first; MPQ virtual paths are used only for unresolved models. No client path is baked into source.");
        Console.WriteLine("  --max-triangles-per-group <n> samples the first n triangles of each group (0 = full geometry; the merge is adjacency-indexed).");
        Console.WriteLine("  Controls: shuffled model labels, unmerged triangle baseline, positive self.");
    }
}
