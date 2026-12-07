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

        bool applyCut = true;
        string? cutText = Option(args, "--cut");
        if (!string.IsNullOrWhiteSpace(cutText))
        {
            if (string.Equals(cutText, "none", StringComparison.OrdinalIgnoreCase)
                || string.Equals(cutText, "off", StringComparison.OrdinalIgnoreCase))
                applyCut = false;
            else if (!string.Equals(cutText, "on", StringComparison.OrdinalIgnoreCase))
            {
                Console.Error.WriteLine("Error: --cut must be 'on' or 'none'.");
                Environment.ExitCode = 1;
                return;
            }
        }
        if (args.Contains("--no-cut", StringComparer.OrdinalIgnoreCase))
            applyCut = false;
        bool singlePlacementOnly = args.Contains("--single-placement", StringComparer.OrdinalIgnoreCase);

        Pm4Stage1FaceRule faceRule = Pm4Stage1FaceRule.Current;
        string? faceRuleText = Option(args, "--face-rule");
        if (!string.IsNullOrWhiteSpace(faceRuleText))
        {
            if (string.Equals(faceRuleText, "authority", StringComparison.OrdinalIgnoreCase))
                faceRule = Pm4Stage1FaceRule.Authority;
            else if (string.Equals(faceRuleText, "exact", StringComparison.OrdinalIgnoreCase))
                faceRule = Pm4Stage1FaceRule.Exact;
            else if (string.Equals(faceRuleText, "collidable-only", StringComparison.OrdinalIgnoreCase)
                     || string.Equals(faceRuleText, "collidable", StringComparison.OrdinalIgnoreCase))
                faceRule = Pm4Stage1FaceRule.CollidableOnly;
            else if (!string.Equals(faceRuleText, "current", StringComparison.OrdinalIgnoreCase))
            {
                Console.Error.WriteLine("Error: --face-rule must be 'exact', 'collidable-only', 'current' or 'authority'.");
                Environment.ExitCode = 1;
                return;
            }
        }
        bool fitTransform = args.Contains("--fit-transform", StringComparer.OrdinalIgnoreCase);
        bool shapeAudit = args.Contains("--shape-audit", StringComparer.OrdinalIgnoreCase);
        bool shapeAuditMany = args.Contains("--shape-audit-many", StringComparer.OrdinalIgnoreCase);
        bool shapeAuditManyRefined = args.Contains("--shape-audit-many-refined", StringComparer.OrdinalIgnoreCase);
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
            input, adtDir, wmoDir!, archive, maxTrianglesPerGroup,
            applyCut, singlePlacementOnly, faceRule, fitTransform, shapeAudit, shapeAuditMany,
            shapeAuditManyRefined);

        Console.WriteLine("Stage-1 direct reconstruction probe (read-only; Spec 279, Titi L313-355)");
        Console.WriteLine($"input:   {report.InputDirectory}");
        Console.WriteLine($"adt:     {report.AdtDirectory}");
        Console.WriteLine($"wmo:     {report.WmoDirectory}");
        Console.WriteLine(Invariant($"mode: cut={(applyCut ? "on" : "off")} single-placement-only={(singlePlacementOnly ? "true" : "false")} face-rule={faceRule} fit-transform={(fitTransform ? "true" : "false")}"));
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (with MSUR {report.FilesWithMsur}); MSUR polygons: {report.MsurPolygons}"));
        Console.WriteLine(Invariant($"models: distinct={report.DistinctModels} source-available={report.ModelsWithSource} missing-source={report.ModelsMissingSource}"));
        Console.WriteLine(Invariant($"sources: loose={report.SourcesLoose} mpq={report.SourcesMpq} missing={report.SourcesMissing}"));
        Console.WriteLine(Invariant($"stage1: triangles-in={report.TrianglesIn} groups-in={report.GroupsIn} after-merge={report.PolygonsAfterMerge} after-cut={report.PolygonsAfterCut} step-groups-removed={report.GroupsRemoved}"));
        Console.WriteLine(Invariant($"rings: reconstructed={report.ReconstructedRings} pm4-compared={report.Pm4RingsCompared} exact={report.ExactMatches} near={report.NearMatches} unmerged-baseline={report.UnmergedBaselineMatches}"));
        Console.WriteLine(Invariant($"diagnostics: merge-pair-checks={report.MergePairChecks} cutter-tests={report.CutterTests} match-comparisons={report.MatchComparisons} degenerate-rings={report.DegenerateRings}"));
        if (report.Diagnostics is { } d)
        {
            Console.WriteLine(Invariant($"diagnostics: fixture single-placement-models={d.SinglePlacementModels} models-compared={d.ModelsCompared} reconstructed-rings={d.ReconstructedRings} pm4-rings={d.Pm4Rings}"));
            Console.WriteLine(Invariant($"diagnostics: corners reconstructed=[{string.Join(',', d.ReconstructedCornerHistogram)}] pm4=[{string.Join(',', d.Pm4CornerHistogram)}]"));
            Console.WriteLine(Invariant($"diagnostics: areas reconstructed=[{string.Join(',', d.ReconstructedAreaHistogram)}] pm4=[{string.Join(',', d.Pm4AreaHistogram)}]"));
            Console.WriteLine(Invariant($"diagnostics: centroid reconstructed=({d.ReconstructedCentroidX:F4},{d.ReconstructedCentroidY:F4},{d.ReconstructedCentroidZ:F4}) pm4=({d.Pm4CentroidX:F4},{d.Pm4CentroidY:F4},{d.Pm4CentroidZ:F4}) offset=({d.CentroidOffsetX:F4},{d.CentroidOffsetY:F4},{d.CentroidOffsetZ:F4}) length={d.CentroidOffsetLength:F4}"));
            Console.WriteLine(Invariant($"diagnostics: transform round-trip-max-residual={d.MaxTransformResidual:F6} samples={d.TransformResidualSamples} convention-max-delta={d.MaxTransformConventionDelta:F6} convention-samples={d.TransformConventionSamples}"));
            Console.WriteLine(Invariant($"diagnostics: face-rule current={d.CurrentRuleFaces} collidable-only={d.CurrentRuleFaces} exact={d.ExactRuleFaces} authority={d.AuthorityRuleFaces}"));
            if (d.TransformFit is { } fit)
            {
                Console.WriteLine(Invariant($"diagnostics: transform-fit models={fit.ModelsFitted} denominator={fit.Denominator} mean-offset=({fit.MeanOffsetX:F4},{fit.MeanOffsetY:F4},{fit.MeanOffsetZ:F4}) mean-length={fit.MeanOffsetLength:F4} max-length={fit.MaxOffsetLength:F4} offset-spread={fit.OffsetSpreadLength:F4}"));
                Console.WriteLine(Invariant($"diagnostics: transform-fit residual before={fit.ResidualBefore:F4} after-translation={fit.ResidualAfterTranslation:F4} after-translation-and-yaw={fit.ResidualAfterTranslationAndYaw:F4}"));
                Console.WriteLine(Invariant($"diagnostics: transform-fit near before={fit.NearMatchesBefore} after-translation={fit.NearMatchesAfterTranslation} after-translation-and-yaw={fit.NearMatchesAfterTranslationAndYaw}"));
            }
            if (d.ShapeAudit is { } audit)
            {
                Console.WriteLine(Invariant($"diagnostics: shape-audit models={audit.ModelsAudited} non-matching={audit.NonMatchingRings} matching={audit.MatchingRings} over-merge={audit.NonMatching.OverMerge} under-merge={audit.NonMatching.UnderMerge} cut-remainder={audit.NonMatching.CutRemainder} stage2={audit.NonMatching.Stage2Alteration} unclassified={audit.NonMatching.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit shares over-merge={Share(audit.NonMatching.OverMerge, audit.NonMatchingRings)} under-merge={Share(audit.NonMatching.UnderMerge, audit.NonMatchingRings)} cut-remainder={Share(audit.NonMatching.CutRemainder, audit.NonMatchingRings)} stage2={Share(audit.NonMatching.Stage2Alteration, audit.NonMatchingRings)} unclassified={Share(audit.NonMatching.Unclassified, audit.NonMatchingRings)}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit control-matching match={audit.MatchingControlMatches} over-merge={audit.MatchingControl.OverMerge} under-merge={audit.MatchingControl.UnderMerge} cut-remainder={audit.MatchingControl.CutRemainder} stage2={audit.MatchingControl.Stage2Alteration} unclassified={audit.MatchingControl.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit control-shuffled rings={audit.ShuffledRings} match={audit.ShuffledMatches} over-merge={audit.ShuffledControl.OverMerge} under-merge={audit.ShuffledControl.UnderMerge} cut-remainder={audit.ShuffledControl.CutRemainder} stage2={audit.ShuffledControl.Stage2Alteration} unclassified={audit.ShuffledControl.Unclassified}"));
                foreach (Pm4Stage1ShapeExample example in audit.Examples)
                    Console.WriteLine(Invariant($"diagnostics: shape-audit example class={example.Class} model={example.ModelPath} ring={example.RingIndex} corners={example.ReconstructedCorners}/{example.Pm4Corners} area={example.ReconstructedArea:F4}/{example.Pm4Area:F4} ratio={example.AreaRatio:F4} centroid-distance={example.CentroidDistance:F4} detail={example.Detail}"));
            }
            if (d.RingSetAlignment is { } many)
            {
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many models={many.ModelsAudited} non-matching={many.NonMatchingRings} matching={many.MatchingRings} over-merge={many.NonMatching.OverMerge} under-merge={many.NonMatching.UnderMerge} cut-remainder={many.NonMatching.CutRemainder} stage2={many.NonMatching.Stage2Alteration} unclassified={many.NonMatching.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many shares over-merge={Share(many.NonMatching.OverMerge, many.NonMatchingRings)} under-merge={Share(many.NonMatching.UnderMerge, many.NonMatchingRings)} cut-remainder={Share(many.NonMatching.CutRemainder, many.NonMatchingRings)} stage2={Share(many.NonMatching.Stage2Alteration, many.NonMatchingRings)} unclassified={Share(many.NonMatching.Unclassified, many.NonMatchingRings)}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many control-matching match={many.MatchingControlMatches} over-merge={many.MatchingControl.OverMerge} under-merge={many.MatchingControl.UnderMerge} cut-remainder={many.MatchingControl.CutRemainder} stage2={many.MatchingControl.Stage2Alteration} unclassified={many.MatchingControl.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many control-shuffled rings={many.ShuffledRings} match={many.ShuffledMatches} over-merge={many.ShuffledControl.OverMerge} under-merge={many.ShuffledControl.UnderMerge} cut-remainder={many.ShuffledControl.CutRemainder} stage2={many.ShuffledControl.Stage2Alteration} unclassified={many.ShuffledControl.Unclassified}"));
                foreach (Pm4Stage1ShapeExample example in many.Examples)
                    Console.WriteLine(Invariant($"diagnostics: shape-audit-many example class={example.Class} model={example.ModelPath} ring={example.RingIndex} corners={example.ReconstructedCorners}/{example.Pm4Corners} area={example.ReconstructedArea:F4}/{example.Pm4Area:F4} ratio={example.AreaRatio:F4} centroid-distance={example.CentroidDistance:F4} detail={example.Detail}"));
            }
            if (d.RingSetRefinement is { } refined)
            {
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined models={refined.ModelsAudited} non-matching={refined.NonMatchingRings} matching={refined.MatchingRings} over-merge={refined.NonMatching.OverMerge} under-merge={refined.NonMatching.UnderMerge} cut-remainder={refined.NonMatching.CutRemainder} containment-artifact={refined.NonMatching.ContainmentArtifact} stage2={refined.NonMatching.Stage2Alteration} unclassified={refined.NonMatching.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined shares over-merge={Share(refined.NonMatching.OverMerge, refined.NonMatchingRings)} under-merge={Share(refined.NonMatching.UnderMerge, refined.NonMatchingRings)} cut-remainder={Share(refined.NonMatching.CutRemainder, refined.NonMatchingRings)} containment-artifact={Share(refined.NonMatching.ContainmentArtifact, refined.NonMatchingRings)} stage2={Share(refined.NonMatching.Stage2Alteration, refined.NonMatchingRings)} unclassified={Share(refined.NonMatching.Unclassified, refined.NonMatchingRings)}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined guards cut-candidates={refined.CutCandidates} two-way-pass={refined.TwoWayOverlapPass} two-way-fail={refined.TwoWayOverlapFail} boundary-pass={refined.BoundaryContactPass} boundary-fail={refined.BoundaryContactFail}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined control-matching match={refined.MatchingControlMatches} over-merge={refined.MatchingControl.OverMerge} under-merge={refined.MatchingControl.UnderMerge} cut-remainder={refined.MatchingControl.CutRemainder} containment-artifact={refined.MatchingControl.ContainmentArtifact} stage2={refined.MatchingControl.Stage2Alteration} unclassified={refined.MatchingControl.Unclassified}"));
                Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined control-shuffled rings={refined.ShuffledRings} match={refined.ShuffledMatches} over-merge={refined.ShuffledControl.OverMerge} under-merge={refined.ShuffledControl.UnderMerge} cut-remainder={refined.ShuffledControl.CutRemainder} containment-artifact={refined.ShuffledControl.ContainmentArtifact} stage2={refined.ShuffledControl.Stage2Alteration} unclassified={refined.ShuffledControl.Unclassified}"));
                foreach (Pm4Stage1ShapeExample example in refined.Examples)
                    Console.WriteLine(Invariant($"diagnostics: shape-audit-many-refined example class={example.Class} model={example.ModelPath} ring={example.RingIndex} corners={example.ReconstructedCorners}/{example.Pm4Corners} area={example.ReconstructedArea:F4}/{example.Pm4Area:F4} ratio={example.AreaRatio:F4} centroid-distance={example.CentroidDistance:F4} detail={example.Detail}"));
            }
        }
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

    private static string Share(int count, int denominator)
        => denominator == 0 ? "n/a" : (count / (double)denominator).ToString("0.0000", CultureInfo.InvariantCulture);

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
        Console.WriteLine("Usage: wowviewer-inspect pm4 stage1-reconstruct --input <directory> --wmo-dir <directory> [--mpq-dir <directory>] [--adt-dir <dir>] [--max-triangles-per-group <n>] [--no-cut|--cut <on|none>] [--single-placement] [--face-rule <exact|collidable-only|current|authority>] [--fit-transform] [--shape-audit] [--shape-audit-many] [--shape-audit-many-refined] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279: do stage-1 reconstructed WMO model-space rings match PM4 rings mapped back to model coordinates?");
        Console.WriteLine("  --wmo-dir is a read-only loose WMO source root; --mpq-dir is an optional read-only MPQ archive root (Data dir or client root).");
        Console.WriteLine("  Loose files are tried first; MPQ virtual paths are used only for unresolved models. No client path is baked into source.");
        Console.WriteLine("  --max-triangles-per-group <n> samples the first n triangles of each group (0 = full geometry; the merge is adjacency-indexed).");
        Console.WriteLine("  Controls: shuffled model labels, unmerged triangle baseline, positive self.");
    }
}
