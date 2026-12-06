using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q19 MSLK adjacency-component probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MslkAdjacencyComponentProbe"/>. The upstream authority is
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (Unlinked polygons L1038–1043;
/// retracted 34.4% verdict L1087), diffed locally in
/// <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// No client roots, GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MslkAdjacencySupport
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

        string? output = Option(args, "--output", "-o");
        Pm4MslkAdjacencyReport report = Pm4MslkAdjacencyComponentProbe.AnalyzeDirectory(input);

        Console.WriteLine("MSLK adjacency-component probe (read-only; Spec 279 Q19 rank 3)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"seed: {Pm4MslkAdjacencyComponentProbe.ShuffleSeed}; claim under test: {Pm4MslkAdjacencyComponentProbe.ClaimedUnlinkedRate:P1} (retracted upstream)");
        Console.WriteLine($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, with surfaces {report.FilesWithSurfaces})");
        Console.WriteLine($"surfaces: {report.Surfaces:N0}; MSLK records: {report.MslkRecords:N0}; resolved {report.ResolvedLinks:N0}, unresolved {report.UnresolvedLinks:N0}");
        Console.WriteLine($"links: local {report.LocalLinks:N0}, cross-tile {report.CrossTileLinks:N0}, cross-marker-same-tile {report.CrossMarkerSameTile:N0}, orphan {report.OrphanLinks:N0}, invalid windows {report.InvalidWindows:N0}");
        Console.WriteLine();

        Console.WriteLine("=== COMPONENT METRICS (explicit definitions in JSON)");
        foreach (Pm4MslkComponentMetric metric in report.ComponentMetrics)
        {
            Console.WriteLine(Invariant(
                $"{metric.Name,-12} considered={metric.LinksConsidered,9:N0} same={metric.SameComponent,9:N0} different={metric.DifferentComponent,9:N0} unresolved={metric.UnresolvedLinks,7:N0} sameRate={metric.SameComponentRate:0.0000} unlinkedRate={metric.UnlinkedRate:0.0000}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== ONE-WAY CROSS-TILE CLASSIFICATION");
        Pm4MslkOneWayClass one = report.OneWay;
        Console.WriteLine(Invariant(
            $"cross-tile={one.CrossTileLinks:N0}; absent file={one.AbsentTargetFile:N0}; empty target={one.EmptyTargetFile:N0}; out-of-range RefIndex={one.OutOfRangeRefIndex:N0}"));
        Console.WriteLine(Invariant(
            $"reciprocal (receipted sweep metric)={one.ReciprocalSweepStyle:N0}; strict cross-tile reciprocal={one.ReciprocalStrictCrossTile:N0}; present-target one-way={one.PresentTargetNonReciprocal:N0}"));
        Console.WriteLine(Invariant(
            $"one-way split: metric-definition tile-level={one.MetricDefinitionTileLevel:N0}; genuine asymmetry={one.GenuineAsymmetry:N0}; same-edge among strict={one.SameEdgeReciprocalAmongStrict:N0}"));
        Console.WriteLine();

        Console.WriteLine("=== POLYGON-LEVEL UNLINKED (the metric the 34.4% claim describes)");
        Pm4MslkPolygonUnlinked polygon = report.PolygonUnlinked;
        Console.WriteLine(Invariant(
            $"surfaces={polygon.Surfaces:N0}; no outgoing link={polygon.SurfacesWithNoOutgoingLink:N0}; corpus rate={polygon.CorpusRate:0.0000}"));
        Console.WriteLine(Invariant(
            $"max tile rate={polygon.MaxTileRate:0.0000} ({polygon.MaxTileFileId}); tiles scored={polygon.TilesScored}; tiles >= 34.4%={polygon.TilesAtOrAbove34Point4}"));
        foreach (Pm4MslkTileUnlinked tile in polygon.TopTiles.Take(6))
            Console.WriteLine(Invariant($"  {tile.FileId,-28} surfaces={tile.Surfaces,7:N0} unlinked={tile.Unlinked,7:N0} rate={tile.Rate:0.0000}"));
        Console.WriteLine();

        Console.WriteLine("=== 34.4% CLAIM TESTS (match tolerance +/-0.005)");
        foreach (Pm4MslkClaimTest test in report.ClaimTests)
        {
            Console.WriteLine(Invariant(
                $"{test.Metric,-42} {test.Numerator,9:N0}/{test.Denominator,9:N0} = {test.Rate:0.0000} (|delta|={test.DistanceFrom34Point4:0.0000}, match={test.Matches34Point4}) [{test.DenominatorText}]"));
        }
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MslkControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-34} {control.Role,-12} {control.Hits,9:N0}/{control.Denominator,9:N0} = {control.Rate:0.0000} pass={control.Passed} :: {control.Criterion}"));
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 mslk-adjacency --input <directory> [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q19 probe: explicit adjacency-component metrics vs the retracted 34.4% claim.");
        Console.WriteLine("  Controls: reciprocal cross-tile/same-tile positives; absent-target, shuffled-tile and random-pair negatives.");
    }
}
