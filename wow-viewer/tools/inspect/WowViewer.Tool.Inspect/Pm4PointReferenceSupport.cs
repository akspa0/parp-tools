using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 T021 point-reference and subtype edge-ordinal probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4PointReferenceProbe"/>. Enumerates non-zero-byte
/// <c>*.pm4</c> files with tile coordinates, runs point-domain and subtype edge-ordinal controls,
/// and prints an aggregated summary plus optional deterministic JSON output.
/// </remarks>
internal static class Pm4PointReferenceSupport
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

        if (!Directory.Exists(input))
        {
            Console.Error.WriteLine($"Error: input directory does not exist: {input}");
            Environment.ExitCode = 1;
            return;
        }

        string? output = Option(args, "--output", "-o");
        bool skipPointCandidates = args.Contains("--skip-point-candidates", StringComparer.OrdinalIgnoreCase);

        string inputFull = Path.GetFullPath(input);
        string[] paths = Directory.GetFiles(inputFull, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        int filesTotal = paths.Length;
        int filesZeroByte = 0;
        int filesSkippedNonTile = 0;
        var seenTiles = new HashSet<(int X, int Y)>();
        var inputs = new List<Pm4MapAuditInput>();

        foreach (string path in paths)
        {
            if (new FileInfo(path).Length == 0)
            {
                filesZeroByte++;
                continue;
            }

            string fileName = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileName, out int tileX, out int tileY)
                || !seenTiles.Add((tileX, tileY)))
            {
                filesSkippedNonTile++;
                continue;
            }

            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(path);
            inputs.Add(new Pm4MapAuditInput(fileName, doc));
        }

        Pm4PointReferenceReport report = Pm4PointReferenceProbe.Analyze(
            inputs, includePointCandidates: !skipPointCandidates);

        Console.WriteLine("PM4 T021 point-reference and subtype edge-ordinal probe (read-only; Spec 279)");
        Console.WriteLine($"input: {inputFull}");
        Console.WriteLine(Invariant(
            $"files: {filesTotal} (zero-byte {filesZeroByte}, skipped-non-tile {filesSkippedNonTile}, analyzed {report.Files})"));
        Console.WriteLine(Invariant(
            $"links: {report.WindowLinks} (missing-target {report.MissingTargetLinks}, invalid-target {report.InvalidTargetReferences}); tight={report.TightTolerance:0.##}, loose={report.LooseTolerance:0.##}"));

        if (report.PointRows.Count > 0)
        {
            Console.WriteLine();
            Console.WriteLine("=== POINT CANDIDATES (aggregated across RawType / Ck24)");
            foreach (var group in report.PointRows
                         .GroupBy(static r => r.Candidate, StringComparer.Ordinal)
                         .OrderBy(static g => g.Key, StringComparer.Ordinal))
            {
                long links = group.Sum(static r => r.Links);
                long avail = group.Sum(static r => r.CandidateAvailable);
                long srcTight = group.Sum(static r => r.SourceBoundaryTight);
                long tgtTight = group.Sum(static r => r.TargetBoundaryTight);
                long bothTight = group.Sum(static r => r.BothBoundariesTight);
                long centroid = group.Sum(static r => r.SourceCentroidTight);
                Console.WriteLine(Invariant(
                    $"  {group.Key,-28} links={links,9:N0} avail={avail,9:N0} src={srcTight,9:N0} tgt={tgtTight,9:N0} both={bothTight,9:N0} centroid={centroid,9:N0}"));
            }
        }

        Console.WriteLine();
        Console.WriteLine("=== SUBTYPE EDGE HYPOTHESES (aggregated across RawType / Ck24)");
        foreach (var group in report.SubtypeRows
                     .GroupBy(static r => r.Hypothesis, StringComparer.Ordinal)
                     .OrderBy(static g => g.Key, StringComparer.Ordinal))
        {
            long links = group.Sum(static r => r.Links);
            long validOrd = group.Sum(static r => r.ValidOrdinal);
            long otherBoundary = group.Sum(static r => r.MatchesOtherBoundary);
            long auxAvail = group.Sum(static r => r.AuxiliaryAvailable);
            long auxEdge = group.Sum(static r => r.MatchesAuxiliaryEdge);
            long auxPlane = group.Sum(static r => r.AuxiliaryInSelectedVerticalPlane);
            Console.WriteLine(Invariant(
                $"  {group.Key,-24} links={links,9:N0} validOrd={validOrd,9:N0} otherBnd={otherBoundary,9:N0} auxAvail={auxAvail,9:N0} auxEdge={auxEdge,9:N0} auxPlane={auxPlane,9:N0}"));
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);

            var payload = new
            {
                InputDirectory = inputFull,
                FilesTotal = filesTotal,
                FilesZeroByte = filesZeroByte,
                FilesSkippedNonTile = filesSkippedNonTile,
                Report = report,
            };
            File.WriteAllText(outputPath, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }));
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
        Console.WriteLine("Usage: wowviewer-inspect pm4 t021-point-reference --input <directory> [--skip-point-candidates] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 T021 probe: runs Pm4PointReferenceProbe across non-zero-byte *.pm4 tiles.");
    }
}
