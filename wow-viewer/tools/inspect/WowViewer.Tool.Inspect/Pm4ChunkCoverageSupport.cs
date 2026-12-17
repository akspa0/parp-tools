using System.Globalization;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

internal sealed record UncoveredRange(int Offset, int Length, string Hex);

internal sealed record ChunkSizeMismatch(string Chunk, int Declared, int RecordSum, int Remainder);

internal sealed record ChunkCoverageReport(
    string File,
    string Tile,
    int FileSize,
    int ChunkCoveredBytes,
    IReadOnlyList<UncoveredRange> UncoveredRanges,
    IReadOnlyList<ChunkSizeMismatch> ChunkSizeMismatches,
    string Disposition);

internal sealed record ChunkCoverageSummary(
    string InputDirectory,
    int FilesTotal,
    int FilesStub,
    int FilesCovered,
    int FilesWithGap,
    long TotalFileBytes,
    long TotalChunkCoveredBytes,
    long TotalUncoveredBytes,
    IReadOnlyList<ChunkCoverageReport> Files,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 324 US2 probe: compares each PM4 file's size with the sum of chunk headers and
/// payloads, and each chunk's declared size with the sum of its records. Reports any uncovered byte
/// range with offset, length and hex.
/// </summary>
internal static class Pm4ChunkCoverageSupport
{
    private const int MaxHexBytes = 64;

    private static readonly Dictionary<string, int> RecordStrides = new(StringComparer.Ordinal)
    {
        ["MVER"] = 4,
        ["MSHD"] = 32,
        ["MSLK"] = 20,
        ["MSPV"] = 12,
        ["MSPI"] = 4,
        ["MSVT"] = 12,
        ["MSVI"] = 4,
        ["MSUR"] = 32,
        ["MSCN"] = 12,
        ["MPRL"] = 24,
        ["MPRR"] = 16,
        ["MDBH"] = 4,
        ["MDBI"] = 4,
        ["MDOS"] = 8,
        ["MDSF"] = 8,
    };

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Pm4AuditProbeCommon.Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        string? output = Pm4AuditProbeCommon.Option(args, "--output", "-o");
        ChunkCoverageSummary summary = AnalyzeDirectory(input);

        Console.WriteLine("PM4 chunk-coverage audit (read-only; Spec 324 US2)");
        Console.WriteLine($"input: {summary.InputDirectory}");
        Console.WriteLine(Invariant($"files: {summary.FilesTotal} (stub {summary.FilesStub}, covered {summary.FilesCovered}, gap {summary.FilesWithGap})"));
        Console.WriteLine(Invariant($"bytes: file={summary.TotalFileBytes} chunkCovered={summary.TotalChunkCoveredBytes} uncovered={summary.TotalUncoveredBytes}"));
        Console.WriteLine();

        foreach (ChunkCoverageReport report in summary.Files.Where(static f => f.Disposition == "gap"))
        {
            Console.WriteLine(Invariant($"GAP {report.File} tile={report.Tile} size={report.FileSize} covered={report.ChunkCoveredBytes}"));
            foreach (UncoveredRange range in report.UncoveredRanges)
                Console.WriteLine(Invariant($"  uncovered off=0x{range.Offset:X} len={range.Length} hex={range.Hex}"));
            foreach (ChunkSizeMismatch mismatch in report.ChunkSizeMismatches)
                Console.WriteLine(Invariant($"  mismatch {mismatch.Chunk} declared={mismatch.Declared} recordSum={mismatch.RecordSum} remainder={mismatch.Remainder}"));
        }

        Pm4AuditProbeCommon.WriteJson(output, summary);
    }

    public static ChunkCoverageSummary AnalyzeDirectory(string inputDirectory)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        IReadOnlyList<Pm4AuditFile> files = Pm4AuditProbeCommon.EnumerateFiles(resolved);

        var reports = new List<ChunkCoverageReport>(files.Count);
        int stub = 0, covered = 0, gap = 0;
        long totalFile = 0, totalCovered = 0, totalUncovered = 0;

        foreach (Pm4AuditFile file in files)
        {
            byte[] bytes = File.ReadAllBytes(file.Path);
            totalFile += bytes.Length;

            if (bytes.Length == 0)
            {
                stub++;
                reports.Add(new ChunkCoverageReport(file.FileName, file.TileLabel, 0, 0, [], [], "stub"));
                continue;
            }

            Pm4ResearchDocument document;
            try
            {
                document = Pm4ResearchReader.Read(bytes, file.Path);
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                gap++;
                reports.Add(new ChunkCoverageReport(file.FileName, file.TileLabel, bytes.Length, 0,
                    [new UncoveredRange(0, bytes.Length, Hex(bytes, 0, bytes.Length))], [], "gap"));
                totalUncovered += bytes.Length;
                continue;
            }

            if (document.Chunks.Count == 0)
            {
                stub++;
                reports.Add(new ChunkCoverageReport(file.FileName, file.TileLabel, bytes.Length, 0, [], [], "stub"));
                continue;
            }

            int chunkCovered = 0;
            var coveredRanges = new List<(int Start, int End)>();
            var mismatches = new List<ChunkSizeMismatch>();

            foreach (Pm4ChunkRecord chunk in document.Chunks)
            {
                int start = chunk.HeaderOffset;
                int end = chunk.DataOffset + (int)chunk.Size;
                chunkCovered += end - start;
                coveredRanges.Add((start, end));

                if (RecordStrides.TryGetValue(chunk.Signature, out int stride) && stride > 0)
                {
                    int declared = (int)chunk.Size;
                    int recordSum = (declared / stride) * stride;
                    int remainder = declared - recordSum;
                    if (remainder != 0)
                        mismatches.Add(new ChunkSizeMismatch(chunk.Signature, declared, recordSum, remainder));
                }
            }

            var uncovered = FindUncovered(coveredRanges, bytes);
            totalCovered += chunkCovered;
            totalUncovered += uncovered.Sum(static r => (long)r.Length);

            string disposition = uncovered.Count > 0 || mismatches.Count > 0 ? "gap" : "covered";
            if (disposition == "gap")
                gap++;
            else
                covered++;

            reports.Add(new ChunkCoverageReport(
                file.FileName, file.TileLabel, bytes.Length, chunkCovered, uncovered, mismatches, disposition));
        }

        return new ChunkCoverageSummary(
            resolved, files.Count, stub, covered, gap, totalFile, totalCovered, totalUncovered, reports,
            [
                "Read-only coverage audit; no production reader or writer is changed.",
                "Chunk-covered bytes are the sum of 8-byte headers plus declared payload sizes.",
                "Uncovered ranges are bytes inside the file not covered by any chunk header or payload.",
                "Chunk-size mismatches are declared payload sizes that are not a whole multiple of the chunk's record stride.",
            ]);
    }

    private static List<UncoveredRange> FindUncovered(List<(int Start, int End)> ranges, byte[] bytes)
    {
        int fileSize = bytes.Length;
        var result = new List<UncoveredRange>();
        ranges.Sort(static (a, b) => a.Start.CompareTo(b.Start));
        int cursor = 0;
        foreach ((int start, int end) in ranges)
        {
            if (start > cursor)
                result.Add(new UncoveredRange(cursor, start - cursor, Hex(bytes, cursor, start - cursor)));
            if (end > cursor)
                cursor = end;
        }
        if (cursor < fileSize)
            result.Add(new UncoveredRange(cursor, fileSize - cursor, Hex(bytes, cursor, fileSize - cursor)));
        return result;
    }

    private static string Hex(byte[] bytes, int offset, int length)
    {
        if (bytes.Length == 0)
            return "(unavailable)";
        int count = Math.Min(Math.Min(length, MaxHexBytes), bytes.Length - offset);
        if (count <= 0)
            return "";
        return Convert.ToHexString(bytes, offset, count);
    }

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 chunk-coverage --input <directory> [--output <json>]");
        Console.WriteLine("  Read-only Spec 324 US2: inter-chunk padding/gap and chunk-size-vs-record-sum audit.");
    }
}
