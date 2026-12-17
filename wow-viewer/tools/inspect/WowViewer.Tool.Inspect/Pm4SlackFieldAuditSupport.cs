using System.Buffers.Binary;
using System.Globalization;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

internal sealed record SlackFieldOutlier(string File, string Tile, string Value);

internal sealed record SlackFieldAudit(
    string Chunk,
    string Field,
    int Offset,
    int Width,
    string Expected,
    int DistinctValues,
    IReadOnlyDictionary<string, long> Counts,
    IReadOnlyList<SlackFieldOutlier> Outliers,
    string Disposition,
    string? Rival);

internal sealed record SlackFieldAuditReport(
    string InputDirectory,
    int FilesTotal,
    int FilesNonZero,
    int FilesStub,
    IReadOnlyList<SlackFieldAudit> Fields,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 324 US1 probe: audits every constant/reserved PM4 field for hidden signal across
/// the whole corpus. Reports each field's offset, width, expected constant, observed distribution,
/// outliers and disposition (constant / signal / insufficient-data).
/// </summary>
internal static class Pm4SlackFieldAuditSupport
{
    private const int MaxOutliers = 100;
    private const int TopCounts = 12;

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
        SlackFieldAuditReport report = AnalyzeDirectory(input);

        Console.WriteLine("PM4 slack-field audit (read-only; Spec 324 US1)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (non-zero {report.FilesNonZero}, stub {report.FilesStub})"));
        Console.WriteLine();
        Console.WriteLine("=== FIELDS (chunk.field offset width expected distinct disposition)");
        foreach (SlackFieldAudit field in report.Fields)
        {
            Console.WriteLine(Invariant(
                $"{field.Field,-18} off=0x{field.Offset:X2} w={field.Width} expected={field.Expected,-8} distinct={field.DistinctValues,6} disposition={field.Disposition}"));
            string top = string.Join(", ", field.Counts.Take(6).Select(static kv => $"{kv.Key}:{kv.Value}"));
            Console.WriteLine($"    counts: {top}");
            if (field.Outliers.Count > 0)
            {
                string sample = string.Join(", ", field.Outliers.Take(4).Select(static o => $"{o.File}={o.Value}"));
                Console.WriteLine($"    outliers({field.Outliers.Count}): {sample}");
            }
            if (field.Rival is not null)
                Console.WriteLine($"    rival: {field.Rival}");
        }

        Pm4AuditProbeCommon.WriteJson(output, report);
    }

    public static SlackFieldAuditReport AnalyzeDirectory(string inputDirectory)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        IReadOnlyList<Pm4AuditFile> files = Pm4AuditProbeCommon.EnumerateFiles(resolved);

        var accumulators = BuildAccumulators();
        int nonZero = 0, stub = 0;

        foreach (Pm4AuditFile file in files)
        {
            byte[] bytes = File.ReadAllBytes(file.Path);
            if (bytes.Length == 0)
            {
                stub++;
                continue;
            }

            Pm4ResearchDocument document;
            try
            {
                document = Pm4ResearchReader.Read(bytes, file.Path);
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            if (document.Chunks.Count == 0)
            {
                stub++;
                continue;
            }
            nonZero++;

            foreach (Pm4ChunkRecord chunk in document.Chunks)
            {
                switch (chunk.Signature)
                {
                    case "MSHD":
                        AccumulateMshd(accumulators, chunk.Payload, file);
                        break;
                    case "MSLK":
                        AccumulateFixed(accumulators["MSLK.0x02"], chunk.Payload, 20, 2, 2, file, static p => BinaryPrimitives.ReadUInt16LittleEndian(p));
                        break;
                    case "MPRL":
                        AccumulateFixed(accumulators["MPRL.0x02"], chunk.Payload, 24, 2, 2, file, static p => BinaryPrimitives.ReadInt16LittleEndian(p));
                        AccumulateFixed(accumulators["MPRL.0x06"], chunk.Payload, 24, 6, 2, file, static p => BinaryPrimitives.ReadUInt16LittleEndian(p));
                        break;
                    case "MSUR":
                        AccumulateFixed(accumulators["MSUR.0x03"], chunk.Payload, 32, 3, 1, file, static p => p[0]);
                        break;
                    case "MPRR":
                        AccumulateMprrLeaf06(accumulators["MPRR.leaf.0x06"], chunk.Payload, file);
                        break;
                }
            }
        }

        var fields = new List<SlackFieldAudit>(accumulators.Count);
        foreach (FieldAccumulator accumulator in accumulators.Values)
            fields.Add(accumulator.ToAudit());

        return new SlackFieldAuditReport(
            resolved,
            files.Count,
            nonZero,
            stub,
            fields,
            [
                "Read-only variance audit over every PM4 file; no production reader or writer is changed.",
                "MPRR leaf +0x06 was already closed by Spec 306 T007-T009 (constant zero across 4,287,660 blocks); this audit re-confirms it in the same pass and does not re-run that probe.",
                "MSHD a/b/c are expected to vary (multi-tile rectangle fields, Spec 279 Q02); they are reported as signal with the rectangle rival.",
                "A non-constant field is reported as signal with a named rival; no meaning is claimed without a control.",
            ]);
    }

    private static Dictionary<string, FieldAccumulator> BuildAccumulators()
    {
        var map = new Dictionary<string, FieldAccumulator>(StringComparer.Ordinal);
        void Add(string chunk, string field, int offset, int width, string expected, string? rival)
            => map[field] = new FieldAccumulator(chunk, field, offset, width, expected, rival);

        Add("MSHD", "MSHD.zero0", 0x0C, 4, "0", null);
        Add("MSHD", "MSHD.zero1", 0x10, 4, "0", null);
        Add("MSHD", "MSHD.zero2", 0x14, 4, "0", null);
        Add("MSHD", "MSHD.zero3", 0x18, 4, "0", null);
        Add("MSHD", "MSHD.zero4", 0x1C, 4, "0", null);
        Add("MSHD", "MSHD.a", 0x00, 4, "varies", "multi-tile rectangle overlap (Spec 279 Q02) or per-tile coordinate");
        Add("MSHD", "MSHD.b", 0x04, 4, "varies", "constant over a neighbouring-tile group (Spec 279 Q02) or region id");
        Add("MSHD", "MSHD.c", 0x08, 4, "varies", "multi-tile rectangle overlap (Spec 279 Q02) or per-tile coordinate");
        Add("MSLK", "MSLK.0x02", 2, 2, "0", "build/version marker or per-record padding");
        Add("MPRL", "MPRL.0x02", 2, 2, "-1", "build/version marker or per-record padding");
        Add("MPRL", "MPRL.0x06", 6, 2, "0x8000", "build/version marker or per-record flag");
        Add("MSUR", "MSUR.0x03", 3, 1, "0", "build/version marker or per-record padding");
        Add("MPRR", "MPRR.leaf.0x06", 6, 2, "0", "hidden per-leaf height or flag");
        return map;
    }

    private static void AccumulateMshd(Dictionary<string, FieldAccumulator> accumulators, byte[] payload, Pm4AuditFile file)
    {
        if (payload.Length < 32)
            return;

        accumulators["MSHD.a"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0, 4)));
        accumulators["MSHD.b"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(4, 4)));
        accumulators["MSHD.c"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(8, 4)));
        accumulators["MSHD.zero0"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0x0C, 4)));
        accumulators["MSHD.zero1"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0x10, 4)));
        accumulators["MSHD.zero2"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0x14, 4)));
        accumulators["MSHD.zero3"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0x18, 4)));
        accumulators["MSHD.zero4"].Add(file, BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0x1C, 4)));
    }

    private static void AccumulateFixed(
        FieldAccumulator accumulator,
        byte[] payload,
        int stride,
        int offset,
        int width,
        Pm4AuditFile file,
        Func<ReadOnlySpan<byte>, long> read)
    {
        for (int position = 0; position + stride <= payload.Length; position += stride)
            accumulator.Add(file, read(payload.AsSpan(position + offset, width)));
    }

    private static void AccumulateMprrLeaf06(FieldAccumulator accumulator, byte[] payload, Pm4AuditFile file)
    {
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(payload);
        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf)
                continue;
            accumulator.Add(file, block.Pair1High);
        }
    }

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 slack-field-audit --input <directory> [--output <json>]");
        Console.WriteLine("  Read-only Spec 324 US1: variance audit of every constant/reserved PM4 field.");
    }

    private sealed class FieldAccumulator(string chunk, string field, int offset, int width, string expected, string? rival)
    {
        private readonly Dictionary<long, long> _counts = [];
        private readonly Dictionary<string, (string Tile, long Value)> _fileValues = new(StringComparer.Ordinal);

        public void Add(Pm4AuditFile file, long value)
        {
            _counts[value] = _counts.TryGetValue(value, out long existing) ? existing + 1 : 1;
            if (!_fileValues.ContainsKey(file.FileName))
                _fileValues[file.FileName] = (file.TileLabel, value);
        }

        public SlackFieldAudit ToAudit()
        {
            long total = _counts.Values.Sum();
            if (total == 0)
            {
                return new SlackFieldAudit(chunk, field, offset, width, expected, 0,
                    new Dictionary<string, long>(), [], "insufficient-data", null);
            }

            long majority = _counts.OrderByDescending(static kv => kv.Value).ThenBy(static kv => kv.Key).First().Key;
            bool expectedVaries = string.Equals(expected, "varies", StringComparison.Ordinal);
            string disposition = _counts.Count == 1 ? "constant" : "signal";

            var top = _counts
                .OrderByDescending(static kv => kv.Value)
                .ThenBy(static kv => kv.Key)
                .Take(TopCounts)
                .ToDictionary(static kv => Format(kv.Key), static kv => kv.Value, StringComparer.Ordinal);
            long other = _counts
                .OrderByDescending(static kv => kv.Value)
                .ThenBy(static kv => kv.Key)
                .Skip(TopCounts)
                .Sum(static kv => kv.Value);
            if (other > 0)
                top["other"] = other;

            var outliers = new List<SlackFieldOutlier>();
            if (!expectedVaries && _counts.Count > 1)
            {
                foreach (var pair in _fileValues.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
                {
                    if (pair.Value.Value == majority)
                        continue;
                    outliers.Add(new SlackFieldOutlier(pair.Key, pair.Value.Tile, Format(pair.Value.Value)));
                    if (outliers.Count >= MaxOutliers)
                        break;
                }
            }

            string? rivalText = disposition == "signal" ? rival : null;
            return new SlackFieldAudit(chunk, field, offset, width, expected, _counts.Count, top, outliers, disposition, rivalText);
        }

        private static string Format(long value)
            => value is >= 0 and <= 0xFFFF ? $"0x{value:X}" : value.ToString(CultureInfo.InvariantCulture);
    }
}
