using System.Globalization;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

internal sealed record WindowGap(int MsurIndex, string Kind, long Start, long End);

internal sealed record WindowLayoutReport(
    string File,
    string Tile,
    int MsurCount,
    int MsviCount,
    int MslkCount,
    int MsvtCount,
    bool MsviContiguous,
    bool MslkContiguous,
    bool MsvtFirstUseOrder,
    IReadOnlyList<WindowGap> Gaps,
    string Disposition);

internal sealed record WindowLayoutSummary(
    string InputDirectory,
    int FilesTotal,
    int FilesWithObjects,
    int FilesContiguous,
    int FilesWithGap,
    long MsurTotal,
    long MsviPairs,
    long MsviFits,
    long MslkPairs,
    long MslkFits,
    long MsvtFirstUseFiles,
    IReadOnlyList<WindowLayoutReport> Files,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 324 US4 probe: confirms or refutes the MSUR -> MSVI / MSLK / MSVT window layout
/// across every object file. Checks that each window starts where the previous one ended, that the
/// windows cover MSVI and MSLK exactly, and that MSVT is in first-use order.
/// </summary>
internal static class Pm4MsurWindowSupport
{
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
        WindowLayoutSummary summary = AnalyzeDirectory(input);

        Console.WriteLine("PM4 MSUR window-layout audit (read-only; Spec 324 US4)");
        Console.WriteLine($"input: {summary.InputDirectory}");
        Console.WriteLine(Invariant($"files: {summary.FilesTotal} (with objects {summary.FilesWithObjects}, contiguous {summary.FilesContiguous}, gap {summary.FilesWithGap})"));
        Console.WriteLine(Invariant($"MSUR total: {summary.MsurTotal}"));
        Console.WriteLine(Invariant($"MSVI pairs: {summary.MsviFits}/{summary.MsviPairs} back-to-back"));
        Console.WriteLine(Invariant($"MSLK pairs: {summary.MslkFits}/{summary.MslkPairs} back-to-back"));
        Console.WriteLine(Invariant($"MSVT first-use order files: {summary.MsvtFirstUseFiles}/{summary.FilesWithObjects}"));
        Console.WriteLine();

        foreach (WindowLayoutReport report in summary.Files.Where(static f => f.Disposition == "gap"))
        {
            Console.WriteLine(Invariant($"GAP {report.File} tile={report.Tile} msur={report.MsurCount} msviContiguous={report.MsviContiguous} mslkContiguous={report.MslkContiguous} msvtFirstUse={report.MsvtFirstUseOrder}"));
            foreach (WindowGap gap in report.Gaps.Take(8))
                Console.WriteLine(Invariant($"  msur[{gap.MsurIndex}] {gap.Kind} start={gap.Start} end={gap.End}"));
        }

        Pm4AuditProbeCommon.WriteJson(output, summary);
    }

    public static WindowLayoutSummary AnalyzeDirectory(string inputDirectory)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        IReadOnlyList<Pm4AuditFile> files = Pm4AuditProbeCommon.EnumerateFiles(resolved);

        var reports = new List<WindowLayoutReport>(files.Count);
        int withObjects = 0, contiguous = 0, withGap = 0;
        long msurTotal = 0, msviPairs = 0, msviFits = 0, mslkPairs = 0, mslkFits = 0, msvtFirstUseFiles = 0;

        foreach (Pm4AuditFile file in files)
        {
            byte[] bytes = File.ReadAllBytes(file.Path);
            if (bytes.Length == 0)
                continue;

            Pm4ResearchDocument document;
            try
            {
                document = Pm4ResearchReader.Read(bytes, file.Path);
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            Pm4KnownChunkSet chunks = document.KnownChunks;
            IReadOnlyList<Pm4MsurEntry> surfaces = chunks.Msur;
            if (surfaces.Count == 0)
            {
                reports.Add(new WindowLayoutReport(file.FileName, file.TileLabel, 0,
                    chunks.Msvi.Count, chunks.Mslk.Count, chunks.Msvt.Count,
                    true, true, true, [], "no-objects"));
                continue;
            }

            withObjects++;
            msurTotal += surfaces.Count;

            var gaps = new List<WindowGap>();
            (bool msviContiguous, long pairs, long fits) = CheckWindows(
                surfaces, chunks.Msvi.Count, static s => s.MsviFirstIndex, static s => s.IndexCount, "msvi", gaps);
            msviPairs += pairs;
            msviFits += fits;

            (bool mslkContiguous, long mslkPairCount, long mslkFitCount) = CheckWindows(
                surfaces, chunks.Mslk.Count, static s => s._0x18, static s => s.AttributeMask, "mslk", gaps);
            mslkPairs += mslkPairCount;
            mslkFits += mslkFitCount;

            bool msvtFirstUse = CheckMsvtFirstUse(chunks.Msvi, chunks.Msvt.Count);
            if (msvtFirstUse)
                msvtFirstUseFiles++;

            string disposition = msviContiguous && mslkContiguous && msvtFirstUse && gaps.Count == 0 ? "contiguous" : "gap";
            if (disposition == "contiguous")
                contiguous++;
            else
                withGap++;

            reports.Add(new WindowLayoutReport(
                file.FileName, file.TileLabel, surfaces.Count,
                chunks.Msvi.Count, chunks.Mslk.Count, chunks.Msvt.Count,
                msviContiguous, mslkContiguous, msvtFirstUse, gaps, disposition));
        }

        return new WindowLayoutSummary(
            resolved, files.Count, withObjects, contiguous, withGap,
            msurTotal, msviPairs, msviFits, mslkPairs, mslkFits, msvtFirstUseFiles, reports,
            [
                "Read-only window-layout audit; no production reader or writer is changed.",
                "MSVI window: start = MSUR.0x14 (MsviFirstIndex), length = MSUR.0x01 (IndexCount).",
                "MSLK window: start = MSUR.0x18, length = MSUR.0x02 (AttributeMask, a count).",
                "MSVT first-use order: the first time each vertex index appears in MSVI it must equal the running distinct-vertex count.",
            ]);
    }

    private static (bool Contiguous, long Pairs, long Fits) CheckWindows(
        IReadOnlyList<Pm4MsurEntry> surfaces,
        int streamCount,
        Func<Pm4MsurEntry, uint> start,
        Func<Pm4MsurEntry, uint> length,
        string kind,
        List<WindowGap> gaps)
    {
        bool contiguous = true;
        long pairs = 0, fits = 0;
        var covered = streamCount > 0 ? new bool[streamCount] : [];

        for (int i = 0; i < surfaces.Count; i++)
        {
            uint windowStart = start(surfaces[i]);
            uint windowLength = length(surfaces[i]);
            long windowEnd = (long)windowStart + windowLength;

            if (windowEnd > streamCount)
            {
                contiguous = false;
                gaps.Add(new WindowGap(i, $"{kind}-out-of-range", windowStart, windowEnd));
            }
            else
            {
                for (long c = windowStart; c < windowEnd; c++)
                    covered[c] = true;
            }

            if (i + 1 >= surfaces.Count)
                continue;

            pairs++;
            uint nextStart = start(surfaces[i + 1]);
            if (windowEnd == nextStart)
            {
                fits++;
            }
            else
            {
                contiguous = false;
                string gapKind = nextStart > windowEnd ? $"{kind}-gap" : $"{kind}-overlap";
                gaps.Add(new WindowGap(i, gapKind, windowEnd, nextStart));
            }
        }

        // Exact coverage: every stream entry covered once (no gaps, no overlaps).
        if (streamCount > 0)
        {
            int coveredCount = 0;
            foreach (bool c in covered)
            {
                if (c)
                    coveredCount++;
            }
            if (coveredCount != streamCount)
            {
                contiguous = false;
                gaps.Add(new WindowGap(-1, $"{kind}-coverage", coveredCount, streamCount));
            }
        }

        return (contiguous, pairs, fits);
    }

    private static bool CheckMsvtFirstUse(IReadOnlyList<uint> msvi, int msvtCount)
    {
        if (msvtCount == 0)
            return msvi.Count == 0;

        var seen = new bool[msvtCount];
        int distinct = 0;
        foreach (uint index in msvi)
        {
            if (index >= msvtCount)
                return false;
            if (seen[index])
                continue;
            if (index != distinct)
                return false;
            seen[index] = true;
            distinct++;
        }

        return distinct == msvtCount;
    }

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 msur-window --input <directory> [--output <json>]");
        Console.WriteLine("  Read-only Spec 324 US4: MSUR -> MSVI / MSLK / MSVT window contiguity audit.");
    }
}
