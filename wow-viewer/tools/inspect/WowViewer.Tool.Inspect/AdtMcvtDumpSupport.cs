using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

/// <summary>
/// Diagnostic dump of per-MCNK base height (header 0x70) and MCVT relative heights for LK root ADTs,
/// read through <see cref="LkAdtReader"/> (the same reader the donor pipelines and the viewer's
/// round-trip checks use). Purpose: distinguish a genuine geometry defect (wild relative spans,
/// non-finite values, base-height steps between neighbouring chunks) from a renderer-side
/// interpretation defect when donor-written tiles render as spikes.
/// </summary>
internal static class AdtMcvtDumpSupport
{
    public static void Run(string[] args)
    {
        string? input = GetOpt(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <file.adt|directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        int firstValues = 18;
        string? firstOpt = GetOpt(args, "--first", "-f");
        if (firstOpt is not null) _ = int.TryParse(firstOpt, out firstValues);

        var files = File.Exists(input)
            ? new List<string> { input }
            : Directory.EnumerateFiles(input, "*.adt", SearchOption.AllDirectories).OrderBy(static p => p, StringComparer.Ordinal).ToList();

        if (files.Count == 0)
        {
            Console.Error.WriteLine($"Error: no .adt files under {input}");
            Environment.ExitCode = 1;
            return;
        }

        foreach (string path in files)
            DumpFile(path, firstValues);
    }

    /// <summary>
    /// Gate summary for one ADT: non-finite MCVT heights and the "inner-zero" defect signature (all 64
    /// inner odd/odd relative heights are zero while at least one outer vertex is non-zero). Used by
    /// <c>brush-apply</c>; the human dump above stays unchanged.
    /// </summary>
    internal static McvtGateResult AnalyzeFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        byte[] bytes = File.ReadAllBytes(path);
        string stem = Path.GetFileNameWithoutExtension(path);
        string[] parts = stem.Split('_');
        int tx = 0, ty = 0;
        if (parts.Length >= 3)
        {
            _ = int.TryParse(parts[^2], out tx);
            _ = int.TryParse(parts[^1], out ty);
        }

        LkAdtData adt = LkAdtReader.Read(bytes, null, null, tx, ty);
        int nonFinite = 0, innerZero = 0, wildSpans = 0, zeroBase = 0;
        var innerZeroChunks = new List<int>();
        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if (chunk.Heights.Length == 0)
                continue;

            float min = float.MaxValue, max = float.MinValue;
            bool anyOuterNonZero = false, allInnerZero = true;
            for (int i = 0; i < chunk.Heights.Length; i++)
            {
                float h = chunk.Heights[i];
                if (!float.IsFinite(h)) nonFinite++;
                if (h < min) min = h;
                if (h > max) max = h;
                var (x, y) = DonorHeight257Sampler.McvtToLocalDense(i);
                if ((x & 1) == 1 && (y & 1) == 1)
                {
                    if (h != 0f) allInnerZero = false;
                }
                else if (h != 0f) anyOuterNonZero = true;
            }

            if (chunk.BaseHeight == 0f) zeroBase++;
            if (max - min > 200f) wildSpans++;
            if (allInnerZero && anyOuterNonZero)
            {
                innerZero++;
                innerZeroChunks.Add((chunk.IndexY * 16) + chunk.IndexX);
            }
        }

        return new McvtGateResult(adt.Chunks.Count, nonFinite, innerZero, wildSpans, zeroBase, innerZeroChunks);
    }

    private static void DumpFile(string path, int firstValues)
    {
        string stem = Path.GetFileNameWithoutExtension(path);
        string[] parts = stem.Split('_');
        int tx = 0, ty = 0;
        if (parts.Length >= 3)
        {
            _ = int.TryParse(parts[^2], out tx);
            _ = int.TryParse(parts[^1], out ty);
        }

        byte[] bytes = File.ReadAllBytes(path);
        LkAdtData adt;
        try
        {
            adt = LkAdtReader.Read(bytes, null, null, tx, ty);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"{stem}: READ FAILED: {ex.Message}");
            return;
        }

        Console.WriteLine($"== {stem}  bytes={bytes.Length} chunks={adt.Chunks.Count}");

        double globalAbsMin = double.MaxValue, globalAbsMax = double.MinValue;
        int nonFinite = 0, wildSpans = 0, zeroBase = 0;

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if (chunk.Heights.Length == 0)
                continue;

            float min = float.MaxValue, max = float.MinValue;
            foreach (float h in chunk.Heights)
            {
                if (!float.IsFinite(h)) nonFinite++;
                if (h < min) min = h;
                if (h > max) max = h;
            }

            float absMin = chunk.BaseHeight + min;
            float absMax = chunk.BaseHeight + max;
            globalAbsMin = Math.Min(globalAbsMin, absMin);
            globalAbsMax = Math.Max(globalAbsMax, absMax);
            if (chunk.BaseHeight == 0f) zeroBase++;
            if (max - min > 200f) wildSpans++;

            Console.WriteLine(
                $"  chunk({chunk.IndexX,2},{chunk.IndexY,2}) base={chunk.BaseHeight,9:F3} " +
                $"rel[min={min,9:F3} max={max,9:F3} span={max - min,9:F3}] abs[min={absMin,9:F3} max={absMax,9:F3}]");
        }

        Console.WriteLine(
            $"  SUMMARY abs[min={globalAbsMin:F3} max={globalAbsMax:F3}] nonFinite={nonFinite} " +
            $"wildSpans(>200yd)={wildSpans} zeroBaseChunks={zeroBase}");

        // Full 145-value dump of chunk (0,0) in MCVT index order for eyeballing row smoothness.
        LkMcnkData? first = adt.Chunks.FirstOrDefault(static c => c.IndexX == 0 && c.IndexY == 0 && c.Heights.Length > 0);
        if (first is null)
            return;

        var sb = new System.Text.StringBuilder();
        for (int i = 0; i < first.Heights.Length && i < Math.Max(firstValues, 0); i++)
            sb.Append(first.Heights[i].ToString("F2")).Append(' ');
        Console.WriteLine($"  chunk(0,0) first{Math.Min(firstValues, first.Heights.Length)} rel: {sb}");

        // Row-wise view: interleaved rows of 9 outer + 8 inner, absolute Z.
        sb.Clear();
        int idx = 0;
        for (int row = 0; row < 17 && idx < first.Heights.Length; row++)
        {
            int count = (row & 1) == 0 ? 9 : 8;
            sb.Append("    row").Append(row).Append('(').Append(count).Append("):");
            for (int k = 0; k < count && idx < first.Heights.Length; k++, idx++)
                sb.Append(' ').Append((first.BaseHeight + first.Heights[idx]).ToString("F2"));
            sb.AppendLine();
        }
        Console.WriteLine($"  chunk(0,0) absolute rows (interleaved 9/8):");
        Console.Write(sb.ToString());
    }

    internal sealed record McvtGateResult(
        int Chunks, int NonFinite, int InnerZero, int WildSpans, int ZeroBase,
        IReadOnlyList<int> InnerZeroChunks);

    private static string? GetOpt(string[] args, string longName, string shortName)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase)
                || string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        }
        return null;
    }
}
