using System.Globalization;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Read-only triage for the development tiles the Spec 317 rebuild does not cover. For each
/// requested tile it reports whether the development minimap exists and whether it is flat
/// (ocean / empty), the WDL height span and flatness, and a coarse classification so the
/// interior terrain targets can be separated from the ocean/edge slots before any donor work.
/// </summary>
internal static class DevelopmentMissingTriageSupport
{
    private const string Usage =
        "development-missing-triage --tiles <x_y,...> --minimap-dir <dir> --wdl <development.wdl> " +
        "--out <triage.json>";

    private const float MinimapFlatRange = 4f;
    private const float WdlFlatEpsilon = 0.5f;

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
    };

    internal sealed record TileTriage(
        int TileX,
        int TileY,
        bool Edge,
        bool MinimapExists,
        float? MinimapMean,
        float? MinimapStd,
        float? MinimapRange,
        bool MinimapFlat,
        bool WdlExists,
        float? WdlSpanYd,
        bool WdlFlat,
        string Classification);

    internal sealed record TriagePayload(
        int Tiles,
        int Interior,
        int OceanOrEdge,
        int NoMinimap,
        IReadOnlyList<TileTriage> Rows);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out string? tilesText, out string? minimapDir, out string? wdlPath,
                out string? outPath, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            var tiles = new List<(int X, int Y)>();
            foreach (string token in tilesText!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!TryParseTile(token, out int x, out int y))
                {
                    Console.Error.WriteLine($"development-missing-triage: bad tile token '{token}'");
                    return 2;
                }
                tiles.Add((x, y));
            }

            WdlSummary wdl = WdlSummaryReader.Read(wdlPath!);
            var rows = new List<TileTriage>(tiles.Count);
            foreach ((int x, int y) in tiles.OrderBy(t => t.Y).ThenBy(t => t.X))
            {
                bool edge = x <= 1 || y <= 1 || x >= 62 || y >= 62;
                string png = Path.Combine(minimapDir!, $"development_{x}_{y}.png");
                bool minimapExists = File.Exists(png);
                float? mean = null, std = null, range = null;
                bool minimapFlat = true;
                if (minimapExists)
                {
                    (mean, std, range) = MinimapStats(png);
                    minimapFlat = range is null || range.Value < MinimapFlatRange;
                }

                bool wdlExists = wdl.TryGetTile(x, y, out WdlTileSummary? summary) && summary is not null;
                float? span = null;
                bool wdlFlat = true;
                if (wdlExists && summary is not null)
                {
                    float min = float.MaxValue, max = float.MinValue;
                    foreach (short h in summary.OuterHeights)
                    {
                        float v = h;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                    foreach (short h in summary.InnerHeights)
                    {
                        float v = h;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }
                    span = min == float.MaxValue ? 0f : max - min;
                    wdlFlat = span.Value < WdlFlatEpsilon;
                }

                string classification;
                if (!minimapExists) classification = "no-minimap";
                else if (minimapFlat && wdlFlat) classification = "ocean-or-flat";
                else if (minimapFlat) classification = "minimap-flat";
                else classification = "terrain";

                rows.Add(new TileTriage(
                    x, y, edge, minimapExists,
                    mean is null ? null : MathF.Round(mean.Value, 2),
                    std is null ? null : MathF.Round(std.Value, 2),
                    range is null ? null : MathF.Round(range.Value, 2),
                    minimapFlat, wdlExists,
                    span is null ? null : MathF.Round(span.Value, 2),
                    wdlFlat, classification));
            }

            var payload = new TriagePayload(
                rows.Count,
                rows.Count(r => r.Classification == "terrain"),
                rows.Count(r => r.Classification == "ocean-or-flat"),
                rows.Count(r => r.Classification == "no-minimap"),
                rows);

            string? directory = Path.GetDirectoryName(Path.GetFullPath(outPath!));
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);
            File.WriteAllText(outPath!, JsonSerializer.Serialize(payload, Json));

            Console.WriteLine(
                $"development-missing-triage: tiles={payload.Tiles} terrain={payload.Interior} " +
                $"ocean_or_flat={payload.OceanOrEdge} no_minimap={payload.NoMinimap} out={outPath}");
            return 0;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-missing-triage: {ex.Message}");
            return 3;
        }
    }

    private static (float Mean, float Std, float Range) MinimapStats(string path)
    {
        using Image<Rgba32> image = Image.Load<Rgba32>(path);
        double sum = 0, sumSq = 0;
        float min = float.MaxValue, max = float.MinValue;
        long count = 0;
        for (int y = 0; y < image.Height; y++)
        for (int x = 0; x < image.Width; x++)
        {
            Rgba32 p = image[x, y];
            float lum = (p.R + p.G + p.B) / 3f;
            sum += lum;
            sumSq += lum * lum;
            if (lum < min) min = lum;
            if (lum > max) max = lum;
            count++;
        }
        if (count == 0) return (0f, 0f, 0f);
        double mean = sum / count;
        double variance = Math.Max(0, (sumSq / count) - (mean * mean));
        return ((float)mean, (float)Math.Sqrt(variance), max - min);
    }

    private static bool TryParseArgs(
        string[] args,
        out string? tiles,
        out string? minimapDir,
        out string? wdlPath,
        out string? outPath,
        out string? error)
    {
        tiles = null;
        minimapDir = null;
        wdlPath = null;
        outPath = null;
        error = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--tiles": tiles = Next(args, ref i); break;
                case "--minimap-dir": minimapDir = Next(args, ref i); break;
                case "--wdl": wdlPath = Next(args, ref i); break;
                case "--out": outPath = Next(args, ref i); break;
                default:
                    error = $"unknown argument: {args[i]}";
                    return false;
            }
        }
        if (string.IsNullOrWhiteSpace(tiles) || string.IsNullOrWhiteSpace(minimapDir) ||
            string.IsNullOrWhiteSpace(wdlPath) || string.IsNullOrWhiteSpace(outPath))
        {
            error = "missing required argument (--tiles, --minimap-dir, --wdl, --out)";
            return false;
        }
        return true;
    }

    private static string? Next(string[] args, ref int index)
    {
        if (index + 1 >= args.Length) return null;
        index++;
        return args[index];
    }

    private static bool TryParseTile(string text, out int x, out int y)
    {
        x = 0;
        y = 0;
        string[] parts = text.Split('_');
        return parts.Length == 2 &&
               int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out x) &&
               int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out y);
    }
}
