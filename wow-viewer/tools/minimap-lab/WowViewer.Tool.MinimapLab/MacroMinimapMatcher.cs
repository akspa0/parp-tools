using System.Collections.Concurrent;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// A 64x64 tile minimap mosaic reduced to luminance (for display and validity statistics),
/// a Sobel gradient/edge <see cref="Feature"/> channel (the sole matching signal), and a
/// per-pixel validity mask. Validity excludes black, flat/blank, dark uniform, and
/// near-white-with-dark-text tiles while retaining textured snow.
/// </summary>
public sealed record MacroMosaic(
    int GridTiles,
    int PixelsPerTile,
    float[] Luminance,
    float[] Feature,
    byte[] Validity,
    bool[] TilePresent,
    int ValidTileCount,
    int MinTileX,
    int MaxTileX,
    int MinTileY,
    int MaxTileY)
{
    public int SidePixels => GridTiles * PixelsPerTile;
}

/// <summary>
/// Reflection applied to a donor window before structural matching.
/// <see cref="FlipX"/> mirrors left/right, <see cref="FlipY"/> mirrors top/bottom,
/// and <see cref="Rotate180"/> applies both reflections.
/// </summary>
public enum MirrorMode
{
    None = 0,
    FlipX = 1,
    FlipY = 2,
    Rotate180 = 3,
}

public sealed record MacroMatchCandidate(
    string DonorMap,
    string DonorEra,
    string DonorMinimapRoot,
    int WindowTiles,
    float Correlation,
    double OffsetXTiles,
    double OffsetYTiles,
    int DevPixelX,
    int DevPixelY,
    int DonorPixelX,
    int DonorPixelY,
    int ValidPixels,
    MirrorMode Mirror = MirrorMode.None);

public sealed record MacroRegion(
    string DonorMap,
    string DonorEra,
    string DonorMinimapRoot,
    int WindowTiles,
    float Correlation,
    double OffsetXTiles,
    double OffsetYTiles,
    int DevPixelX,
    int DevPixelY,
    int DonorPixelX,
    int DonorPixelY,
    int DevTileMinX,
    int DevTileMaxX,
    int DevTileMinY,
    int DevTileMaxY,
    int DonorTileMinX,
    int DonorTileMaxX,
    int DonorTileMinY,
    int DonorTileMaxY,
    int ValidPixels,
    MirrorMode Mirror = MirrorMode.None)
{
    public int TileCount => (DevTileMaxX - DevTileMinX + 1) * (DevTileMaxY - DevTileMinY + 1);
}

public sealed record MacroMatchOptions(
    float MinR = 0.50f,
    IReadOnlyList<int>? WindowTiles = null,
    int MaxRegions = 24,
    int CoarseStridePx = 2,
    int RefineRadiusPx = 4,
    float MinTemplateValidFraction = 0.40f,
    float MinJointValidFraction = 0.40f,
    IReadOnlyList<MirrorMode>? MirrorModes = null)
{
    public IReadOnlyList<int> EffectiveWindowTiles => WindowTiles is { Count: > 0 } ? WindowTiles : [8, 12];
    public IReadOnlyList<MirrorMode> EffectiveMirrorModes =>
        MirrorModes is { Count: > 0 }
            ? MirrorModes
            : [MirrorMode.None, MirrorMode.FlipX, MirrorMode.FlipY, MirrorMode.Rotate180];

    public static string FormatMirrorMode(MirrorMode mode) => mode switch
    {
        MirrorMode.None => "none",
        MirrorMode.FlipX => "flipx",
        MirrorMode.FlipY => "flipy",
        MirrorMode.Rotate180 => "rot180",
        _ => throw new ArgumentOutOfRangeException(nameof(mode)),
    };
}

/// <summary>
/// Macro-scale minimap image matching and congealed-region selection.
/// Builds 64x64 tile mosaics at 8 px/tile, extracts a Sobel gradient/edge structural feature
/// channel, computes exact masked normalized cross-correlation over arbitrary sub-tile offsets
/// via a fast coarse-to-fine direct search, and selects non-overlapping macro regions so each
/// matched prefab stays coherent instead of becoming a per-tile quilt. No ADT, WDL, or donor
/// data is modified by this service.
/// </summary>
public static class MacroMinimapMatcher
{
    public const int GridTiles = 64;
    public const int PixelsPerTile = 8;
    public const float LuminanceFloor = 20f;
    public const float LocalDeviationFloor = 3.0f;
    public const float FeatureFloor = 2.0f;
    public const float TextMeanThreshold = 205f;
    public const float TextEdgeThreshold = 90f;
    public const float TextEdgeDensityThreshold = 0.12f;
    public const float DarkUniformMeanThreshold = 45f;
    public const float DarkUniformFeatureThreshold = 4.0f;
    private const int CoarseFactor = 2;
    private const int TopCoarsePeaksPerWindow = 3;
    private const float CoarseThresholdSlack = 0.12f;

    public static MacroMosaic BuildMosaic(string minimapsDir, string mapName, int pixelsPerTile = PixelsPerTile)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(minimapsDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        string fullDir = Path.GetFullPath(minimapsDir);
        return BuildMosaicFromReader(
            (x, y) =>
            {
                string path = Path.Combine(fullDir, $"{mapName}_{x}_{y}.png");
                return File.Exists(path) ? File.ReadAllBytes(path) : null;
            },
            pixelsPerTile);
    }

    /// <summary>
    /// Builds a mosaic from a tile PNG reader. Exposed for deterministic synthetic tests and
    /// for callers whose minimap tiles come from an archive rather than loose PNGs.
    /// </summary>
    public static MacroMosaic BuildMosaicFromReader(
        Func<int, int, byte[]?> tileReader,
        int pixelsPerTile = PixelsPerTile)
    {
        ArgumentNullException.ThrowIfNull(tileReader);
        if (pixelsPerTile <= 0)
            throw new ArgumentOutOfRangeException(nameof(pixelsPerTile));

        int side = GridTiles * pixelsPerTile;
        float[] lum = new float[side * side];
        bool[] present = new bool[GridTiles * GridTiles];

        for (int ty = 0; ty < GridTiles; ty++)
        {
            for (int tx = 0; tx < GridTiles; tx++)
            {
                byte[]? png = tileReader(tx, ty);
                if (png is null || png.Length == 0)
                    continue;

                using Image<Rgba32> image = Image.Load<Rgba32>(png);
                if (image.Width != pixelsPerTile || image.Height != pixelsPerTile)
                    image.Mutate(ctx => ctx.Resize(pixelsPerTile, pixelsPerTile, KnownResamplers.Bicubic));

                image.ProcessPixelRows(accessor =>
                {
                    for (int py = 0; py < pixelsPerTile; py++)
                    {
                        Span<Rgba32> row = accessor.GetRowSpan(py);
                        int dst = ((ty * pixelsPerTile + py) * side) + (tx * pixelsPerTile);
                        for (int px = 0; px < pixelsPerTile; px++)
                        {
                            Rgba32 c = row[px];
                            lum[dst + px] = (0.299f * c.R) + (0.587f * c.G) + (0.114f * c.B);
                        }
                    }
                });
                present[(ty * GridTiles) + tx] = true;
            }
        }

        float[] feature = ComputeStructuralFeature(lum, side);
        byte[] valid = ComputeValidity(lum, feature, side, Math.Max(1, pixelsPerTile / 4), GridTiles, pixelsPerTile);
        return Summarize(lum, feature, valid, present, GridTiles, pixelsPerTile);
    }

    public static MacroMosaic Downsample(MacroMosaic source, int factor = CoarseFactor)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (factor <= 0 || source.PixelsPerTile % factor != 0)
            throw new ArgumentException("Downsample factor must divide PixelsPerTile.", nameof(factor));

        int ppt = source.PixelsPerTile / factor;
        int side = source.GridTiles * ppt;
        float[] lum = new float[side * side];
        int srcSide = source.SidePixels;
        float inv = 1f / (factor * factor);

        for (int y = 0; y < side; y++)
        {
            for (int x = 0; x < side; x++)
            {
                float sum = 0f;
                for (int dy = 0; dy < factor; dy++)
                {
                    int srcRow = (y * factor + dy) * srcSide + (x * factor);
                    for (int dx = 0; dx < factor; dx++)
                        sum += source.Luminance[srcRow + dx];
                }
                lum[y * side + x] = sum * inv;
            }
        }

        float[] feature = ComputeStructuralFeature(lum, side);
        byte[] valid = ComputeValidity(lum, feature, side, Math.Max(1, ppt / 4), source.GridTiles, ppt);
        return Summarize(lum, feature, valid, source.TilePresent, source.GridTiles, ppt);
    }

    /// <summary>
    /// Exact masked normalized cross-correlation of a WxW template at development offset
    /// <paramref name="devX"/>,<paramref name="devY"/>. Correlation is computed only over
    /// jointly valid pixels; returns -1 when fewer than the required fraction overlap.
    /// </summary>
    public static float MaskedNcc(
        MacroMosaic dev,
        float[] template,
        byte[] templateValid,
        int templateSize,
        int devX,
        int devY,
        float minJointValidFraction,
        int templateValidSum,
        out int validPixels)
    {
        ArgumentNullException.ThrowIfNull(dev);
        ArgumentNullException.ThrowIfNull(template);
        ArgumentNullException.ThrowIfNull(templateValid);
        validPixels = 0;
        if (templateSize <= 0 || template.Length < templateSize * templateSize ||
            templateValid.Length < templateSize * templateSize)
            throw new ArgumentException("Invalid template dimensions.");

        int side = dev.SidePixels;
        if (devX < 0 || devY < 0 || devX + templateSize > side || devY + templateSize > side)
            return -1f;

        float required = minJointValidFraction * templateValidSum;
        float[] a = dev.Feature;
        byte[] av = dev.Validity;

        float n = 0f, sA = 0f, sA2 = 0f, sB = 0f, sB2 = 0f, sAB = 0f;
        for (int y = 0; y < templateSize; y++)
        {
            int aRow = ((devY + y) * side) + devX;
            int bRow = y * templateSize;
            for (int x = 0; x < templateSize; x++)
            {
                int bi = bRow + x;
                if (templateValid[bi] == 0)
                    continue;
                int ai = aRow + x;
                if (av[ai] == 0)
                    continue;

                float value = a[ai];
                float tmpl = template[bi];
                n += 1f;
                sA += value;
                sA2 += value * value;
                sB += tmpl;
                sB2 += tmpl * tmpl;
                sAB += value * tmpl;
            }
        }

        validPixels = (int)n;
        if (n <= 0f || n < required)
            return -1f;

        float varA = MathF.Max(sA2 - (sA * sA / n), 1e-6f);
        float varB = MathF.Max(sB2 - (sB * sB / n), 1e-6f);
        float denom = MathF.Sqrt(varA * varB);
        if (denom <= 0f || !float.IsFinite(denom))
            return -1f;

        return Math.Clamp((sAB - (sA * sB / n)) / denom, -1f, 1f);
    }

    /// <summary>
    /// Finds all macro peaks for one donor map across the requested window sizes, refining
    /// coarse peaks at full 8 px/tile resolution so offsets are sub-tile accurate.
    /// </summary>
    public static IReadOnlyList<MacroMatchCandidate> FindCandidates(
        MacroMosaic dev,
        MacroMosaic donor,
        string donorMap,
        string donorEra,
        string donorMinimapRoot,
        MacroMatchOptions options)
    {
        ArgumentNullException.ThrowIfNull(dev);
        ArgumentNullException.ThrowIfNull(donor);
        ArgumentNullException.ThrowIfNull(options);

        if (donor.ValidTileCount == 0 || dev.ValidTileCount == 0)
            return [];

        MacroMosaic coarseDev = Downsample(dev, CoarseFactor);
        MacroMosaic coarseDonor = Downsample(donor, CoarseFactor);
        int coarsePpt = coarseDev.PixelsPerTile;
        int coarseSide = coarseDev.SidePixels;
        int fullPpt = dev.PixelsPerTile;
        int fullSide = dev.SidePixels;
        int coarseStride = Math.Max(1, options.CoarseStridePx);
        int refineRadius = Math.Max(0, options.RefineRadiusPx);
        float coarseMinR = MathF.Max(0f, options.MinR - CoarseThresholdSlack);

        List<MacroMatchCandidate> candidates = [];
        foreach (MirrorMode mirror in options.EffectiveMirrorModes.Distinct())
        {
            foreach (int windowTiles in options.EffectiveWindowTiles.Distinct().OrderBy(static w => w))
            {
                if (windowTiles <= 0 || windowTiles > GridTiles)
                    continue;

                int wCoarse = windowTiles * coarsePpt;
                int wFull = windowTiles * fullPpt;
                if (wCoarse > coarseSide || wFull > fullSide)
                    continue;

                int maxCoarseOffset = coarseSide - wCoarse;
                int donorX0 = Math.Clamp(donor.MinTileX * coarsePpt, 0, maxCoarseOffset);
                int donorX1 = Math.Clamp(((donor.MaxTileX + 1) * coarsePpt) - wCoarse, 0, maxCoarseOffset);
                int donorY0 = Math.Clamp(donor.MinTileY * coarsePpt, 0, maxCoarseOffset);
                int donorY1 = Math.Clamp(((donor.MaxTileY + 1) * coarsePpt) - wCoarse, 0, maxCoarseOffset);
                if (donorX1 < donorX0 || donorY1 < donorY0)
                    continue;

                // Slide donor windows at every tile boundary (matching the read-only prototype's
                // exhaustive window search) so non-tile-aligned macro peaks are never skipped.
                int windowStridePx = coarsePpt;

                for (int dy = donorY0; dy <= donorY1; dy += windowStridePx)
                {
                    for (int dx = donorX0; dx <= donorX1; dx += windowStridePx)
                    {
                        ExtractTemplate(coarseDonor, dx, dy, wCoarse, mirror,
                            out float[] coarseTemplate, out byte[] coarseValid, out int coarseValidSum);
                        if (coarseValidSum < options.MinTemplateValidFraction * wCoarse * wCoarse)
                            continue;

                        List<(float R, int X, int Y)> coarsePeaks = [];
                        for (int oy = 0; oy <= maxCoarseOffset; oy += coarseStride)
                        {
                            for (int ox = 0; ox <= maxCoarseOffset; ox += coarseStride)
                            {
                                float r = MaskedNcc(
                                    coarseDev, coarseTemplate, coarseValid, wCoarse,
                                    ox, oy, options.MinJointValidFraction, coarseValidSum, out _);
                                if (r < coarseMinR)
                                    continue;

                                if (coarsePeaks.Count < TopCoarsePeaksPerWindow)
                                {
                                    coarsePeaks.Add((r, ox, oy));
                                    coarsePeaks.Sort(static (p, q) => q.R.CompareTo(p.R));
                                }
                                else if (r > coarsePeaks[^1].R)
                                {
                                    coarsePeaks[^1] = (r, ox, oy);
                                    coarsePeaks.Sort(static (p, q) => q.R.CompareTo(p.R));
                                }
                            }
                        }

                        if (coarsePeaks.Count == 0)
                            continue;

                        int fullDonorX = dx * CoarseFactor;
                        int fullDonorY = dy * CoarseFactor;
                        ExtractTemplate(donor, fullDonorX, fullDonorY, wFull, mirror,
                            out float[] fullTemplate, out byte[] fullValid, out int fullValidSum);
                        if (fullValidSum < options.MinTemplateValidFraction * wFull * wFull)
                            continue;

                        int maxFullOffset = fullSide - wFull;
                        foreach ((_, int coarseX, int coarseY) in coarsePeaks)
                        {
                            int centerX = coarseX * CoarseFactor;
                            int centerY = coarseY * CoarseFactor;
                            int y0 = Math.Clamp(centerY - refineRadius, 0, maxFullOffset);
                            int y1 = Math.Clamp(centerY + refineRadius, 0, maxFullOffset);
                            int x0 = Math.Clamp(centerX - refineRadius, 0, maxFullOffset);
                            int x1 = Math.Clamp(centerX + refineRadius, 0, maxFullOffset);

                            float bestR = -1f;
                            int bestX = 0, bestY = 0, bestValid = 0;
                            for (int oy = y0; oy <= y1; oy++)
                            {
                                for (int ox = x0; ox <= x1; ox++)
                                {
                                    float r = MaskedNcc(
                                        dev, fullTemplate, fullValid, wFull,
                                        ox, oy, options.MinJointValidFraction, fullValidSum, out int validPx);
                                    if (r > bestR)
                                    {
                                        bestR = r;
                                        bestX = ox;
                                        bestY = oy;
                                        bestValid = validPx;
                                    }
                                }
                            }

                            if (bestR < options.MinR)
                                continue;

                            candidates.Add(new MacroMatchCandidate(
                                donorMap, donorEra, donorMinimapRoot, windowTiles, bestR,
                                (fullDonorX - bestX) / (double)fullPpt,
                                (fullDonorY - bestY) / (double)fullPpt,
                                bestX, bestY, fullDonorX, fullDonorY, bestValid, mirror));
                        }
                    }
                }
            }
        }

        return DeduplicateCandidates(candidates);
    }

    /// <summary>
    /// Greedy non-overlapping selection over development tile rectangles. Each selected match
    /// becomes one congealed macro prefab; overlapping development or donor rectangles are
    /// rejected so adjacent tiles from one region are never quilted from competing donors.
    /// </summary>
    public static IReadOnlyList<MacroRegion> SelectNonOverlappingRegions(
        IReadOnlyList<MacroMatchCandidate> candidates,
        int maxRegions = 24,
        int pixelsPerTile = PixelsPerTile)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        if (maxRegions <= 0)
            return [];

        List<MacroRegion> selected = [];
        foreach (MacroMatchCandidate c in candidates
            .OrderByDescending(static c => c.Correlation)
            .ThenByDescending(static c => c.WindowTiles)
            .ThenBy(static c => c.DonorMap, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static c => c.DevPixelY)
            .ThenBy(static c => c.DevPixelX))
        {
            int wPx = c.WindowTiles * pixelsPerTile;
            int devMinX = DivideRoundUp(c.DevPixelX, pixelsPerTile);
            int devMinY = DivideRoundUp(c.DevPixelY, pixelsPerTile);
            int devMaxX = ((c.DevPixelX + wPx) / pixelsPerTile) - 1;
            int devMaxY = ((c.DevPixelY + wPx) / pixelsPerTile) - 1;
            int donorMinX = c.DonorPixelX / pixelsPerTile;
            int donorMinY = c.DonorPixelY / pixelsPerTile;
            int donorMaxX = donorMinX + c.WindowTiles - 1;
            int donorMaxY = donorMinY + c.WindowTiles - 1;

            bool overlapsDev = selected.Any(r =>
                devMinX <= r.DevTileMaxX && devMaxX >= r.DevTileMinX &&
                devMinY <= r.DevTileMaxY && devMaxY >= r.DevTileMinY);
            if (overlapsDev)
                continue;

            bool overlapsDonor = selected.Any(r =>
                string.Equals(r.DonorMap, c.DonorMap, StringComparison.OrdinalIgnoreCase) &&
                donorMinX <= r.DonorTileMaxX && donorMaxX >= r.DonorTileMinX &&
                donorMinY <= r.DonorTileMaxY && donorMaxY >= r.DonorTileMinY);
            if (overlapsDonor)
                continue;

            selected.Add(new MacroRegion(
                c.DonorMap, c.DonorEra, c.DonorMinimapRoot, c.WindowTiles, c.Correlation,
                c.OffsetXTiles, c.OffsetYTiles, c.DevPixelX, c.DevPixelY, c.DonorPixelX, c.DonorPixelY,
                devMinX, devMaxX, devMinY, devMaxY,
                donorMinX, donorMaxX, donorMinY, donorMaxY, c.ValidPixels, c.Mirror));

            if (selected.Count >= maxRegions)
                break;
        }

        return selected;
    }

    /// <summary>
    /// Runs matching over every donor map directory under the supplied roots (or a root that is
    /// itself a single map directory) and returns the selected non-overlapping macro regions.
    /// </summary>
    public static IReadOnlyList<MacroRegion> MatchAll(
        string developmentMinimapsDir,
        IReadOnlyList<string> donorMinimapRoots,
        MacroMatchOptions options,
        TextWriter? log = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(developmentMinimapsDir);
        ArgumentNullException.ThrowIfNull(donorMinimapRoots);
        ArgumentNullException.ThrowIfNull(options);
        log ??= TextWriter.Null;

        MacroMosaic dev = BuildMosaic(developmentMinimapsDir, "development");
        log.WriteLine($"Development mosaic: validTiles={dev.ValidTileCount}, validPixels={dev.Validity.Count(static v => v != 0)}");
        log.WriteLine($"Mirror modes: {string.Join(",", options.EffectiveMirrorModes.Select(MacroMatchOptions.FormatMirrorMode))}");

        List<(string Map, string Era, string Root, string Dir)> donorMaps = DiscoverDonorMaps(donorMinimapRoots);
        log.WriteLine($"Donor maps discovered: {donorMaps.Count} across {donorMinimapRoots.Count} root(s)");

        ConcurrentBag<MacroMatchCandidate> bag = [];
        Parallel.ForEach(donorMaps, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount) }, entry =>
        {
            MacroMosaic donor = BuildMosaic(entry.Dir, entry.Map);
            if (donor.ValidTileCount == 0)
                return;
            foreach (MacroMatchCandidate c in FindCandidates(dev, donor, entry.Map, entry.Era, entry.Root, options))
                bag.Add(c);
        });

        List<MacroMatchCandidate> all = [.. bag];
        log.WriteLine($"Raw macro candidates (r >= {options.MinR:F3}): {all.Count}");
        IReadOnlyList<MacroRegion> regions = SelectNonOverlappingRegions(all, options.MaxRegions);
        log.WriteLine($"Selected non-overlapping macro regions: {regions.Count}");
        return regions;
    }

    /// <summary>
    /// Enumerates donor map directories. A root containing map subdirectories is expanded;
    /// a root containing <c><map>_<x>_<y>.png</c> files is treated as one map.
    /// </summary>
    public static List<(string Map, string Era, string Root, string Dir)> DiscoverDonorMaps(
        IReadOnlyList<string> donorMinimapRoots)
    {
        ArgumentNullException.ThrowIfNull(donorMinimapRoots);
        List<(string Map, string Era, string Root, string Dir)> result = [];
        HashSet<string> seen = new(StringComparer.OrdinalIgnoreCase);

        foreach (string rawRoot in donorMinimapRoots)
        {
            string root = Path.GetFullPath(rawRoot);
            if (!Directory.Exists(root))
                throw new DirectoryNotFoundException($"Donor minimap root does not exist: '{root}'.");

            string era = DetectEra(root);
            string[] subDirs = Directory.GetDirectories(root);
            if (subDirs.Length > 0)
            {
                foreach (string dir in subDirs.OrderBy(static d => d, StringComparer.OrdinalIgnoreCase))
                {
                    string map = Path.GetFileName(dir);
                    if (!HasMinimapTiles(dir, map) || !seen.Add($"{era}|{map}"))
                        continue;
                    result.Add((map, era, root, dir));
                }
            }
            else
            {
                string? map = InferMapNameFromDirectory(root);
                if (map is not null && HasMinimapTiles(root, map) && seen.Add($"{era}|{map}"))
                    result.Add((map, era, root, root));
            }
        }

        return result;
    }

    public static string DetectEra(string path)
    {
        string normalized = Path.GetFullPath(path).Replace('\\', '/');
        if (normalized.Contains("301", StringComparison.OrdinalIgnoreCase) ||
            normalized.Contains("3.0.1", StringComparison.OrdinalIgnoreCase))
            return "301";
        if (normalized.Contains("053", StringComparison.OrdinalIgnoreCase) ||
            normalized.Contains("0.5.3", StringComparison.OrdinalIgnoreCase))
            return "053";
        return "unknown";
    }

    private static bool HasMinimapTiles(string dir, string map)
    {
        string prefix = map + "_";
        return Directory.EnumerateFiles(dir, prefix + "*.png")
            .Any(p => TryParseTileCoordinate(Path.GetFileNameWithoutExtension(p)[prefix.Length..], out _, out _));
    }

    private static string? InferMapNameFromDirectory(string dir)
    {
        foreach (string file in Directory.EnumerateFiles(dir, "*.png"))
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            int last = stem.LastIndexOf('_');
            if (last <= 0)
                continue;
            int prev = stem.LastIndexOf('_', last - 1);
            if (prev <= 0)
                continue;
            if (TryParseTileCoordinate(stem[(prev + 1)..], out _, out _))
                return stem[..prev];
        }
        return null;
    }

    internal static bool TryParseTileCoordinate(string text, out int x, out int y)
    {
        x = y = 0;
        string[] parts = text.Split('_');
        return parts.Length == 2 &&
            int.TryParse(parts[0], System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out x) &&
            int.TryParse(parts[1], System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out y) &&
            x >= 0 && x < GridTiles && y >= 0 && y < GridTiles;
    }

    /// <summary>
    /// Maps a destination coordinate inside a square window of <paramref name="size"/> back to
    /// the corresponding source donor coordinate for <paramref name="mirror"/>.
    /// </summary>
    public static void MirrorCoordinate(int x, int y, int size, MirrorMode mirror, out int srcX, out int srcY)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size));
        srcX = mirror is MirrorMode.FlipX or MirrorMode.Rotate180 ? (size - 1) - x : x;
        srcY = mirror is MirrorMode.FlipY or MirrorMode.Rotate180 ? (size - 1) - y : y;
    }

    private static void ExtractTemplate(
        MacroMosaic mosaic, int x, int y, int size, MirrorMode mirror,
        out float[] template, out byte[] valid, out int validSum)
    {
        template = new float[size * size];
        valid = new byte[size * size];
        validSum = 0;
        int side = mosaic.SidePixels;
        for (int row = 0; row < size; row++)
        {
            int dst = row * size;
            for (int col = 0; col < size; col++)
            {
                MirrorCoordinate(col, row, size, mirror, out int srcCol, out int srcRow);
                int src = ((y + srcRow) * side) + x + srcCol;
                template[dst + col] = mosaic.Feature[src];
                byte v = mosaic.Validity[src];
                valid[dst + col] = v;
                validSum += v;
            }
        }
    }

    private static IReadOnlyList<MacroMatchCandidate> DeduplicateCandidates(IReadOnlyList<MacroMatchCandidate> candidates)
    {
        Dictionary<(string Map, int Window, int OffsetX, int OffsetY, MirrorMode Mirror), MacroMatchCandidate> best = [];
        foreach (MacroMatchCandidate c in candidates)
        {
            var key = (c.DonorMap, c.WindowTiles,
                (int)Math.Round(c.OffsetXTiles), (int)Math.Round(c.OffsetYTiles), c.Mirror);
            if (!best.TryGetValue(key, out MacroMatchCandidate? existing) || c.Correlation > existing.Correlation)
                best[key] = c;
        }
        return best.Values.OrderByDescending(static c => c.Correlation).ToArray();
    }

    /// <summary>
    /// Sobel gradient magnitude <c>|gx| + |gy|</c> on the mosaic luminance. Correlation of this
    /// channel rewards aligned terrain boundaries, ridges, and coastlines instead of matching
    /// color/luminance histograms.
    /// </summary>
    public static float[] ComputeStructuralFeature(float[] lum, int side)
    {
        float[] feature = new float[side * side];
        for (int y = 0; y < side; y++)
        {
            int y0 = Math.Max(0, y - 1) * side;
            int y1 = y * side;
            int y2 = Math.Min(side - 1, y + 1) * side;
            for (int x = 0; x < side; x++)
            {
                int x0 = Math.Max(0, x - 1);
                int x2 = Math.Min(side - 1, x + 1);
                float tl = lum[y0 + x0], tc = lum[y0 + x], tr = lum[y0 + x2];
                float ml = lum[y1 + x0], mr = lum[y1 + x2];
                float bl = lum[y2 + x0], bc = lum[y2 + x], br = lum[y2 + x2];
                float gx = (tr - tl) + (2f * (mr - ml)) + (br - bl);
                float gy = (bl - tl) + (2f * (bc - tc)) + (br - tr);
                feature[y1 + x] = MathF.Abs(gx) + MathF.Abs(gy);
            }
        }
        return feature;
    }

    private static byte[] ComputeValidity(
        float[] lum, float[] feature, int side, int radius, int gridTiles, int pixelsPerTile)
    {
        // Separable box blur approximates the prototype's GaussianBlur(2) local deviation test.
        float[] temp = new float[side * side];
        float[] blur = new float[side * side];
        int window = (2 * radius) + 1;
        float inv = 1f / window;

        for (int y = 0; y < side; y++)
        {
            int row = y * side;
            float sum = 0f;
            for (int k = -radius; k <= radius; k++)
                sum += lum[row + Math.Clamp(k, 0, side - 1)];
            for (int x = 0; x < side; x++)
            {
                temp[row + x] = sum * inv;
                int remove = Math.Clamp(x - radius, 0, side - 1);
                int add = Math.Clamp(x + radius + 1, 0, side - 1);
                sum += lum[row + add] - lum[row + remove];
            }
        }

        for (int x = 0; x < side; x++)
        {
            float sum = 0f;
            for (int k = -radius; k <= radius; k++)
                sum += temp[(Math.Clamp(k, 0, side - 1) * side) + x];
            for (int y = 0; y < side; y++)
            {
                blur[(y * side) + x] = sum * inv;
                int remove = Math.Clamp(y - radius, 0, side - 1);
                int add = Math.Clamp(y + radius + 1, 0, side - 1);
                sum += temp[(add * side) + x] - temp[(remove * side) + x];
            }
        }

        // Gradient magnitude scales with sampling spacing; normalize thresholds to 8 px/tile.
        float scale = PixelsPerTile / (float)pixelsPerTile;
        float featureFloor = FeatureFloor * scale;
        float edgeThreshold = TextEdgeThreshold * scale;
        // Tile statistics and validity use the interior so tile-boundary discontinuities
        // between adjacent minimap tiles never masquerade as terrain edges.
        int margin = pixelsPerTile >= 8 ? 1 : 0;
        int interiorSide = pixelsPerTile - (2 * margin);
        int interiorPixels = interiorSide * interiorSide;
        bool[] tileRejected = new bool[gridTiles * gridTiles];

        for (int ty = 0; ty < gridTiles; ty++)
        {
            for (int tx = 0; tx < gridTiles; tx++)
            {
                float sumLum = 0f, sumFeature = 0f;
                int strongEdges = 0;
                for (int py = margin; py < pixelsPerTile - margin; py++)
                {
                    int row = ((ty * pixelsPerTile + py) * side) + (tx * pixelsPerTile);
                    for (int px = margin; px < pixelsPerTile - margin; px++)
                    {
                        int i = row + px;
                        sumLum += lum[i];
                        sumFeature += feature[i];
                        if (feature[i] > edgeThreshold)
                            strongEdges++;
                    }
                }
                float meanLum = sumLum / interiorPixels;
                float meanFeature = sumFeature / interiorPixels;
                float edgeDensity = strongEdges / (float)interiorPixels;
                tileRejected[(ty * gridTiles) + tx] =
                    meanFeature < featureFloor ||
                    (meanLum > TextMeanThreshold && edgeDensity > TextEdgeDensityThreshold) ||
                    (meanLum < DarkUniformMeanThreshold && meanFeature < DarkUniformFeatureThreshold);
            }
        }

        byte[] valid = new byte[side * side];
        for (int ty = 0; ty < gridTiles; ty++)
        {
            for (int tx = 0; tx < gridTiles; tx++)
            {
                if (tileRejected[(ty * gridTiles) + tx])
                    continue;
                for (int py = margin; py < pixelsPerTile - margin; py++)
                {
                    int row = ((ty * pixelsPerTile + py) * side) + (tx * pixelsPerTile);
                    for (int px = margin; px < pixelsPerTile - margin; px++)
                    {
                        int i = row + px;
                        valid[i] = (lum[i] > LuminanceFloor &&
                            (feature[i] > featureFloor || MathF.Abs(lum[i] - blur[i]) > LocalDeviationFloor))
                            ? (byte)1 : (byte)0;
                    }
                }
            }
        }
        return valid;
    }

    private static MacroMosaic Summarize(
        float[] lum, float[] feature, byte[] valid, bool[] present, int gridTiles, int pixelsPerTile)
    {
        int validTiles = 0, minX = gridTiles, maxX = -1, minY = gridTiles, maxY = -1;
        int side = gridTiles * pixelsPerTile;
        for (int ty = 0; ty < gridTiles; ty++)
        {
            for (int tx = 0; tx < gridTiles; tx++)
            {
                bool any = false;
                for (int py = 0; py < pixelsPerTile && !any; py++)
                {
                    int row = ((ty * pixelsPerTile + py) * side) + (tx * pixelsPerTile);
                    for (int px = 0; px < pixelsPerTile; px++)
                    {
                        if (valid[row + px] != 0)
                        {
                            any = true;
                            break;
                        }
                    }
                }
                if (!any)
                    continue;
                validTiles++;
                minX = Math.Min(minX, tx);
                maxX = Math.Max(maxX, tx);
                minY = Math.Min(minY, ty);
                maxY = Math.Max(maxY, ty);
            }
        }
        return new MacroMosaic(
            gridTiles, pixelsPerTile, lum, feature, valid, present, validTiles, minX, maxX, minY, maxY);
    }

    private static int DivideRoundUp(int value, int divisor) => (value + divisor - 1) / divisor;
}
