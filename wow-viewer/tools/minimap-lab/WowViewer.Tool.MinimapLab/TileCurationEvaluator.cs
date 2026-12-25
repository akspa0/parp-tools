using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

public sealed record TileCurationOptions(
    float MaxWaterFraction = 0.90f,
    float MinHeightRange = 1.0f,
    float MinShadeStd = 0.008f,
    float MaxUntexturedChunkFraction = 0.25f,
    float MaxFlatChunkFraction = 0.90f,
    float MaxWhiteAlbedoFraction = 0.92f,
    float MinAlbedoStdForWhiteplate = 0.025f,
    int MinDistinctHeightLevels = 64,
    float CompressedRichMinRange = 0.35f,
    int CompressedRichMinLevels = 128,
    float CompressedRichMinNormGradStd = 0.015f)
{
    public static TileCurationOptions Default { get; } = new();
}

public sealed record TileCurationMetrics(
    float HeightRange,
    float HeightStd,
    float WaterFraction,
    float ObjectFraction,
    int TexturedChunkCount,
    float UntexturedChunkFraction,
    float FlatChunkFraction,
    float AlbedoLumaMean,
    float AlbedoLumaStd,
    float AlbedoWhiteFraction,
    float ShadeStd,
    bool IsOcean,
    bool IsWhiteplate,
    bool IsFlat,
    IReadOnlyList<string> RejectReasons,
    int DistinctHeightLevels = 0,
    bool IsStepCliff = false,
    bool IsCompressedRich = false)
{
    public bool Accepted => RejectReasons.Count == 0;
}

/// <summary>
/// Deterministic tile curation evaluator that flags ocean tiles, untextured/blank whiteplates,
/// step-cliff poison tiles, and zero-relief flat plates while rescuing compressed-rich sculpted
/// terrain using ADT geometry, MCLY coverage, albedo, and hillshade signals.
/// </summary>
public static class TileCurationEvaluator
{
    private const int TileChunkCount = 256;
    private const int TilePixels = 256 * 256;

    /// <summary>
    /// Fast geometry/MCLY/liquid pre-check that runs before minimap composition so obvious
    /// ocean, untextured whiteplate, step-cliff, and flat seabed tiles can be skipped with zero render/disk cost.
    /// </summary>
    public static bool TryQuickReject(
        TerrainTileTensorPack pack,
        IReadOnlyDictionary<int, byte[,,]> texturesById,
        TileCurationOptions options,
        out IReadOnlyList<string> reasons)
    {
        ArgumentNullException.ThrowIfNull(pack);
        ArgumentNullException.ThrowIfNull(texturesById);
        ArgumentNullException.ThrowIfNull(options);

        List<string> reject = [];

        AnalyzeHeightLevelsInternal(
            pack.Height257,
            options,
            out float heightRange,
            out _,
            out float flatChunkFraction,
            out int distinctLevels,
            out float normGradStd,
            out bool isStepCliff,
            out bool isCompressedRich);

        int texturedChunks = CountTexturedChunks(pack, texturesById);
        float untexturedChunkFraction = (TileChunkCount - texturedChunks) / (float)TileChunkCount;
        float quickWaterFraction = EstimateWaterFraction(pack);

        if (quickWaterFraction >= options.MaxWaterFraction)
            reject.Add("ocean");

        if (pack.MclyTextureNames.Count == 0 ||
            texturesById.Count == 0 ||
            untexturedChunkFraction > options.MaxUntexturedChunkFraction)
        {
            reject.Add("whiteplate");
        }

        if (isStepCliff)
            reject.Add("step_cliff");

        bool isFlat = isCompressedRich
            ? flatChunkFraction >= options.MaxFlatChunkFraction
            : (heightRange < options.MinHeightRange || flatChunkFraction >= options.MaxFlatChunkFraction);

        if (isFlat)
            reject.Add("flat");

        reasons = reject;
        return reject.Count > 0;
    }

    public static TileCurationMetrics Evaluate(
        TerrainTileTensorPack pack,
        IReadOnlyDictionary<int, byte[,,]> texturesById,
        Image<Rgba32> albedoImage,
        float[,] shadeArray,
        int waterMaskPixels,
        int objectPixelCount,
        TileCurationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(pack);
        ArgumentNullException.ThrowIfNull(texturesById);
        ArgumentNullException.ThrowIfNull(albedoImage);
        ArgumentNullException.ThrowIfNull(shadeArray);

        options ??= TileCurationOptions.Default;

        AnalyzeHeightLevelsInternal(
            pack.Height257,
            options,
            out float heightRange,
            out float heightStd,
            out float flatChunkFraction,
            out int distinctLevels,
            out _,
            out bool isStepCliff,
            out bool isCompressedRich);

        int texturedChunks = CountTexturedChunks(pack, texturesById);
        float untexturedChunkFraction = (TileChunkCount - texturedChunks) / (float)TileChunkCount;
        float waterFraction = Math.Clamp(waterMaskPixels / (float)TilePixels, 0f, 1f);
        float objectFraction = Math.Clamp(objectPixelCount / (float)TilePixels, 0f, 1f);

        (float albedoMean, float albedoStd, float whiteFraction) = AnalyzeAlbedo(albedoImage);
        float shadeStd = ComputeStd(shadeArray);

        bool isOcean = waterFraction >= options.MaxWaterFraction;
        bool isWhiteplate =
            pack.MclyTextureNames.Count == 0 ||
            texturesById.Count == 0 ||
            untexturedChunkFraction > options.MaxUntexturedChunkFraction ||
            (whiteFraction >= options.MaxWhiteAlbedoFraction && albedoStd < options.MinAlbedoStdForWhiteplate);
        bool isFlat = isCompressedRich
            ? flatChunkFraction >= options.MaxFlatChunkFraction
            : (heightRange < options.MinHeightRange ||
               flatChunkFraction >= options.MaxFlatChunkFraction ||
               shadeStd < options.MinShadeStd);

        List<string> reasons = [];
        if (isOcean) reasons.Add("ocean");
        if (isWhiteplate) reasons.Add("whiteplate");
        if (isStepCliff) reasons.Add("step_cliff");
        if (isFlat) reasons.Add("flat");

        return new TileCurationMetrics(
            HeightRange: heightRange,
            HeightStd: heightStd,
            WaterFraction: waterFraction,
            ObjectFraction: objectFraction,
            TexturedChunkCount: texturedChunks,
            UntexturedChunkFraction: untexturedChunkFraction,
            FlatChunkFraction: flatChunkFraction,
            AlbedoLumaMean: albedoMean,
            AlbedoLumaStd: albedoStd,
            AlbedoWhiteFraction: whiteFraction,
            ShadeStd: shadeStd,
            IsOcean: isOcean,
            IsWhiteplate: isWhiteplate,
            IsFlat: isFlat,
            RejectReasons: reasons,
            DistinctHeightLevels: distinctLevels,
            IsStepCliff: isStepCliff,
            IsCompressedRich: isCompressedRich);
    }

    /// <summary>
    /// Shared height-level &amp; slope richness analyzer used by both <see cref="TileCurationEvaluator"/>
    /// and <see cref="CoreSetCuratorService"/> to classify step-cliff poison tiles and compressed-rich terrain.
    /// </summary>
    public static void AnalyzeHeightLevels(
        float[,]? heights,
        out float range,
        out float std,
        out float flatChunkFraction,
        out int distinctLevels,
        out float normGradStd)
    {
        AnalyzeHeightLevelsInternal(
            heights,
            TileCurationOptions.Default,
            out range,
            out std,
            out flatChunkFraction,
            out distinctLevels,
            out normGradStd,
            out _,
            out _);
    }

    internal static void AnalyzeHeightLevelsInternal(
        float[,]? heights,
        TileCurationOptions options,
        out float range,
        out float std,
        out float flatChunkFraction,
        out int distinctLevels,
        out float normGradStd,
        out bool isStepCliff,
        out bool isCompressedRich)
    {
        if (heights is null || heights.Length == 0)
        {
            range = 0f;
            std = 0f;
            flatChunkFraction = 1f;
            distinctLevels = 0;
            normGradStd = 0f;
            isStepCliff = false;
            isCompressedRich = false;
            return;
        }

        int h = heights.GetLength(0);
        int w = heights.GetLength(1);
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        double sum = 0;
        long count = 0;

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float v = heights[y, x];
                if (!float.IsFinite(v))
                    continue;
                if (v < min) min = v;
                if (v > max) max = v;
                sum += v;
                count++;
            }
        }

        if (count == 0)
        {
            range = 0f;
            std = 0f;
            flatChunkFraction = 1f;
            distinctLevels = 0;
            normGradStd = 0f;
            isStepCliff = false;
            isCompressedRich = false;
            return;
        }

        double mean = sum / count;
        range = max - min;

        // Quantization step scales smoothly across normal and compressed-rich tiles:
        // for range <= 2.048 yd, step = 0.002 yd; for larger ranges, step = range / 1024.
        // Bin indices therefore always sit in [0, 1025], allowing a zero-allocation stack bitmap.
        float quantStep = MathF.Max(0.002f, range / 1024f);
        Span<byte> seenBins = stackalloc byte[1028];
        seenBins.Clear();

        double sumSqDiff = 0;
        int levelCount = 0;
        if (range <= 1e-6f)
        {
            levelCount = 1;
        }
        else
        {
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float v = heights[y, x];
                    if (!float.IsFinite(v))
                        continue;

                    double diff = v - mean;
                    sumSqDiff += diff * diff;

                    int bin = Math.Clamp((int)MathF.Round((v - min) / quantStep), 0, seenBins.Length - 1);
                    if (seenBins[bin] == 0)
                    {
                        seenBins[bin] = 1;
                        levelCount++;
                    }
                }
            }
        }

        std = (float)Math.Sqrt(Math.Max(0.0, sumSqDiff / count));
        distinctLevels = levelCount;

        // Normalized central finite-difference outer gradients (D4-invariant pooled std of gx, gy).
        normGradStd = ComputeNormalizedOuterGradientStd(heights, range);

        isStepCliff = range >= options.MinHeightRange && distinctLevels < options.MinDistinctHeightLevels;
        isCompressedRich =
            !isStepCliff &&
            range >= options.CompressedRichMinRange &&
            range < options.MinHeightRange &&
            distinctLevels >= options.CompressedRichMinLevels &&
            normGradStd >= options.CompressedRichMinNormGradStd;

        float flatChunkThreshold = isCompressedRich
            ? MathF.Min(0.05f, range * 0.05f)
            : 0.05f;

        int flatChunks = 0;
        if (h >= 257 && w >= 257)
        {
            for (int cy = 0; cy < 16; cy++)
            {
                int y0 = cy * 16;
                for (int cx = 0; cx < 16; cx++)
                {
                    int x0 = cx * 16;
                    float cMin = float.PositiveInfinity;
                    float cMax = float.NegativeInfinity;
                    for (int dy = 0; dy <= 16; dy++)
                    {
                        for (int dx = 0; dx <= 16; dx++)
                        {
                            float v = heights[y0 + dy, x0 + dx];
                            if (!float.IsFinite(v)) continue;
                            if (v < cMin) cMin = v;
                            if (v > cMax) cMax = v;
                        }
                    }

                    if (!float.IsFinite(cMin) || (cMax - cMin) < flatChunkThreshold)
                        flatChunks++;
                }
            }
        }

        flatChunkFraction = flatChunks / (float)TileChunkCount;
    }

    private static float ComputeNormalizedOuterGradientStd(float[,] heights, float range)
    {
        if (range <= 1e-4f)
            return 0f;

        int h = heights.GetLength(0);
        int w = heights.GetLength(1);
        int step = (h >= 257 && w >= 257) ? 2 : 1;
        if (h <= 2 * step || w <= 2 * step)
            return 0f;

        double invRange = 1.0 / range;
        double sumGx = 0, sumSqGx = 0;
        double sumGy = 0, sumSqGy = 0;
        long samples = 0;

        for (int y = step; y < h - step; y += step)
        {
            for (int x = step; x < w - step; x += step)
            {
                float hl = heights[y, x - step];
                float hr = heights[y, x + step];
                float hu = heights[y - step, x];
                float hd = heights[y + step, x];
                if (!float.IsFinite(hl) || !float.IsFinite(hr) || !float.IsFinite(hu) || !float.IsFinite(hd))
                    continue;

                double gx = (hr - hl) * invRange;
                double gy = (hd - hu) * invRange;
                sumGx += gx;
                sumSqGx += gx * gx;
                sumGy += gy;
                sumSqGy += gy * gy;
                samples++;
            }
        }

        if (samples < 2)
            return 0f;

        double meanGx = sumGx / samples;
        double meanGy = sumGy / samples;
        double varGx = Math.Max(0.0, (sumSqGx / samples) - (meanGx * meanGx));
        double varGy = Math.Max(0.0, (sumSqGy / samples) - (meanGy * meanGy));
        return (float)Math.Sqrt(0.5 * (varGx + varGy));
    }

    private static int CountTexturedChunks(TerrainTileTensorPack pack, IReadOnlyDictionary<int, byte[,,]> texturesById)
    {
        int[,,]? texIds = pack.MclyTextureIds;
        bool[,,]? layerMask = pack.MclyLayerMask;
        if (texIds is null || texIds.GetLength(0) < 16 || texIds.GetLength(1) < 16)
            return 0;

        int count = 0;
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                bool hasLayer0 = layerMask is null || layerMask[cy, cx, 0];
                int texId = texIds[cy, cx, 0];
                if (hasLayer0 && texId >= 0 && texturesById.ContainsKey(texId))
                    count++;
            }
        }

        return count;
    }

    private static float EstimateWaterFraction(TerrainTileTensorPack pack)
    {
        float[,]? mask = pack.UnifiedLiquidMask;
        if (mask is null || mask.GetLength(0) == 0 || mask.GetLength(1) == 0)
            return 0f;

        float[,]? liquidHeight = pack.UnifiedLiquidHeight;
        float[,]? terrainHeight = pack.Height257;
        int h = mask.GetLength(0);
        int w = mask.GetLength(1);
        int wet = 0;
        int total = h * w;

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float cov = mask[y, x];
                if (!float.IsFinite(cov) || cov <= 0f)
                    continue;

                if (liquidHeight is not null && terrainHeight is not null &&
                    y < liquidHeight.GetLength(0) && x < liquidHeight.GetLength(1) &&
                    y < terrainHeight.GetLength(0) && x < terrainHeight.GetLength(1))
                {
                    float tz = terrainHeight[y, x];
                    float lz = liquidHeight[y, x];
                    if (float.IsFinite(tz) && float.IsFinite(lz) && lz < tz)
                        continue;
                }

                wet++;
            }
        }

        return total > 0 ? wet / (float)total : 0f;
    }

    private static (float Mean, float Std, float WhiteFraction) AnalyzeAlbedo(Image<Rgba32> albedo)
    {
        int w = albedo.Width;
        int h = albedo.Height;
        if (w <= 0 || h <= 0)
            return (0f, 0f, 0f);

        double sum = 0;
        double sumSq = 0;
        int whitePixels = 0;
        int total = w * h;

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                Rgba32 px = albedo[x, y];
                double luma = ((0.2126 * px.R) + (0.7152 * px.G) + (0.0722 * px.B)) / 255.0;
                sum += luma;
                sumSq += luma * luma;
                if (px.R >= 245 && px.G >= 245 && px.B >= 245)
                    whitePixels++;
            }
        }

        double mean = sum / total;
        double variance = Math.Max(0.0, (sumSq / total) - (mean * mean));
        return ((float)mean, (float)Math.Sqrt(variance), whitePixels / (float)total);
    }

    private static float ComputeStd(float[,] values)
    {
        int h = values.GetLength(0);
        int w = values.GetLength(1);
        double sum = 0;
        double sumSq = 0;
        long count = 0;

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float v = values[y, x];
                if (!float.IsFinite(v)) continue;
                sum += v;
                sumSq += (double)v * v;
                count++;
            }
        }

        if (count == 0)
            return 0f;

        double mean = sum / count;
        double variance = Math.Max(0.0, (sumSq / count) - (mean * mean));
        return (float)Math.Sqrt(variance);
    }
}
