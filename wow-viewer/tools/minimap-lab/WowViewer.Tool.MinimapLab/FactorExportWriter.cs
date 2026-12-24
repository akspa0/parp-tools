using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Terrain;

namespace WowViewer.Tool.MinimapLab;

public sealed record FactorExportOptions(
    string? BuildVersion = null,
    string? EraOverride = null,
    bool DetailTexels = false,
    ClientMapFormat Format = ClientMapFormat.StandardLK,
    int DecodedTextureCount = 0,
    uint WdtMphdFlags = 0u,
    bool UseWeightedAlpha = false,
    bool EnforceCuration = false,
    TileCurationOptions? Curation = null,
    float? SunAzimuthDegrees = null,
    float? SunElevationDegrees = null);

public sealed record FactorExportResult(
    string OutputDirectory,
    bool HasRealMinimap,
    int LiquidPixelCount,
    int ObjectPixelCount,
    string EraProfileName,
    bool Written = true,
    TileCurationMetrics? Curation = null);

/// <summary>
/// Writes per-tile intrinsic factor packs (PNGs, NumPy v1.0 .npy tensors, meta.json, and 4-panel preview.png).
/// </summary>
public static class FactorExportWriter
{
    public const int TileImageSize = 256;
    private const int VertexGridSize = 257;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    public static FactorExportResult WriteTile(
        TerrainTileTensorPack pack,
        IReadOnlyDictionary<int, byte[,,]> texturesById,
        string outputDir,
        FactorExportOptions options,
        Image<Rgba32>? realMinimap = null,
        string? realMinimapSource = null)
    {
        ArgumentNullException.ThrowIfNull(pack);
        ArgumentNullException.ThrowIfNull(texturesById);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDir);
        ArgumentNullException.ThrowIfNull(options);

        TileCurationOptions curationOptions = options.Curation ?? TileCurationOptions.Default;
        (MinimapEraProfile era, bool exactEraMatch, string effectiveBuild) = ResolveEra(options);
        Vector3 lightDirection = (options.SunAzimuthDegrees.HasValue || options.SunElevationDegrees.HasValue)
            ? TerrainSolarDirection.FromSpherical(
                options.SunAzimuthDegrees ?? 225f,
                options.SunElevationDegrees ?? 45f)
            : era.ResolveLightDirection(0.5f);

        TerrainMinimapLighting shadedLighting = TerrainMinimapLighting.CreateShadedTerrain(
            0.5f,
            era.AmbientColor,
            era.CastShadowsEnabled ? era.CastShadowStrength : 0f,
            era.CastShadowSoftness) with
        {
            LightDirection = lightDirection,
            ApplyCastShadows = era.CastShadowsEnabled,
        };

        TerrainMinimapCompositionOptions albedoOptions = new(
            TileImageSize,
            TerrainMinimapLighting.Neutral,
            options.DetailTexels,
            options.UseWeightedAlpha);

        TerrainMinimapCompositionOptions shadedOptions = new(
            TileImageSize,
            shadedLighting,
            options.DetailTexels,
            options.UseWeightedAlpha);

        using Image<Rgba32> albedoImage = TerrainMinimapCompositor.Compose(pack, texturesById, albedoOptions);
        float[,] shadeArray = TerrainMinimapCompositor.ComposeShadowArray(pack, shadedOptions);
        using Image<Rgba32> waterMask = BuildWaterMaskImage(pack, out int waterMaskPixels);
        using Image<Rgba32> objectMask = BuildObjectMaskImage(pack, out int objectPixelCount);

        TileCurationMetrics curation = TileCurationEvaluator.Evaluate(
            pack,
            texturesById,
            albedoImage,
            shadeArray,
            waterMaskPixels,
            objectPixelCount,
            curationOptions);

        if (options.EnforceCuration && !curation.Accepted)
        {
            return new FactorExportResult(
                outputDir,
                HasRealMinimap: realMinimap is not null,
                LiquidPixelCount: waterMaskPixels,
                ObjectPixelCount: objectPixelCount,
                EraProfileName: era.Name,
                Written: false,
                Curation: curation);
        }

        Directory.CreateDirectory(outputDir);

        albedoImage.SaveAsPng(Path.Combine(outputDir, "a_albedo.png"));
        NpyWriter.Write(Path.Combine(outputDir, "s_shade.npy"), shadeArray);
        using Image<Rgba32> shadeImage = BuildGrayscaleImage(shadeArray);
        shadeImage.SaveAsPng(Path.Combine(outputDir, "s_shade.png"));

        using Image<Rgba32> shadedTerrain = TerrainMinimapCompositor.Compose(pack, texturesById, shadedOptions);
        using Image<Rgba32> cleanImage = TerrainMinimapLiquidCompositor.Compose(
            shadedTerrain,
            pack,
            out int liquidPixelCount,
            era.Liquid);
        cleanImage.SaveAsPng(Path.Combine(outputDir, "i_clean.png"));

        Image<Rgba32>? normalizedReal = null;
        try
        {
            if (realMinimap is not null)
            {
                normalizedReal = realMinimap.Clone();
                if (normalizedReal.Width != TileImageSize || normalizedReal.Height != TileImageSize)
                    normalizedReal.Mutate(ctx => ctx.Resize(TileImageSize, TileImageSize));

                normalizedReal.SaveAsPng(Path.Combine(outputDir, "i_real.png"));
            }

            waterMask.SaveAsPng(Path.Combine(outputDir, "m_water.png"));
            objectMask.SaveAsPng(Path.Combine(outputDir, "m_obj.png"));

            float[,,] normals = pack.McnrNormalXyz ?? new float[VertexGridSize, VertexGridSize, 3];
            NpyWriter.Write(Path.Combine(outputDir, "n_mcnr.npy"), normals);

            float[,] heights = pack.Height257 ?? new float[VertexGridSize, VertexGridSize];
            NpyWriter.Write(Path.Combine(outputDir, "h_mcvt.npy"), heights);

            float[,,] alpha = pack.McalAlphaPack256 ?? CreateDefaultAlphaPack256();
            NpyWriter.Write(Path.Combine(outputDir, "m_alpha.npy"), alpha);

            using Image<Rgba32> preview = BuildPreviewStrip(normalizedReal, cleanImage, albedoImage, shadeImage);
            preview.SaveAsPng(Path.Combine(outputDir, "preview.png"));

            (float? minH, float? maxH, float? meanH) = ComputeHeightStats(pack.Height257);

            var metadata = new
            {
                map = pack.MapName,
                tile_name = pack.TileName,
                tile_x = pack.TileX,
                tile_y = pack.TileY,
                format = options.Format.ToString(),
                build_version = effectiveBuild,
                era_profile = era.Name,
                era_label = era.EraLabel,
                exact_era_match = exactEraMatch,
                detail_texels = options.DetailTexels,
                wdt_mphd_flags = options.WdtMphdFlags,
                use_weighted_alpha = options.UseWeightedAlpha,
                light_direction = new[] { lightDirection.X, lightDirection.Y, lightDirection.Z },
                ambient_color = new[] { era.AmbientColor.X, era.AmbientColor.Y, era.AmbientColor.Z },
                cast_shadows_enabled = era.CastShadowsEnabled,
                mtex_names = pack.MclyTextureNames,
                decoded_texture_count = options.DecodedTextureCount > 0 ? options.DecodedTextureCount : texturesById.Count,
                height_stats = new
                {
                    min = minH,
                    max = maxH,
                    mean = meanH,
                },
                liquid_pixel_count = liquidPixelCount,
                water_mask_pixel_count = waterMaskPixels,
                object_pixel_count = objectPixelCount,
                has_i_real = normalizedReal is not null,
                i_real_source = realMinimapSource,
                has_mcnr = pack.McnrNormalXyz is not null,
                has_height = pack.Height257 is not null,
                has_mcal = pack.McalAlphaPack256 is not null,
                placement_mddf_count = pack.PlacementMddfCount,
                placement_modf_count = pack.PlacementModfCount,
                curation = new
                {
                    accepted = curation.Accepted,
                    reject_reasons = curation.RejectReasons,
                    is_ocean = curation.IsOcean,
                    is_whiteplate = curation.IsWhiteplate,
                    is_flat = curation.IsFlat,
                    height_range = curation.HeightRange,
                    height_std = curation.HeightStd,
                    water_fraction = curation.WaterFraction,
                    object_fraction = curation.ObjectFraction,
                    textured_chunk_count = curation.TexturedChunkCount,
                    untextured_chunk_fraction = curation.UntexturedChunkFraction,
                    flat_chunk_fraction = curation.FlatChunkFraction,
                    albedo_luma_mean = curation.AlbedoLumaMean,
                    albedo_luma_std = curation.AlbedoLumaStd,
                    albedo_white_fraction = curation.AlbedoWhiteFraction,
                    shade_std = curation.ShadeStd,
                },
            };

            File.WriteAllText(
                Path.Combine(outputDir, "meta.json"),
                JsonSerializer.Serialize(metadata, JsonOptions));

            return new FactorExportResult(
                outputDir,
                HasRealMinimap: normalizedReal is not null,
                LiquidPixelCount: liquidPixelCount,
                ObjectPixelCount: objectPixelCount,
                EraProfileName: era.Name,
                Written: true,
                Curation: curation);
        }
        finally
        {
            normalizedReal?.Dispose();
        }
    }

    private static (MinimapEraProfile Era, bool ExactMatch, string EffectiveBuild) ResolveEra(FactorExportOptions options)
    {
        string effectiveBuild = !string.IsNullOrWhiteSpace(options.BuildVersion)
            ? options.BuildVersion.Trim()
            : (options.Format == ClientMapFormat.Alpha053 ? "0.5.3.3368" : "3.3.5.12340");

        if (!string.IsNullOrWhiteSpace(options.EraOverride))
        {
            MinimapEraProfile? byName = MinimapEraProfile.TryResolveByName(options.EraOverride);
            if (byName is not null)
                return (byName, true, effectiveBuild);
        }

        MinimapEraProfile resolved = MinimapEraProfile.ResolveForBuild(effectiveBuild, out bool exactMatch);
        return (resolved, exactMatch, effectiveBuild);
    }

    private static Image<Rgba32> BuildGrayscaleImage(float[,] values)
    {
        int height = values.GetLength(0);
        int width = values.GetLength(1);
        Image<Rgba32> image = new(width, height);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float v = values[y, x];
                byte b = float.IsFinite(v)
                    ? (byte)Math.Clamp((int)MathF.Round(v * 255f), 0, 255)
                    : (byte)0;
                image[x, y] = new Rgba32(b, b, b, 255);
            }
        }

        return image;
    }

    private static Image<Rgba32> BuildWaterMaskImage(TerrainTileTensorPack pack, out int waterPixelCount)
    {
        Image<Rgba32> image = new(TileImageSize, TileImageSize, new Rgba32(0, 0, 0, 255));
        waterPixelCount = 0;

        float[,]? mask = pack.UnifiedLiquidMask;
        if (mask is null || mask.GetLength(0) < 2 || mask.GetLength(1) < 2)
            return image;

        float[,]? liquidHeight = pack.UnifiedLiquidHeight;
        float[,]? terrainHeight = pack.Height257;
        byte[,]? basicTypes = pack.LiquidBasicType257;
        int maskH = mask.GetLength(0);
        int maskW = mask.GetLength(1);

        for (int y = 0; y < TileImageSize; y++)
        {
            float sampleY = (y + 0.5f) * (maskH - 1f) / TileImageSize;
            int y0 = Math.Clamp((int)MathF.Floor(sampleY), 0, maskH - 2);
            float fy = Math.Clamp(sampleY - y0, 0f, 1f);
            int cellY = fy < 0.5f ? y0 : y0 + 1;

            for (int x = 0; x < TileImageSize; x++)
            {
                float sampleX = (x + 0.5f) * (maskW - 1f) / TileImageSize;
                int x0 = Math.Clamp((int)MathF.Floor(sampleX), 0, maskW - 2);
                float fx = Math.Clamp(sampleX - x0, 0f, 1f);
                int cellX = fx < 0.5f ? x0 : x0 + 1;

                float top = mask[y0, x0] + ((mask[y0, x0 + 1] - mask[y0, x0]) * fx);
                float bottom = mask[y0 + 1, x0] + ((mask[y0 + 1, x0 + 1] - mask[y0 + 1, x0]) * fx);
                float coverage = top + ((bottom - top) * fy);
                if (!float.IsFinite(coverage) || coverage <= 0f)
                    continue;

                if (liquidHeight is not null && terrainHeight is not null)
                {
                    int ty = Math.Clamp(cellY, 0, terrainHeight.GetLength(0) - 1);
                    int tx = Math.Clamp(cellX, 0, terrainHeight.GetLength(1) - 1);
                    float tz = terrainHeight[ty, tx];
                    float lz = liquidHeight[Math.Clamp(cellY, 0, liquidHeight.GetLength(0) - 1), Math.Clamp(cellX, 0, liquidHeight.GetLength(1) - 1)];
                    if (float.IsFinite(tz) && float.IsFinite(lz) && lz < tz)
                        continue;
                }

                byte r = (byte)Math.Clamp((int)MathF.Round(Math.Clamp(coverage, 0f, 1f) * 255f), 0, 255);
                byte g = 0;
                if (basicTypes is not null && basicTypes.GetLength(0) > 0 && basicTypes.GetLength(1) > 0)
                {
                    int typeY = Math.Clamp((int)MathF.Round(cellY * (basicTypes.GetLength(0) - 1f) / (maskH - 1f)), 0, basicTypes.GetLength(0) - 1);
                    int typeX = Math.Clamp((int)MathF.Round(cellX * (basicTypes.GetLength(1) - 1f) / (maskW - 1f)), 0, basicTypes.GetLength(1) - 1);
                    byte basicType = basicTypes[typeY, typeX];
                    g = basicType == 0xFF ? (byte)0 : (byte)Math.Clamp(basicType + 1, 1, 255);
                }
                else
                {
                    g = 1; // Default Water (0 + 1) when coverage is present without explicit type grid
                }

                image[x, y] = new Rgba32(r, g, 0, 255);
                waterPixelCount++;
            }
        }

        return image;
    }

    private static Image<Rgba32> BuildObjectMaskImage(TerrainTileTensorPack pack, out int objectPixelCount)
    {
        Image<Rgba32> image = new(TileImageSize, TileImageSize, new Rgba32(0, 0, 0, 255));
        objectPixelCount = 0;

        float[,]? source = pack.ObjectGeometryVisibleMask257
            ?? pack.ObjectPreciseMask257
            ?? pack.ObjectMask257;

        if (source is null || source.GetLength(0) == 0 || source.GetLength(1) == 0)
            return image;

        int srcH = source.GetLength(0);
        int srcW = source.GetLength(1);

        for (int y = 0; y < TileImageSize; y++)
        {
            int sy = srcH > 1 ? Math.Clamp((int)MathF.Round(y * (srcH - 1f) / (TileImageSize - 1f)), 0, srcH - 1) : 0;
            for (int x = 0; x < TileImageSize; x++)
            {
                int sx = srcW > 1 ? Math.Clamp((int)MathF.Round(x * (srcW - 1f) / (TileImageSize - 1f)), 0, srcW - 1) : 0;
                float value = source[sy, sx];
                if (!float.IsFinite(value) || value <= 0f)
                    continue;

                byte b = (byte)Math.Clamp((int)MathF.Round(Math.Clamp(value, 0f, 1f) * 255f), 0, 255);
                if (b > 0)
                    objectPixelCount++;

                image[x, y] = new Rgba32(b, b, b, 255);
            }
        }

        return image;
    }

    private static Image<Rgba32> BuildPreviewStrip(
        Image<Rgba32>? realMinimap,
        Image<Rgba32> cleanImage,
        Image<Rgba32> albedoImage,
        Image<Rgba32> shadeImage)
    {
        Image<Rgba32> strip = new(TileImageSize * 4, TileImageSize, new Rgba32(24, 24, 28, 255));

        if (realMinimap is not null)
        {
            BlitPanel(strip, realMinimap, 0);
        }
        else
        {
            // Dark checkerboard placeholder when i_real is absent
            for (int y = 0; y < TileImageSize; y++)
            {
                for (int x = 0; x < TileImageSize; x++)
                {
                    bool alt = ((x / 16) + (y / 16)) % 2 == 0;
                    byte v = alt ? (byte)28 : (byte)20;
                    strip[x, y] = new Rgba32(v, v, (byte)(v + 4), 255);
                }
            }
        }

        BlitPanel(strip, cleanImage, TileImageSize);
        BlitPanel(strip, albedoImage, TileImageSize * 2);
        BlitPanel(strip, shadeImage, TileImageSize * 3);
        return strip;
    }

    private static void BlitPanel(Image<Rgba32> destination, Image<Rgba32> panel, int offsetX)
    {
        int height = Math.Min(TileImageSize, panel.Height);
        int width = Math.Min(TileImageSize, panel.Width);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
                destination[offsetX + x, y] = panel[x, y];
        }
    }

    private static float[,,] CreateDefaultAlphaPack256()
    {
        float[,,] alpha = new float[TileImageSize, TileImageSize, 4];
        for (int y = 0; y < TileImageSize; y++)
            for (int x = 0; x < TileImageSize; x++)
                alpha[y, x, 0] = 1f;
        return alpha;
    }

    private static (float? Min, float? Max, float? Mean) ComputeHeightStats(float[,]? heights)
    {
        if (heights is null || heights.Length == 0)
            return (null, null, null);

        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        double sum = 0;
        long count = 0;

        int h = heights.GetLength(0);
        int w = heights.GetLength(1);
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
            return (null, null, null);

        return (min, max, (float)(sum / count));
    }
}
