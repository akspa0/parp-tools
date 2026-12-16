using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Terrain;

/// <summary>
/// <c>inspect adt lighting-match</c>: infers a tile's authored-minimap lighting provenance
/// (time-of-day / azimuth / elevation) for the Spec 318 deterministic inversion.
///
/// Calls <see cref="MinimapShadingMatch.Evaluate"/> for the contract status/confidence/hour
/// (0.5.3.3368-only by Spec 111 FR-006, so a 3.3.5 development tile is <c>not_evaluated</c>)
/// and <see cref="MinimapShadingMatch.SweepSolarAzimuth"/> (deliberately not build-gated) for
/// the actual azimuth/hour on any build. C# owns ADT parsing; Python never reads ADT binaries.
/// </summary>
internal static class AdtLightingMatchSupport
{
    private const string DefaultBuild = "3.3.5.12340";

    public static int Run(string[] args)
    {
        string? input = null, minimap = null, output = null, build = null, textureSource = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--input": input = args[++i]; break;
                case "--minimap": minimap = args[++i]; break;
                case "--out": output = args[++i]; break;
                case "--build": build = args[++i]; break;
                case "--texture-source": textureSource = args[++i]; break;
            }
        }
        if (string.IsNullOrWhiteSpace(input) || string.IsNullOrWhiteSpace(minimap)
            || string.IsNullOrWhiteSpace(output) || !File.Exists(input) || !File.Exists(minimap))
        {
            Console.Error.WriteLine(
                "usage: adt lighting-match --input <file.adt> --minimap <png> --out <json> [--build <version>] [--texture-source <dir>]");
            return 2;
        }

        string buildFingerprint = string.IsNullOrWhiteSpace(build) ? DefaultBuild : build;
        TerrainTileTensorPack pack = AdtTensorPackBuilder.Build(input, textureSource, buildFingerprint);
        byte[,,] authoredRgb = LoadMinimapRgb(minimap);
        Dictionary<int, byte[,,]> textures = BuildNeutralTextures(pack);

        MinimapLightingProvenance provenance = MinimapShadingMatch.Evaluate(
            MinimapLightingProvenance.NotEvaluated("lighting-match"),
            pack,
            textures,
            authoredRgb,
            buildFingerprint);

        MinimapShadingMatch.AzimuthSweepResult sweep = MinimapShadingMatch.SweepSolarAzimuth(
            pack, textures, authoredRgb);

        float? azimuth = null, elevation = null;
        string lightingSource = "none";
        if (provenance.ShadingMatchStatus == "matched" && provenance.ShadingMatchedTimeOfDayHours is float matchedHour)
        {
            azimuth = TerrainSolarDirection.TracedSourceAzimuthDegrees;
            elevation = TerrainSolarDirection.EvaluateElevationDegrees(matchedHour / 24f);
            lightingSource = "shading_match";
        }
        else if (sweep.Evaluable)
        {
            azimuth = sweep.BestAzimuthDegrees;
            elevation = TerrainSolarDirection.EvaluateElevationDegrees(sweep.BestHour / 24f);
            lightingSource = "azimuth_sweep";
        }

        var record = new Dictionary<string, object?>
        {
            ["input"] = input,
            ["minimap"] = minimap,
            ["build"] = buildFingerprint,
            ["status"] = provenance.ShadingMatchStatus,
            ["hour"] = provenance.ShadingMatchedTimeOfDayHours,
            ["confidence"] = provenance.ShadingMatchConfidence,
            ["evidence"] = provenance.ShadingMatchEvidence,
            ["excluded_mcsh_fraction"] = provenance.ShadingMatchExcludedMcshFraction,
            ["azimuth_deg"] = azimuth,
            ["elevation_deg"] = elevation,
            ["lighting_source"] = lightingSource,
            ["sweep"] = new Dictionary<string, object?>
            {
                ["evaluable"] = sweep.Evaluable,
                ["best_azimuth_deg"] = sweep.BestAzimuthDegrees,
                ["best_hour"] = sweep.BestHour,
                ["best_score"] = sweep.BestScore01,
                ["azimuth_margin"] = sweep.AzimuthMargin,
                ["signal_strength"] = sweep.SignalStrength,
            },
        };

        string? dir = Path.GetDirectoryName(Path.GetFullPath(output));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(output, JsonSerializer.Serialize(record, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(
            $"lighting-match: status={provenance.ShadingMatchStatus} hour={provenance.ShadingMatchedTimeOfDayHours} " +
            $"sweep={(sweep.Evaluable ? $"{sweep.BestAzimuthDegrees:0.#}deg/{sweep.BestHour:0.#}h" : "not_evaluable")} " +
            $"-> azimuth={azimuth:0.#} elevation={elevation:0.#} ({lightingSource})");
        return 0;
    }

    private static byte[,,] LoadMinimapRgb(string path)
    {
        using Image<Rgba32> image = Image.Load<Rgba32>(path);
        int height = image.Height, width = image.Width;
        var rgb = new byte[height, width, 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                Rgba32 px = image[x, y];
                rgb[y, x, 0] = px.R;
                rgb[y, x, 1] = px.G;
                rgb[y, x, 2] = px.B;
            }
        }
        return rgb;
    }

    /// <summary>
    /// A single flat white material for every referenced texture id. The shading-match score is a
    /// Pearson correlation of luma patterns, which is invariant to a flat material colour, so the
    /// real BLP textures are not needed and the client MPQ is not read.
    /// </summary>
    private static Dictionary<int, byte[,,]> BuildNeutralTextures(TerrainTileTensorPack pack)
    {
        var white = new byte[1, 1, 3];
        white[0, 0, 0] = 255;
        white[0, 0, 1] = 255;
        white[0, 0, 2] = 255;

        var textures = new Dictionary<int, byte[,,]> { [0] = white };
        int[,,]? ids = pack.MclyTextureIds;
        if (ids is not null)
        {
            for (int y = 0; y < ids.GetLength(0); y++)
                for (int x = 0; x < ids.GetLength(1); x++)
                    for (int layer = 0; layer < Math.Min(4, ids.GetLength(2)); layer++)
                        if (ids[y, x, layer] >= 0)
                            textures[ids[y, x, layer]] = white;
        }
        return textures;
    }
}
