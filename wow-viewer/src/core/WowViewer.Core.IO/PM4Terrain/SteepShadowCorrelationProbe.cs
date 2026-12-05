using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.IO.PM4Investigation;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Result of one deterministic steep↔shadow correlation measurement (Spec 305 A1.3).</summary>
public sealed record SteepShadowCorrelation(
    string TileLabel,
    int SteepPixels,
    double ShadowCorrelation,
    double ShadowEdgeCorrelation,
    double LuminanceGradientCorrelation,
    double ShuffledControlCorrelation,
    double FlippedControlCorrelation,
    int EdgePixels,
    int InteriorPixels,
    double EdgeSteepFraction,
    double InteriorSteepFraction);

/// <summary>
/// Aligns MPRR steep cells to the 256×256 minimap grid and measures correlation against MCSH
/// shadow, shadow edges and minimap luminance gradient, with shuffled and flipped controls.
/// No model is fitted; every number is measured from real fixtures.
/// </summary>
public static class SteepShadowCorrelationProbe
{
    public const int MinimapSize = 256;

    /// <summary>Reports which required source is unavailable for a tile.</summary>
    public static string Diagnose(string rootDirectory, string mapName, string tileLabel)
    {
        if (!TileCoordinateMap.TryParse(tileLabel, out int fileX, out int fileY, out int viewerX, out int viewerY))
            return "invalid tile label";

        string mapDir = Path.Combine(rootDirectory, "World", "Maps");
        string pm4 = Path.Combine(mapDir, mapName, $"{mapName}_{fileX}_{fileY}.pm4");
        string wdt = Path.Combine(mapDir, mapName, $"{mapName}.wdt");
        string png = Path.Combine(rootDirectory, "World", "Textures", "Minimap", $"{mapName}_{fileX}_{fileY}.png");
        if (!File.Exists(pm4)) return $"missing PM4 {pm4}";
        if (!File.Exists(wdt)) return $"missing WDT {wdt}";
        if (!File.Exists(png)) return $"missing minimap {png}";
        if (!AlphaWdtReader.TryReadTile(wdt, viewerX, viewerY, out AlphaTileData? tileData) || tileData is null)
        {
            if (!AlphaWdtReader.TryReadTile(wdt, fileX, fileY, out tileData) || tileData is null)
                return $"WDT has no tile ({viewerX},{viewerY}) or ({fileX},{fileY})";
        }
        TerrainTileTensorPack pack = AlphaTensorPackBuilder.Build(tileData, viewerX, viewerY);
        if (pack.McshShadowMask256 is null) return "no MCSH shadow mask in tile";
        return "ok";
    }

    public static SteepShadowCorrelation? Run(string rootDirectory, string mapName, string tileLabel)
    {
        if (!TileCoordinateMap.TryParse(tileLabel, out int fileX, out int fileY, out int viewerX, out int viewerY))
            throw new ArgumentException($"Invalid tile label '{tileLabel}'.", nameof(tileLabel));

        string mapDir = Path.Combine(rootDirectory, "World", "Maps");
        string pm4 = Path.Combine(mapDir, mapName, $"{mapName}_{fileX}_{fileY}.pm4");
        string wdt = Path.Combine(mapDir, mapName, $"{mapName}.wdt");
        string png = Path.Combine(rootDirectory, "World", "Textures", "Minimap", $"{mapName}_{fileX}_{fileY}.png");
        if (!File.Exists(pm4) || !File.Exists(wdt) || !File.Exists(png))
            return null;

        float[,] steep = BuildSteepMask(pm4);
        if (!AlphaWdtReader.TryReadTile(wdt, viewerX, viewerY, out AlphaTileData? tileData) || tileData is null)
            return null;

        TerrainTileTensorPack pack = AlphaTensorPackBuilder.Build(tileData, viewerX, viewerY);
        float[,]? shadow = pack.McshShadowMask256;
        if (shadow is null || shadow.GetLength(0) != MinimapSize || shadow.GetLength(1) != MinimapSize)
            return null;

        float[,] luminance = LoadLuminance(png);
        float[,] shadowEdges = EdgeMagnitude(shadow);
        float[,] luminanceEdges = EdgeMagnitude(luminance);

        int steepPixels = 0;
        for (int y = 0; y < MinimapSize; y++)
            for (int x = 0; x < MinimapSize; x++)
                if (steep[y, x] > 0f) steepPixels++;

        var rng = new Random(305);
        float[,] shuffled = (float[,])steep.Clone();
        for (int i = shuffled.Length - 1; i > 0; i--)
        {
            int a = i / MinimapSize, b = i % MinimapSize;
            int j = rng.Next(i + 1);
            int c = j / MinimapSize, d = j % MinimapSize;
            (shuffled[a, b], shuffled[c, d]) = (shuffled[c, d], shuffled[a, b]);
        }

        var flipped = new float[MinimapSize, MinimapSize];
        for (int y = 0; y < MinimapSize; y++)
            for (int x = 0; x < MinimapSize; x++)
                flipped[y, x] = steep[y, MinimapSize - 1 - x];

        int edgePixels = 0, interiorPixels = 0;
        double edgeSteep = 0, interiorSteep = 0;
        for (int y = 0; y < MinimapSize; y++)
        {
            for (int x = 0; x < MinimapSize; x++)
            {
                if (shadowEdges[y, x] > 0.08f)
                {
                    edgePixels++;
                    edgeSteep += steep[y, x];
                }
                else
                {
                    interiorPixels++;
                    interiorSteep += steep[y, x];
                }
            }
        }

        return new SteepShadowCorrelation(
            tileLabel,
            steepPixels,
            Pearson(steep, shadow),
            Pearson(steep, shadowEdges),
            Pearson(steep, luminanceEdges),
            Pearson(shuffled, shadow),
            Pearson(flipped, shadow),
            edgePixels,
            interiorPixels,
            edgePixels == 0 ? 0 : edgeSteep / edgePixels,
            interiorPixels == 0 ? 0 : interiorSteep / interiorPixels);
    }

    private static float[,] BuildSteepMask(string pm4Path)
    {
        var grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4Path));
        var mask = new float[MinimapSize, MinimapSize];
        for (int y = 0; y < MinimapSize; y++)
        {
            for (int x = 0; x < MinimapSize; x++)
            {
                int steepCount = 0;
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++)
                        if (grid[(x * 2) + dx, (y * 2) + dy].IsSteep) steepCount++;
                mask[y, x] = steepCount / 4f;
            }
        }

        return mask;
    }

    private static float[,] LoadLuminance(string pngPath)
    {
        using Image<Rgba32> image = Image.Load<Rgba32>(pngPath);
        var result = new float[MinimapSize, MinimapSize];
        for (int y = 0; y < MinimapSize; y++)
        {
            for (int x = 0; x < MinimapSize; x++)
            {
                Rgba32 p = image[x, y];
                result[y, x] = (0.299f * p.R + 0.587f * p.G + 0.114f * p.B) / 255f;
            }
        }

        return result;
    }

    private static float[,] EdgeMagnitude(float[,] field)
    {
        var result = new float[MinimapSize, MinimapSize];
        for (int y = 1; y < MinimapSize - 1; y++)
        {
            for (int x = 1; x < MinimapSize - 1; x++)
            {
                float gx = field[y, x + 1] - field[y, x - 1];
                float gy = field[y + 1, x] - field[y - 1, x];
                result[y, x] = MathF.Sqrt(gx * gx + gy * gy);
            }
        }

        return result;
    }

    private static double Pearson(float[,] a, float[,] b)
    {
        double sumA = 0, sumB = 0, sumAA = 0, sumBB = 0, sumAB = 0;
        int n = MinimapSize * MinimapSize;
        for (int y = 0; y < MinimapSize; y++)
        {
            for (int x = 0; x < MinimapSize; x++)
            {
                double av = a[y, x], bv = b[y, x];
                sumA += av; sumB += bv; sumAA += av * av; sumBB += bv * bv; sumAB += av * bv;
            }
        }

        double cov = sumAB - (sumA * sumB / n);
        double varA = sumAA - (sumA * sumA / n);
        double varB = sumBB - (sumB * sumB / n);
        double denom = Math.Sqrt(varA * varB);
        return denom <= 1e-12 ? 0 : cov / denom;
    }
}
