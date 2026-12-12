using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

namespace WowViewer.Core.IO.Maps;

/// <summary>Fractal generator families for the opt-in P7 candidate lane.</summary>
public enum FractalGenerator
{
    Fbm = 0,
    Ridged = 1,
    DomainWarpFbm = 2,
}

/// <summary>
/// Generator parameters. <see cref="WarpStrength"/> and <see cref="WarpScale"/> are only read by
/// <see cref="FractalGenerator.DomainWarpFbm"/>; the other families carry the neutral values.
/// </summary>
public readonly record struct FractalParams(
    int Octaves, float Lacunarity, float Gain, float WarpStrength, float WarpScale);

/// <summary>Development span with no donor/corpus coverage (same shape as a brush source region).</summary>
public sealed record FractalRegion(string Map, int Tile0X, int Tile0Y, int Tile1X, int Tile1Y)
{
    public static FractalRegion SingleTile(string map, int tileX, int tileY) =>
        new(map, tileX, tileY, tileX, tileY);
}

/// <summary>
/// One fitted fractal candidate. <see cref="ReconstructionMaeYd"/> is the thresholded score: the WDL
/// anchor MAE alone when no minimap exists, otherwise a fixed blend of the WDL MAE and the minimap
/// luminance-proxy MAE (both in native yards). <see cref="MinimapMaeYd"/> is null — never fabricated —
/// when the tile has no minimap PNG.
/// </summary>
public sealed record FractalCandidate(
    FractalRegion Region,
    string Generator,
    int Seed,
    FractalParams Params,
    float ReconstructionMaeYd,
    float WdlMaeYd,
    float? MinimapMaeYd,
    bool MinimapAvailable,
    string Status);

/// <summary>
/// P7 opt-in fractal lane: deterministic fBm / ridged / domain-warp fBm height fields fitted to a
/// region's WDL anchors plus a minimap luminance proxy. Heights only — this type has no ADT, WDT,
/// WDL, liquid, object or texture write path, and never fabricates a missing signal.
///
/// The reconstruction is <c>a·field + b + c·u + d·v</c> (u,v normalised tile coordinates), fitted by
/// ordinary least squares over the 257×257 anchor field. The planar trend absorbs the regional slope
/// so a flat or tilted region reconstructs exactly; the fractal field supplies the residual detail.
/// </summary>
public static class DonorFractalFitter
{
    /// <summary>Dense height-field edge length (17×17 outer + 16×16 inner WDL expansion).</summary>
    public const int FieldSize = 257;

    /// <summary>Minimap proxy cell edge in samples; 16×16 cells cover the tile.</summary>
    public const int CellSize = 16;

    /// <summary>Minimap proxy cell count per axis.</summary>
    public const int CellCount = 16;

    /// <summary>Default acceptance threshold for <see cref="FractalCandidate.ReconstructionMaeYd"/>.</summary>
    public const float DefaultThresholdMaeYd = 8f;

    /// <summary>Weight of the WDL anchor MAE in the blended score when a minimap exists.</summary>
    public const float WdlWeight = 0.75f;

    /// <summary>Weight of the minimap luminance-proxy MAE in the blended score.</summary>
    public const float MinimapWeight = 0.25f;

    private const int SampleCount = FieldSize * FieldSize;

    private static readonly FractalGenerator[] AllGenerators =
        [FractalGenerator.Fbm, FractalGenerator.Ridged, FractalGenerator.DomainWarpFbm];

    // Fixed, ordinal-ordered parameter grids. No randomness beyond the seed: the search is a bounded
    // enumeration of these lists, so two runs over the same inputs produce the same candidate order.
    private static readonly FractalParams[] FbmGrid =
    [
        new(3, 2f, 0.5f, 0f, 1f),
        new(4, 2f, 0.5f, 0f, 1f),
        new(5, 2f, 0.5f, 0f, 1f),
        new(4, 2f, 0.6f, 0f, 1f),
        new(5, 2f, 0.6f, 0f, 1f),
        new(4, 2.2f, 0.5f, 0f, 1f),
    ];

    private static readonly FractalParams[] RidgedGrid =
    [
        new(3, 2f, 0.5f, 0f, 1f),
        new(4, 2f, 0.5f, 0f, 1f),
        new(5, 2f, 0.5f, 0f, 1f),
    ];

    private static readonly FractalParams[] DomainWarpGrid =
    [
        new(4, 2f, 0.5f, 0.15f, 2f),
        new(4, 2f, 0.5f, 0.35f, 2f),
        new(4, 2f, 0.5f, 0.15f, 4f),
        new(5, 2f, 0.5f, 0.35f, 4f),
    ];

    /// <summary>Stable JSON/CLI name for a generator family.</summary>
    public static string Name(FractalGenerator generator) => generator switch
    {
        FractalGenerator.Fbm => "fbm",
        FractalGenerator.Ridged => "ridged",
        FractalGenerator.DomainWarpFbm => "domainwarp-fbm",
        _ => throw new ArgumentOutOfRangeException(nameof(generator)),
    };

    /// <summary>Parses a CLI generator name; unknown names are rejected.</summary>
    public static bool TryParseGenerator(string? name, out FractalGenerator generator)
    {
        switch (name?.Trim().ToLowerInvariant())
        {
            case "fbm": generator = FractalGenerator.Fbm; return true;
            case "ridged": generator = FractalGenerator.Ridged; return true;
            case "domainwarp-fbm": generator = FractalGenerator.DomainWarpFbm; return true;
            default: generator = FractalGenerator.Fbm; return false;
        }
    }

    /// <summary>The fixed parameter grid for one generator family, in ordinal order.</summary>
    public static IReadOnlyList<FractalParams> CandidateParams(FractalGenerator generator) => generator switch
    {
        FractalGenerator.Fbm => FbmGrid,
        FractalGenerator.Ridged => RidgedGrid,
        FractalGenerator.DomainWarpFbm => DomainWarpGrid,
        _ => Array.Empty<FractalParams>(),
    };

    /// <summary>
    /// Generates a 257×257 height field normalised to [0,1]. Deterministic: the same generator, seed
    /// and parameters always produce a byte-identical field.
    /// </summary>
    public static float[] Generate(FractalGenerator generator, int seed, FractalParams parameters)
    {
        if (parameters.Octaves < 1)
            throw new ArgumentOutOfRangeException(nameof(parameters), "Octaves must be at least 1.");

        var field = new float[SampleCount];
        float min = float.MaxValue, max = float.MinValue;
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
        {
            float u = x / (float)(FieldSize - 1);
            float v = y / (float)(FieldSize - 1);
            float value = generator switch
            {
                FractalGenerator.Fbm => Fbm(u, v, seed, parameters),
                FractalGenerator.Ridged => Ridged(u, v, seed, parameters),
                FractalGenerator.DomainWarpFbm => DomainWarpFbm(u, v, seed, parameters),
                _ => throw new ArgumentOutOfRangeException(nameof(generator)),
            };
            field[(y * FieldSize) + x] = value;
            min = MathF.Min(min, value);
            max = MathF.Max(max, value);
        }

        float range = max - min;
        if (range <= 1e-12f)
            return field; // constant field: leave it constant, the trend fit absorbs it
        for (int i = 0; i < field.Length; i++)
            field[i] = (field[i] - min) / range;
        return field;
    }

    /// <summary>
    /// Fits every candidate in the bounded grid against the region's 257×257 WDL anchor field and,
    /// when supplied, the 16×16 minimap luminance proxy. Candidates above the threshold are emitted
    /// with status <c>rejected</c> — never dropped.
    /// </summary>
    public static IReadOnlyList<FractalCandidate> Fit(
        FractalRegion region,
        float[] target,
        float[]? minimapLuminance,
        int seed,
        IReadOnlyList<FractalGenerator>? generators = null,
        float thresholdMaeYd = DefaultThresholdMaeYd)
    {
        ArgumentNullException.ThrowIfNull(region);
        ArgumentNullException.ThrowIfNull(target);
        if (target.Length != SampleCount)
            throw new ArgumentException($"Target fields must contain exactly {SampleCount} samples.", nameof(target));
        if (minimapLuminance is not null && minimapLuminance.Length != CellCount * CellCount)
            throw new ArgumentException(
                $"Minimap luminance proxies must contain exactly {CellCount * CellCount} cells.",
                nameof(minimapLuminance));

        var results = new List<FractalCandidate>();
        foreach (var generator in generators ?? AllGenerators)
        foreach (var parameters in CandidateParams(generator))
        {
            float[] field = Generate(generator, seed, parameters);
            var (a, b, c, d) = FitTrend(field, target);
            float wdlMae = MeanAbsoluteError(field, target, a, b, c, d);

            float? minimapMae = null;
            if (minimapLuminance is not null)
                minimapMae = MinimapMaeYd(CellMeans(field, a, b, c, d), minimapLuminance);

            float score = minimapMae is null
                ? wdlMae
                : (WdlWeight * wdlMae) + (MinimapWeight * minimapMae.Value);
            string status = score <= thresholdMaeYd ? "candidate" : "rejected";

            results.Add(new FractalCandidate(region, Name(generator), seed, parameters, score, wdlMae,
                minimapMae, minimapLuminance is not null, status));
        }

        return results;
    }

    /// <summary>Lowest-scoring candidate, with ordinal tie-breakers so the choice is deterministic.</summary>
    public static FractalCandidate? Best(IReadOnlyList<FractalCandidate> candidates)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        return candidates
            .OrderBy(static candidate => candidate.ReconstructionMaeYd)
            .ThenBy(static candidate => candidate.Generator, StringComparer.Ordinal)
            .ThenBy(static candidate => candidate.Params.Octaves)
            .ThenBy(static candidate => candidate.Params.Lacunarity)
            .ThenBy(static candidate => candidate.Params.Gain)
            .ThenBy(static candidate => candidate.Params.WarpStrength)
            .ThenBy(static candidate => candidate.Params.WarpScale)
            .FirstOrDefault();
    }

    /// <summary>
    /// Loads the 16×16 mean-luminance proxy from a minimap PNG. Returns null when the file is absent
    /// so callers record <c>minimapAvailable: false</c> instead of inventing a value.
    /// </summary>
    public static float[]? TryLoadMinimapLuminance(string? pngPath)
    {
        if (string.IsNullOrWhiteSpace(pngPath) || !File.Exists(pngPath))
            return null;

        using var image = Image.Load<Rgba32>(pngPath);
        var means = new float[CellCount * CellCount];
        for (int cy = 0; cy < CellCount; cy++)
        for (int cx = 0; cx < CellCount; cx++)
        {
            int x0 = cx * image.Width / CellCount;
            int x1 = (cx + 1) * image.Width / CellCount;
            int y0 = cy * image.Height / CellCount;
            int y1 = (cy + 1) * image.Height / CellCount;
            if (x1 <= x0) x1 = x0 + 1;
            if (y1 <= y0) y1 = y0 + 1;

            double sum = 0;
            int count = 0;
            for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
            {
                Rgba32 pixel = image[x, y];
                sum += ((0.2126 * pixel.R) + (0.7152 * pixel.G) + (0.0722 * pixel.B)) / 255.0;
                count++;
            }

            means[(cy * CellCount) + cx] = (float)(sum / count);
        }

        return means;
    }

    private static float Fbm(float u, float v, int seed, FractalParams parameters)
    {
        double sum = 0, amplitude = 1, frequency = 1, normaliser = 0;
        for (int octave = 0; octave < parameters.Octaves; octave++)
        {
            sum += amplitude * ValueNoise(u * (float)frequency, v * (float)frequency, seed + (octave * 1013));
            normaliser += amplitude;
            amplitude *= parameters.Gain;
            frequency *= parameters.Lacunarity;
        }

        return (float)(sum / normaliser);
    }

    private static float Ridged(float u, float v, int seed, FractalParams parameters)
    {
        double sum = 0, amplitude = 1, frequency = 1, normaliser = 0;
        for (int octave = 0; octave < parameters.Octaves; octave++)
        {
            float noise = ValueNoise(u * (float)frequency, v * (float)frequency, seed + (octave * 1013));
            double ridge = 1.0 - Math.Abs((2.0 * noise) - 1.0);
            sum += amplitude * ridge * ridge;
            normaliser += amplitude;
            amplitude *= parameters.Gain;
            frequency *= parameters.Lacunarity;
        }

        return (float)(sum / normaliser);
    }

    private static float DomainWarpFbm(float u, float v, int seed, FractalParams parameters)
    {
        float scale = parameters.WarpScale <= 0f ? 1f : parameters.WarpScale;
        float warpX = ValueNoise(u * scale, v * scale, seed + 7919) - 0.5f;
        float warpY = ValueNoise((u * scale) + 5.2f, (v * scale) + 1.3f, seed + 104729) - 0.5f;
        return Fbm(u + (parameters.WarpStrength * warpX), v + (parameters.WarpStrength * warpY), seed, parameters);
    }

    /// <summary>Deterministic integer-lattice value noise with smoothstep interpolation.</summary>
    private static float ValueNoise(float x, float y, int seed)
    {
        int x0 = (int)MathF.Floor(x);
        int y0 = (int)MathF.Floor(y);
        float fx = x - x0;
        float fy = y - y0;
        float sx = fx * fx * (3f - (2f * fx));
        float sy = fy * fy * (3f - (2f * fy));

        float n00 = Hash(x0, y0, seed);
        float n10 = Hash(x0 + 1, y0, seed);
        float n01 = Hash(x0, y0 + 1, seed);
        float n11 = Hash(x0 + 1, y0 + 1, seed);

        float top = n00 + ((n10 - n00) * sx);
        float bottom = n01 + ((n11 - n01) * sx);
        return top + ((bottom - top) * sy);
    }

    private static float Hash(int x, int y, int seed)
    {
        unchecked
        {
            uint h = (uint)((x * 374761393) + (y * 668265263) + (seed * 1442695041));
            h = (h ^ (h >> 13)) * 1274126177u;
            h ^= h >> 16;
            return (h & 0xFFFFFF) / 16777215f;
        }
    }

    /// <summary>
    /// Ordinary least squares for <c>a·field + b + c·u + d·v</c>. A tiny ridge keeps the normal
    /// equations solvable when the field is constant or collinear with the trend.
    /// </summary>
    private static (double A, double B, double C, double D) FitTrend(float[] field, float[] target)
    {
        double sff = 0, sf = 0, sfu = 0, sfv = 0, s1 = 0, su = 0, sv = 0, suu = 0, suv = 0, svv = 0;
        double sft = 0, st = 0, sut = 0, svt = 0;
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
        {
            int index = (y * FieldSize) + x;
            double f = field[index];
            double u = x / (double)(FieldSize - 1);
            double v = y / (double)(FieldSize - 1);
            double t = target[index];

            sff += f * f;
            sf += f;
            sfu += f * u;
            sfv += f * v;
            s1 += 1;
            su += u;
            sv += v;
            suu += u * u;
            suv += u * v;
            svv += v * v;
            sft += f * t;
            st += t;
            sut += u * t;
            svt += v * t;
        }

        double ridge = 1e-9 * s1;
        var matrix = new double[4, 4]
        {
            { sff + ridge, sf, sfu, sfv },
            { sf, s1 + ridge, su, sv },
            { sfu, su, suu + ridge, suv },
            { sfv, sv, suv, svv + ridge },
        };
        double[] solution = Solve(matrix, [sft, st, sut, svt]);
        return (solution[0], solution[1], solution[2], solution[3]);
    }

    private static double[] Solve(double[,] matrix, double[] rhs)
    {
        const int n = 4;
        for (int column = 0; column < n; column++)
        {
            int pivot = column;
            for (int row = column + 1; row < n; row++)
                if (Math.Abs(matrix[row, column]) > Math.Abs(matrix[pivot, column]))
                    pivot = row;

            if (pivot != column)
            {
                for (int k = 0; k < n; k++)
                    (matrix[column, k], matrix[pivot, k]) = (matrix[pivot, k], matrix[column, k]);
                (rhs[column], rhs[pivot]) = (rhs[pivot], rhs[column]);
            }

            double diagonal = matrix[column, column];
            if (Math.Abs(diagonal) < 1e-12)
                diagonal = diagonal >= 0 ? 1e-12 : -1e-12;

            for (int row = column + 1; row < n; row++)
            {
                double factor = matrix[row, column] / diagonal;
                if (factor == 0)
                    continue;
                for (int k = column; k < n; k++)
                    matrix[row, k] -= factor * matrix[column, k];
                rhs[row] -= factor * rhs[column];
            }
        }

        var solution = new double[n];
        for (int row = n - 1; row >= 0; row--)
        {
            double sum = rhs[row];
            for (int k = row + 1; k < n; k++)
                sum -= matrix[row, k] * solution[k];
            solution[row] = sum / matrix[row, row];
        }

        return solution;
    }

    private static float MeanAbsoluteError(float[] field, float[] target, double a, double b, double c, double d)
    {
        double sum = 0;
        for (int y = 0; y < FieldSize; y++)
        for (int x = 0; x < FieldSize; x++)
        {
            int index = (y * FieldSize) + x;
            double u = x / (double)(FieldSize - 1);
            double v = y / (double)(FieldSize - 1);
            double reconstructed = (a * field[index]) + b + (c * u) + (d * v);
            sum += Math.Abs(reconstructed - target[index]);
        }

        return (float)(sum / SampleCount);
    }

    private static float[] CellMeans(float[] field, double a, double b, double c, double d)
    {
        var means = new float[CellCount * CellCount];
        for (int cy = 0; cy < CellCount; cy++)
        for (int cx = 0; cx < CellCount; cx++)
        {
            double sum = 0;
            for (int y = cy * CellSize; y < (cy * CellSize) + CellSize; y++)
            for (int x = cx * CellSize; x < (cx * CellSize) + CellSize; x++)
            {
                double u = x / (double)(FieldSize - 1);
                double v = y / (double)(FieldSize - 1);
                sum += (a * field[(y * FieldSize) + x]) + b + (c * u) + (d * v);
            }

            means[(cy * CellCount) + cx] = (float)(sum / (CellSize * CellSize));
        }

        return means;
    }

    /// <summary>
    /// Yards error between the candidate's cell means and the luminance proxy mapped onto the
    /// candidate's own height range. Unitless luminance is never compared to yards directly.
    /// </summary>
    private static float MinimapMaeYd(float[] cellMeans, float[] luminance)
    {
        float min = float.MaxValue, max = float.MinValue;
        foreach (float mean in cellMeans)
        {
            min = MathF.Min(min, mean);
            max = MathF.Max(max, mean);
        }

        float range = max - min;
        if (range <= 1e-6f)
            range = 1f; // degenerate flat field: compare in normalised units scaled by one yard

        double sum = 0;
        for (int i = 0; i < cellMeans.Length; i++)
        {
            float normalised = (cellMeans[i] - min) / range;
            sum += Math.Abs(normalised - luminance[i]) * range;
        }

        return (float)(sum / cellMeans.Length);
    }
}
