using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.IO.Maps;

/// <summary>Options for the Museum-anchored smooth residual field (Spec 317 Amendment A5).</summary>
public sealed record MuseumResidualOptions(
    float SigmaCells = 12f,
    float SigmaLowCells = 8f,
    float Weight = 1f,
    int HaloCells = 48);

/// <summary>
/// Spec 317 Amendment A5: the Museum ADT terrain is the base surface and the v317 height field is
/// applied as a smooth residual, not a per-chunk paste.
/// <para>
/// The raw residual <c>R = H_v317 - H_museum</c> has two unwanted components: a broad tile-scale
/// difference (the WDL overview can be tens of yards off the Museum) and 1-2 chunk-scale noise from
/// the pixel-based depth estimate (the power spectrum peaks at 16-32 cells). The field is therefore
/// high-passed (<see cref="MuseumResidualOptions.SigmaLowCells"/>, default 8 cells) to remove the
/// broad WDL error, plane-detrended to remove any constant/linear bias, and low-passed with a
/// separable Gaussian (<see cref="MuseumResidualOptions.SigmaCells"/>, default 12 cells = 0.75
/// chunk) so only a smooth ~2-chunk-scale correction survives. The smoothed residual is added to the
/// Museum base and the Museum's own 545 anchor values are restored exactly.
/// </para>
/// </summary>
public static class MuseumResidualField
{
    public const int DenseSize = 257;
    public const int Outer = 17;
    public const int Inner = 16;
    public const int Cell = 16;
    public const int HalfCell = 8;

    /// <summary>
    /// Single-tile residual: <c>museum + weight * blur(detrend(target - museum))</c>, then the
    /// Museum's anchors are restored. No cross-tile halo; use
    /// <see cref="BuildTileWithNeighbours"/> for the map path.
    /// </summary>
    public static float[,] BuildTile(
        float[,] targetHeight257,
        float[,] museumHeight257,
        MuseumResidualOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(targetHeight257);
        ArgumentNullException.ThrowIfNull(museumHeight257);
        MuseumResidualOptions opts = options ?? new MuseumResidualOptions();
        var residual = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
        for (int x = 0; x < DenseSize; x++)
            residual[y, x] = targetHeight257[y, x] - museumHeight257[y, x];

        float[,] detail = HighPass(residual, 0, opts.SigmaLowCells);
        float[,] detrended = DetrendPlane(detail);
        float[,] smoothed = GaussianBlur(detrended, opts.SigmaCells);
        var result = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
        for (int x = 0; x < DenseSize; x++)
            result[y, x] = museumHeight257[y, x] + (opts.Weight * smoothed[y, x]);

        return RestoreMuseumAnchors(result, museumHeight257);
    }

    /// <summary>
    /// Cross-tile residual: the residual is sampled from the 3x3 tile neighbourhood into a padded
    /// field (halo cells on every side), the plane trend is removed, the residual is low-passed, and
    /// the centre 257x257 is added to the Museum base. Because the detrend and the blur see the
    /// neighbour tiles, the shared edge of two adjacent tiles is continuous (jigsaw fit). Missing
    /// neighbours clamp to the current tile's edge.
    /// </summary>
    public static float[,] BuildTileWithNeighbours(
        int tileX,
        int tileY,
        Func<int, int, float[,]?> targetProvider,
        Func<int, int, float[,]?> museumProvider,
        MuseumResidualOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(targetProvider);
        ArgumentNullException.ThrowIfNull(museumProvider);
        MuseumResidualOptions opts = options ?? new MuseumResidualOptions();
        float[,]? target = targetProvider(tileX, tileY);
        float[,]? museum = museumProvider(tileX, tileY);
        if (target is null || museum is null)
            throw new InvalidOperationException($"tile {tileX}_{tileY}: target or Museum height field missing");

        var targets = new Dictionary<(int Dx, int Dy), float[,]?>();
        var museums = new Dictionary<(int Dx, int Dy), float[,]?>();
        for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            targets[(dx, dy)] = dx == 0 && dy == 0 ? target : targetProvider(tileX + dx, tileY + dy);
            museums[(dx, dy)] = dx == 0 && dy == 0 ? museum : museumProvider(tileX + dx, tileY + dy);
        }

        int halo = Math.Max(0, opts.HaloCells);
        int size = DenseSize + (2 * halo);
        var padded = new float[size, size];
        for (int py = 0; py < size; py++)
        for (int px = 0; px < size; px++)
        {
            int gy = py - halo;
            int gx = px - halo;
            padded[py, px] = SampleResidual(gx, gy, targets, museums, target, museum);
        }

        float[,] detail = HighPass(padded, halo, opts.SigmaLowCells);
        float[,] detrended = DetrendPlane(detail);
        float[,] blurred = GaussianBlur(detrended, opts.SigmaCells);
        var result = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
        for (int x = 0; x < DenseSize; x++)
            result[y, x] = museum[y, x] + (opts.Weight * blurred[y + halo, x + halo]);

        return RestoreMuseumAnchors(result, museum);
    }

    /// <summary>
    /// Removes the coarse/mid-frequency component from a residual field: the result is
    /// <c>residual - lowpass(residual, sigmaLow)</c>. With the default sigma of 8 cells the WDL's
    /// 1-chunk-scale shape (16 cells) is removed and only the sub-chunk detail remains.
    /// </summary>
    public static float[,] HighPass(float[,] residual, int halo, float sigmaLow)
    {
        ArgumentNullException.ThrowIfNull(residual);
        float[,] low = GaussianBlur(residual, sigmaLow);
        int height = residual.GetLength(0);
        int width = residual.GetLength(1);
        var detail = new float[height, width];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            detail[y, x] = residual[y, x] - low[y, x];
        return detail;
    }

    /// <summary>
    /// Removes the constant and linear trend from a residual field with a least-squares plane
    /// <c>z = a + b*x + c*y</c>. The tile-scale bias (the WDL overview can be tens of yards off the
    /// Museum) is removed; the broad 2-4 chunk shape is kept for the low-pass.
    /// </summary>
    public static float[,] DetrendPlane(float[,] field)
    {
        ArgumentNullException.ThrowIfNull(field);
        int height = field.GetLength(0);
        int width = field.GetLength(1);
        double n = (double)height * width;
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sz = 0, sxz = 0, syz = 0;
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            double z = field[y, x];
            sx += x;
            sy += y;
            sxx += (double)x * x;
            syy += (double)y * y;
            sxy += (double)x * y;
            sz += z;
            sxz += x * z;
            syz += y * z;
        }

        // Normal equations for [a, b, c]:
        // [ n   sx  sy ] [a]   [ sz ]
        // [ sx  sxx sxy] [b] = [sxz ]
        // [ sy  sxy syy] [c]   [syz ]
        double[,] m =
        {
            { n, sx, sy },
            { sx, sxx, sxy },
            { sy, sxy, syy },
        };
        double[] rhs = { sz, sxz, syz };
        double[] coef = Solve3(m, rhs);

        var result = new float[height, width];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            result[y, x] = (float)(field[y, x] - (coef[0] + (coef[1] * x) + (coef[2] * y)));
        return result;
    }

    private static double[] Solve3(double[,] m, double[] rhs)
    {
        double det = Determinant3(m);
        if (Math.Abs(det) < 1e-12)
            return new[] { rhs[0] / Math.Max(1.0, m[0, 0]), 0.0, 0.0 };
        var result = new double[3];
        for (int col = 0; col < 3; col++)
        {
            var replaced = (double[,])m.Clone();
            for (int row = 0; row < 3; row++)
                replaced[row, col] = rhs[row];
            result[col] = Determinant3(replaced) / det;
        }
        return result;
    }

    private static double Determinant3(double[,] m) =>
        (m[0, 0] * ((m[1, 1] * m[2, 2]) - (m[1, 2] * m[2, 1])))
        - (m[0, 1] * ((m[1, 0] * m[2, 2]) - (m[1, 2] * m[2, 0])))
        + (m[0, 2] * ((m[1, 0] * m[2, 1]) - (m[1, 1] * m[2, 0])));

    /// <summary>Separable Gaussian blur with clamped edges. <paramref name="sigma"/> is in cells.</summary>
    public static float[,] GaussianBlur(float[,] field, float sigma)
    {
        ArgumentNullException.ThrowIfNull(field);
        if (sigma <= 0f)
            return (float[,])field.Clone();

        int radius = Math.Max(1, (int)MathF.Ceiling(3f * sigma));
        var kernel = new float[(radius * 2) + 1];
        float sum = 0f;
        for (int i = -radius; i <= radius; i++)
        {
            float w = MathF.Exp(-(i * i) / (2f * sigma * sigma));
            kernel[i + radius] = w;
            sum += w;
        }
        for (int i = 0; i < kernel.Length; i++)
            kernel[i] /= sum;

        int height = field.GetLength(0);
        int width = field.GetLength(1);
        var temp = new float[height, width];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            float acc = 0f;
            for (int k = -radius; k <= radius; k++)
            {
                int xx = Math.Clamp(x + k, 0, width - 1);
                acc += kernel[k + radius] * field[y, xx];
            }
            temp[y, x] = acc;
        }

        var result = new float[height, width];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            float acc = 0f;
            for (int k = -radius; k <= radius; k++)
            {
                int yy = Math.Clamp(y + k, 0, height - 1);
                acc += kernel[k + radius] * temp[yy, x];
            }
            result[y, x] = acc;
        }
        return result;
    }

    /// <summary>Restores the 545 WDL anchors (17x17 outer at multiples of 16, 16x16 inner at +8).</summary>
    public static float[,] RestoreAnchors(float[,] field, float[,] outer17, float[,] inner16)
    {
        ArgumentNullException.ThrowIfNull(field);
        ArgumentNullException.ThrowIfNull(outer17);
        ArgumentNullException.ThrowIfNull(inner16);
        var result = (float[,])field.Clone();
        for (int y = 0; y < Outer; y++)
        for (int x = 0; x < Outer; x++)
            result[y * Cell, x * Cell] = outer17[y, x];
        for (int y = 0; y < Inner; y++)
        for (int x = 0; x < Inner; x++)
            result[(y * Cell) + HalfCell, (x * Cell) + HalfCell] = inner16[y, x];
        return result;
    }

    /// <summary>
    /// Restores the Museum's own 545 anchor values (the authored reference wins over the coarse
    /// WDL overview, which can be tens of yards off the Museum terrain).
    /// </summary>
    public static float[,] RestoreMuseumAnchors(float[,] field, float[,] museum)
    {
        ArgumentNullException.ThrowIfNull(field);
        ArgumentNullException.ThrowIfNull(museum);
        var result = (float[,])field.Clone();
        for (int y = 0; y < Outer; y++)
        for (int x = 0; x < Outer; x++)
            result[y * Cell, x * Cell] = museum[y * Cell, x * Cell];
        for (int y = 0; y < Inner; y++)
        for (int x = 0; x < Inner; x++)
            result[(y * Cell) + HalfCell, (x * Cell) + HalfCell] =
                museum[(y * Cell) + HalfCell, (x * Cell) + HalfCell];
        return result;
    }

    /// <summary>Maximum absolute difference between the field and the 545 WDL anchors.</summary>
    public static float AnchorMaxError(float[,] field, float[,] outer17, float[,] inner16)
    {
        ArgumentNullException.ThrowIfNull(field);
        ArgumentNullException.ThrowIfNull(outer17);
        ArgumentNullException.ThrowIfNull(inner16);
        float max = 0f;
        for (int y = 0; y < Outer; y++)
        for (int x = 0; x < Outer; x++)
            max = MathF.Max(max, MathF.Abs(field[y * Cell, x * Cell] - outer17[y, x]));
        for (int y = 0; y < Inner; y++)
        for (int x = 0; x < Inner; x++)
            max = MathF.Max(max, MathF.Abs(field[(y * Cell) + HalfCell, (x * Cell) + HalfCell] - inner16[y, x]));
        return max;
    }

    /// <summary>Reshapes a flat WDL anchor array (row-major) into a square grid.</summary>
    public static float[,] ToGrid(float[] flat, int side)
    {
        ArgumentNullException.ThrowIfNull(flat);
        if (flat.Length != side * side)
            throw new ArgumentException($"expected {side * side} values, got {flat.Length}", nameof(flat));
        var grid = new float[side, side];
        for (int i = 0; i < flat.Length; i++)
            grid[i / side, i % side] = flat[i];
        return grid;
    }

    /// <summary>
    /// Samples the residual at a global coordinate relative to the current tile. The tile lattice
    /// duplicates the shared edge (tile 0 col 256 == tile 1 col 0), so the world coordinate is
    /// <c>tileX * 256 + x</c>: the shared edge is a single coordinate (0 on the left, 256 on the
    /// right) and is averaged with the neighbour on the other side.
    /// </summary>
    private static float SampleResidual(
        int gx,
        int gy,
        Dictionary<(int Dx, int Dy), float[,]?> targets,
        Dictionary<(int Dx, int Dy), float[,]?> museums,
        float[,] target,
        float[,] museum)
    {
        (int dx, int lx) = MapAxis(gx);
        (int dy, int ly) = MapAxis(gy);
        float[,]? t = targets[(dx, dy)];
        float[,]? m = museums[(dx, dy)];
        if (t is null || m is null)
        {
            lx = Math.Clamp(gx, 0, DenseSize - 1);
            ly = Math.Clamp(gy, 0, DenseSize - 1);
            t = target;
            m = museum;
        }
        float value = t[ly, lx] - m[ly, lx];

        if (gx == 0 && targets.TryGetValue((-1, dy), out float[,]? lt) && lt is not null &&
            museums.TryGetValue((-1, dy), out float[,]? lm) && lm is not null)
        {
            value = 0.5f * (value + (lt[ly, DenseSize - 1] - lm[ly, DenseSize - 1]));
        }
        else if (gx == DenseSize - 1 && targets.TryGetValue((1, dy), out float[,]? rt) && rt is not null &&
                 museums.TryGetValue((1, dy), out float[,]? rm) && rm is not null)
        {
            value = 0.5f * (value + (rt[ly, 0] - rm[ly, 0]));
        }

        if (gy == 0 && targets.TryGetValue((dx, -1), out float[,]? tt) && tt is not null &&
            museums.TryGetValue((dx, -1), out float[,]? tm) && tm is not null)
        {
            value = 0.5f * (value + (tt[DenseSize - 1, lx] - tm[DenseSize - 1, lx]));
        }
        else if (gy == DenseSize - 1 && targets.TryGetValue((dx, 1), out float[,]? bt) && bt is not null &&
                 museums.TryGetValue((dx, 1), out float[,]? bm) && bm is not null)
        {
            value = 0.5f * (value + (bt[0, lx] - bm[0, lx]));
        }

        return value;
    }

    private static (int TileDelta, int Local) MapAxis(int g)
    {
        if (g < 0)
            return (-1, DenseSize - 1 + g);
        if (g >= DenseSize)
            return (1, g - (DenseSize - 1));
        return (0, g);
    }
}

/// <summary>
/// Caches the target height fields and Museum ADT lattices for the 3x3 neighbourhood reads of
/// <see cref="MuseumResidualField.BuildTileWithNeighbours"/>.
/// </summary>
public sealed class MuseumResidualContext
{
    private readonly string _heightDir;
    private readonly string _museumDir;
    private readonly MuseumResidualOptions _options;
    private readonly Dictionary<(int X, int Y), float[,]?> _targets = new();
    private readonly Dictionary<(int X, int Y), float[,]?> _museums = new();

    public MuseumResidualContext(
        string heightDir,
        string museumDir,
        MuseumResidualOptions? options = null)
    {
        _heightDir = heightDir;
        _museumDir = museumDir;
        _options = options ?? new MuseumResidualOptions();
    }

    public float[,]? Target(int x, int y)
    {
        if (_targets.TryGetValue((x, y), out float[,]? cached))
            return cached;
        string path = Path.Combine(_heightDir, $"{x}_{y}.npz");
        float[,]? field = File.Exists(path) ? HeightNpzReader.ReadHeight257(path) : null;
        _targets[(x, y)] = field;
        return field;
    }

    public float[,]? Museum(int x, int y)
    {
        if (_museums.TryGetValue((x, y), out float[,]? cached))
            return cached;
        string path = Path.Combine(_museumDir, $"development_{x}_{y}.adt");
        float[,]? field = File.Exists(path) ? MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(path) : null;
        _museums[(x, y)] = field;
        return field;
    }

    public bool HasMuseum(int x, int y) => Museum(x, y) is not null;

    /// <summary>
    /// Builds the enhanced field for one tile: Museum base + smooth detrended low-pass residual with
    /// cross-tile halo and the Museum's anchors restored. A tile without a Museum ADT returns the
    /// target field unchanged.
    /// </summary>
    public float[,] Build(int x, int y, MuseumResidualOptions? options = null)
    {
        float[,]? target = Target(x, y);
        if (target is null)
            throw new FileNotFoundException($"height field not found for tile {x}_{y}");
        if (Museum(x, y) is null)
            return target;
        return MuseumResidualField.BuildTileWithNeighbours(x, y, Target, Museum, options ?? _options);
    }
}
