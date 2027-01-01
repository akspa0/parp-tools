namespace WowViewer.Core.PM4.Matching;

/// <summary>
/// Albedo-invariant structural similarity between two minimap RGB buffers.
/// All components are clamped to [0, 1] (uncorrelated structure yields 0, identical structure yields 1).
/// </summary>
public sealed record Pm4GeometrySimilarity(
    float Score,
    float GradientMagnitudeNcc,
    float GradientOrientationSimilarity,
    float HighPassLuminanceNcc);

/// <summary>
/// Pure C# Sobel gradient magnitude/orientation + high-pass luminance NCC descriptor over
/// 256x256 RGB byte arrays (and any smaller square RGB buffer). Downsampling to ~64x64
/// suppresses fine tileset albedo texture while retaining hillshade/ridge geometry, so
/// seasonal or retextured clones (e.g. Winter Arathi Basin) match on geometry alone.
/// No external image libraries and no Python.
/// </summary>
public static class Pm4GeometryDescriptor
{
    public const int MinimapSize = 256;
    private const int TargetGridSize = 64;
    private const int HighPassRadius = 3;
    private const double Epsilon = 1e-9;

    public static Pm4GeometrySimilarity ComputeGeometrySimilarity(byte[] targetRgb, byte[] donorRgb)
    {
        ArgumentNullException.ThrowIfNull(targetRgb);
        ArgumentNullException.ThrowIfNull(donorRgb);
        if (targetRgb.Length != donorRgb.Length || targetRgb.Length % 3 != 0)
            throw new ArgumentException("Target and donor RGB buffers must have equal length divisible by 3.");

        int side = (int)MathF.Sqrt(targetRgb.Length / 3);
        if (side < 8 || (side * side * 3) != targetRgb.Length)
            throw new ArgumentException("Expected a square RGB buffer with side >= 8.");

        int factor = Math.Max(1, side / TargetGridSize);
        float[] targetLum = DownsampleLuminance(targetRgb, side, factor, out int grid);
        float[] donorLum = DownsampleLuminance(donorRgb, side, factor, out int donorGrid);
        if (grid != donorGrid)
            throw new ArgumentException("Target and donor grid sizes disagree.");

        ComputeSobel(targetLum, grid, out float[] tMag, out float[] tCos2, out float[] tSin2);
        ComputeSobel(donorLum, grid, out float[] dMag, out float[] dCos2, out float[] dSin2);

        float gradMagNcc = (float)Clamp01(Pearson(tMag, dMag, 0, grid * grid));
        float gradOrient = ComputeOrientationSimilarity(tMag, tCos2, tSin2, dMag, dCos2, dSin2, grid);

        int radius = Math.Max(1, Math.Min(HighPassRadius, grid / 4));
        float[] tHighPass = ComputeHighPass(targetLum, grid, radius);
        float[] dHighPass = ComputeHighPass(donorLum, grid, radius);
        float highPassNcc = (float)Clamp01(Pearson(tHighPass, dHighPass, 0, grid));

        float score = (0.45f * gradMagNcc) + (0.20f * gradOrient) + (0.35f * highPassNcc);
        return new Pm4GeometrySimilarity(
            Math.Clamp(score, 0f, 1f),
            gradMagNcc,
            gradOrient,
            highPassNcc);
    }

    private static float[] DownsampleLuminance(byte[] rgb, int side, int factor, out int grid)
    {
        grid = Math.Max(1, side / factor);
        float[] lum = new float[grid * grid];
        for (int gy = 0; gy < grid; gy++)
        {
            int y0 = gy * factor;
            int y1 = Math.Min(side, y0 + factor);
            int dstRow = gy * grid;
            for (int gx = 0; gx < grid; gx++)
            {
                int x0 = gx * factor;
                int x1 = Math.Min(side, x0 + factor);
                double sum = 0;
                int count = 0;
                for (int y = y0; y < y1; y++)
                {
                    int row = y * side * 3;
                    for (int x = x0; x < x1; x++)
                    {
                        int off = row + (x * 3);
                        sum += (0.299 * rgb[off]) + (0.587 * rgb[off + 1]) + (0.114 * rgb[off + 2]);
                        count++;
                    }
                }
                lum[dstRow + gx] = count > 0 ? (float)(sum / count) : 0f;
            }
        }
        return lum;
    }

    private static void ComputeSobel(float[] lum, int grid, out float[] mag, out float[] cos2, out float[] sin2)
    {
        int len = grid * grid;
        mag = new float[len];
        cos2 = new float[len];
        sin2 = new float[len];

        for (int y = 1; y < grid - 1; y++)
        {
            int row = y * grid;
            int up = row - grid;
            int down = row + grid;
            for (int x = 1; x < grid - 1; x++)
            {
                float tl = lum[up + x - 1], tc = lum[up + x], tr = lum[up + x + 1];
                float ml = lum[row + x - 1], mr = lum[row + x + 1];
                float bl = lum[down + x - 1], bc = lum[down + x], br = lum[down + x + 1];

                float gx = (tr - tl) + (2f * (mr - ml)) + (br - bl);
                float gy = (bl - tl) + (2f * (bc - tc)) + (br - tr);
                float m2 = (gx * gx) + (gy * gy);
                int i = row + x;
                mag[i] = MathF.Sqrt(m2);
                if (m2 > Epsilon)
                {
                    cos2[i] = (gx * gx - gy * gy) / m2;
                    sin2[i] = (2f * gx * gy) / m2;
                }
            }
        }
    }

    private static float ComputeOrientationSimilarity(
        float[] tMag, float[] tCos2, float[] tSin2,
        float[] dMag, float[] dCos2, float[] dSin2,
        int grid)
    {
        double weightedSum = 0, weightTotal = 0;
        for (int y = 1; y < grid - 1; y++)
        {
            int row = y * grid;
            for (int x = 1; x < grid - 1; x++)
            {
                int i = row + x;
                float tm = tMag[i], dm = dMag[i];
                if (tm <= 1e-4f || dm <= 1e-4f)
                    continue;

                double dot = (tCos2[i] * dCos2[i]) + (tSin2[i] * dSin2[i]);
                double sim = 0.5 + (0.5 * Math.Clamp(dot, -1.0, 1.0));
                double w = Math.Min(tm, dm);
                weightedSum += sim * w;
                weightTotal += w;
            }
        }
        return weightTotal > Epsilon ? (float)Clamp01(weightedSum / weightTotal) : 0f;
    }

    private static float[] ComputeHighPass(float[] lum, int grid, int radius)
    {
        float[] blur = new float[lum.Length];
        int diameter = (2 * radius) + 1;
        for (int y = 0; y < grid; y++)
        {
            int row = y * grid;
            for (int x = 0; x < grid; x++)
            {
                double sum = 0;
                int count = 0;
                for (int ky = -radius; ky <= radius; ky++)
                {
                    int sy = Math.Clamp(y + ky, 0, grid - 1);
                    int srcRow = sy * grid;
                    for (int kx = -radius; kx <= radius; kx++)
                    {
                        int sx = Math.Clamp(x + kx, 0, grid - 1);
                        sum += lum[srcRow + sx];
                        count++;
                    }
                }
                blur[row + x] = count > 0 ? (float)(sum / count) : 0f;
            }
        }

        float[] highPass = new float[lum.Length];
        for (int i = 0; i < lum.Length; i++)
            highPass[i] = lum[i] - blur[i];
        return highPass;
    }

    private static double Pearson(float[] a, float[] b, int start, int endExclusive)
    {
        int count = endExclusive - start;
        if (count <= 1)
            return 0;

        double sumA = 0, sumB = 0;
        for (int i = start; i < endExclusive; i++)
        {
            sumA += a[i];
            sumB += b[i];
        }
        double meanA = sumA / count;
        double meanB = sumB / count;

        double num = 0, denA = 0, denB = 0;
        for (int i = start; i < endExclusive; i++)
        {
            double da = a[i] - meanA;
            double db = b[i] - meanB;
            num += da * db;
            denA += da * da;
            denB += db * db;
        }
        double denom = Math.Sqrt(denA * denB);
        return denom > Epsilon ? num / denom : 0;
    }

    private static double Clamp01(double value) => value < 0 ? 0 : (value > 1 ? 1 : value);
}
