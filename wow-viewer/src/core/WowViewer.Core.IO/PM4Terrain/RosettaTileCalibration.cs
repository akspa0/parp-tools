using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

public sealed record RosettaCalibration(
    string Tile,
    int Samples,
    bool WdlTilePresent,
    double WdlMinZ,
    double WdlMaxZ,
    double GroundMeanZ,
    double GroundMinZ,
    double GroundMaxZ,
    double FallbackMinZ,
    double FallbackMaxZ,
    double FallbackMeanAbsDelta,
    double FallbackMaxAbsDelta,
    double FallbackCorrelation,
    double FallbackBestOffset,
    double RefinedMeanAbsDelta,
    double RefinedMaxAbsDelta,
    double RefinedCorrelation,
    double RefinedBestOffset,
    double FlipYMeanAbsDelta,
    double FlipXMeanAbsDelta,
    double TransposeMeanAbsDelta,
    double FlipYCorrelation,
    double FlipXCorrelation,
    double TransposeCorrelation,
    double MprlMinZ,
    double MprlMaxZ,
    double MprlGroundCorrelation,
    double MprlGroundMeanAbsDelta,
    int MprlCount,
    int MprrBlocks,
    int SteepLeaves);

/// <summary>
/// Calibrates the PM4 terrain pipeline against a known-real ADT tile (the "Rosetta stone").
///
/// Tile 0_0 shipped in every client through ~2011, so its ADT is real ground truth. This probe
/// compares that ADT's 257x257 height lattice against (a) the WDL+MPRL fallback field and
/// (b) the MPRR-refined field, and also tests axis flips so a frame error is visible instead of
/// being mistaken for model error.
/// </summary>
public static class RosettaTileCalibration
{
    private const int DenseSize = 257;
    private const int MprrSize = 512;

    public static RosettaCalibration Run(
        string adtPath, string pm4Path, string? wdlPath, int tileX, int tileY)
    {
        byte[] adtBytes = File.ReadAllBytes(adtPath);
        HybridTerrainHeightResolver truth =
            HybridTerrainHeightResolver.FromDonorBytes(adtBytes, tileX, tileY);

        var ground = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                ground[y, x] = truth.SampleDense(x, y);

        WdlTileSummary? wdlTile = null;
        if (!string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
        {
            WdlSummary summary = WdlSummaryReader.Read(wdlPath);
            if (!summary.TryGetTile(tileX, tileY, out wdlTile))
                wdlTile = null;
        }

        Pm4ResearchDocument document = Pm4ResearchReader.ReadFile(pm4Path);
        var mprlWorld = document.KnownChunks.Mprl
            .Select(static p => Pm4CoordinateService.MprlToAdtPlacement(p.Position))
            .ToList();

        HybridTerrainHeightResolver fallback =
            HybridTerrainHeightResolver.FromFallback(wdlTile, mprlWorld, tileX, tileY);

        var fallbackField = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                fallbackField[y, x] = fallback.SampleDense(x, y);

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
        float[,] refined = new MprrHeightRefiner(fallbackField, grid).Refine();

        var refinedField = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                refinedField[y, x] = refined[Math.Min(MprrSize - 1, y * 2), Math.Min(MprrSize - 1, x * 2)];

        int steep = 0;
        foreach (MprrBlock16 block in blocks)
            if (block.IsLeaf && block.HighFlags == 0x05) steep++;

        double gMin = double.MaxValue, gMax = double.MinValue, gSum = 0;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
            {
                float v = ground[y, x];
                gMin = Math.Min(gMin, v);
                gMax = Math.Max(gMax, v);
                gSum += v;
            }

        double fMin = double.MaxValue, fMax = double.MinValue;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
            {
                fMin = Math.Min(fMin, fallbackField[y, x]);
                fMax = Math.Max(fMax, fallbackField[y, x]);
            }

        return new RosettaCalibration(
            $"{tileX}_{tileY}",
            DenseSize * DenseSize,
            wdlTile is not null,
            wdlTile?.MinHeight ?? 0,
            wdlTile?.MaxHeight ?? 0,
            gSum / (DenseSize * DenseSize),
            gMin,
            gMax,
            fMin,
            fMax,
            MeanAbsDelta(ground, fallbackField),
            MaxAbsDelta(ground, fallbackField),
            Correlation(ground, fallbackField),
            BestOffset(ground, fallbackField),
            MeanAbsDelta(ground, refinedField),
            MaxAbsDelta(ground, refinedField),
            Correlation(ground, refinedField),
            BestOffset(ground, refinedField),
            MeanAbsDelta(ground, FlipY(fallbackField)),
            MeanAbsDelta(ground, FlipX(fallbackField)),
            MeanAbsDelta(ground, Transpose(fallbackField)),
            Correlation(ground, FlipY(fallbackField)),
            Correlation(ground, FlipX(fallbackField)),
            Correlation(ground, Transpose(fallbackField)),
            mprlWorld.Count > 0 ? mprlWorld.Min(p => p.Z) : 0,
            mprlWorld.Count > 0 ? mprlWorld.Max(p => p.Z) : 0,
            MprlGroundCorrelation(mprlWorld, ground, tileX, tileY, out double mprlMeanAbs),
            mprlMeanAbs,
            mprlWorld.Count,
            blocks.Count,
            steep);
    }

    private static float[,] FlipY(float[,] f)
    {
        var r = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                r[y, x] = f[DenseSize - 1 - y, x];
        return r;
    }

    private static float[,] FlipX(float[,] f)
    {
        var r = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                r[y, x] = f[y, DenseSize - 1 - x];
        return r;
    }

    private static float[,] Transpose(float[,] f)
    {
        var r = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                r[y, x] = f[x, y];
        return r;
    }

    private static double MeanAbsDelta(float[,] a, float[,] b)
    {
        double sum = 0;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                sum += Math.Abs(a[y, x] - b[y, x]);
        return sum / (DenseSize * DenseSize);
    }

    private static double MaxAbsDelta(float[,] a, float[,] b)
    {
        double max = 0;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                max = Math.Max(max, Math.Abs(a[y, x] - b[y, x]));
        return max;
    }

    private static double BestOffset(float[,] a, float[,] b)
    {
        double sum = 0;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                sum += a[y, x] - b[y, x];
        return sum / (DenseSize * DenseSize);
    }

    private static double Correlation(float[,] a, float[,] b)
    {
        double ma = 0, mb = 0;
        int n = DenseSize * DenseSize;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
            {
                ma += a[y, x];
                mb += b[y, x];
            }
        ma /= n;
        mb /= n;

        double cov = 0, va = 0, vb = 0;
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
            {
                double da = a[y, x] - ma;
                double db = b[y, x] - mb;
                cov += da * db;
                va += da * da;
                vb += db * db;
            }
        if (va <= 0 || vb <= 0) return 0;
        return cov / Math.Sqrt(va * vb);
    }

    private static double MprlGroundCorrelation(
        IReadOnlyList<System.Numerics.Vector3> mprlWorld,
        float[,] ground, int tileX, int tileY, out double meanAbs)
    {
        meanAbs = 0;
        var a = new List<double>();
        var b = new List<double>();
        foreach (System.Numerics.Vector3 p in mprlWorld)
        {
            // p is already ADT placement: X = MapOrigin - rawX, Y = MapOrigin - rawY, Z = rawZ.
            // worldX = MapOrigin - ADT Y, worldY = MapOrigin - ADT X.
            float worldX = 17066.666f - p.Y;
            float worldY = 17066.666f - p.X;
            float dx = (worldX - (tileX * 533.33333f)) * 256f / 533.33333f;
            float dy = ((17066.666f - (tileY * 533.33333f)) - worldY) * 256f / 533.33333f;
            int ix = (int)MathF.Round(dx), iy = (int)MathF.Round(dy);
            if (ix < 0 || ix >= DenseSize || iy < 0 || iy >= DenseSize) continue;
            a.Add(p.Z);
            b.Add(ground[iy, ix]);
        }

        if (a.Count < 2) return 0;

        double ma = a.Average(), mb = b.Average();
        double cov = 0, va = 0, vb = 0, abs = 0;
        for (int i = 0; i < a.Count; i++)
        {
            double da = a[i] - ma, db = b[i] - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
            abs += Math.Abs(a[i] - b[i]);
        }
        meanAbs = abs / a.Count;
        if (va <= 0 || vb <= 0) return 0;
        return cov / Math.Sqrt(va * vb);
    }

    public sealed record WdlTileMatch(int TileX, int TileY, double Correlation, double MeanAbsDelta);

    /// <summary>
    /// Scans every WDL tile and ranks it by correlation with the given ADT's height lattice.
    /// This finds the real WDL-to-ADT tile mapping instead of assuming it.
    /// </summary>
    public static IReadOnlyList<WdlTileMatch> ScanWdl(
        string adtPath, string wdlPath, int tileX, int tileY, int top = 5)
    {
        byte[] adtBytes = File.ReadAllBytes(adtPath);
        HybridTerrainHeightResolver truth =
            HybridTerrainHeightResolver.FromDonorBytes(adtBytes, tileX, tileY);

        var ground = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                ground[y, x] = truth.SampleDense(x, y);

        WdlSummary summary = WdlSummaryReader.Read(wdlPath);
        var matches = new List<WdlTileMatch>();
        var empty = Array.Empty<System.Numerics.Vector3>();

        foreach (WdlTileSummary tile in summary.Tiles)
        {
            HybridTerrainHeightResolver field =
                HybridTerrainHeightResolver.FromFallback(tile, empty, tileX, tileY);
            var f = new float[DenseSize, DenseSize];
            for (int y = 0; y < DenseSize; y++)
                for (int x = 0; x < DenseSize; x++)
                    f[y, x] = field.SampleDense(x, y);

            matches.Add(new WdlTileMatch(
                tile.TileX, tile.TileY, Correlation(ground, f), MeanAbsDelta(ground, f)));
        }

        return matches.OrderByDescending(m => Math.Abs(m.Correlation)).Take(top).ToList();
    }
}
