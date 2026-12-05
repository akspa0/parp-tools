namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Deterministic MPRR-conditioned upsampling of a coarse height field. MPRR carries no ground Z,
/// so every output sample is inferred; the steep classification is used only as a local relief
/// prior. This is a baseline for the operator's refiner-model request, not a trained model.
/// </summary>
public sealed class MprrHeightRefiner
{
    public const int DenseSize = 257;
    public const int MprrSize = MprrTerrainGrid.GridSize;

    private readonly float[,] _coarse;
    private readonly MprrTerrainGrid _grid;
    private readonly float _steepReliefGain;

    public MprrHeightRefiner(float[,] coarse, MprrTerrainGrid grid, float steepReliefGain = 0.25f)
    {
        ArgumentNullException.ThrowIfNull(coarse);
        ArgumentNullException.ThrowIfNull(grid);
        if (coarse.GetLength(0) != DenseSize || coarse.GetLength(1) != DenseSize)
            throw new ArgumentException($"Coarse field must be {DenseSize}x{DenseSize}.", nameof(coarse));

        _coarse = coarse;
        _grid = grid;
        _steepReliefGain = steepReliefGain;
    }

    /// <summary>Refines the coarse field to MPRR resolution, labelling steep cells with extra relief.</summary>
    public float[,] Refine()
    {
        var result = new float[MprrSize, MprrSize];
        for (int y = 0; y < MprrSize; y++)
        {
            for (int x = 0; x < MprrSize; x++)
            {
                float baseHeight = SampleBilinear(x / 2f, y / 2f);
                MprrTerrainCell cell = _grid[x, y];
                if (!cell.IsSteep)
                {
                    result[y, x] = baseHeight;
                    continue;
                }

                // Steep cells get a bounded local relief boost derived from the coarse gradient.
                float gx = SampleBilinear(Math.Min(MprrSize - 1f, x / 2f + 1f), y / 2f)
                    - SampleBilinear(Math.Max(0f, x / 2f - 1f), y / 2f);
                float gy = SampleBilinear(x / 2f, Math.Min(MprrSize - 1f, y / 2f + 1f))
                    - SampleBilinear(x / 2f, Math.Max(0f, y / 2f - 1f));
                float relief = MathF.Sqrt(gx * gx + gy * gy) * _steepReliefGain;
                result[y, x] = baseHeight + relief;
            }
        }

        return result;
    }

    private float SampleBilinear(float x, float y)
    {
        x = Math.Clamp(x, 0f, DenseSize - 1f);
        y = Math.Clamp(y, 0f, DenseSize - 1f);
        int x0 = (int)MathF.Floor(x), y0 = (int)MathF.Floor(y);
        int x1 = Math.Min(x0 + 1, DenseSize - 1), y1 = Math.Min(y0 + 1, DenseSize - 1);
        float tx = x - x0, ty = y - y0;
        float top = float.Lerp(_coarse[y0, x0], _coarse[y0, x1], tx);
        float bottom = float.Lerp(_coarse[y1, x0], _coarse[y1, x1], tx);
        return float.Lerp(top, bottom, ty);
    }
}
