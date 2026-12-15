using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 317 Amendment A5 (T045): the Museum ADT terrain is the base and the v317 height field is a
/// smooth detrended low-pass residual with cross-tile continuity and the Museum's anchors restored.
/// </summary>
public sealed class MuseumResidualFieldTests
{
    private const int Size = MuseumResidualField.DenseSize;

    [Fact]
    public void DetrendRemovesCoarseOffset()
    {
        float[,] museum = BuildMuseumField();
        float[,] target = AddConstant(museum, 10f);

        float[,] result = MuseumResidualField.BuildTile(target, museum);

        // A constant residual is a coarse offset (the WDL overview can be tens of yards off the
        // Museum); the plane detrend removes it, so the output stays on the Museum base.
        for (int y = 40; y < Size - 40; y += 7)
        for (int x = 40; x < Size - 40; x += 7)
            Assert.InRange(result[y, x] - museum[y, x], -0.5f, 0.5f);
    }

    [Fact]
    public void LowPassKeepsBroadShape()
    {
        float[,] museum = BuildMuseumField();
        float[,] target = AddBroadShape(museum, 10f);

        float[,] result = MuseumResidualField.BuildTile(target, museum);

        float max = 0f;
        for (int y = 40; y < Size - 40; y += 7)
        for (int x = 40; x < Size - 40; x += 7)
            max = MathF.Max(max, MathF.Abs(result[y, x] - museum[y, x]));
        Assert.True(max > 0.5f, $"expected the broad shape to survive, max {max} yd");
    }

    [Fact]
    public void LowPassRemovesChunkScaleNoise()
    {
        float[,] museum = BuildMuseumField();
        float[,] target = AddChunkScaleNoise(museum, 8f);

        float[,] result = MuseumResidualField.BuildTile(target, museum);

        float max = 0f;
        for (int y = 40; y < Size - 40; y += 7)
        for (int x = 40; x < Size - 40; x += 7)
            max = MathF.Max(max, MathF.Abs(result[y, x] - museum[y, x]));
        Assert.True(max < 0.5f, $"expected the chunk-scale noise to be filtered, max {max} yd");
    }

    [Fact]
    public void RestoreMuseumAnchorsIsExact()
    {
        float[,] museum = BuildMuseumField();
        float[,] target = AddBroadShape(museum, 5f);

        float[,] result = MuseumResidualField.BuildTile(target, museum);

        for (int y = 0; y < MuseumResidualField.Outer; y++)
        for (int x = 0; x < MuseumResidualField.Outer; x++)
            Assert.Equal(museum[y * 16, x * 16], result[y * 16, x * 16]);
        for (int y = 0; y < MuseumResidualField.Inner; y++)
        for (int x = 0; x < MuseumResidualField.Inner; x++)
            Assert.Equal(museum[(y * 16) + 8, (x * 16) + 8], result[(y * 16) + 8, (x * 16) + 8]);
    }

    [Fact]
    public void CrossTileHaloMakesSharedEdgeAgree()
    {
        // The Museum base is continuous across the shared edge: tile 0 col 256 == tile 1 col 0.
        float[,] museum0 = BuildMuseumField(0);
        float[,] museum1 = BuildMuseumField(Size - 1);
        float[,] target0 = AddConstant(museum0, 0f);
        float[,] target1 = AddBroadShape(museum1, 40f);

        float[,] withHalo0 = MuseumResidualField.BuildTileWithNeighbours(
            0, 0,
            (x, y) => x == 0 ? target0 : x == 1 ? target1 : null,
            (x, y) => x == 0 ? museum0 : x == 1 ? museum1 : null);
        float[,] withHalo1 = MuseumResidualField.BuildTileWithNeighbours(
            1, 0,
            (x, y) => x == 0 ? target0 : x == 1 ? target1 : null,
            (x, y) => x == 0 ? museum0 : x == 1 ? museum1 : null);

        float haloDelta = 0f;
        for (int row = 0; row < Size; row++)
            haloDelta = MathF.Max(haloDelta, MathF.Abs(withHalo0[row, Size - 1] - withHalo1[row, 0]));

        float[,] noHalo0 = MuseumResidualField.BuildTile(target0, museum0);
        float[,] noHalo1 = MuseumResidualField.BuildTile(target1, museum1);
        float noHaloDelta = 0f;
        for (int row = 0; row < Size; row++)
            noHaloDelta = MathF.Max(noHaloDelta, MathF.Abs(noHalo0[row, Size - 1] - noHalo1[row, 0]));

        Assert.True(haloDelta < 1f, $"halo shared-edge delta {haloDelta} yd");
        Assert.True(noHaloDelta > 2f, $"no-halo shared-edge delta {noHaloDelta} yd");
    }

    [Fact]
    public void GaussianBlurPreservesConstant()
    {
        var field = new float[Size, Size];
        for (int y = 0; y < Size; y++)
        for (int x = 0; x < Size; x++)
            field[y, x] = 7.5f;

        float[,] blurred = MuseumResidualField.GaussianBlur(field, 8f);

        for (int y = 0; y < Size; y += 13)
        for (int x = 0; x < Size; x += 13)
            Assert.InRange(blurred[y, x], 7.49f, 7.51f);
    }

    [Fact]
    public void MissingNeighbourClampsToEdge()
    {
        float[,] museum = BuildMuseumField();
        float[,] target = AddBroadShape(museum, 5f);

        float[,] result = MuseumResidualField.BuildTileWithNeighbours(
            0, 0,
            (x, y) => x == 0 && y == 0 ? target : null,
            (x, y) => x == 0 && y == 0 ? museum : null);

        Assert.Equal(Size, result.GetLength(0));
        Assert.Equal(Size, result.GetLength(1));
        Assert.True(float.IsFinite(result[128, 128]));
    }

    private static float[,] BuildMuseumField(int xOffset = 0)
    {
        var field = new float[Size, Size];
        for (int y = 0; y < Size; y++)
        for (int x = 0; x < Size; x++)
        {
            // Low-frequency ramp plus a high-frequency detail the Museum is supposed to keep.
            // xOffset makes two adjacent tiles share the same edge value (tile 0 col 256 == tile 1 col 0).
            int gx = x + xOffset;
            float ramp = (y * 0.05f) + (gx * 0.03f);
            float detail = MathF.Sin(gx * 0.7f) * MathF.Cos(y * 0.9f) * 0.5f;
            field[y, x] = ramp + detail;
        }
        return field;
    }

    private static float[,] AddConstant(float[,] field, float value)
    {
        var result = new float[Size, Size];
        for (int y = 0; y < Size; y++)
        for (int x = 0; x < Size; x++)
            result[y, x] = field[y, x] + value;
        return result;
    }

    /// <summary>Broad shape: wavelength ~63 cells (4 chunks), survives the sigma=12 low-pass.</summary>
    private static float[,] AddBroadShape(float[,] field, float amplitude)
    {
        var result = new float[Size, Size];
        for (int y = 0; y < Size; y++)
        for (int x = 0; x < Size; x++)
            result[y, x] = field[y, x] + (amplitude * MathF.Cos(x * 0.1f) * MathF.Cos(y * 0.1f));
        return result;
    }

    /// <summary>Chunk-scale noise: wavelength ~16 cells (1 chunk), removed by the sigma=12 low-pass.</summary>
    private static float[,] AddChunkScaleNoise(float[,] field, float amplitude)
    {
        var result = new float[Size, Size];
        for (int y = 0; y < Size; y++)
        for (int x = 0; x < Size; x++)
            result[y, x] = field[y, x] + (amplitude * MathF.Cos(x * 0.4f) * MathF.Cos(y * 0.4f));
        return result;
    }
}
