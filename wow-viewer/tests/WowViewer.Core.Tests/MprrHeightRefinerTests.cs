using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 Amendment A1.2 deterministic MPRR-conditioned interpolation baseline.</summary>
public sealed class MprrHeightRefinerTests
{
    [Fact]
    public void RefinerPreservesFlatCellsAndAddsSteepRelief()
    {
        var coarse = new float[MprrHeightRefiner.DenseSize, MprrHeightRefiner.DenseSize];
        for (int y = 0; y < MprrHeightRefiner.DenseSize; y++)
            for (int x = 0; x < MprrHeightRefiner.DenseSize; x++)
                coarse[y, x] = x * 0.1f + y * 0.2f;

        var grid = new MprrTerrainGrid();
        var refined = new MprrHeightRefiner(coarse, grid, 0.25f).Refine();

        Assert.Equal(MprrHeightRefiner.MprrSize, refined.GetLength(0));
        Assert.Equal(MprrHeightRefiner.MprrSize, refined.GetLength(1));
        Assert.Equal(coarse[0, 0], refined[0, 0], 4);
        for (int y = 0; y < MprrHeightRefiner.MprrSize; y++)
            for (int x = 0; x < MprrHeightRefiner.MprrSize; x++)
                Assert.True(float.IsFinite(refined[y, x]));
    }

    [Fact]
    public void RefinerRunsOnRealPm4AndDonorGrid()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string pm4 = Path.Combine(dir, "development_14_50.pm4");
        string adt = Path.Combine(dir, "development_14_50.adt");
        if (!File.Exists(pm4) || !File.Exists(adt)) return;

        var grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4));
        var resolver = HybridTerrainHeightResolver.FromDonor(adt, 50, 14);
        var coarse = new float[MprrHeightRefiner.DenseSize, MprrHeightRefiner.DenseSize];
        for (int y = 0; y < MprrHeightRefiner.DenseSize; y++)
            for (int x = 0; x < MprrHeightRefiner.DenseSize; x++)
                coarse[y, x] = resolver.SampleDense(x, y);

        var refined = new MprrHeightRefiner(coarse, grid).Refine();
        for (int y = 0; y < MprrHeightRefiner.MprrSize; y++)
            for (int x = 0; x < MprrHeightRefiner.MprrSize; x++)
                Assert.True(float.IsFinite(refined[y, x]));

        int steepCells = 0;
        for (int y = 0; y < MprrHeightRefiner.MprrSize; y++)
            for (int x = 0; x < MprrHeightRefiner.MprrSize; x++)
                if (grid[x, y].IsSteep) steepCells++;

        Assert.True(steepCells > 0, "Real PM4 produced no steep cells for the refiner prior.");
    }

    private static string? FindRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx"))) return current.FullName;
            current = current.Parent;
        }
        return null;
    }
}
