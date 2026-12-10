using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T015: focused, client-root-free checks on the two pure candidate computations —
/// deterministic row-major little-endian lattice hashing and the 256-chunk MCNR payload size.
/// </summary>
public sealed class TerrainHarvestLaneTests
{
    private static float[,] Ramp(float offset = 0f)
    {
        var grid = new float[DonorHeight257Sampler.DenseSize, DonorHeight257Sampler.DenseSize];
        for (int y = 0; y < DonorHeight257Sampler.DenseSize; y++)
        {
            for (int x = 0; x < DonorHeight257Sampler.DenseSize; x++)
                grid[y, x] = x + (y * 300f) + offset;
        }
        return grid;
    }

    [Fact]
    public void ComputeLatticeSha256_IdenticalInput_IsDeterministic()
    {
        string first = TerrainHarvestLane.ComputeLatticeSha256(Ramp());
        string second = TerrainHarvestLane.ComputeLatticeSha256(Ramp());

        Assert.Equal(first, second);
        Assert.Equal(64, first.Length);
    }

    [Fact]
    public void BuildMcnrBytes_Has256ChunksOf448Bytes()
    {
        byte[] bytes = TerrainHarvestLane.BuildMcnrBytes(Ramp());

        Assert.Equal(256 * 448, bytes.Length);
        Assert.Equal(TerrainHarvestLane.McnrTotalByteCount, bytes.Length);
    }

    [Fact]
    public void ComputeLatticeSha256_DifferentLattice_ProducesDifferentHash()
    {
        Assert.NotEqual(
            TerrainHarvestLane.ComputeLatticeSha256(Ramp()),
            TerrainHarvestLane.ComputeLatticeSha256(Ramp(1f)));
    }
}
