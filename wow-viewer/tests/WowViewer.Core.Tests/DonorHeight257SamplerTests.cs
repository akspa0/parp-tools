using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 307 T020 / Epic 311 S5: the donor <c>height_257</c> sampler maps a 257x257 dense lattice
/// into 256 MCNK chunks of 145 interleaved MCVT heights and 448-byte MCNR normals. These tests pin
/// the 1:1 half-outer-cell pitch, the identity/transform mapping, the flat-normal encoding, and the
/// single-tile neighborhood equivalence. No client MPQ or machine-local corpus is read.
/// </summary>
public sealed class DonorHeight257SamplerTests
{
    private const int Dense = DonorHeight257Sampler.DenseSize; // 257

    private static float[,] Ramp()
    {
        var grid = new float[Dense, Dense];
        for (int y = 0; y < Dense; y++)
        {
            for (int x = 0; x < Dense; x++)
                grid[y, x] = x + (y * 300f);
        }
        return grid;
    }

    [Fact]
    public void SampleTile_IdentityZeroOffset_MatchesDonorAtEveryMcvtVertex()
    {
        float[,] donor = Ramp();
        DonorSampledTile tile = DonorHeight257Sampler.SampleTile(donor);

        Assert.Equal(DonorHeight257Sampler.ChunkCount, tile.Chunks.Count);
        Assert.Equal(0, tile.ClampedSampleCount);
        Assert.Equal(0, tile.MissingTileSampleCount);

        foreach (DonorSampledChunk chunk in tile.Chunks)
        {
            Assert.Equal(DonorHeight257Sampler.McvtFloatCount, chunk.AbsoluteHeights.Length);
            Assert.Equal(DonorHeight257Sampler.McvtFloatCount, chunk.RelativeHeights.Length);
            Assert.Equal(DonorHeight257Sampler.McnrByteCount, chunk.Normals.Length);

            for (int v = 0; v < DonorHeight257Sampler.McvtFloatCount; v++)
            {
                (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
                float expected = donor[(chunk.ChunkY * 16) + ly, (chunk.ChunkX * 16) + lx];
                Assert.Equal(expected, chunk.AbsoluteHeights[v]);
                Assert.Equal(expected - chunk.BaseHeight, chunk.RelativeHeights[v]);
            }
        }
    }

    [Fact]
    public void ChunksToHeight257_RoundTripsSameParityVertices()
    {
        float[,] donor = Ramp();
        DonorSampledTile tile = DonorHeight257Sampler.SampleTile(donor);
        float[,] rebuilt = DonorHeight257Sampler.ChunksToHeight257(tile.Chunks, interpolateMixedParity: false);

        for (int y = 0; y < Dense; y++)
        {
            for (int x = 0; x < Dense; x++)
            {
                if ((x & 1) == (y & 1))
                    Assert.Equal(donor[y, x], rebuilt[y, x]);
            }
        }
    }

    [Fact]
    public void EncodeChunkNormals_FlatLattice_IsUpAndPadded()
    {
        var flat = new float[DonorHeight257Sampler.McvtFloatCount];
        byte[] normals = DonorHeight257Sampler.EncodeChunkNormals(flat);

        Assert.Equal(DonorHeight257Sampler.McnrByteCount, normals.Length);
        for (int v = 0; v < DonorHeight257Sampler.McvtFloatCount; v++)
        {
            Assert.Equal(0, normals[v * 3]);
            Assert.Equal(0, normals[(v * 3) + 1]);
            Assert.Equal(127, normals[(v * 3) + 2]);
        }

        for (int i = DonorHeight257Sampler.McvtFloatCount * 3; i < normals.Length; i++)
            Assert.Equal(0, normals[i]);
    }

    [Fact]
    public void ApplyTransform_Rot180_MapsOppositeCorner()
    {
        float[,] donor = Ramp();
        float[,] rotated = DonorHeight257Sampler.ApplyTransform(donor, DonorDihedralTransform.Rot180);

        Assert.Equal(donor[0, 0], rotated[256, 256]);
        Assert.Equal(donor[256, 256], rotated[0, 0]);
        Assert.Equal(donor[10, 20], rotated[246, 236]);
    }

    [Fact]
    public void SampleFromTileNeighborhood_SingleTile_MatchesSampleTile()
    {
        float[,] donor = Ramp();
        var neighborhood = new Dictionary<(int TileX, int TileY), float[,]>
        {
            [(0, 0)] = donor,
        };

        DonorSampledTile direct = DonorHeight257Sampler.SampleTile(donor);
        DonorSampledTile viaNeighborhood = DonorHeight257Sampler.SampleFromTileNeighborhood(neighborhood, 0, 0);

        Assert.Equal(0, viaNeighborhood.MissingTileSampleCount);
        for (int i = 0; i < DonorHeight257Sampler.ChunkCount; i++)
        {
            Assert.Equal(direct.Chunks[i].AbsoluteHeights, viaNeighborhood.Chunks[i].AbsoluteHeights);
            Assert.Equal(direct.Chunks[i].Normals, viaNeighborhood.Chunks[i].Normals);
        }
    }

    [Fact]
    public void ParseTransform_AcceptsAllEightDihedralNames()
    {
        foreach (string name in new[]
                 {
                     "identity", "rot90", "rot180", "rot270",
                     "flipx", "flipy", "transpose", "antitranspose",
                 })
        {
            Assert.True(DonorHeight257Sampler.TryParseTransform(name, out _));
        }

        Assert.False(DonorHeight257Sampler.TryParseTransform("nope", out _));
    }
}
