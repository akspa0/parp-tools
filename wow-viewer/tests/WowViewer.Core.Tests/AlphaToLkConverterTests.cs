using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// Spec 321 T013: the Alpha-to-LK converter must read the native 1024x1024 alpha pack (64 px per
/// chunk) and the <c>[cx, cy, l]</c> layer arrays, not the 256x256 downsample or the transposed
/// <c>[cy, cx, l]</c> order. These tests pin the native paint encoding: layer stack, texture ids,
/// MCLY flags (0x100 for uncompressed 4096-byte alpha), sequential offsets and the exact 64x64
/// alpha bytes.
/// </summary>
public sealed class AlphaToLkConverterTests
{
    private const int ChunksPerSide = 16;
    private const int ChunkAlphaSize = 64;
    private const int AlphaMapBytes = ChunkAlphaSize * ChunkAlphaSize;

    [Fact]
    public void ConvertTile_UsesNativeAlphaPackAndChunkOrder()
    {
        const int cx = 3;
        const int cy = 7;

        float[,] heightmap = FlatHeightmap(10f);
        float[,,] fullPack = new float[1024, 1024, 4];
        float[,,] downsampled = new float[256, 256, 4];
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++)
                for (int l = 0; l < 4; l++)
                    downsampled[y, x, l] = 0.5f;

        // Distinct native values for the target chunk's overlay layers.
        for (int y = 0; y < ChunkAlphaSize; y++)
        {
            for (int x = 0; x < ChunkAlphaSize; x++)
            {
                fullPack[(cy * ChunkAlphaSize) + y, (cx * ChunkAlphaSize) + x, 1] =
                    ((x * 3) + (y * 5)) % 256 / 255f;
                fullPack[(cy * ChunkAlphaSize) + y, (cx * ChunkAlphaSize) + x, 2] =
                    ((x * 7) + (y * 11) + 13) % 256 / 255f;
            }
        }

        int[,,] texIds = new int[ChunksPerSide, ChunksPerSide, 4];
        bool[,,] layerMask = new bool[ChunksPerSide, ChunksPerSide, 4];
        texIds[cx, cy, 0] = 5;
        texIds[cx, cy, 1] = 6;
        texIds[cx, cy, 2] = 7;
        layerMask[cx, cy, 0] = true;
        layerMask[cx, cy, 1] = true;
        layerMask[cx, cy, 2] = true;

        // The transposed slot carries a different stack; reading [cy, cx, l] would swap the two.
        texIds[cy, cx, 0] = 9;
        layerMask[cy, cx, 0] = true;

        bool[,] holes = new bool[ChunksPerSide, ChunksPerSide];
        holes[cx, cy] = true;

        var tile = new AlphaTileData(
            "test",
            heightmap,
            downsampled,
            texIds,
            layerMask,
            holes,
            ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9"],
            [],
            [],
            [],
            mcalAlphaPackFull: fullPack);

        LkAdtData lk = AlphaToLkConverter.ConvertTile(tile, 0, 0);

        LkMcnkData chunk = lk.Chunks[(cy * ChunksPerSide) + cx];
        Assert.Equal(cx, chunk.IndexX);
        Assert.Equal(cy, chunk.IndexY);
        Assert.Equal(3, chunk.NLayers);
        Assert.Equal(3, chunk.Layers.Count);
        Assert.Equal(5u, chunk.Layers[0].TextureId);
        Assert.Equal(6u, chunk.Layers[1].TextureId);
        Assert.Equal(7u, chunk.Layers[2].TextureId);
        Assert.Equal(0u, chunk.Layers[0].Flags);
        Assert.Equal(0x100u, chunk.Layers[1].Flags);
        Assert.Equal(0x100u, chunk.Layers[2].Flags);
        Assert.Equal(0u, chunk.Layers[1].AlphaOffset);
        Assert.Equal((uint)AlphaMapBytes, chunk.Layers[2].AlphaOffset);
        Assert.NotNull(chunk.AlphaMapData);
        Assert.Equal(2 * AlphaMapBytes, chunk.AlphaMapData!.Length);
        Assert.Equal(1, chunk.HoleMask);

        for (int y = 0; y < ChunkAlphaSize; y++)
        {
            for (int x = 0; x < ChunkAlphaSize; x++)
            {
                int index = (y * ChunkAlphaSize) + x;
                byte expectedLayer1 = ToByte(fullPack[(cy * ChunkAlphaSize) + y, (cx * ChunkAlphaSize) + x, 1]);
                byte expectedLayer2 = ToByte(fullPack[(cy * ChunkAlphaSize) + y, (cx * ChunkAlphaSize) + x, 2]);
                Assert.Equal(expectedLayer1, chunk.AlphaMapData[index]);
                Assert.Equal(expectedLayer2, chunk.AlphaMapData[AlphaMapBytes + index]);
            }
        }

        LkMcnkData transposed = lk.Chunks[(cx * ChunksPerSide) + cy];
        Assert.Equal(1, transposed.NLayers);
        Assert.Equal(9u, transposed.Layers[0].TextureId);
        Assert.Equal(0, transposed.HoleMask);

        LkMcnkData empty = lk.Chunks[0];
        Assert.Equal(0, empty.NLayers);
        Assert.Empty(empty.Layers);
        Assert.Null(empty.AlphaMapData);
    }

    [Fact]
    public void ConvertTile_FallsBackToDownsampledPackWhenFullMissing()
    {
        const int cx = 2;
        const int cy = 5;

        float[,] heightmap = FlatHeightmap(10f);
        float[,,] downsampled = new float[256, 256, 4];
        for (int sy = 0; sy < 16; sy++)
        {
            for (int sx = 0; sx < 16; sx++)
            {
                downsampled[(cy * 16) + sy, (cx * 16) + sx, 1] = ((sx * 3) + (sy * 5)) % 16 / 15f;
            }
        }

        int[,,] texIds = new int[ChunksPerSide, ChunksPerSide, 4];
        bool[,,] layerMask = new bool[ChunksPerSide, ChunksPerSide, 4];
        texIds[cx, cy, 0] = 1;
        texIds[cx, cy, 1] = 2;
        layerMask[cx, cy, 0] = true;
        layerMask[cx, cy, 1] = true;

        var tile = new AlphaTileData(
            "test",
            heightmap,
            downsampled,
            texIds,
            layerMask,
            new bool[ChunksPerSide, ChunksPerSide],
            ["a", "b"],
            [],
            [],
            []);

        LkAdtData lk = AlphaToLkConverter.ConvertTile(tile, 0, 0);

        LkMcnkData chunk = lk.Chunks[(cy * ChunksPerSide) + cx];
        Assert.Equal(2, chunk.NLayers);
        Assert.Equal(0x100u, chunk.Layers[1].Flags);
        Assert.Equal(0u, chunk.Layers[1].AlphaOffset);
        Assert.NotNull(chunk.AlphaMapData);
        Assert.Equal(AlphaMapBytes, chunk.AlphaMapData!.Length);

        for (int y = 0; y < ChunkAlphaSize; y++)
        {
            for (int x = 0; x < ChunkAlphaSize; x++)
            {
                float source = downsampled[(cy * 16) + (y / 4), (cx * 16) + (x / 4), 1];
                Assert.Equal(ToByte(source), chunk.AlphaMapData[(y * ChunkAlphaSize) + x]);
            }
        }
    }

    [Fact]
    public void ConvertTile_EncodesFourLayerSequentialOffsets()
    {
        const int cx = 1;
        const int cy = 1;

        float[,] heightmap = FlatHeightmap(10f);
        float[,,] fullPack = new float[1024, 1024, 4];
        int[,,] texIds = new int[ChunksPerSide, ChunksPerSide, 4];
        bool[,,] layerMask = new bool[ChunksPerSide, ChunksPerSide, 4];
        for (int l = 0; l < 4; l++)
        {
            texIds[cx, cy, l] = 10 + l;
            layerMask[cx, cy, l] = true;
        }

        var tile = new AlphaTileData(
            "test",
            heightmap,
            null,
            texIds,
            layerMask,
            new bool[ChunksPerSide, ChunksPerSide],
            ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12", "t13"],
            [],
            [],
            [],
            mcalAlphaPackFull: fullPack);

        LkAdtData lk = AlphaToLkConverter.ConvertTile(tile, 0, 0);

        LkMcnkData chunk = lk.Chunks[(cy * ChunksPerSide) + cx];
        Assert.Equal(4, chunk.NLayers);
        Assert.Equal(4, chunk.Layers.Count);
        Assert.Equal(0u, chunk.Layers[0].Flags);
        for (int l = 1; l < 4; l++)
        {
            Assert.Equal(0x100u, chunk.Layers[l].Flags);
            Assert.Equal((uint)((l - 1) * AlphaMapBytes), chunk.Layers[l].AlphaOffset);
        }
        Assert.NotNull(chunk.AlphaMapData);
        Assert.Equal(3 * AlphaMapBytes, chunk.AlphaMapData!.Length);
    }

    private static float[,] FlatHeightmap(float value)
    {
        var heightmap = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                heightmap[y, x] = value;
        return heightmap;
    }

    private static byte ToByte(float value) => (byte)Math.Clamp((int)(value * 255f), 0, 255);
}
