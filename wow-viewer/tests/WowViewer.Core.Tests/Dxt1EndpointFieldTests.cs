using WowViewer.Core.IO.Blp;

namespace WowViewer.Core.Tests;

public sealed class Dxt1EndpointFieldTests
{
    private static byte[] EmptyTileBlocks()
    {
        byte[] blocks = new byte[64 * 64 * 8];
        for (int i = 0; i < 64 * 64; i++)
        {
            // c0 = 0xF800 (pure red RGB565), c1 = 0x0000 (black), all indices 0.
            int o = i * 8;
            blocks[o] = 0x00;
            blocks[o + 1] = 0xF8;
            blocks[o + 2] = 0x00;
            blocks[o + 3] = 0x00;
        }

        return blocks;
    }

    [Fact]
    public void FromRawBlocks_ComputesEndpointsContrastAndZeroEntropy()
    {
        Dxt1EndpointField field = Dxt1EndpointField.FromRawBlocks(EmptyTileBlocks());

        Assert.Equal(64, field.C0.GetLength(0));
        Assert.Equal(64, field.C1.GetLength(1));
        Assert.Equal((ushort)0xF800, field.C0[0, 0]);
        Assert.Equal((ushort)0x0000, field.C1[63, 63]);
        Assert.Equal(1f / 3f, field.Contrast[0, 0], 5); // (255 + 0 + 0) / (3 * 255)
        Assert.Equal(0f, field.IndexEntropy[0, 0], 5);
    }

    [Fact]
    public void FromRawBlocks_MixedIndicesGiveNormalizedEntropy()
    {
        byte[] blocks = EmptyTileBlocks();
        // 8 zeros + 8 ones in the 16 2-bit indices -> 1 bit / 2 = 0.5 normalized entropy.
        uint indices = 0u;
        for (int p = 0; p < 8; p++)
            indices |= 1u << (p * 2);
        for (int b = 0; b < 4; b++)
            blocks[4 + b] = (byte)((indices >> (b * 8)) & 0xFF);

        Dxt1EndpointField field = Dxt1EndpointField.FromRawBlocks(blocks);
        Assert.Equal(0.5f, field.IndexEntropy[0, 0], 5);
        Assert.Equal(0f, field.IndexEntropy[1, 1], 5);
    }

    [Fact]
    public void FromRawBlocks_RejectsWrongLength()
    {
        Assert.Throws<ArgumentException>(() => Dxt1EndpointField.FromRawBlocks(new byte[16]));
    }
}
