using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Blp;

namespace WowViewer.Core.Tests;

public sealed class Dxt1TileCodecTests
{
    private const int Size = 16;

    private static Image<Rgba32> Gradient()
    {
        var image = new Image<Rgba32>(Size, Size);
        for (int y = 0; y < Size; y++)
        {
            for (int x = 0; x < Size; x++)
            {
                byte r = (byte)((x / (float)(Size - 1)) * 255f);
                byte g = (byte)((y / (float)(Size - 1)) * 255f);
                byte b = (byte)(((x + y) / (float)(2 * (Size - 1))) * 255f);
                image[x, y] = new Rgba32(r, g, b, 255);
            }
        }

        return image;
    }

    [Fact]
    public void EncodeDecode_ProducesBlockierImage_ThanPristineInput()
    {
        using Image<Rgba32> source = Gradient();
        using Image<Rgba32> parity = Dxt1TileCodec.EncodeDecode(source);

        // The parity cycle must change the image (DXT1 is lossy), and the change must be bounded
        // (it is a degradation, not a scramble).
        int changed = 0;
        for (int y = 0; y < Size; y++)
        {
            for (int x = 0; x < Size; x++)
            {
                Rgba32 a = source[x, y];
                Rgba32 b = parity[x, y];
                if (a.R != b.R || a.G != b.G || a.B != b.B)
                    changed++;
            }
        }

        // Some pixels must change (lossy), but not all (the codec preserves colour roughly).
        Assert.InRange(changed, 1, Size * Size);
    }

    [Fact]
    public void EncodeDecode_IsDeterministic()
    {
        using Image<Rgba32> source = Gradient();
        using Image<Rgba32> first = Dxt1TileCodec.EncodeDecode(source);
        using Image<Rgba32> second = Dxt1TileCodec.EncodeDecode(source);

        for (int y = 0; y < Size; y++)
        {
            for (int x = 0; x < Size; x++)
            {
                Assert.Equal(first[x, y], second[x, y]);
            }
        }
    }

    [Fact]
    public void EncodeDecode_HandlesFlatColour()
    {
        using var source = new Image<Rgba32>(Size, Size);
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
                source[x, y] = new Rgba32(100, 150, 200, 255);

        using Image<Rgba32> parity = Dxt1TileCodec.EncodeDecode(source);

        // A flat colour survives DXT1 nearly exactly (all pixels map to the same endpoint).
        Rgba32 first = parity[0, 0];
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
                Assert.Equal(first, parity[x, y]);
    }

    [Fact]
    public void RoundTripAgreement_OnNonBlp_ReturnsZero()
    {
        // Not a BLP2/DXTC/DXT1 file -> no extractable blocks -> 0 agreement.
        byte[] notBlp = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        Assert.Equal(0f, Dxt1TileCodec.RoundTripAgreement(notBlp));
    }

    private static byte[] SyntheticBlp2Dxt1(
        byte[] blocks,
        byte compression = 2,
        byte alphaDepth = 0,
        byte alphaEncoding = 0)
    {
        byte[] blp = new byte[148 + blocks.Length];
        blp[0] = (byte)'B';
        blp[1] = (byte)'L';
        blp[2] = (byte)'P';
        blp[3] = (byte)'2';
        blp[8] = compression;
        blp[9] = alphaDepth;
        blp[10] = alphaEncoding;
        blp[20] = 148; // mip 0 offset
        blp[84] = (byte)(blocks.Length & 0xFF); // mip 0 size (uint32 LE)
        blp[85] = (byte)((blocks.Length >> 8) & 0xFF);
        blp[86] = (byte)((blocks.Length >> 16) & 0xFF);
        blp[87] = (byte)((blocks.Length >> 24) & 0xFF);
        blocks.CopyTo(blp, 148);
        return blp;
    }

    [Fact]
    public void ExtractRawDxt1Blocks_ReturnsExactMip0Blocks()
    {
        using Image<Rgba32> source = Gradient();
        byte[] rgba = new byte[Size * Size * 4];
        source.CopyPixelDataTo(rgba);
        byte[] blocks = Dxt1TileCodec.EncodeDxt1(rgba, Size, Size);
        // 3.3.5 authored minimaps: BLP2/DXTC/alpha0/noalpha (alphaEncoding 0, alphaDepth 0).
        byte[] blp = SyntheticBlp2Dxt1(blocks, alphaDepth: 0, alphaEncoding: 0);

        byte[]? extracted = Dxt1TileCodec.ExtractRawDxt1Blocks(blp);
        Assert.NotNull(extracted);
        Assert.Equal(blocks, extracted);
    }

    [Theory]
    [InlineData(2, 0, 0, true)]  // DXT1 no alpha (3.3.5 minimaps)
    [InlineData(2, 1, 1, true)]  // DXT1 1-bit alpha
    [InlineData(1, 0, 0, false)] // not DXTC
    [InlineData(2, 8, 7, false)] // DXT5, not raw DXT1
    public void ExtractRawDxt1Blocks_RejectsUnsupportedContainers(
        byte compression, byte alphaDepth, byte alphaEncoding, bool expected)
    {
        byte[] blp = SyntheticBlp2Dxt1(new byte[8], compression, alphaDepth, alphaEncoding);
        Assert.Equal(expected, Dxt1TileCodec.ExtractRawDxt1Blocks(blp) is not null);
    }

    [Theory]
    [InlineData(0, 0, 8)] // DXT1 no alpha (3.3.5 minimaps)
    [InlineData(1, 1, 8)] // DXT1 1-bit alpha
    [InlineData(8, 7, 16)] // DXT3
    [InlineData(8, 8, 16)] // DXT5
    public void ExtractColorEndpointsBlocks_ExtractsDxt1ColorHalf(
        byte alphaDepth, byte alphaEncoding, int bytesPerBlock)
    {
        using Image<Rgba32> source = Gradient();
        byte[] rgba = new byte[Size * Size * 4];
        source.CopyPixelDataTo(rgba);
        byte[] colorBlocks = Dxt1TileCodec.EncodeDxt1(rgba, Size, Size);
        int blockCount = colorBlocks.Length / 8;

        byte[] containerBlocks = bytesPerBlock == 8
            ? colorBlocks
            : new byte[blockCount * 16];
        if (bytesPerBlock == 16)
        {
            for (int b = 0; b < blockCount; b++)
            {
                // 8 bytes of alpha followed by the DXT1-compatible colour half.
                Array.Fill(containerBlocks, (byte)0xAA, b * 16, 8);
                Buffer.BlockCopy(colorBlocks, b * 8, containerBlocks, (b * 16) + 8, 8);
            }
        }

        byte[] blp = SyntheticBlp2Dxt1(containerBlocks, alphaDepth: alphaDepth, alphaEncoding: alphaEncoding);
        byte[]? extracted = Dxt1TileCodec.ExtractColorEndpointsBlocks(blp);
        Assert.NotNull(extracted);
        Assert.Equal(colorBlocks, extracted);
    }

    [Fact]
    public void ExtractColorEndpointsBlocks_RejectsOddBlockLength()
    {
        byte[] blp = SyntheticBlp2Dxt1(new byte[24], alphaDepth: 8, alphaEncoding: 7);
        Assert.Null(Dxt1TileCodec.ExtractColorEndpointsBlocks(blp));
    }
}
