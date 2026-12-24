using System.Buffers.Binary;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class AdtMcalDecoderTests
{
    [Fact]
    public void DecodeLayer_CompressedPayload_ReturnsExpandedAlpha()
    {
        byte[] mcal =
        [
            0x83, 0x11,
            0x02, 0x22, 0x33,
            0xFF, 0x44,
        ];

        AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
            mcal,
            new AdtTextureLayerDescriptor(1, 7, 0x200, 0, 0),
            nextLayer: null,
            useBigAlpha: false,
            doNotFixAlphaMap: false,
            AdtMcalDecodeProfile.LichKingStrict);

        Assert.NotNull(decoded);
        Assert.Equal(AdtMcalAlphaEncoding.Compressed, decoded.Encoding);
        Assert.Equal(7, decoded.SourceBytesConsumed);
        Assert.Equal(0x11, decoded.AlphaMap[0]);
        Assert.Equal(0x11, decoded.AlphaMap[2]);
        Assert.Equal(0x22, decoded.AlphaMap[3]);
        Assert.Equal(0x33, decoded.AlphaMap[4]);
        Assert.Equal(0x44, decoded.AlphaMap[5]);
    }

    [Fact]
    public void DecodeLayer_PackedPayload_AppliesLegacyEdgeFix()
    {
        byte[] mcal = Enumerable.Repeat((byte)0x21, 2048).ToArray();

        AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
            mcal,
            new AdtTextureLayerDescriptor(1, 1, 0x100, 0, 0),
            nextLayer: null,
            useBigAlpha: false,
            doNotFixAlphaMap: false,
            AdtMcalDecodeProfile.LichKingStrict);

        Assert.NotNull(decoded);
        Assert.Equal(AdtMcalAlphaEncoding.Packed4Bit, decoded.Encoding);
        Assert.True(decoded.AppliedFixup);
        Assert.Equal(2048, decoded.SourceBytesConsumed);
        Assert.Equal(decoded.AlphaMap[62], decoded.AlphaMap[63]);
        Assert.Equal(decoded.AlphaMap[(62 * 64) + 5], decoded.AlphaMap[(63 * 64) + 5]);
    }

    [Fact]
    public void DecodeLayer_CataclysmFixedBigPayload_ExpandsToFullGrid()
    {
        byte[] mcal = Enumerable.Repeat((byte)0x7F, 63 * 63).ToArray();

        AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
            mcal,
            new AdtTextureLayerDescriptor(1, 2, 0x100, 0, 0),
            nextLayer: null,
            useBigAlpha: true,
            doNotFixAlphaMap: false,
            AdtMcalDecodeProfile.Cataclysm400);

        Assert.NotNull(decoded);
        Assert.Equal(AdtMcalAlphaEncoding.BigAlphaFixed, decoded.Encoding);
        Assert.True(decoded.AppliedFixup);
        Assert.Equal(63 * 63, decoded.SourceBytesConsumed);
        Assert.Equal(0x7F, decoded.AlphaMap[0]);
        Assert.Equal(0x7F, decoded.AlphaMap[63]);
        Assert.Equal(0x7F, decoded.AlphaMap[(63 * 64) + 63]);
    }

    [Fact]
    public void DecodeLayer_CompressedLastLayerExceeding2048Bytes_DoesNotTruncateTailRows()
    {
        // Build a valid RLE stream > 2048 bytes (and < 4096 bytes) that fills all 4096 alpha texels:
        // 2400 literal bytes (24 chunks of 100 literals = 2424 encoded bytes) + 14 fill runs (28 encoded bytes)
        // = 2452 bytes total encoding 4096 output texels, with the final rows filled with 0xEE.
        using MemoryStream ms = new();
        for (int block = 0; block < 24; block++)
        {
            ms.WriteByte(100); // literal run of 100
            for (int i = 0; i < 100; i++)
                ms.WriteByte(0xAA);
        }

        int remaining = 4096 - 2400; // 1696 texels left (tail rows)
        while (remaining > 0)
        {
            int run = Math.Min(127, remaining);
            ms.WriteByte((byte)(0x80 | run)); // fill run
            ms.WriteByte(0xEE);
            remaining -= run;
        }

        byte[] mcal = ms.ToArray();
        Assert.InRange(mcal.Length, 2049, 4095);

        AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
            mcal,
            new AdtTextureLayerDescriptor(1, 3, 0x300u, 0, 0),
            nextLayer: null,
            useBigAlpha: false,
            doNotFixAlphaMap: true,
            AdtMcalDecodeProfile.LichKingStrict);

        Assert.NotNull(decoded);
        Assert.Equal(AdtMcalAlphaEncoding.Compressed, decoded.Encoding);
        Assert.False(decoded.AppliedFixup);
        Assert.Equal(mcal.Length, decoded.SourceBytesConsumed);
        Assert.Equal(0xAA, decoded.AlphaMap[0]);
        Assert.Equal(0xEE, decoded.AlphaMap[2400]);
        Assert.Equal(0xEE, decoded.AlphaMap[4095]);
    }
}