using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorArchiveAddressTests
{
    [Fact]
    public void Parse_CanonicalChunkAddress_ResolvesIndex()
    {
        DonorArchiveAddress address = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/53/mcvt");

        Assert.Equal("3_0_1_8303", address.BuildId);
        Assert.Equal("Northrend", address.Map);
        Assert.Equal(12, address.TileX);
        Assert.Equal(28, address.TileY);
        Assert.Equal(53, address.Chunk);
        Assert.Equal(3, address.ChunkRow);
        Assert.Equal(5, address.ChunkCol);
        Assert.Equal("mcvt", address.Kind);
        Assert.Equal(new[] { 28, 12, 53 }, address.ResolveIndex());
        Assert.Equal("3_0_1_8303/Northrend/12_28/53/mcvt", address.ToString());
    }

    [Fact]
    public void Parse_RowColChunk_ConvertsToCanonicalIndex()
    {
        DonorArchiveAddress address = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/3,5/mcvt");

        Assert.Equal(53, address.Chunk);
        Assert.Equal("3_0_1_8303/Northrend/12_28/53/mcvt", address.ToString());
    }

    [Fact]
    public void Parse_TileLevelAddress_HasNoChunk()
    {
        DonorArchiveAddress address = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/-/height_257");

        Assert.Null(address.Chunk);
        Assert.Null(address.ChunkRow);
        Assert.Equal(new[] { 28, 12 }, address.ResolveIndex());
        Assert.Equal("3_0_1_8303/Northrend/12_28/-/height_257", address.ToString());
    }

    [Fact]
    public void Parse_CellAddress_AppendsCellToIndex()
    {
        DonorArchiveAddress address = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/53/liquid_present#7");

        Assert.Equal(7, address.Cell);
        Assert.Equal(new[] { 28, 12, 53, 7 }, address.ResolveIndex());
        Assert.Equal("3_0_1_8303/Northrend/12_28/53/liquid_present#7", address.ToString());
    }

    [Theory]
    [InlineData("")]
    [InlineData("3_0_1_8303/Northrend/12_28/mcvt")]
    [InlineData("3_0_1_8303/Northrend/12/mcvt")]
    [InlineData("3_0_1_8303/Northrend/64_28/53/mcvt")]
    [InlineData("3_0_1_8303/Northrend/12_28/256/mcvt")]
    [InlineData("3_0_1_8303/Northrend/12_28/16,0/mcvt")]
    [InlineData("3.0.1.8303/Northrend/12_28/53/mcvt")]
    [InlineData("3_0_1_8303/North/rend/12_28/53/mcvt")]
    [InlineData("3_0_1_8303/Northrend/12_28/53/mcvt#81")]
    public void TryParse_InvalidAddress_ReturnsFalse(string text)
    {
        Assert.False(DonorArchiveAddress.TryParse(text, out DonorArchiveAddress? address, out string error));
        Assert.Null(address);
        Assert.False(string.IsNullOrWhiteSpace(error));
    }

    [Fact]
    public void Parse_InvalidAddress_Throws()
    {
        Assert.Throws<FormatException>(() => DonorArchiveAddress.Parse("not-an-address"));
    }
}
