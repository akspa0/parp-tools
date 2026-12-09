using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 309 T010 / Epic 311 G2: the MCNK flag layout is pinned for the development
/// split format and standard LK. The synthetic test always runs; the known-tile test
/// records the fixture hash and skips cleanly when the corpus is absent, so portable
/// test runs never depend on a machine-local corpus path.
/// </summary>
public sealed class McnkFlagLayoutTests
{
    // SHA-256 of test_data/development/World/Maps/development/development_0_0.adt
    // measured 2026-12-08. If the corpus changes, this test fails loudly instead of
    // silently asserting against different bytes.
    private const string DevelopmentTile00Sha256 =
        "A92AE30A5545BAE959D724D86D1DE5A1C26FA0C77F61B65A3D155BC8477ED01E";

    [Fact]
    public void PinnedLayout_ClassifiesLiquidMccvAndDevelopmentConstantBits()
    {
        Assert.Equal(0x00, McnkFlagLayout.FlagsOffset);
        Assert.Equal(0x04, McnkFlagLayout.IndexXOffset);
        Assert.Equal(0x08, McnkFlagLayout.IndexYOffset);
        Assert.Equal(0x70, McnkFlagLayout.BaseHeightOffset);
        Assert.Equal(0x80, McnkFlagLayout.SubchunkOffset);
        Assert.Equal(0x3Cu, McnkFlagLayout.LiquidMask);

        Assert.True(McnkFlagLayout.HasLiquid(McnkFlagLayout.River));
        Assert.True(McnkFlagLayout.HasLiquid(McnkFlagLayout.Ocean));
        Assert.True(McnkFlagLayout.HasLiquid(McnkFlagLayout.Magma));
        Assert.True(McnkFlagLayout.HasLiquid(McnkFlagLayout.Slime));
        Assert.True(McnkFlagLayout.HasLiquid(0x3Cu));

        // The Phase 0 mask 0x48 included 0x40 (MCCV); it is not a liquid bit.
        Assert.False(McnkFlagLayout.HasLiquid(McnkFlagLayout.MccvBit));
        // 0x48 still fires on ocean (0x08); the Phase 0 defect was that it ALSO
        // fired on MCCV-only chunks (0x40), which the pinned mask excludes.
        Assert.True(McnkFlagLayout.HasLiquid(0x48u));
        Assert.False(McnkFlagLayout.HasLiquid(0x40u));
        Assert.False(McnkFlagLayout.HasLiquid(McnkFlagLayout.DevelopmentConstant));
        Assert.False(McnkFlagLayout.HasLiquid(0x8000u));

        Assert.True(McnkFlagLayout.HasMccv(0x40u));
        Assert.True(McnkFlagLayout.HasMccv(0x8040u));
        Assert.False(McnkFlagLayout.HasMccv(0x8000u));

        Assert.True(McnkFlagLayout.HasDevelopmentConstant(0x8000u));
        Assert.True(McnkFlagLayout.HasDevelopmentConstant(0x8001u));
        Assert.False(McnkFlagLayout.HasDevelopmentConstant(0x0001u));
    }

    [Fact]
    public void DevelopmentTile00_FlagsAreConstantHighBit_NoLiquidAndNoMccv()
    {
        string? tilePath = FindDevelopmentTile("development_0_0.adt");
        if (tilePath is null)
            return; // corpus absent: portable test run skips cleanly

        byte[] data = File.ReadAllBytes(tilePath);
        string hash = Convert.ToHexString(SHA256.HashData(data));
        Assert.Equal(DevelopmentTile00Sha256, hash);

        int mcnkCount = 0;
        int mclqCount = 0;
        int payload = FindFirstMcnkPayload(data);
        Assert.True(payload > 0, "development_0_0.adt has no MCNK chunk");

        uint firstFlags = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(payload, 4));
        Assert.Equal(0x8000u, firstFlags & McnkFlagLayout.DevelopmentConstant);
        Assert.False(McnkFlagLayout.HasLiquid(firstFlags));
        Assert.False(McnkFlagLayout.HasMccv(firstFlags));

        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (pos + 8 + size > data.Length)
                break;
            if (tag is "KNCM" or "MCNK")
            {
                mcnkCount++;
                if (ContainsSubchunk(data, pos + 8, (int)size, "MCLQ"))
                    mclqCount++;
            }
            pos += 8 + (int)size;
        }

        Assert.Equal(256, mcnkCount);
        Assert.Equal(0, mclqCount);
    }

    private static bool ContainsSubchunk(byte[] data, int payload, int size, string logicalTag)
    {
        int end = payload + size;
        int pos = payload + McnkFlagLayout.SubchunkOffset;
        while (pos + 8 <= end)
        {
            string raw = Encoding.ASCII.GetString(data, pos, 4);
            string reversed = new(raw.Reverse().ToArray());
            uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (pos + 8 + subSize > end)
                break;
            if (raw == logicalTag || reversed == logicalTag)
                return true;
            pos += 8 + (int)subSize;
        }
        return false;
    }

    private static int FindFirstMcnkPayload(byte[] data)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (pos + 8 + size > data.Length)
                break;
            if (tag is "KNCM" or "MCNK")
                return pos + 8;
            pos += 8 + (int)size;
        }
        return -1;
    }

    private static string? FindDevelopmentTile(string fileName)
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
            {
                string candidate = Path.Combine(
                    current.FullName, "test_data", "development", "World", "Maps", "development", fileName);
                return File.Exists(candidate) ? candidate : null;
            }
            current = current.Parent;
        }
        return null;
    }
}
