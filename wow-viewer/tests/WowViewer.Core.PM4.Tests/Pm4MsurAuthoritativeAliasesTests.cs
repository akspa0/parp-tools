using System.Numerics;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4MsurAuthoritativeAliasesTests
{
    [Fact]
    public void ResearchMsurAliases_ForwardToLegacyFieldsWithoutChangingValues()
    {
        float placementZ = 42.375f;
        Pm4MsurEntry surface = new(
            GroupKey: 0x12,
            IndexCount: 4,
            AttributeMask: 3,
            Padding: 0,
            Normal: Vector3.UnitZ,
            Height: -42.375f,
            MsviFirstIndex: 7,
            _0x18: 19,
            PackedParams: BitConverter.SingleToUInt32Bits(placementZ));

        Assert.Equal(surface.GroupKey, surface.SurfaceClass);
        Assert.Equal(surface.AttributeMask, surface.MslkIndexCount);
        Assert.Equal(surface._0x18, surface.MslkFirstIndex);
        Assert.Equal(placementZ, surface.PlacementZ);
        Assert.True(surface.IsWmoSurface);
        Assert.False(surface.IsUnderLiquidSurface);
        Assert.False(surface.IsM2Surface);

        Pm4MsurEntry underLiquid = surface with { GroupKey = 0x14 };
        Assert.True(underLiquid.IsWmoSurface);
        Assert.True(underLiquid.IsUnderLiquidSurface);

        Pm4MsurEntry m2 = surface with { GroupKey = 0x03 };
        Assert.False(m2.IsWmoSurface);
        Assert.True(m2.IsM2Surface);
    }

    [Fact]
    public void SegmentSurfaceAliases_ForwardToLegacyFields()
    {
        float placementZ = -17.25f;
        Pm4ObjectSegmentSurface surface = new(
            SurfaceIndex: 2,
            GroupKey: 0x11,
            AttributeMask: 2,
            IndexCount: 3,
            PlaneDistance: 17.25f,
            MsviFirstIndex: 5,
            MscnRefIndex: 11,
            PackedParams: BitConverter.SingleToUInt32Bits(placementZ),
            Ck24: 0,
            Ck24Type: 0,
            Ck24ObjectId: 0,
            Normal: Vector3.UnitZ);

        Assert.Equal(surface.GroupKey, surface.SurfaceClass);
        Assert.Equal(surface.AttributeMask, surface.MslkIndexCount);
        Assert.Equal(surface.MscnRefIndex, surface.MslkFirstIndex);
        Assert.Equal(placementZ, surface.PlacementZ);
    }
}
