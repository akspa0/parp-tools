using System.Numerics;
using WowViewer.Core.PM4.Services;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4TitiPlacementMathTests
{
    [Fact]
    public void IdentityMatrix_PlacesVertexWithTitiAxisOrder()
    {
        float[] m = Pm4TitiPlacementMath.BuildPlacementMatrix([0f, 0f, 0f], 1f);
        Assert.Equal([1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f], m);

        Vector3 p = Pm4TitiPlacementMath.PlaceVertex(m, new Vector3(3f, 4f, 5f), new Vector3(10f, 20f, 30f), false);
        // Stored x,y,z = row*vertex + pos[2], pos[0], pos[1]
        Assert.Equal(33f, p.X); // row0*vertex = 3, + pos.Z = 30
        Assert.Equal(14f, p.Y); // row1*vertex = 4, + pos.X = 10
        Assert.Equal(25f, p.Z); // row2*vertex = 5, + pos.Y = 20
    }

    [Fact]
    public void TiltedMatrix_UsesFloat32ProductGrouping()
    {
        float[] m = Pm4TitiPlacementMath.BuildPlacementMatrix([12.5f, -7.25f, 33f], 1.03125f);
        float ax = 12.5f * Pm4TitiPlacementMath.DegreesToRadians;
        float ay = -7.25f * Pm4TitiPlacementMath.DegreesToRadians;
        float az = 33f * Pm4TitiPlacementMath.DegreesToRadians;
        float sx = MathF.Sin(ax), cx = MathF.Cos(ax);
        float sy = MathF.Sin(ay), cy = MathF.Cos(ay);
        float sz = MathF.Sin(az), cz = MathF.Cos(az);
        const float s = 1.03125f;

        Assert.Equal((cz * cy) * s, m[0]);
        Assert.Equal(((cz * sy) * sx - sz * cx) * s, m[1]);
        Assert.Equal(((cz * sy) * cx + sz * sx) * s, m[2]);
        Assert.Equal((sz * cy) * s, m[3]);
        Assert.Equal(((sz * sy) * sx + cz * cx) * s, m[4]);
        Assert.Equal(((sz * sy) * cx - cz * sx) * s, m[5]);
        Assert.Equal((-sy) * s, m[6]);
        Assert.Equal((cy * sx) * s, m[7]);
        Assert.Equal((cy * cx) * s, m[8]);
    }

    [Fact]
    public void M2CornerOrders_AreDistinctFloat32SumOrder()
    {
        float[] m = Pm4TitiPlacementMath.BuildPlacementMatrix([17f, 23f, 41f], 1.7f);
        Vector3 v = new(123.456f, -78.125f, 45.75f);
        Vector3 pos = new(16000f, 15000f, 200f);
        Vector3 corner0 = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, useM2Corner12Order: false);
        Vector3 corner12 = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, useM2Corner12Order: true);
        Assert.Equal(corner0.X, corner12.X);
        Assert.Equal(corner0.Y, corner12.Y);
        // Z differs only when float32 rounding of the two sum orders diverges; both are finite and close.
        Assert.True(MathF.Abs(corner0.Z - corner12.Z) < 0.01f);
    }

    [Fact]
    public void BakeScale_RoundTripAndPlusOne()
    {
        Assert.Equal(572f, Pm4TitiPlacementMath.BakeScale(573f));
        Assert.Equal(573f, Pm4TitiPlacementMath.BakeScalePlusOne(Pm4TitiPlacementMath.BakeScale(573f)));
        Assert.Equal(573f, Pm4TitiPlacementMath.BakeScalePlusOne(572f));
        Assert.Equal(2f, Pm4TitiPlacementMath.BakeScalePlusOne(1f)); // 1+1 is a two-decimal scale
    }

    [Fact]
    public void Constants_MatchTitiAuthority()
    {
        Assert.Equal(0.001f, Pm4TitiPlacementMath.MinCross);
        Assert.Equal(0.01f, Pm4TitiPlacementMath.MinPolygonArea);
        Assert.Equal(0.001f, Pm4TitiPlacementMath.MinJoinedCornerCrossSq);
        Assert.Equal(MathF.Cos(53f * Pm4TitiPlacementMath.DegreesToRadians), Pm4TitiPlacementMath.WalkableNormalZ, 1e-6f);
    }

    [Fact]
    public void MergedPolygon_FlatSquareNormalAndCentroid()
    {
        Vector3[] square =
        [
            new(0f, 0f, 10f), new(4f, 0f, 10f), new(4f, 4f, 10f), new(0f, 4f, 10f),
        ];
        (Vector3 normal, Vector3 point) = Pm4TitiPlacementMath.ComputeMergedPolygonNormalAndPoint(square);
        Assert.Equal(0f, normal.X, 4);
        Assert.Equal(0f, normal.Y, 4);
        Assert.Equal(1f, normal.Z, 4);
        Assert.Equal(2f, point.X, 3);
        Assert.Equal(2f, point.Y, 3);
        Assert.Equal(10f, point.Z, 3);
    }
}
