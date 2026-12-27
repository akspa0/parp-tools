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
    public void TiltedMatrix_UsesFloat32ProductGroupingAndTitiComponentMapping()
    {
        float[] m = Pm4TitiPlacementMath.BuildPlacementMatrix([12.5f, -7.25f, 33f], 1.03125f);
        // Titi: R = Rz(rot[1]) * Ry(rot[0]) * Rx(rot[2])
        float ay = 12.5f * Pm4TitiPlacementMath.DegreesToRadians;
        float az = -7.25f * Pm4TitiPlacementMath.DegreesToRadians;
        float ax = 33f * Pm4TitiPlacementMath.DegreesToRadians;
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
        // Only two-decimal scales stored one integer low get +1 back; arbitrary scales do not.
        Assert.Equal(849f, Pm4TitiPlacementMath.BakeScalePlusOne(849f));
        Assert.Equal(1f, Pm4TitiPlacementMath.BakeScalePlusOne(1f));
    }

    [Fact]
    public void ScaleOf_UsesSixDecimalTextRoundTrip()
    {
        Assert.Equal(0.829102f, Pm4TitiPlacementMath.ScaleOf(849));
        Assert.Equal(0.55957f, Pm4TitiPlacementMath.ScaleOf(573));
        Assert.Equal(0.829102f, Pm4TitiPlacementMath.ScaleOfFromNormalized(849 / 1024f));
        Assert.Equal(0.55957f, Pm4TitiPlacementMath.ScaleOfFromNormalized(572 / 1024f + 1f / 1024f));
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

    [Theory]
    [InlineData(37f)]
    [InlineData(142f)]
    [InlineData(295f)]
    public void PlaceLocalVertexToStored_ReproducesTitiYawLawBitExactly(float yawDeg)
    {
        // Mirrors Pm4ModelMatcherTests' independent Titi line-70 formula:
        //   msvt.x = (c*x - s*y) + rawY, msvt.y = (s*x + c*y) + rawX, msvt.z = z + rawZ
        const float rawX = 1234.5f, rawZ = 91.25f, rawY = 2345.75f;
        Vector3 adtPos = new(
            Pm4CoordinateService.MapOrigin - rawY,
            Pm4CoordinateService.MapOrigin - rawX,
            rawZ);
        Vector3 local = new(12.25f, -7.5f, 3.125f);

        float yawRad = yawDeg * (MathF.PI / 180f);
        float cos = MathF.Cos(yawRad), sin = MathF.Sin(yawRad);
        Vector3 expected = new(
            ((cos * local.X) - (sin * local.Y)) + rawY,
            ((sin * local.X) + (cos * local.Y)) + rawX,
            local.Z + rawZ);

        Vector3 actual = Pm4TitiPlacementMath.PlaceLocalVertexToStored(
            local, adtPos, new Vector3(0f, yawDeg, 0f), 1f, useM2Corner12Order: false);

        Assert.Equal(BitConverter.SingleToUInt32Bits(expected.X), BitConverter.SingleToUInt32Bits(actual.X));
        Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Y), BitConverter.SingleToUInt32Bits(actual.Y));
        Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Z), BitConverter.SingleToUInt32Bits(actual.Z));

        Vector3 world = Pm4TitiPlacementMath.PlaceLocalVertexToWorld(
            local, adtPos, new Vector3(0f, yawDeg, 0f), 1f, useM2Corner12Order: false);
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4CoordinateService.Pm4LocalToAdtPlacement(expected).X),
            BitConverter.SingleToUInt32Bits(world.X));
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4CoordinateService.Pm4LocalToAdtPlacement(expected).Y),
            BitConverter.SingleToUInt32Bits(world.Y));
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4CoordinateService.Pm4LocalToAdtPlacement(expected).Z),
            BitConverter.SingleToUInt32Bits(world.Z));
    }

    [Fact]
    public void TiltedPlacements_AreBitExactAgainstIndependentTitiLaw()
    {
        float[] rotations = [0f, 12.5f, -7.25f, 33f, 89.75f, 180f, 271.25f];
        float[] scales = [1f, Pm4TitiPlacementMath.ScaleOf(849), Pm4TitiPlacementMath.ScaleOf(573)];
        Vector3[] locals =
        [
            new(123.456f, -78.125f, 45.75f),
            new(-0.03125f, 17.5f, -9.75f),
            new(512.25f, 333.125f, 1.0625f),
        ];
        Vector3 adtPos = new(14821.125f, 13712.875f, 217.4375f);

        int checkedCorners = 0;
        int doubleAngleDiffs = 0;
        foreach (float rx in rotations)
        foreach (float ry in rotations)
        foreach (float rz in rotations)
        foreach (float scale in scales)
        foreach (Vector3 local in locals)
        {
            foreach (bool corner12 in new[] { false, true })
            {
                Vector3 expected = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, corner12, doubleAngles: false);
                Vector3 actual = Pm4TitiPlacementMath.PlaceLocalVertexToStored(
                    local, adtPos, new Vector3(rx, ry, rz), scale, corner12);
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.X), BitConverter.SingleToUInt32Bits(actual.X));
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Y), BitConverter.SingleToUInt32Bits(actual.Y));
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Z), BitConverter.SingleToUInt32Bits(actual.Z));
                checkedCorners++;
            }

            Vector3 doubleAngle = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, corner12: true, doubleAngles: true);
            Vector3 floatAngle = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, corner12: true, doubleAngles: false);
            if (BitConverter.SingleToUInt32Bits(doubleAngle.Z) != BitConverter.SingleToUInt32Bits(floatAngle.Z))
                doubleAngleDiffs++;
        }

        Assert.Equal(6174, checkedCorners);
        Assert.True(doubleAngleDiffs > 0, "Float32 angles must be load-bearing on tilted placements.");
    }

    [Fact]
    public void PlaceM2TriangleCorners_UsesCorner0AndCorner12Orders()
    {
        Vector3 adtPos = new(14821.125f, 13712.875f, 217.4375f);
        Vector3 rot = new(12.5f, -7.25f, 33f);
        float scale = Pm4TitiPlacementMath.ScaleOf(849);
        Vector3 a = new(123.456f, -78.125f, 45.75f);
        Vector3 b = new(-0.03125f, 17.5f, -9.75f);
        Vector3 c = new(512.25f, 333.125f, 1.0625f);

        (Vector3 c0, Vector3 c1, Vector3 c2) = Pm4TitiPlacementMath.PlaceM2TriangleCorners(a, b, c, adtPos, rot, scale);
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4TitiPlacementMath.PlaceLocalVertexToWorld(a, adtPos, rot, scale, false).Z),
            BitConverter.SingleToUInt32Bits(c0.Z));
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4TitiPlacementMath.PlaceLocalVertexToWorld(b, adtPos, rot, scale, true).Z),
            BitConverter.SingleToUInt32Bits(c1.Z));
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(Pm4TitiPlacementMath.PlaceLocalVertexToWorld(c, adtPos, rot, scale, true).Z),
            BitConverter.SingleToUInt32Bits(c2.Z));
    }

    [Fact]
    public void TransformLocalBoundsToWorld_MatchesPerCornerPlacement()
    {
        Vector3 adtPos = new(14821.125f, 13712.875f, 217.4375f);
        Vector3 rot = new(12.5f, -7.25f, 33f);
        float scale = Pm4TitiPlacementMath.ScaleOf(849);
        Vector3 localMin = new(-10f, -20f, -5f);
        Vector3 localMax = new(30f, 15f, 40f);

        Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
            localMin, localMax, adtPos, rot, scale,
            out Vector3 worldMin, out Vector3 worldMax, out Vector3[] corners);

        Assert.Equal(8, corners.Length);
        for (int i = 0; i < 8; i++)
        {
            Vector3 local = new(
                (i & 1) == 0 ? localMin.X : localMax.X,
                (i & 2) == 0 ? localMin.Y : localMax.Y,
                (i & 4) == 0 ? localMin.Z : localMax.Z);
            Vector3 expected = Pm4TitiPlacementMath.PlaceLocalVertexToWorld(local, adtPos, rot, scale, false);
            Assert.Equal(BitConverter.SingleToUInt32Bits(expected.X), BitConverter.SingleToUInt32Bits(corners[i].X));
            Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Y), BitConverter.SingleToUInt32Bits(corners[i].Y));
            Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Z), BitConverter.SingleToUInt32Bits(corners[i].Z));
        }

        Assert.Equal(corners.Min(static v => v.X), worldMin.X);
        Assert.Equal(corners.Min(static v => v.Y), worldMin.Y);
        Assert.Equal(corners.Min(static v => v.Z), worldMin.Z);
        Assert.Equal(corners.Max(static v => v.X), worldMax.X);
        Assert.Equal(corners.Max(static v => v.Y), worldMax.Y);
        Assert.Equal(corners.Max(static v => v.Z), worldMax.Z);
    }

    /// <summary>
    /// Independent transcription of Titi's PM4.md line 70 placement law, used as the bit-exact
    /// oracle for the sweep above.
    /// </summary>
    private static Vector3 IndependentTitiPlaceStored(
        Vector3 v, Vector3 adtPos, float rotX, float rotY, float rotZ, float scale,
        bool corner12, bool doubleAngles)
    {
        float ay = rotX * 0.017453292f;
        float az = rotY * 0.017453292f;
        float ax = rotZ * 0.017453292f;
        float sx = doubleAngles ? (float)Math.Sin(rotZ * Math.PI / 180.0) : MathF.Sin(ax);
        float cx = doubleAngles ? (float)Math.Cos(rotZ * Math.PI / 180.0) : MathF.Cos(ax);
        float sy = doubleAngles ? (float)Math.Sin(rotX * Math.PI / 180.0) : MathF.Sin(ay);
        float cy = doubleAngles ? (float)Math.Cos(rotX * Math.PI / 180.0) : MathF.Cos(ay);
        float sz = doubleAngles ? (float)Math.Sin(rotY * Math.PI / 180.0) : MathF.Sin(az);
        float cz = doubleAngles ? (float)Math.Cos(rotY * Math.PI / 180.0) : MathF.Cos(az);

        float x0 = ((cz * cy) * scale) * v.X;
        float y0 = (((cz * sy) * sx - sz * cx) * scale) * v.Y;
        float z0 = (((cz * sy) * cx + sz * sx) * scale) * v.Z;
        float x1 = ((sz * cy) * scale) * v.X;
        float y1 = (((sz * sy) * sx + cz * cx) * scale) * v.Y;
        float z1 = (((sz * sy) * cx - cz * sx) * scale) * v.Z;
        float x2 = ((-sy) * scale) * v.X;
        float y2 = ((cy * sx) * scale) * v.Y;
        float z2 = ((cy * cx) * scale) * v.Z;

        float posX = Pm4CoordinateService.MapOrigin - adtPos.Y;
        float posY = adtPos.Z;
        float posZ = Pm4CoordinateService.MapOrigin - adtPos.X;

        float storedX = ((y0 + z0) + x0) + posZ;
        float storedY = ((y1 + z1) + x1) + posX;
        float storedZ = corner12
            ? ((x2 + y2) + z2) + posY
            : ((y2 + z2) + x2) + posY;
        return new Vector3(storedX, storedY, storedZ);
    }
}
