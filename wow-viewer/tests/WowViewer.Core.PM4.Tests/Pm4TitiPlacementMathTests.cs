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
        float sx = (float)Math.Sin(ax), cx = (float)Math.Cos(ax);
        float sy = (float)Math.Sin(ay), cy = (float)Math.Cos(ay);
        float sz = (float)Math.Sin(az), cz = (float)Math.Cos(az);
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
        Vector3 wmo = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, Pm4PlacementVertexOrder.Wmo);
        Vector3 corner0 = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, Pm4PlacementVertexOrder.M2Corner0);
        Vector3 corner12 = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, Pm4PlacementVertexOrder.M2Corner12);
        Vector3 m2Solid = Pm4TitiPlacementMath.PlaceVertex(m, v, pos, Pm4PlacementVertexOrder.M2Solid);

        // 2026-12-30: M2 corner 0 matches M2 corners 1/2 in X and Y ((x+y)+z), and matches WMO in Z ((y+z)+x).
        Assert.Equal(corner0.X, corner12.X);
        Assert.Equal(corner0.Y, corner12.Y);
        Assert.Equal(wmo.Z, corner0.Z);
        Assert.Equal(corner0, m2Solid);
        Assert.True(MathF.Abs(corner0.Z - corner12.Z) < 0.01f);
        Assert.True(MathF.Abs(wmo.X - corner0.X) < 0.01f);
        Assert.True(MathF.Abs(wmo.Y - corner0.Y) < 0.01f);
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
        Assert.Equal(MathF.Cos(50f * Pm4TitiPlacementMath.DegreesToRadians), Pm4TitiPlacementMath.WalkableNormalZRelease1x, 1e-6f);
        Assert.Equal(512, Pm4TitiPlacementMath.MprrGridSize);
        Assert.Equal(533.33333f / 512f, Pm4TitiPlacementMath.MprrCellSizeYards, 1e-6f);
        Assert.Equal(1.5f, Pm4TitiPlacementMath.WmoLiquidFloorMinDepthYards);
        Assert.Equal(0.25f, Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ);
        Assert.Equal(0.5f, Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards);
        Assert.Equal(4096, Pm4TitiPlacementMath.SearchFindMax);
        Assert.Equal(1600f / 3f, Pm4TitiPlacementMath.TileWidthFloat32);
        Assert.Equal(0.1f, Pm4TitiPlacementMath.MinEdgeLengthYards);
        Assert.Equal(0.01f, Pm4TitiPlacementMath.CornerPoolRadiusYards);
        Assert.Equal(0.005f, Pm4TitiPlacementMath.MergeJoinToleranceYards);
        Assert.Equal(0.05f, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
        Assert.Equal(0.001f, Pm4TitiPlacementMath.CutMinEdgeLengthSq);
        Assert.Equal(0.33f, Pm4TitiPlacementMath.LinkSightEyeHeightYards);
        Assert.Equal(2f / 3f, Pm4TitiPlacementMath.LinkStepHeightYards);
        Assert.Equal(1000f, Pm4TitiPlacementMath.CoverRayLengthYards);
        Assert.Equal(1.0f, Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards);
    }

    [Fact]
    public void WmoLiquidSurfaceHeight_IsFloat32Sum()
    {
        // Titi PM4.md: MSUR._0x1C on bit-0x04 surfaces is f32(MODF height + MLIQ vertex height).
        float modfHeight = 94.321f;
        float mliqVertexHeight = 0.153f;
        float expected = 94.321f + 0.153f;
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(expected),
            BitConverter.SingleToUInt32Bits(
                Pm4TitiPlacementMath.ComputeWmoLiquidSurfaceHeight(modfHeight, mliqVertexHeight)));
    }

    [Fact]
    public void MprrCellFromPlacementPoint_MatchesTileRelative512Grid()
    {
        // MPRL.X runs along world -Y (cell x), MPRL.Z along world -X (cell y);
        // cell (0,0) is the tile corner of largest world X and Y.
        float step = Pm4TitiPlacementMath.MprrCellSizeYards;
        float originX = 14 * Pm4CoordinateService.TileSize;
        float originY = 50 * Pm4CoordinateService.TileSize;
        Vector3 cell00 = new(originX + 0.25f * step, 0f, originY + 0.25f * step);
        Vector3 cell511 = new(originX + 511.75f * step, 0f, originY + 511.75f * step);
        Assert.Equal((0, 0), Pm4TitiPlacementMath.MprrCellFromPlacementPoint(cell00, 14, 50));
        Assert.Equal((511, 511), Pm4TitiPlacementMath.MprrCellFromPlacementPoint(cell511, 14, 50));
        Assert.Equal((256, 128), Pm4TitiPlacementMath.MprrCellFromPlacementPoint(
            new Vector3(originX + 256.5f * step, 0f, originY + 128.5f * step), 14, 50));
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

        float yawRad = yawDeg * Pm4TitiPlacementMath.DegreesToRadians;
        float cos = (float)Math.Cos(yawRad), sin = (float)Math.Sin(yawRad);
        Vector3 expected = new(
            ((cos * local.X) - (sin * local.Y)) + rawY,
            ((sin * local.X) + (cos * local.Y)) + rawX,
            local.Z + rawZ);

        Vector3 actual = Pm4TitiPlacementMath.PlaceLocalVertexToStored(
            local, adtPos, new Vector3(0f, yawDeg, 0f), 1f, Pm4PlacementVertexOrder.Wmo);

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
        foreach (Pm4PlacementVertexOrder order in Enum.GetValues<Pm4PlacementVertexOrder>())
            {
                Vector3 expected = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, order, doubleAngles: false);
                Vector3 actual = Pm4TitiPlacementMath.PlaceLocalVertexToStored(
                    local, adtPos, new Vector3(rx, ry, rz), scale, order);
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.X), BitConverter.SingleToUInt32Bits(actual.X));
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Y), BitConverter.SingleToUInt32Bits(actual.Y));
                Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Z), BitConverter.SingleToUInt32Bits(actual.Z));
                checkedCorners++;
            }

            Vector3 doubleAngle = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, Pm4PlacementVertexOrder.M2Corner12, doubleAngles: true);
            Vector3 floatAngle = IndependentTitiPlaceStored(local, adtPos, rx, ry, rz, scale, Pm4PlacementVertexOrder.M2Corner12, doubleAngles: false);
            if (BitConverter.SingleToUInt32Bits(doubleAngle.Z) != BitConverter.SingleToUInt32Bits(floatAngle.Z))
                doubleAngleDiffs++;
        }

        Assert.Equal(12348, checkedCorners);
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
        Vector3 exp0 = Pm4TitiPlacementMath.PlaceLocalVertexToWorld(a, adtPos, rot, scale, Pm4PlacementVertexOrder.M2Corner0);
        Vector3 exp1 = Pm4TitiPlacementMath.PlaceLocalVertexToWorld(b, adtPos, rot, scale, Pm4PlacementVertexOrder.M2Corner12);
        Vector3 exp2 = Pm4TitiPlacementMath.PlaceLocalVertexToWorld(c, adtPos, rot, scale, Pm4PlacementVertexOrder.M2Corner12);

        Assert.Equal(BitConverter.SingleToUInt32Bits(exp0.X), BitConverter.SingleToUInt32Bits(c0.X));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp0.Y), BitConverter.SingleToUInt32Bits(c0.Y));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp0.Z), BitConverter.SingleToUInt32Bits(c0.Z));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp1.X), BitConverter.SingleToUInt32Bits(c1.X));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp1.Y), BitConverter.SingleToUInt32Bits(c1.Y));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp1.Z), BitConverter.SingleToUInt32Bits(c1.Z));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp2.X), BitConverter.SingleToUInt32Bits(c2.X));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp2.Y), BitConverter.SingleToUInt32Bits(c2.Y));
        Assert.Equal(BitConverter.SingleToUInt32Bits(exp2.Z), BitConverter.SingleToUInt32Bits(c2.Z));
    }

    [Fact]
    public void MergedPolygonFrame_UsesDualSumOrdersAndExcludesSliverFromNormalOnly()
    {
        // Quad with a sliver triangle appended whose cross product length is < MinCross (0.001).
        Vector3[] withSliver =
        [
            new(0f, 0f, 10f),
            new(2f, 0f, 10f),
            new(2f, 2f, 10f),
            new(2f, 2.0002f, 10.0002f), // sliver with cross len < 0.001
            new(0f, 2f, 10f),
        ];
        (Vector3 normal, float planeD, Vector3 point) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(withSliver);
        Assert.Equal(0f, normal.X, 4);
        Assert.Equal(0f, normal.Y, 4);
        Assert.Equal(1f, normal.Z, 4);
        Assert.Equal(-10f, planeD, 4);
        Assert.True(float.IsFinite(point.X) && float.IsFinite(point.Y) && float.IsFinite(point.Z));

        // Verify sliver is excluded from normal by replacing it with a tilted sliver (< 0.001 cross).
        Vector3[] tiltedSliver =
        [
            new(0f, 0f, 0f),
            new(1f, 0f, 0f),
            new(1f, 1f, 0f),
            new(1f, 1.0001f, 0.0002f), // cross length ~0.00022 < 0.001
            new(0f, 1f, 0f),
        ];
        (Vector3 nSliver, _, _) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(tiltedSliver);
        Assert.Equal(0f, nSliver.X, 6);
        Assert.Equal(0f, nSliver.Y, 6);
        Assert.Equal(1f, nSliver.Z, 6);

        // Single triangle frame uses 0.33333f centroid constant.
        Vector3 a = new(10f, 20f, 30f), b = new(13f, 20f, 30f), c = new(10f, 23f, 30f);
        (Vector3 triN, float triD, Vector3 triP) = Pm4TitiPlacementMath.ComputeSingleTriangleFrame(a, b, c);
        Assert.Equal(1f, triN.Z, 6);
        Assert.Equal(-30f, triD, 6);
        Assert.Equal(((a + b) + c) * 0.33333f, triP);
    }

    [Fact]
    public void ComputeTileBorderPlanes_UsesFloat32LowPlusWidth()
    {
        // Titi PM4.md#high-border: tile 20 high = 11199.999f, tile 21 low = 11200.0f.
        (_, float tile20High) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(20);
        (float tile21Low, _) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(21);
        Assert.Equal(11199.999f, tile20High);
        Assert.Equal(11200.0f, tile21Low);
        Assert.NotEqual(BitConverter.SingleToUInt32Bits(tile20High), BitConverter.SingleToUInt32Bits(tile21Low));
    }

    [Fact]
    public void MprrLiquidHeightEncoding_TruncatesTowardZeroAndExcludesDryCorners()
    {
        // Truncate toward zero: -0.3 yd -> int(-1.2) = -1 (NOT floor = -2).
        Assert.Equal((short)-1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(-0.3f));
        Assert.Equal((short)-1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(-0.25f));
        Assert.Equal((short)0, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(-0.1f));
        Assert.Equal((short)1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(0.49f));

        // Titi 56_61 witness (cell row 94, col 33; values given x4 in quarter-yards):
        // (-12.95, -12.96, -12.97, dry -13.36) -> mean of wet = -12.96 -> trunc = -12 (not -13).
        float wetMeanQuarterYards = Pm4TitiPlacementMath.ComputeCellLiquidHeight(
            [-12.95f, -12.96f, -12.97f, -13.36f],
            [true, true, true, false]);
        Assert.Equal((short)-12, (short)MathF.Truncate(wetMeanQuarterYards));
        Assert.True(float.IsNaN(Pm4TitiPlacementMath.ComputeCellLiquidHeight(
            [1f, 2f, 3f, 4f], [false, false, false, false])));
    }

    [Fact]
    public void CollapseShortEdgesSequential_RemovesNextVertexAndClosingCorner0()
    {
        // Two consecutive short edges from v0: v0->v1 (0.05) drops v1, then v0->v2 (0.08) drops v2.
        Vector3[] ring =
        [
            new(0f, 0f, 0f),
            new(0.05f, 0f, 0f),
            new(0.08f, 0f, 0f),
            new(1f, 0f, 0f),
            new(1f, 1f, 0f),
            new(0f, 1f, 0f),
        ];
        List<Vector3> collapsed = Pm4TitiPlacementMath.CollapseShortEdgesSequential(ring);
        Assert.Equal(4, collapsed.Count);
        Assert.Equal(new Vector3(0f, 0f, 0f), collapsed[0]);
        Assert.Equal(new Vector3(1f, 0f, 0f), collapsed[1]);
        Assert.Equal(new Vector3(1f, 1f, 0f), collapsed[2]);
        Assert.Equal(new Vector3(0f, 1f, 0f), collapsed[3]);

        // Short closing edge removes corner 0.
        Vector3[] closingShort =
        [
            new(0f, 0f, 0f),
            new(1f, 0f, 0f),
            new(1f, 1f, 0f),
            new(0f, 0.05f, 0f),
        ];
        List<Vector3> afterClosing = Pm4TitiPlacementMath.CollapseShortEdgesSequential(closingShort);
        Assert.Equal(3, afterClosing.Count);
        Assert.Equal(new Vector3(1f, 0f, 0f), afterClosing[0]);
        Assert.Equal(new Vector3(1f, 1f, 0f), afterClosing[1]);
        Assert.Equal(new Vector3(0f, 0.05f, 0f), afterClosing[2]);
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
    /// Independent transcription of Titi's PM4.md placement law (2026-12-30) and MakePathing.md
    /// double-precision trig rule, used as the bit-exact oracle for the sweep above.
    /// </summary>
    private static Vector3 IndependentTitiPlaceStored(
        Vector3 v, Vector3 adtPos, float rotX, float rotY, float rotZ, float scale,
        Pm4PlacementVertexOrder order, bool doubleAngles)
    {
        float ay = rotX * 0.017453292f;
        float az = rotY * 0.017453292f;
        float ax = rotZ * 0.017453292f;
        float sx = doubleAngles ? (float)Math.Sin(rotZ * Math.PI / 180.0) : (float)Math.Sin(ax);
        float cx = doubleAngles ? (float)Math.Cos(rotZ * Math.PI / 180.0) : (float)Math.Cos(ax);
        float sy = doubleAngles ? (float)Math.Sin(rotX * Math.PI / 180.0) : (float)Math.Sin(ay);
        float cy = doubleAngles ? (float)Math.Cos(rotX * Math.PI / 180.0) : (float)Math.Cos(ay);
        float sz = doubleAngles ? (float)Math.Sin(rotY * Math.PI / 180.0) : (float)Math.Sin(az);
        float cz = doubleAngles ? (float)Math.Cos(rotY * Math.PI / 180.0) : (float)Math.Cos(az);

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

        bool xyM2 = order != Pm4PlacementVertexOrder.Wmo;
        bool zM2 = order == Pm4PlacementVertexOrder.M2Corner12;

        float storedX = (xyM2 ? ((x0 + y0) + z0) : ((y0 + z0) + x0)) + posZ;
        float storedY = (xyM2 ? ((x1 + y1) + z1) : ((y1 + z1) + x1)) + posX;
        float storedZ = (zM2 ? ((x2 + y2) + z2) : ((y2 + z2) + x2)) + posY;
        return new Vector3(storedX, storedY, storedZ);
    }
}
