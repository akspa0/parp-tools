using System.Globalization;
using System.Numerics;

namespace WowViewer.Core.PM4.Services;

/// <summary>
/// Bit-exact PM4 placement and polygon rules from Titi's PM4.md (upstream 2026-12-27,
/// recorded in <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-27.md</c>).
/// <para>
/// Every operation is float32. The product grouping and addition order are load-bearing:
/// 64-bit intermediates or a different sum order lose thousands of exact vertex matches on
/// tilted M2 placements (48,999/48,999 corners with this order vs 86% with 64-bit angles).
/// </para>
/// </summary>
public static class Pm4TitiPlacementMath
{
    public const float DegreesToRadians = 0.017453292f;
    public const float MinCross = 0.001f;
    public const float WalkableNormalZ = 0.601815f; // cos(53 deg)
    public const float MinPolygonArea = 0.01f;
    public const float MinJoinedCornerCrossSq = 0.001f;

    /// <summary>
    /// Builds the 3x3 rotation*scale matrix for R = Rz(rot[1]) * Ry(rot[0]) * Rx(rot[2])
    /// with Titi's exact float32 product grouping: (cz*sy)*sx - sz*cx, (cz*sy)*cx + sz*sx, ...
    /// <para>
    /// Component mapping is load-bearing: <c>rot[0]</c> drives Ry (cy, sy), <c>rot[1]</c> drives
    /// Rz (cz, sz), and <c>rot[2]</c> drives Rx (cx, sx). In ADT placement space
    /// <c>rot = (Rotation.X, Rotation.Y, Rotation.Z)</c>, so <c>rot[1]</c> is the yaw.
    /// </para>
    /// </summary>
    public static float[] BuildPlacementMatrix(float[] rotationDegrees, float scale)
    {
        ArgumentNullException.ThrowIfNull(rotationDegrees);
        if (rotationDegrees.Length < 3)
            throw new ArgumentException("Rotation must have at least 3 components.", nameof(rotationDegrees));

        float ay = rotationDegrees[0] * DegreesToRadians;
        float az = rotationDegrees[1] * DegreesToRadians;
        float ax = rotationDegrees[2] * DegreesToRadians;
        float sx = MathF.Sin(ax), cx = MathF.Cos(ax);
        float sy = MathF.Sin(ay), cy = MathF.Cos(ay);
        float sz = MathF.Sin(az), cz = MathF.Cos(az);

        return
        [
            (cz * cy) * scale,
            ((cz * sy) * sx - sz * cx) * scale,
            ((cz * sy) * cx + sz * sx) * scale,
            (sz * cy) * scale,
            ((sz * sy) * sx + cz * cx) * scale,
            ((sz * sy) * cx - cz * sx) * scale,
            (-sy) * scale,
            (cy * sx) * scale,
            (cy * cx) * scale,
        ];
    }

    /// <summary>
    /// Places one vertex with Titi's exact float32 addition order.
    /// Stored x,y,z = row*vertex + pos[2], pos[0], pos[1].
    /// WMO vertices and M2 triangle corner 0 add (y+z)+x; M2 corners 1 and 2 add (x+y)+z.
    /// </summary>
    public static Vector3 PlaceVertex(
        float[] matrix,
        Vector3 vertex,
        Vector3 position,
        bool useM2Corner12Order)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (matrix.Length < 9)
            throw new ArgumentException("Matrix must have at least 9 components.", nameof(matrix));

        float x0 = matrix[0] * vertex.X;
        float y0 = matrix[1] * vertex.Y;
        float z0 = matrix[2] * vertex.Z;
        float x1 = matrix[3] * vertex.X;
        float y1 = matrix[4] * vertex.Y;
        float z1 = matrix[5] * vertex.Z;
        float x2 = matrix[6] * vertex.X;
        float y2 = matrix[7] * vertex.Y;
        float z2 = matrix[8] * vertex.Z;

        float outX = ((y0 + z0) + x0) + position.Z;
        float outY = ((y1 + z1) + x1) + position.X;
        float outZ = useM2Corner12Order
            ? ((x2 + y2) + z2) + position.Y
            : ((y2 + z2) + x2) + position.Y;
        return new Vector3(outX, outY, outZ);
    }

    /// <summary>
    /// Cataclysm _obj0 scale bake: floor(round(s * 9/16) * 16/9).
    /// </summary>
    public static float BakeScale(float scale)
        => MathF.Floor(MathF.Round(scale * (9f / 16f)) * (16f / 9f));

    /// <summary>
    /// Titi's <c>bake_scale</c>: adds 1 back when stored+1 is a two-decimal scale stored that way.
    /// A two-decimal scale <c>d</c> is stored as <c>floor(d * 1024)</c>; the Cataclysm 1/576 bake
    /// can knock that integer down by one (573 → 572). Only restore the integer when
    /// <c>floor(round((stored + 1) / 1024, 2) * 1024) == stored + 1</c>.
    /// </summary>
    public static float BakeScalePlusOne(float storedScale)
    {
        float candidate = storedScale + 1f;
        float twoDecimals = MathF.Round(candidate / 1024f, 2, MidpointRounding.AwayFromZero);
        float storedFromTwoDecimals = MathF.Floor(twoDecimals * 1024f);
        return storedFromTwoDecimals == candidate ? candidate : storedScale;
    }

    /// <summary>
    /// Titi's <c>models.scale_of</c>: <c>scale / 1024</c> printed with six decimals and read back
    /// as float32 (849 → 0.829102, not the exact quotient 0.8291015625).
    /// </summary>
    public static float ScaleOf(int storedScale)
        => float.Parse((storedScale / 1024f).ToString("F6", CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);

    /// <summary>
    /// Recovers the integer 1/1024 scale from a normalized <c>AdtModelPlacement.Scale</c> and
    /// applies <see cref="ScaleOf"/>.
    /// </summary>
    public static float ScaleOfFromNormalized(float normalizedScale)
        => ScaleOf((int)MathF.Round(normalizedScale * 1024f));

    /// <summary>
    /// Builds Titi's stored-frame placement position <c>pos = (rawX, rawZ, rawY)</c> from an ADT
    /// placement position <c>(MapOrigin - rawY, MapOrigin - rawX, rawZ)</c>.
    /// </summary>
    public static Vector3 BuildStoredPosition(Vector3 adtPlacementPosition)
        => new(
            Pm4CoordinateService.MapOrigin - adtPlacementPosition.Y,
            adtPlacementPosition.Z,
            Pm4CoordinateService.MapOrigin - adtPlacementPosition.X);

    /// <summary>
    /// Places one local model vertex into Titi's stored MSVT frame using the exact float32
    /// placement matrix and addition order. <paramref name="useM2Corner12Order"/> selects
    /// <c>(x+y)+z</c> for M2 triangle corners 1 and 2, or <c>(y+z)+x</c> for WMO vertices and
    /// M2 triangle corner 0.
    /// </summary>
    public static Vector3 PlaceLocalVertexToStored(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        bool useM2Corner12Order)
    {
        float[] matrix = BuildPlacementMatrix(
            [rotationDegrees.X, rotationDegrees.Y, rotationDegrees.Z], scale);
        return PlaceVertex(matrix, localVertex, BuildStoredPosition(adtPlacementPosition), useM2Corner12Order);
    }

    /// <summary>
    /// Places one local model vertex into ADT placement (world) space by composing
    /// <see cref="PlaceLocalVertexToStored"/> with
    /// <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement(Vector3)"/>.
    /// </summary>
    public static Vector3 PlaceLocalVertexToWorld(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        bool useM2Corner12Order)
        => Pm4CoordinateService.Pm4LocalToAdtPlacement(
            PlaceLocalVertexToStored(localVertex, adtPlacementPosition, rotationDegrees, scale, useM2Corner12Order));

    /// <summary>
    /// Places an M2 triangle with Titi's per-corner float32 addition order: corner 0 uses
    /// <c>(y+z)+x</c>, corners 1 and 2 use <c>(x+y)+z</c>.
    /// </summary>
    public static (Vector3 Corner0, Vector3 Corner1, Vector3 Corner2) PlaceM2TriangleCorners(
        Vector3 localA,
        Vector3 localB,
        Vector3 localC,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale)
    {
        float[] matrix = BuildPlacementMatrix(
            [rotationDegrees.X, rotationDegrees.Y, rotationDegrees.Z], scale);
        Vector3 pos = BuildStoredPosition(adtPlacementPosition);
        return (
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localA, pos, useM2Corner12Order: false)),
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localB, pos, useM2Corner12Order: true)),
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localC, pos, useM2Corner12Order: true)));
    }

    /// <summary>
    /// Transforms the eight corners of a local AABB with Titi's bit-exact placement law and
    /// returns their world-space bounds and corners (for footprint hull construction).
    /// AABB corners have no triangle corner index, so they use the corner-0 / WMO order
    /// <c>(y+z)+x</c>, matching Titi's corner pool where shared vertices take the first corner.
    /// </summary>
    public static void TransformLocalBoundsToWorld(
        Vector3 localMin,
        Vector3 localMax,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        out Vector3 worldMin,
        out Vector3 worldMax,
        out Vector3[] worldCorners)
    {
        float[] matrix = BuildPlacementMatrix(
            [rotationDegrees.X, rotationDegrees.Y, rotationDegrees.Z], scale);
        Vector3 pos = BuildStoredPosition(adtPlacementPosition);

        worldCorners = new Vector3[8];
        worldMin = new Vector3(float.PositiveInfinity);
        worldMax = new Vector3(float.NegativeInfinity);
        for (int i = 0; i < 8; i++)
        {
            Vector3 local = new(
                (i & 1) == 0 ? localMin.X : localMax.X,
                (i & 2) == 0 ? localMin.Y : localMax.Y,
                (i & 4) == 0 ? localMin.Z : localMax.Z);
            Vector3 world = Pm4CoordinateService.Pm4LocalToAdtPlacement(
                PlaceVertex(matrix, local, pos, useM2Corner12Order: false));
            worldCorners[i] = world;
            worldMin = Vector3.Min(worldMin, world);
            worldMax = Vector3.Max(worldMax, world);
        }
    }

    /// <summary>
    /// Merged-polygon normal and point with Titi's two distinct float32 summation orders:
    /// w = |n| * ((z*z + y*y) + x*x) for the normal, v = (x*x + z*z) + y*y for the point.
    /// Triangles with cross-product length < <see cref="MinCross"/> are excluded from the
    /// normal (both w sum and normal sum) but still contribute to the point.
    /// </summary>
    public static (Vector3 Normal, Vector3 Point) ComputeMergedPolygonNormalAndPoint(
        IReadOnlyList<Vector3> corners)
    {
        ArgumentNullException.ThrowIfNull(corners);
        if (corners.Count < 3)
            throw new ArgumentException("A polygon needs at least 3 corners.", nameof(corners));

        float nxW = 0f, nyW = 0f, nzW = 0f, wSum = 0f;
        float pxV = 0f, pyV = 0f, pzV = 0f, vSum = 0f;

        for (int i = 0; i < corners.Count - 1; i++)
        {
            Vector3 a = corners[i], b = corners[i + 1], c = corners[^1];
            Vector3 ab = b - a, ac = c - a;
            Vector3 cross = Vector3.Cross(ab, ac);
            float len = cross.Length();
            Vector3 unit = len > 1e-8f ? cross / len : Vector3.Zero;
            Vector3 centroid = ((a + b) + c) * (1f / 3f);

            float w = len;
            float v = len;
            if (len >= MinCross)
            {
                w = len * (((unit.Z * unit.Z + unit.Y * unit.Y) + unit.X * unit.X));
                nxW += unit.X * w;
                nyW += unit.Y * w;
                nzW += unit.Z * w;
                wSum += w;
            }
            else
            {
                w = 0f;
            }

            pxV += centroid.X * v;
            pyV += centroid.Y * v;
            pzV += centroid.Z * v;
            vSum += v;
        }

        Vector3 normal = wSum > 1e-8f
            ? new Vector3(nxW / wSum, nyW / wSum, nzW / wSum)
            : Vector3.UnitZ;
        normal = Vector3.Normalize(normal);
        Vector3 point = vSum > 1e-8f
            ? new Vector3(pxV / vSum, pyV / vSum, pzV / vSum)
            : corners[0];
        return (normal, point);
    }
}
