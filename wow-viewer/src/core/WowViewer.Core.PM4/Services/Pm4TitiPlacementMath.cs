using System.Globalization;
using System.Numerics;

namespace WowViewer.Core.PM4.Services;

/// <summary>
/// Per-vertex float32 product addition order for Titi's bit-exact PM4 placement rule (2026-12-30).
/// </summary>
public enum Pm4PlacementVertexOrder
{
    /// <summary>WMO vertices: <c>(y + z) + x</c> for X, Y, and Z.</summary>
    Wmo = 0,

    /// <summary>M2 floor triangle corner 0: <c>(x + y) + z</c> for X and Y, <c>(y + z) + x</c> only for Z.</summary>
    M2Corner0 = 1,

    /// <summary>M2 floor triangle corners 1 and 2: <c>(x + y) + z</c> for X, Y, and Z.</summary>
    M2Corner12 = 2,

    /// <summary>M2 solid/cover triangle corners (<c>solid_triangles</c>): <c>(x + y) + z</c> for X and Y, <c>(y + z) + x</c> for Z.</summary>
    M2Solid = 3,
}

/// <summary>
/// Bit-exact PM4 placement, polygon frame, terrain, and rule constants from Titi's PM4.md and
/// MakePathing.md (upstream 2026-12-31, recorded in
/// <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md</c>).
/// <para>
/// Every operation is float32 except placement <c>cos</c>/<c>sin</c>, which are evaluated in double
/// precision on float32 angles (matching the 32-bit client's <c>cosf</c>). The product grouping
/// and addition order are load-bearing: a different sum order loses exact vertex matches on
/// tilted placements (48,999/48,999 M2 corners; 22,849/22,889 uncut WMO vertices).
/// </para>
/// </summary>
public static class Pm4TitiPlacementMath
{
    public const float DegreesToRadians = 0.017453292f;
    public const float MinCross = 0.001f;
    public const float WalkableNormalZ = 0.601815f; // cos(53 deg)
    public const float WalkableNormalZRelease1x = 0.6427876f; // cos(50 deg), 1.0 release WMOs
    public const float MinPolygonArea = 0.01f;
    public const float MinJoinedCornerCrossSq = 0.001f;

    /// <summary>Float32 tile width used for tile border planes: <c>float32(1600 / 3)</c>.</summary>
    public const float TileWidthFloat32 = 1600f / 3f;

    /// <summary>Unified k-d tree search cap across cut, merge, link, and corner pool (<c>FIND_MAX</c>).</summary>
    public const int SearchFindMax = 4096;

    /// <summary>Minimum edge length in yards (<c>MIN_EDGE</c>, <c>FAN_MIN_EDGE</c>, <c>M2_SIGHT_EDGE</c>).</summary>
    public const float MinEdgeLengthYards = 0.1f;

    /// <summary>Corner pool weld radius in yards (<c>POOL</c>).</summary>
    public const float CornerPoolRadiusYards = 0.01f;

    /// <summary>Merge corner match tolerance in yards (<c>JOIN</c>).</summary>
    public const float MergeJoinToleranceYards = 0.005f;

    /// <summary>Merge receiver-plane distance tolerance in yards (1/6 yd).</summary>
    public const float MergePlaneToleranceYards = 1f / 6f;

    /// <summary>Cut plane on-plane tolerance in yards (<c>CUT_ON</c>).</summary>
    public const float CutPlaneOnToleranceYards = 0.05f;

    /// <summary>Minimum squared 3D edge length of a clipped cutter (<c>CUT_EDGE2</c>).</summary>
    public const float CutMinEdgeLengthSq = 0.001f;

    /// <summary>Standard clearance room height over a walkable floor in yards.</summary>
    public const float RoomHeightYards = 2.0f;

    /// <summary>WMO ray barycentric edge slack (<c>WMO_RAY_SLACK</c>).</summary>
    public const float WmoRaySlack = 0.01f;

    /// <summary>M2 ray barycentric edge slack (<c>NTempest::Intersect</c>).</summary>
    public const float M2RaySlack = 0.000001f;

    /// <summary>Link line-of-sight eye height above polygon graph point in yards.</summary>
    public const float LinkSightEyeHeightYards = 0.33f;

    /// <summary>Portal height-step threshold for MSLK flag bit <c>0x08</c> (2/3 yd).</summary>
    public const float LinkStepHeightYards = 2f / 3f;

    /// <summary>Terrain object-cover vertical ray length in yards (<c>COVER_RAY</c>).</summary>
    public const float CoverRayLengthYards = 1000f;

    /// <summary>Minimum unscaled M2 header-box X/Y width in yards for floor generation (<c>M2_MIN_WIDTH</c>).</summary>
    public const float M2MinHeaderBoxWidthYards = 1.0f;

    /// <summary>
    /// MPRR quadtree grid: 512 x 512 cells per tile, 1.0417 yd per cell (4 per ADT outer-vertex
    /// spacing). Cell x runs along MPRL.X (world -Y), cell y along MPRL.Z (world -X); cell (0,0)
    /// is the tile corner of largest world X and Y.
    /// </summary>
    public const int MprrGridSize = 512;
    public const float MprrCellSizeYards = Pm4CoordinateService.TileSize / MprrGridSize;

    /// <summary>
    /// WMO liquid floor faces (<c>MSUR._0x00</c> bit <c>0x04</c>): an up-facing WMO face under its
    /// own group's MLIQ by more than 1.5 yd is cut at the surface. The submerged part is cut like
    /// ordinary floors with clearance ending 0.5 yd level above the liquid surface (<c>WATER_ROOM</c>),
    /// and kept down to <c>WATER_WALKABLE = 0.25</c> (observed bounds: 0.14472 dropped on 49_28,
    /// 0.29955 kept on 34_24).
    /// </summary>
    public const float WmoLiquidFloorMinDepthYards = 1.5f;
    public const float WmoLiquidFloorMinNormalZ = 0.25f;
    public const float WmoLiquidFloorObservedMinNormalZ = 0.29955f;
    public const float WmoLiquidFloorObservedMaxDroppedNormalZ = 0.14472f;
    public const float WmoLiquidFloorClearanceOverSurfaceYards = 0.5f;

    /// <summary>
    /// <c>MSUR._0x1C</c> on bit-<c>0x04</c> surfaces is the liquid surface height:
    /// <c>f32(MODF height + MLIQ vertex height)</c>, bit for bit.
    /// </summary>
    public static float ComputeWmoLiquidSurfaceHeight(float modfHeight, float mliqVertexHeight)
        => modfHeight + mliqVertexHeight;

    /// <summary>
    /// Computes Titi's float32 tile border planes (<c>PM4.md#high-border</c>):
    /// <c>low = f32(index * f32(1600/3))</c>, <c>high = f32(low + f32(1600/3))</c>.
    /// Adjacent tiles can differ by 1 ULP (e.g. tile 20 high = 11199.999, tile 21 low = 11200.0).
    /// </summary>
    public static (float Low, float High) ComputeTileBorderPlanes(int tileIndex)
    {
        float low = tileIndex * TileWidthFloat32;
        float high = low + TileWidthFloat32;
        return (low, high);
    }

    /// <summary>
    /// Encodes a leaf's mean liquid surface height into <c>MPRR+0x04</c> quarter-yards,
    /// truncated toward zero (<c>int(4 * mean)</c>, NOT <c>floor</c>).
    /// Note that <c>-1</c> (<c>0xFFFF</c>) is a valid <c>-0.25 yd</c> value when liquid bit <c>0x08</c> is set.
    /// </summary>
    public static short EncodeMprrLiquidHeightQuarterYards(float meanLiquidHeightYards)
        => (short)MathF.Truncate(4f * meanLiquidHeightYards);

    /// <summary>
    /// Computes an ADT cell's liquid height (<c>PM4.md#liquid-height</c>): mean of the four
    /// corner vertex heights excluding corners whose own cell is dry. Returns <c>NaN</c> when
    /// no corner cell is wet.
    /// </summary>
    public static float ComputeCellLiquidHeight(
        ReadOnlySpan<float> cornerHeights,
        ReadOnlySpan<bool> cornerCellIsWet)
    {
        if (cornerHeights.Length != 4)
            throw new ArgumentException("Expected 4 corner heights.", nameof(cornerHeights));
        if (cornerCellIsWet.Length != 4)
            throw new ArgumentException("Expected 4 corner wetness flags.", nameof(cornerCellIsWet));

        float sum = 0f;
        int count = 0;
        for (int i = 0; i < 4; i++)
        {
            if (cornerCellIsWet[i])
            {
                sum += cornerHeights[i];
                count++;
            }
        }

        return count > 0 ? sum / count : float.NaN;
    }

    /// <summary>
    /// Collapses 3D edges shorter than <paramref name="minEdgeLength"/> to their start vertex
    /// in one sequential loop round the ring (<c>PM4.md#finish-loop</c>, 2026-12-30).
    /// A short closing edge removes corner 0.
    /// </summary>
    public static List<Vector3> CollapseShortEdgesSequential(
        IReadOnlyList<Vector3> ring,
        float minEdgeLength = MinEdgeLengthYards)
    {
        ArgumentNullException.ThrowIfNull(ring);
        List<Vector3> verts = [.. ring];

        int k = 0;
        while (verts.Count >= 3 && k < verts.Count - 1)
        {
            if (Vector3.Distance(verts[k], verts[k + 1]) < minEdgeLength)
                verts.RemoveAt(k + 1);
            else
                k++;
        }

        while (verts.Count >= 3 && Vector3.Distance(verts[^1], verts[0]) < minEdgeLength)
            verts.RemoveAt(0);

        return verts;
    }

    /// <summary>
    /// Maps an MPRL placement-frame point to its MPRR cell (0..511) within tile
    /// <c>(tileFileX, tileFileY)</c>. Uses the same double-precision origin/step arithmetic as
    /// <c>Pm4Phase0ForensicProbe</c> so cell boundaries agree with the receipted probe.
    /// </summary>
    public static (int CellX, int CellY) MprrCellFromPlacementPoint(
        Vector3 mprlPosition, int tileFileX, int tileFileY)
    {
        double originX = tileFileX * (double)Pm4CoordinateService.TileSize;
        double originY = tileFileY * (double)Pm4CoordinateService.TileSize;
        double step = Pm4CoordinateService.TileSize / MprrGridSize;
        return (
            (int)Math.Floor((mprlPosition.X - originX) / step),
            (int)Math.Floor((mprlPosition.Z - originY) / step));
    }

    /// <summary>
    /// Builds the 3x3 rotation*scale matrix for R = Rz(rot[1]) * Ry(rot[0]) * Rx(rot[2])
    /// with Titi's exact float32 product grouping: (cz*sy)*sx - sz*cx, (cz*sy)*cx + sz*sx, ...
    /// <para>
    /// Component mapping is load-bearing: <c>rot[0]</c> drives Ry (cy, sy), <c>rot[1]</c> drives
    /// Rz (cz, sz), and <c>rot[2]</c> drives Rx (cx, sx). In ADT placement space
    /// <c>rot = (Rotation.X, Rotation.Y, Rotation.Z)</c>, so <c>rot[1]</c> is the yaw.
    /// Per <c>MakePathing.md</c>, <c>cos</c> and <c>sin</c> are evaluated in double precision on
    /// the float32 angles, matching the 32-bit client's <c>cosf</c>.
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
        float sx = (float)Math.Sin(ax), cx = (float)Math.Cos(ax);
        float sy = (float)Math.Sin(ay), cy = (float)Math.Cos(ay);
        float sz = (float)Math.Sin(az), cz = (float)Math.Cos(az);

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
    /// Places one vertex with Titi's exact float32 addition order (2026-12-30).
    /// Stored x,y,z = row*vertex + pos[2], pos[0], pos[1].
    /// <list type="bullet">
    /// <item><see cref="Pm4PlacementVertexOrder.Wmo"/>: <c>(y+z)+x</c> for X, Y, and Z.</item>
    /// <item><see cref="Pm4PlacementVertexOrder.M2Corner0"/> / <see cref="Pm4PlacementVertexOrder.M2Solid"/>: <c>(x+y)+z</c> for X and Y, <c>(y+z)+x</c> for Z.</item>
    /// <item><see cref="Pm4PlacementVertexOrder.M2Corner12"/>: <c>(x+y)+z</c> for X, Y, and Z.</item>
    /// </list>
    /// </summary>
    public static Vector3 PlaceVertex(
        float[] matrix,
        Vector3 vertex,
        Vector3 position,
        Pm4PlacementVertexOrder order)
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

        bool xyM2 = order != Pm4PlacementVertexOrder.Wmo;
        bool zM2 = order == Pm4PlacementVertexOrder.M2Corner12;

        float outX = (xyM2 ? ((x0 + y0) + z0) : ((y0 + z0) + x0)) + position.Z;
        float outY = (xyM2 ? ((x1 + y1) + z1) : ((y1 + z1) + x1)) + position.X;
        float outZ = (zM2 ? ((x2 + y2) + z2) : ((y2 + z2) + x2)) + position.Y;
        return new Vector3(outX, outY, outZ);
    }

    /// <summary>
    /// Legacy boolean overload delegating to <see cref="PlaceVertex(float[], Vector3, Vector3, Pm4PlacementVertexOrder)"/>.
    /// </summary>
    public static Vector3 PlaceVertex(
        float[] matrix,
        Vector3 vertex,
        Vector3 position,
        bool useM2Corner12Order)
        => PlaceVertex(
            matrix,
            vertex,
            position,
            useM2Corner12Order ? Pm4PlacementVertexOrder.M2Corner12 : Pm4PlacementVertexOrder.Wmo);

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
    /// placement matrix and <paramref name="order"/>.
    /// </summary>
    public static Vector3 PlaceLocalVertexToStored(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        Pm4PlacementVertexOrder order)
    {
        float[] matrix = BuildPlacementMatrix(
            [rotationDegrees.X, rotationDegrees.Y, rotationDegrees.Z], scale);
        return PlaceVertex(matrix, localVertex, BuildStoredPosition(adtPlacementPosition), order);
    }

    /// <summary>
    /// Legacy boolean overload delegating to <see cref="PlaceLocalVertexToStored(Vector3, Vector3, Vector3, float, Pm4PlacementVertexOrder)"/>.
    /// </summary>
    public static Vector3 PlaceLocalVertexToStored(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        bool useM2Corner12Order)
        => PlaceLocalVertexToStored(
            localVertex,
            adtPlacementPosition,
            rotationDegrees,
            scale,
            useM2Corner12Order ? Pm4PlacementVertexOrder.M2Corner12 : Pm4PlacementVertexOrder.Wmo);

    /// <summary>
    /// Places one local model vertex into ADT placement (world) space by composing
    /// <see cref="PlaceLocalVertexToStored(Vector3, Vector3, Vector3, float, Pm4PlacementVertexOrder)"/>
    /// with <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement(Vector3)"/>.
    /// </summary>
    public static Vector3 PlaceLocalVertexToWorld(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        Pm4PlacementVertexOrder order)
        => Pm4CoordinateService.Pm4LocalToAdtPlacement(
            PlaceLocalVertexToStored(localVertex, adtPlacementPosition, rotationDegrees, scale, order));

    /// <summary>
    /// Legacy boolean overload delegating to <see cref="PlaceLocalVertexToWorld(Vector3, Vector3, Vector3, float, Pm4PlacementVertexOrder)"/>.
    /// </summary>
    public static Vector3 PlaceLocalVertexToWorld(
        Vector3 localVertex,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        bool useM2Corner12Order)
        => PlaceLocalVertexToWorld(
            localVertex,
            adtPlacementPosition,
            rotationDegrees,
            scale,
            useM2Corner12Order ? Pm4PlacementVertexOrder.M2Corner12 : Pm4PlacementVertexOrder.Wmo);

    /// <summary>
    /// Places an M2 triangle with Titi's per-corner float32 addition order (2026-12-30):
    /// corner 0 uses <see cref="Pm4PlacementVertexOrder.M2Corner0"/> (<c>(x+y)+z</c> for X/Y,
    /// <c>(y+z)+x</c> for Z); corners 1 and 2 use <see cref="Pm4PlacementVertexOrder.M2Corner12"/>
    /// (<c>(x+y)+z</c> for X/Y/Z).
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
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localA, pos, Pm4PlacementVertexOrder.M2Corner0)),
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localB, pos, Pm4PlacementVertexOrder.M2Corner12)),
            Pm4CoordinateService.Pm4LocalToAdtPlacement(PlaceVertex(matrix, localC, pos, Pm4PlacementVertexOrder.M2Corner12)));
    }

    /// <summary>
    /// Transforms the eight corners of a local AABB with Titi's bit-exact placement law and
    /// returns their world-space bounds and corners (for footprint hull construction).
    /// </summary>
    public static void TransformLocalBoundsToWorld(
        Vector3 localMin,
        Vector3 localMax,
        Vector3 adtPlacementPosition,
        Vector3 rotationDegrees,
        float scale,
        out Vector3 worldMin,
        out Vector3 worldMax,
        out Vector3[] worldCorners,
        Pm4PlacementVertexOrder vertexOrder = Pm4PlacementVertexOrder.Wmo)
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
                PlaceVertex(matrix, local, pos, vertexOrder));
            worldCorners[i] = world;
            worldMin = Vector3.Min(worldMin, world);
            worldMax = Vector3.Max(worldMax, world);
        }
    }

    /// <summary>
    /// Computes the frame (normal, plane distance d, graph point) of an untouched single model
    /// triangle (<c>PM4.md#frame</c>): <c>|n|²</c> summed <c>(z²+y²)+x²</c>,
    /// <c>d = -((nx*x + ny*y) + nz*z)</c> at vertex 0, point <c>((a+b)+c) * 0.33333f</c>.
    /// </summary>
    public static (Vector3 Normal, float PlaneD, Vector3 Point) ComputeSingleTriangleFrame(
        Vector3 a, Vector3 b, Vector3 c)
    {
        Vector3 ab = b - a;
        Vector3 ac = c - a;
        Vector3 cross = Vector3.Cross(ab, ac);
        float lenSq = ((cross.Z * cross.Z) + (cross.Y * cross.Y)) + (cross.X * cross.X);
        float len = MathF.Sqrt(lenSq);
        Vector3 normal = len > 1e-8f ? cross / len : Vector3.UnitZ;
        float d = -(((normal.X * a.X) + (normal.Y * a.Y)) + (normal.Z * a.Z));
        Vector3 point = ((a + b) + c) * 0.33333f;
        return (normal, d, point);
    }

    /// <summary>
    /// Computes the frame (normal, plane distance d, graph point) of a merged or cut polygon
    /// using Titi's two distinct float32 summation orders (<c>PM4.md#frame</c>):
    /// <c>w</c> uses <c>|n|²</c> summed <c>(z²+y²)+x²</c> for the normal (excluding sliver
    /// triangles with <c>lenW &lt; MIN_CROSS</c> from both the normal sum and <c>w</c> sum),
    /// <c>v</c> uses <c>|n|²</c> summed <c>(x²+z²)+y²</c> for the point (counting all triangles).
    /// Normal renormalization and <c>d</c> at vertex 0 use <c>(x, z, y)</c> order.
    /// </summary>
    public static (Vector3 Normal, float PlaneD, Vector3 Point) ComputeMergedPolygonFrame(
        IReadOnlyList<Vector3> corners)
    {
        ArgumentNullException.ThrowIfNull(corners);
        if (corners.Count < 3)
            throw new ArgumentException("A polygon needs at least 3 corners.", nameof(corners));

        int triCount = corners.Count - 2;
        Vector3 c = corners[^1];

        float wSum = 0f;
        float vSum = 0f;
        for (int i = 0; i < triCount; i++)
        {
            Vector3 a = corners[i];
            Vector3 b = corners[i + 1];
            Vector3 cross = Vector3.Cross(b - a, c - a);
            float lenW = MathF.Sqrt(((cross.Z * cross.Z) + (cross.Y * cross.Y)) + (cross.X * cross.X));
            float lenV = MathF.Sqrt(((cross.X * cross.X) + (cross.Z * cross.Z)) + (cross.Y * cross.Y));
            if (lenW >= MinCross)
                wSum += lenW;
            vSum += lenV;
        }

        float invW = wSum > 1e-8f ? 1f / wSum : 0f;
        float invV = vSum > 1e-8f ? 1f / vSum : 0f;

        float nx = 0f, ny = 0f, nz = 0f;
        float px = 0f, py = 0f, pz = 0f;
        for (int i = 0; i < triCount; i++)
        {
            Vector3 a = corners[i];
            Vector3 b = corners[i + 1];
            Vector3 cross = Vector3.Cross(b - a, c - a);
            float lenW = MathF.Sqrt(((cross.Z * cross.Z) + (cross.Y * cross.Y)) + (cross.X * cross.X));
            float lenV = MathF.Sqrt(((cross.X * cross.X) + (cross.Z * cross.Z)) + (cross.Y * cross.Y));

            if (lenW >= MinCross)
            {
                float w = lenW * invW;
                Vector3 unit = cross / lenW;
                nx += unit.X * w;
                ny += unit.Y * w;
                nz += unit.Z * w;
            }

            float v = lenV * invV;
            Vector3 centroid = ((a + b) + c) * (1f / 3f);
            px += centroid.X * v;
            py += centroid.Y * v;
            pz += centroid.Z * v;
        }

        float nLen = MathF.Sqrt(((nx * nx) + (nz * nz)) + (ny * ny));
        Vector3 normal = nLen > 1e-8f
            ? new Vector3(nx / nLen, ny / nLen, nz / nLen)
            : Vector3.UnitZ;
        Vector3 v0 = corners[0];
        float d = -(((normal.X * v0.X) + (normal.Z * v0.Z)) + (normal.Y * v0.Y));
        Vector3 point = vSum > 1e-8f
            ? new Vector3(px, py, pz)
            : v0;
        return (normal, d, point);
    }

    /// <summary>
    /// Merged-polygon normal and point delegating to <see cref="ComputeMergedPolygonFrame"/>.
    /// </summary>
    public static (Vector3 Normal, Vector3 Point) ComputeMergedPolygonNormalAndPoint(
        IReadOnlyList<Vector3> corners)
    {
        (Vector3 normal, _, Vector3 point) = ComputeMergedPolygonFrame(corners);
        return (normal, point);
    }
}
