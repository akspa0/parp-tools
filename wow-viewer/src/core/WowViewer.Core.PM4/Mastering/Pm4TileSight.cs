using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// Collision geometry of one WMO group in model-local space, used by <see cref="Pm4TileSight"/>.
/// </summary>
public sealed record Pm4SightGroup(
    Vector3 BoxMin,
    Vector3 BoxMax,
    Vector3 VertexBoxMin,
    Vector3 VertexBoxMax,
    IReadOnlyList<Vector3> Vertices,
    IReadOnlyList<ushort> Indices,
    IReadOnlyList<byte> FaceFlags);

/// <summary>
/// One placed object that can block line of sight between two floors, mirroring Titi's
/// <c>CPathObjectDef</c>. WMOs are asked only when they own one of the two linked floors;
/// M2s always block (including narrow ones).
/// </summary>
public sealed record Pm4SightObject(
    bool IsWmo,
    uint UniqueId,
    int State,
    Vector3 CollisionMin,
    Vector3 CollisionMax,
    Vector3 DrawnMin,
    Vector3 DrawnMax,
    IReadOnlyList<Vector3> LocalVertices,
    IReadOnlyList<ushort> LocalIndices,
    float[] PlacementMatrix,
    Vector3 StoredPosition,
    IReadOnlyList<Pm4SightGroup> Groups)
{
    /// <summary>Building identity used by <see cref="Pm4TileSight.IsThere"/>.</summary>
    public (uint Id, int State) BuildingKey => (UniqueId, State);

    /// <summary>True when this object is a WMO building (and not an anonymous synthetic object).</summary>
    public bool IsBuilding => IsWmo && UniqueId != 0;
}

/// <summary>
/// 16-yard 2D blocker grid with model-local ray-triangle occlusion, mirroring Titi's
/// <c>CPathTileSight</c> / <c>CPathMapObjSight</c>.
/// <para>
/// <see cref="SetFloors"/> selects the two WMO buildings whose own triangles may block a link;
/// all M2s always block. The two linked floors' own triangles are therefore ignored as blockers
/// from other buildings, while their building's collision faces still occlude the sight line.
/// </para>
/// </summary>
public sealed class Pm4TileSight
{
    /// <summary>Side of one 2D blocker square in yards (<c>SIGHT_SQUARE_SIZE</c>).</summary>
    public const float SightSquareSize = 16.0f;

    /// <summary>Eye height above a floor's graph point in yards (<c>LINK_EYE_HEIGHT</c>).</summary>
    public const float LinkEyeHeight = Pm4TitiPlacementMath.LinkSightEyeHeightYards;

    /// <summary>WMO ray barycentric edge slack (<c>WMO_RAY_TOLERANCE</c>).</summary>
    public const float WmoRayTolerance = Pm4TitiPlacementMath.WmoRaySlack;

    /// <summary>M2 ray barycentric edge slack (<c>M2_RAY_TOLERANCE</c>).</summary>
    public const float M2RayTolerance = Pm4TitiPlacementMath.M2RaySlack;

    /// <summary>Zero tolerance for a WMO's own intra-model links (<c>SIGHT_NO_TOLERANCE</c>).</summary>
    public const float SightNoTolerance = 1e-9f;

    /// <summary>Shortest M2 sight triangle edge in model-local yards (<c>M2_MIN_SIGHT_EDGE</c>).</summary>
    public const float M2MinSightEdge = Pm4TitiPlacementMath.MinEdgeLengthYards;

    private const float SquareMargin = 1.0f;
    private const float VertexBoxMargin = 0.1f;

    private readonly List<Entry> _entries = [];
    private readonly List<List<int>> _squares = [];
    private Vector3 _corner;
    private int _columns;
    private int _rows;
    private (uint Id, int State)? _building0;
    private (uint Id, int State)? _building1;

    /// <summary>
    /// When true, WMO collision faces are tested with <see cref="SightNoTolerance"/> for
    /// intra-model links (Titi's <c>CPathMapObjSight</c>).
    /// </summary>
    public bool UseNoTolerance { get; set; }

    /// <summary>Adds placed objects with a non-inverted collision box.</summary>
    public void AddObjects(IEnumerable<Pm4SightObject> objects)
    {
        ArgumentNullException.ThrowIfNull(objects);
        foreach (Pm4SightObject obj in objects)
        {
            if (obj.CollisionMin.X > obj.CollisionMax.X
                || obj.CollisionMin.Y > obj.CollisionMax.Y
                || obj.CollisionMin.Z > obj.CollisionMax.Z)
                continue;

            _entries.Add(new Entry(obj));
        }
    }

    /// <summary>Builds the deduplicated 16-yard 2D blocker grid over all added objects.</summary>
    public void Build()
    {
        if (_entries.Count == 0)
            return;

        // Tile's own objects come first, then neighbors'; dedup by (uniqueId, state).
        _entries.Sort(static (a, b) =>
        {
            int cmp = a.Object.UniqueId.CompareTo(b.Object.UniqueId);
            return cmp != 0 ? cmp : a.Object.State.CompareTo(b.Object.State);
        });

        int left = 1;
        for (int i = 1; i < _entries.Count; i++)
        {
            if (_entries[i].Object.UniqueId != _entries[left - 1].Object.UniqueId
                || _entries[i].Object.State != _entries[left - 1].Object.State)
                _entries[left++] = _entries[i];
        }

        if (left != _entries.Count)
            _entries.RemoveRange(left, _entries.Count - left);

        Vector3 min = _entries[0].Object.CollisionMin;
        Vector3 max = _entries[0].Object.CollisionMax;
        for (int i = 1; i < _entries.Count; i++)
        {
            min = Vector3.Min(min, _entries[i].Object.CollisionMin);
            max = Vector3.Max(max, _entries[i].Object.CollisionMax);
        }

        _corner = min;
        _columns = (int)((max.X - min.X) / SightSquareSize) + 1;
        _rows = (int)((max.Y - min.Y) / SightSquareSize) + 1;
        _squares.Clear();
        for (int i = 0; i < _columns * _rows; i++)
            _squares.Add([]);

        for (int i = 0; i < _entries.Count; i++)
        {
            Entry entry = _entries[i];
            Pm4SightObject obj = entry.Object;
            entry.FirstColumn = GetColumn(obj.CollisionMin.X - SquareMargin);
            entry.FirstRow = GetRow(obj.CollisionMin.Y - SquareMargin);
            entry.LastColumn = GetColumn(obj.CollisionMax.X + SquareMargin);
            entry.LastRow = GetRow(obj.CollisionMax.Y + SquareMargin);
            entry.InverseMatrix = Invert3x3(obj.PlacementMatrix);

            for (int row = entry.FirstRow; row <= entry.LastRow; row++)
            {
                for (int column = entry.FirstColumn; column <= entry.LastColumn; column++)
                    _squares[(row * _columns) + column].Add(i);
            }
        }
    }

    /// <summary>
    /// Selects the two WMO buildings whose collision faces may block the next sight test.
    /// Pass <c>null</c> for a floor that does not belong to a building.
    /// </summary>
    public void SetFloors(Pm4FloorNode? first, Pm4FloorNode? second)
    {
        _building0 = first is not null && first.IsBuilding ? first.BuildingKey : null;
        _building1 = second is not null && second.IsBuilding ? second.BuildingKey : null;
    }

    /// <summary>True when <paramref name="obj"/> is eligible to block the current pair of floors.</summary>
    public bool IsThere(Pm4SightObject obj)
        => !obj.IsBuilding
        || (_building0.HasValue && obj.BuildingKey == _building0.Value)
        || (_building1.HasValue && obj.BuildingKey == _building1.Value);

    /// <summary>True when any eligible collision triangle intersects segment <c>eye → target</c>.</summary>
    public bool IsBlocked(Vector3 eye, Vector3 target)
    {
        if (_entries.Count == 0)
            return false;

        Vector3 lineMin = Vector3.Min(eye, target) - new Vector3(SquareMargin, SquareMargin, SquareMargin);
        Vector3 lineMax = Vector3.Max(eye, target) + new Vector3(SquareMargin, SquareMargin, SquareMargin);
        int firstColumn = GetColumn(lineMin.X);
        int firstRow = GetRow(lineMin.Y);
        int lastColumn = GetColumn(lineMax.X);
        int lastRow = GetRow(lineMax.Y);

        for (int row = firstRow; row <= lastRow; row++)
        {
            for (int column = firstColumn; column <= lastColumn; column++)
            {
                List<int> square = _squares[(row * _columns) + column];
                for (int i = 0; i < square.Count; i++)
                {
                    Entry entry = _entries[square[i]];
                    Pm4SightObject obj = entry.Object;

                    // Of the squares that it shares with the line only the first one asks it.
                    if (column != Math.Max(entry.FirstColumn, firstColumn)
                        || row != Math.Max(entry.FirstRow, firstRow)
                        || !BoxesIntersect(obj.CollisionMin, obj.CollisionMax, lineMin, lineMax)
                        || !IsThere(obj))
                        continue;

                    if (obj.IsWmo)
                    {
                        float tolerance = UseNoTolerance ? SightNoTolerance : WmoRayTolerance;
                        if (IsMapObjBlocking(obj, entry.InverseMatrix!, eye, target, tolerance, useGroupBoxes: true))
                            return true;
                    }
                    else if (IsModelBlocking(obj, entry.InverseMatrix!, eye, target))
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    /// <summary>
    /// Tests a WMO's own collision faces with <see cref="SightNoTolerance"/> (intra-model links).
    /// </summary>
    public static bool IsOwnModelBlocking(Pm4SightObject wmo, Vector3 eye, Vector3 target)
    {
        float[] inverse = Invert3x3(wmo.PlacementMatrix);
        return IsMapObjBlocking(wmo, inverse, eye, target, SightNoTolerance, useGroupBoxes: false);
    }

    private int GetColumn(float x)
        => Math.Clamp((int)MathF.Floor((x - _corner.X) / SightSquareSize), 0, _columns - 1);

    private int GetRow(float y)
        => Math.Clamp((int)MathF.Floor((y - _corner.Y) / SightSquareSize), 0, _rows - 1);

    private static bool IsMapObjBlocking(
        Pm4SightObject obj, float[] inverse, Vector3 eye, Vector3 target,
        float tolerance, bool useGroupBoxes)
    {
        for (int g = 0; g < obj.Groups.Count; g++)
        {
            Pm4SightGroup group = obj.Groups[g];
            Vector3 bMin = useGroupBoxes ? group.BoxMin : group.VertexBoxMin - new Vector3(VertexBoxMargin);
            Vector3 bMax = useGroupBoxes ? group.BoxMax : group.VertexBoxMax + new Vector3(VertexBoxMargin);
            if (!IsSegmentInBox(eye, target, bMin, bMax))
                continue;

            Vector3 localEye = ToModel(eye, inverse, obj.StoredPosition);
            Vector3 localTarget = ToModel(target, inverse, obj.StoredPosition);
            int triCount = group.Indices.Count / 3;
            for (int t = 0; t < triCount; t++)
            {
                if (t >= group.FaceFlags.Count || !IsCollidableWmoFace(group.FaceFlags[t]))
                    continue;

                int i0 = group.Indices[(t * 3) + 0];
                int i1 = group.Indices[(t * 3) + 1];
                int i2 = group.Indices[(t * 3) + 2];
                if (i0 >= group.Vertices.Count || i1 >= group.Vertices.Count || i2 >= group.Vertices.Count)
                    continue;

                if (IsHit(localEye, localTarget, group.Vertices[i0], group.Vertices[i1], group.Vertices[i2], tolerance))
                    return true;
            }
        }

        return false;
    }

    private static bool IsModelBlocking(Pm4SightObject obj, float[] inverse, Vector3 eye, Vector3 target)
    {
        // Seen from above the line has to meet the drawn box, whatever the height.
        Vector3 drawnMin = new(obj.DrawnMin.X, obj.DrawnMin.Y, float.NegativeInfinity);
        Vector3 drawnMax = new(obj.DrawnMax.X, obj.DrawnMax.Y, float.PositiveInfinity);
        if (!IsSegmentInBox(eye, target, drawnMin, drawnMax))
            return false;

        Vector3 localEye = ToModel(eye, inverse, obj.StoredPosition);
        Vector3 localTarget = ToModel(target, inverse, obj.StoredPosition);
        int triCount = obj.LocalIndices.Count / 3;
        for (int t = 0; t < triCount; t++)
        {
            int i0 = obj.LocalIndices[(t * 3) + 0];
            int i1 = obj.LocalIndices[(t * 3) + 1];
            int i2 = obj.LocalIndices[(t * 3) + 2];
            if (i0 >= obj.LocalVertices.Count || i1 >= obj.LocalVertices.Count || i2 >= obj.LocalVertices.Count)
                continue;

            Vector3 a = obj.LocalVertices[i0];
            Vector3 b = obj.LocalVertices[i1];
            Vector3 c = obj.LocalVertices[i2];
            if (HasShortEdge(a, b, c))
                continue;

            if (IsHit(localEye, localTarget, a, b, c, M2RayTolerance))
                return true;
        }

        return false;
    }

    private static bool IsCollidableWmoFace(byte flags)
        => (flags & 0x08) != 0 || ((flags & 0x20) != 0 && (flags & 0x04) == 0);

    private static bool HasShortEdge(Vector3 a, Vector3 b, Vector3 c)
        => Vector3.Distance(a, b) < M2MinSightEdge
        || Vector3.Distance(b, c) < M2MinSightEdge
        || Vector3.Distance(c, a) < M2MinSightEdge;

    /// <summary>Möller–Trumbore ray-triangle test with barycentric edge slack.</summary>
    private static bool IsHit(Vector3 start, Vector3 end, Vector3 a, Vector3 b, Vector3 c, float tolerance)
    {
        Vector3 dir = end - start;
        Vector3 e1 = b - a;
        Vector3 e2 = c - a;
        Vector3 p = Vector3.Cross(dir, e2);
        float det = Vector3.Dot(e1, p);
        if (MathF.Abs(det) < 1e-12f)
            return false;

        float invDet = 1f / det;
        Vector3 t = start - a;
        float u = Vector3.Dot(t, p) * invDet;
        if (u < -tolerance || u > 1f + tolerance)
            return false;

        Vector3 q = Vector3.Cross(t, e1);
        float v = Vector3.Dot(dir, q) * invDet;
        if (v < -tolerance || u + v > 1f + tolerance)
            return false;

        float rayT = Vector3.Dot(e2, q) * invDet;
        return rayT >= 0f && rayT <= 1f;
    }

    private static bool IsSegmentInBox(Vector3 start, Vector3 end, Vector3 boxMin, Vector3 boxMax)
    {
        float tMin = 0f;
        float tMax = 1f;
        Vector3 dir = end - start;

        for (int axis = 0; axis < 3; axis++)
        {
            float s = axis switch { 0 => start.X, 1 => start.Y, _ => start.Z };
            float d = axis switch { 0 => dir.X, 1 => dir.Y, _ => dir.Z };
            float lo = axis switch { 0 => boxMin.X, 1 => boxMin.Y, _ => boxMin.Z };
            float hi = axis switch { 0 => boxMax.X, 1 => boxMax.Y, _ => boxMax.Z };

            if (MathF.Abs(d) < 1e-12f)
            {
                if (s < lo || s > hi)
                    return false;
                continue;
            }

            float t0 = (lo - s) / d;
            float t1 = (hi - s) / d;
            if (t0 > t1)
                (t0, t1) = (t1, t0);
            tMin = MathF.Max(tMin, t0);
            tMax = MathF.Min(tMax, t1);
            if (tMin > tMax)
                return false;
        }

        return true;
    }

    private static bool BoxesIntersect(Vector3 aMin, Vector3 aMax, Vector3 bMin, Vector3 bMax)
        => aMin.X <= bMax.X && aMax.X >= bMin.X
        && aMin.Y <= bMax.Y && aMax.Y >= bMin.Y
        && aMin.Z <= bMax.Z && aMax.Z >= bMin.Z;

    private static Vector3 ToModel(Vector3 world, float[] inverse, Vector3 storedPosition)
    {
        float x = world.X - storedPosition.X;
        float y = world.Y - storedPosition.Y;
        float z = world.Z - storedPosition.Z;
        return new Vector3(
            (inverse[0] * x) + (inverse[1] * y) + (inverse[2] * z),
            (inverse[3] * x) + (inverse[4] * y) + (inverse[5] * z),
            (inverse[6] * x) + (inverse[7] * y) + (inverse[8] * z));
    }

    private static float[] Invert3x3(float[] m)
    {
        float a = m[0], b = m[1], c = m[2];
        float d = m[3], e = m[4], f = m[5];
        float g = m[6], h = m[7], i = m[8];
        float c00 = (e * i) - (f * h);
        float c01 = (f * g) - (d * i);
        float c02 = (d * h) - (e * g);
        float det = (a * c00) + (b * c01) + (c * c02);
        if (MathF.Abs(det) < 1e-12f)
            return [1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f];

        float invDet = 1f / det;
        return
        [
            c00 * invDet, ((c * h) - (b * i)) * invDet, ((b * f) - (c * e)) * invDet,
            c01 * invDet, ((a * i) - (c * g)) * invDet, ((c * d) - (a * f)) * invDet,
            c02 * invDet, ((b * g) - (a * h)) * invDet, ((a * e) - (b * d)) * invDet,
        ];
    }

    /// <summary>
    /// Builds sight blockers from placed WMOs and M2s (including narrow M2s, which still block
    /// sight even though they produce no floors).
    /// </summary>
    public static List<Pm4SightObject> BuildSightObjects(
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s)
    {
        List<Pm4SightObject> result = [];
        uint syntheticId = 0x80000000u;

        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput wmo = wmos[i];
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [wmo.RotationDegrees.X, wmo.RotationDegrees.Y, wmo.RotationDegrees.Z], wmo.Scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(wmo.Position);
            Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
                wmo.BoundsMin, wmo.BoundsMax,
                wmo.Position, wmo.RotationDegrees, wmo.Scale,
                out Vector3 worldMin, out Vector3 worldMax, out _,
                Pm4PlacementVertexOrder.Wmo);

            List<Pm4SightGroup> groups = new(wmo.Groups.Count);
            for (int g = 0; g < wmo.Groups.Count; g++)
            {
                Pm4WmoGroupInput grp = wmo.Groups[g];
                (Vector3 vMin, Vector3 vMax) = CollidableVertexBounds(grp.Vertices, grp.Indices, grp.FaceFlags);
                groups.Add(new Pm4SightGroup(
                    grp.BoundsMin, grp.BoundsMax, vMin, vMax,
                    grp.Vertices, grp.Indices, grp.FaceFlags));
            }

            result.Add(new Pm4SightObject(
                IsWmo: true,
                UniqueId: wmo.UniqueId != 0 ? wmo.UniqueId : syntheticId++,
                State: 0,
                CollisionMin: worldMin,
                CollisionMax: worldMax,
                DrawnMin: worldMin,
                DrawnMax: worldMax,
                LocalVertices: [],
                LocalIndices: [],
                PlacementMatrix: matrix,
                StoredPosition: storedPos,
                Groups: groups));
        }

        for (int i = 0; i < m2s.Count; i++)
        {
            Pm4M2PlacementInput m2 = m2s[i];
            float scale = Pm4TitiPlacementMath.ScaleOf(m2.RawScale1024);
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [m2.RotationDegrees.X, m2.RotationDegrees.Y, m2.RotationDegrees.Z], scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m2.Position);
            Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
                m2.HeaderBoundsMin, m2.HeaderBoundsMax,
                m2.Position, m2.RotationDegrees, scale,
                out Vector3 worldMin, out Vector3 worldMax, out _,
                Pm4PlacementVertexOrder.M2Solid);

            result.Add(new Pm4SightObject(
                IsWmo: false,
                UniqueId: m2.UniqueId != 0 ? m2.UniqueId : syntheticId++,
                State: 0,
                CollisionMin: worldMin,
                CollisionMax: worldMax,
                DrawnMin: worldMin,
                DrawnMax: worldMax,
                LocalVertices: m2.CollisionVertices,
                LocalIndices: m2.CollisionIndices,
                PlacementMatrix: matrix,
                StoredPosition: storedPos,
                Groups: []));
        }

        return result;
    }

    /// <summary>Builds the model-local sight blocker for Stage-1 intra-WMO links.</summary>
    public static Pm4SightObject BuildStage1SightObject(IReadOnlyList<Pm4WmoGroupInput> groups)
    {
        List<Pm4SightGroup> sightGroups = new(groups.Count);
        Vector3 min = new(float.PositiveInfinity);
        Vector3 max = new(float.NegativeInfinity);

        for (int g = 0; g < groups.Count; g++)
        {
            Pm4WmoGroupInput grp = groups[g];
            min = Vector3.Min(min, grp.BoundsMin);
            max = Vector3.Max(max, grp.BoundsMax);
            (Vector3 vMin, Vector3 vMax) = CollidableVertexBounds(grp.Vertices, grp.Indices, grp.FaceFlags);
            sightGroups.Add(new Pm4SightGroup(
                grp.BoundsMin, grp.BoundsMax, vMin, vMax,
                grp.Vertices, grp.Indices, grp.FaceFlags));
        }

        if (float.IsPositiveInfinity(min.X))
        {
            min = Vector3.Zero;
            max = Vector3.Zero;
        }

        return new Pm4SightObject(
            IsWmo: true,
            UniqueId: 0,
            State: 0,
            CollisionMin: min,
            CollisionMax: max,
            DrawnMin: min,
            DrawnMax: max,
            LocalVertices: [],
            LocalIndices: [],
            PlacementMatrix: [1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f],
            StoredPosition: Vector3.Zero,
            Groups: sightGroups);
    }

    private static (Vector3 Min, Vector3 Max) CollidableVertexBounds(
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<ushort> indices,
        IReadOnlyList<byte> faceFlags)
    {
        Vector3 min = new(float.PositiveInfinity);
        Vector3 max = new(float.NegativeInfinity);
        int triCount = indices.Count / 3;
        for (int t = 0; t < triCount && t < faceFlags.Count; t++)
        {
            byte flags = faceFlags[t];
            if ((flags & 0x08) == 0 && ((flags & 0x20) == 0 || (flags & 0x04) != 0))
                continue;
            for (int c = 0; c < 3; c++)
            {
                int idx = indices[(t * 3) + c];
                if (idx >= vertices.Count)
                    continue;
                min = Vector3.Min(min, vertices[idx]);
                max = Vector3.Max(max, vertices[idx]);
            }
        }

        if (float.IsPositiveInfinity(min.X))
            return (Vector3.Zero, Vector3.Zero);
        return (min, max);
    }

    /// <summary>
    /// Builds placed collision triangles for MPRR cover rays (both WMOs and wide M2s), sharing
    /// the placement math used by sight blockers.
    /// </summary>
    public static List<Pm4MprrCoverObject> BuildMprrCoverObjects(
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        bool includeM2s)
    {
        List<Pm4MprrCoverObject> result = [];

        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput w = wmos[i];
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [w.RotationDegrees.X, w.RotationDegrees.Y, w.RotationDegrees.Z], w.Scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(w.Position);

            List<Pm4MprrCoverTriangle> tris = [];
            Vector3 min = new(float.PositiveInfinity);
            Vector3 max = new(float.NegativeInfinity);

            for (int g = 0; g < w.Groups.Count; g++)
            {
                Pm4WmoGroupInput grp = w.Groups[g];
                int triCount = grp.Indices.Count / 3;
                for (int t = 0; t < triCount; t++)
                {
                    if (t >= grp.FaceFlags.Count || !IsCollidableWmoFace(grp.FaceFlags[t]))
                        continue;

                    int i0 = grp.Indices[(t * 3) + 0];
                    int i1 = grp.Indices[(t * 3) + 1];
                    int i2 = grp.Indices[(t * 3) + 2];
                    if (i0 >= grp.Vertices.Count || i1 >= grp.Vertices.Count || i2 >= grp.Vertices.Count)
                        continue;

                    Vector3 l0 = grp.Vertices[i0];
                    Vector3 l1 = grp.Vertices[i1];
                    Vector3 l2 = grp.Vertices[i2];
                    Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, l0, storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, l1, storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, l2, storedPos, Pm4PlacementVertexOrder.Wmo);

                    min = Vector3.Min(min, Vector3.Min(v0, Vector3.Min(v1, v2)));
                    max = Vector3.Max(max, Vector3.Max(v0, Vector3.Max(v1, v2)));

                    bool upInModel = Vector3.Cross(l1 - l0, l2 - l0).Z > 0f;
                    bool upInWorld = Vector3.Cross(v1 - v0, v2 - v0).Z > 0f;
                    tris.Add(new Pm4MprrCoverTriangle(v0, v1, v2, l0, l1, l2, IsWmo: true, upInModel, upInWorld, grp.GroupIndex));
                }
            }

            if (tris.Count > 0)
                result.Add(new Pm4MprrCoverObject(IsWmo: true, min, max, tris));
        }

        if (includeM2s)
        {
            for (int i = 0; i < m2s.Count; i++)
            {
                Pm4M2PlacementInput m = m2s[i];
                float widthX = MathF.Abs(m.HeaderBoundsMax.X - m.HeaderBoundsMin.X);
                float widthY = MathF.Abs(m.HeaderBoundsMax.Y - m.HeaderBoundsMin.Y);
                if (widthX < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards
                    || widthY < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards)
                    continue;

                float scale = Pm4TitiPlacementMath.ScaleOf(m.RawScale1024);
                float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                    [m.RotationDegrees.X, m.RotationDegrees.Y, m.RotationDegrees.Z], scale);
                Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m.Position);

                List<Pm4MprrCoverTriangle> tris = [];
                Vector3 min = new(float.PositiveInfinity);
                Vector3 max = new(float.NegativeInfinity);

                int triCount = m.CollisionIndices.Count / 3;
                for (int t = 0; t < triCount; t++)
                {
                    int i0 = m.CollisionIndices[(t * 3) + 0];
                    int i1 = m.CollisionIndices[(t * 3) + 1];
                    int i2 = m.CollisionIndices[(t * 3) + 2];
                    if (i0 >= m.CollisionVertices.Count || i1 >= m.CollisionVertices.Count || i2 >= m.CollisionVertices.Count)
                        continue;

                    Vector3 l0 = m.CollisionVertices[i0];
                    Vector3 l1 = m.CollisionVertices[i1];
                    Vector3 l2 = m.CollisionVertices[i2];
                    Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, l0, storedPos, Pm4PlacementVertexOrder.M2Solid);
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, l1, storedPos, Pm4PlacementVertexOrder.M2Solid);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, l2, storedPos, Pm4PlacementVertexOrder.M2Solid);

                    min = Vector3.Min(min, Vector3.Min(v0, Vector3.Min(v1, v2)));
                    max = Vector3.Max(max, Vector3.Max(v0, Vector3.Max(v1, v2)));

                    bool upInModel = Vector3.Cross(l1 - l0, l2 - l0).Z > 0f;
                    bool upInWorld = Vector3.Cross(v1 - v0, v2 - v0).Z > 0f;
                    tris.Add(new Pm4MprrCoverTriangle(v0, v1, v2, l0, l1, l2, IsWmo: false, upInModel, upInWorld, 0));
                }

                if (tris.Count > 0)
                    result.Add(new Pm4MprrCoverObject(IsWmo: false, min, max, tris));
            }
        }

        return result;
    }

    private sealed class Entry(Pm4SightObject obj)
    {
        public Pm4SightObject Object { get; } = obj;
        public int FirstColumn { get; set; }
        public int FirstRow { get; set; }
        public int LastColumn { get; set; }
        public int LastRow { get; set; }
        public float[]? InverseMatrix { get; set; }
    }
}
