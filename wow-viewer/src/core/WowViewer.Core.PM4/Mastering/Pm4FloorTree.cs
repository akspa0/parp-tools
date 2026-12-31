using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// Upright or sloped plane <c>n·p + d = 0</c> used by floor edge clipping, ceilings and portals.
/// </summary>
public readonly record struct Pm4Plane(Vector3 Normal, float D)
{
    /// <summary>True when the plane has a usable unit-length normal.</summary>
    public bool IsValid => Vector3.Dot(Normal, Normal) > 0.5f;

    /// <summary>Signed distance of <paramref name="p"/> from the plane.</summary>
    public float Distance(Vector3 p) => Vector3.Dot(Normal, p) + D;

    /// <summary>Height of the plane over <c>(x, y)</c>, or 0 for a vertical plane.</summary>
    public float HeightAt(float x, float y)
        => MathF.Abs(Normal.Z) > 1e-8f
            ? -(((Normal.X * x) + (Normal.Y * y)) + D) / Normal.Z
            : 0f;
}

/// <summary>
/// One directed link owned by a <see cref="Pm4FloorNode"/>, mirroring Titi's <c>PATHFLOORLINK</c>.
/// </summary>
public sealed record Pm4FloorLinkRecord(
    byte Flags,
    byte Edge,
    Pm4FloorNode Target,
    List<Vector3> Portal);

/// <summary>
/// A floor polygon as seen by the floor tree, sight tests and link solver.
/// Coordinates are model-local in Stage 1 and stored MSVT frame in Stage 2.
/// </summary>
public sealed class Pm4FloorNode
{
    /// <summary>Index of this floor in the owning floor list (also its MSUR index).</summary>
    public int Index { get; init; }

    /// <summary>Ordered polygon ring.</summary>
    public List<Vector3> Corners { get; init; } = [];

    /// <summary>Axis-aligned bounding box of <see cref="Corners"/>.</summary>
    public Vector3 Min { get; init; }

    /// <summary>Axis-aligned bounding box of <see cref="Corners"/>.</summary>
    public Vector3 Max { get; init; }

    /// <summary>Polygon frame normal.</summary>
    public Vector3 Normal { get; init; }

    /// <summary>Polygon frame distance (<c>n·p + d = 0</c>).</summary>
    public float PlaneD { get; init; }

    /// <summary>Polygon graph point (MSCN).</summary>
    public Vector3 GraphPoint { get; init; }

    /// <summary>MSUR surface class byte.</summary>
    public byte SurfaceClass { get; init; }

    /// <summary>Liquid surface height in the same frame as <see cref="Corners"/>, when submerged.</summary>
    public float? LiquidHeightLimit { get; init; }

    /// <summary>Originating WMO group index (0 for M2).</summary>
    public int GroupIndex { get; init; }

    /// <summary>Originating placement unique id.</summary>
    public uint UniqueId { get; init; }

    /// <summary>Provenance asset kind ("WMO" or "M2").</summary>
    public string AssetKind { get; init; } = string.Empty;

    /// <summary>Destructible building id; 0 when the floor does not belong to a building.</summary>
    public uint BuildingId { get; init; }

    /// <summary>Destructible building state for <see cref="IsSameState"/> / <see cref="IsOtherState"/>.</summary>
    public int BuildingState { get; init; }

    /// <summary>Upright inward edge planes, one per edge of <see cref="Corners"/>.</summary>
    public Pm4Plane[] EdgePlanes { get; init; } = [];

    /// <summary>Floor plane with the file's normal.</summary>
    public Pm4Plane FloorPlane { get; init; }

    /// <summary>Downward-facing clearance ceiling (2 yd above the floor, or 0.5 yd over liquid).</summary>
    public Pm4Plane CeilingPlane { get; init; }

    /// <summary>Outgoing links owned by this floor.</summary>
    public List<Pm4FloorLinkRecord> Links { get; } = [];

    /// <summary>True when the floor lies under a WMO liquid surface.</summary>
    public bool IsUnderLiquid => LiquidHeightLimit.HasValue;

    /// <summary>True when the floor belongs to a destructible building.</summary>
    public bool IsBuilding => BuildingId != 0;

    /// <summary>Building identity used by <see cref="Pm4TileSight.IsThere"/>.</summary>
    public (uint Id, int State) BuildingKey => (BuildingId, BuildingState);

    /// <summary>Titi's <c>IsSameState</c>: floors of different buildings, or of one state, agree.</summary>
    public bool IsSameState(Pm4FloorNode other)
        => BuildingId == 0 || other.BuildingId == 0
        || BuildingId != other.BuildingId
        || BuildingState == other.BuildingState;

    /// <summary>Titi's <c>IsOtherState</c>: two states of the same destructible building.</summary>
    public bool IsOtherState(Pm4FloorNode other)
        => BuildingId != 0 && BuildingId == other.BuildingId && BuildingState != other.BuildingState;

    /// <summary>True when this floor already owns an outgoing link to <paramref name="other"/>.</summary>
    public bool HasLinkTo(Pm4FloorNode other)
    {
        for (int i = 0; i < Links.Count; i++)
        {
            if (ReferenceEquals(Links[i].Target, other))
                return true;
        }

        return false;
    }

    /// <summary>
    /// Builds the 4-corner wall standing on edge <paramref name="edge"/>, <c>PATH_ROOM</c> tall
    /// (or ending <c>PATH_ROOM_OVER_LIQUID</c> above the liquid surface).
    /// </summary>
    public List<Vector3> GetWall(int edge)
    {
        Vector3 a = Corners[edge];
        Vector3 b = Corners[(edge + 1) % Corners.Count];
        float topA = IsUnderLiquid ? LiquidHeightLimit!.Value : a.Z + Pm4FloorLinker.RoomHeight;
        float topB = IsUnderLiquid ? LiquidHeightLimit!.Value : b.Z + Pm4FloorLinker.RoomHeight;
        return
        [
            b,
            new Vector3(b.X, b.Y, topB),
            new Vector3(a.X, a.Y, topA),
            a,
        ];
    }

    /// <summary>
    /// Computes the upright inward edge planes of a polygon ring.
    /// <c>raisedCornerFirst</c> matches Titi's <c>RAISED_CORNER_FIRST</c> (CCW floor rings);
    /// <c>false</c> matches <c>RAISED_CORNER_SECOND</c> (CW gap-front rectangles).
    /// </summary>
    public static Pm4Plane[] GetEdgePlanes(IReadOnlyList<Vector3> ring, bool raisedCornerFirst)
    {
        Pm4Plane[] planes = new Pm4Plane[ring.Count];
        for (int i = 0; i < ring.Count; i++)
        {
            Vector3 a = ring[i];
            Vector3 b = ring[(i + 1) % ring.Count];
            planes[i] = MakeEdgePlane(a, b, raisedCornerFirst);
        }

        return planes;
    }

    /// <summary>
    /// Plane of the three corners <c>a</c>, <c>b</c> and one of them raised 2 yd. The normal points
    /// <b>inward</b> (into the floor's room), matching Titi's <c>GetEdgePlanes</c>: the room clip
    /// keeps the front side, and the gap-front rectangle is built by moving <c>-normal</c>.
    /// </summary>
    public static Pm4Plane MakeEdgePlane(Vector3 a, Vector3 b, bool raisedCornerFirst)
    {
        Vector3 raised = (raisedCornerFirst ? a : b) + new Vector3(0f, 0f, Pm4FloorLinker.RoomHeight);
        Vector3 p0 = raisedCornerFirst ? raised : a;
        Vector3 p1 = raisedCornerFirst ? a : b;
        Vector3 p2 = raisedCornerFirst ? b : raised;
        Vector3 n = Vector3.Cross(p2 - p0, p1 - p0);
        n.Z = 0f;
        float len = MathF.Sqrt((n.X * n.X) + (n.Y * n.Y));
        if (len < 1e-8f)
            return default;

        n /= len;
        return new Pm4Plane(n, -Vector3.Dot(n, a));
    }

    /// <summary>Downward-facing clearance ceiling of a floor.</summary>
    public static Pm4Plane MakeCeiling(Vector3 normal, float planeD, float? liquidHeight)
    {
        if (liquidHeight.HasValue)
            return new Pm4Plane(-Vector3.UnitZ, liquidHeight.Value + Pm4FloorLinker.RoomHeightOverLiquid);

        float raisedD = planeD - (Pm4FloorLinker.RoomHeight * normal.Z);
        return new Pm4Plane(-normal, -raisedD);
    }
}

/// <summary>
/// 3D integer-cell AABB k-d tree over floor polygons, mirroring Titi's <c>CPathFloorTree</c>.
/// Splits lazily on the longest axis (ties: Y before Z before X) and caps every search at
/// <see cref="FindMax"/> = <see cref="Pm4TitiPlacementMath.SearchFindMax"/> (4096) floors.
/// </summary>
public sealed class Pm4FloorTree
{
    /// <summary>Search margin around a query box in yards (<c>FLOOR_SEARCH_MARGIN</c>).</summary>
    public const float FloorSearchMargin = 1.0f;

    /// <summary>Maximum floors returned by one <see cref="Find"/> (<c>FIND_MAX</c>).</summary>
    public const int FindMax = Pm4TitiPlacementMath.SearchFindMax;

    private const int SplitThreshold = 16;
    private const int MaxDepth = 16;
    private static readonly int[] s_axisOrder = [1, 2, 0];

    private readonly List<Pm4FloorNode> _entries = [];
    private readonly Node _root;
    private readonly int[] _stamps;
    private int _stamp;

    /// <summary>Creates a tree over <paramref name="floors"/>.</summary>
    public Pm4FloorTree(IReadOnlyList<Pm4FloorNode> floors)
    {
        ArgumentNullException.ThrowIfNull(floors);
        _entries = new List<Pm4FloorNode>(floors);
        _stamps = new int[_entries.Count];

        if (_entries.Count == 0)
        {
            _root = new Node(new Cells(0, 0, 0, 0, 0, 0));
            return;
        }

        Vector3 min = _entries[0].Min;
        Vector3 max = _entries[0].Max;
        for (int i = 1; i < _entries.Count; i++)
        {
            min = Vector3.Min(min, _entries[i].Min);
            max = Vector3.Max(max, _entries[i].Max);
        }

        Cells rootCells = GetCells(min, max);
        _root = new Node(rootCells);
        for (int i = 0; i < _entries.Count; i++)
            Insert(_root, rootCells, 0, i);
    }

    /// <summary>Number of floors indexed by this tree.</summary>
    public int Count => _entries.Count;

    /// <summary>
    /// Finds up to <see cref="FindMax"/> floors whose expanded cells overlap the query box.
    /// Returns <c>true</c> when the search was not truncated by the cap.
    /// </summary>
    public bool Find(Vector3 min, Vector3 max, List<Pm4FloorNode> results)
    {
        ArgumentNullException.ThrowIfNull(results);
        results.Clear();
        if (_entries.Count == 0)
            return true;

        _stamp++;
        if (_stamp == int.MaxValue)
        {
            Array.Clear(_stamps);
            _stamp = 1;
        }

        return FindNode(_root, GetCells(min, max), results);
    }

    /// <summary>Whole-yard integer cells expanded by <see cref="FloorSearchMargin"/>.</summary>
    public static Cells GetCells(Vector3 min, Vector3 max)
        => new(
            (int)(min.X - FloorSearchMargin), (int)(min.Y - FloorSearchMargin), (int)(min.Z - FloorSearchMargin),
            (int)(max.X + FloorSearchMargin), (int)(max.Y + FloorSearchMargin), (int)(max.Z + FloorSearchMargin));

    private bool FindNode(Node node, Cells query, List<Pm4FloorNode> results)
    {
        // The split plane alone is not enough: a query can sit entirely outside a child's cells
        // while still being on the child's side of the plane. Reject non-overlapping subtrees.
        if (!node.Cells.Overlaps(query))
            return true;

        if (node.Low is not null)
        {
            int axis = node.Axis;
            if (query.GetLow(axis) <= node.Middle && !FindNode(node.Low, query, results))
                return false;
            return query.GetHigh(axis) <= node.Middle || node.High is null || FindNode(node.High, query, results);
        }

        List<int> items = node.Items!;
        for (int i = 0; i < items.Count; i++)
        {
            int id = items[i];
            if (_stamps[id] == _stamp)
                continue;
            if (results.Count >= FindMax)
                return false;

            _stamps[id] = _stamp;
            results.Add(_entries[id]);
        }

        return true;
    }

    private void Insert(Node node, Cells cells, int depth, int index)
    {
        if (node.Low is not null)
        {
            Cells floorCells = GetCells(_entries[index].Min, _entries[index].Max);
            int axis = node.Axis;
            int splitMiddle = node.Middle;
            if (floorCells.GetLow(axis) <= splitMiddle)
                InsertBelow(node.Low!, cells, depth, index, axis, splitMiddle, low: true);
            if (floorCells.GetHigh(axis) > splitMiddle)
                InsertBelow(node.High!, cells, depth, index, axis, splitMiddle, low: false);
            return;
        }

        List<int> items = node.Items!;
        items.Add(index);
        if (items.Count > SplitThreshold && CanSplit(cells, depth, out int splitAxis, out int middle))
            SplitLeaf(node, splitAxis, middle, depth);
    }

    private void InsertBelow(Node child, Cells cells, int depth, int index, int axis, int middle, bool low)
    {
        // The low child owns [parentLow, middle]; the high child owns [middle + 1, parentHigh].
        // The split axis and middle come from the parent, not from the (possibly unsplit) child.
        cells = low ? cells.WithHigh(axis, middle) : cells.WithLow(axis, middle + 1);
        Insert(child, cells, depth + 1, index);
    }

    private static bool CanSplit(Cells cells, int depth, out int axis, out int middle)
    {
        axis = 0;
        middle = 0;
        if (depth >= MaxDepth)
            return false;

        int span = 0;
        for (int i = 0; i < 3; i++)
        {
            int candidate = s_axisOrder[i];
            int size = cells.GetHigh(candidate) - cells.GetLow(candidate);
            if (size > span)
            {
                span = size;
                axis = candidate;
            }
        }

        if (span <= 0)
            return false;

        middle = (cells.GetLow(axis) + cells.GetHigh(axis)) >> 1;
        return true;
    }

    private void SplitLeaf(Node node, int axis, int middle, int depth)
    {
        Cells b = node.Cells;
        Cells lowCells = b.WithHigh(axis, middle);
        Cells highCells = b.WithLow(axis, middle + 1);

        Node low = new(lowCells, axis, middle);
        Node high = new(highCells, axis, middle);
        List<int> items = node.Items!;
        node.Items = null;
        node.Low = low;
        node.High = high;

        int nextDepth = depth + 1;
        for (int i = 0; i < items.Count; i++)
        {
            int id = items[i];
            Cells floorCells = GetCells(_entries[id].Min, _entries[id].Max);
            if (floorCells.GetLow(axis) <= middle)
                Insert(low, lowCells, nextDepth, id);
            if (floorCells.GetHigh(axis) > middle)
                Insert(high, highCells, nextDepth, id);
        }
    }

    /// <summary>Integer cell bounds along X, Y, Z.</summary>
    public readonly record struct Cells(
        int LowX, int LowY, int LowZ,
        int HighX, int HighY, int HighZ)
    {
        public int GetLow(int axis) => axis switch { 0 => LowX, 1 => LowY, _ => LowZ };
        public int GetHigh(int axis) => axis switch { 0 => HighX, 1 => HighY, _ => HighZ };

        /// <summary>True when this cell box intersects <paramref name="other"/> on every axis.</summary>
        public bool Overlaps(Cells other)
            => LowX <= other.HighX && HighX >= other.LowX
            && LowY <= other.HighY && HighY >= other.LowY
            && LowZ <= other.HighZ && HighZ >= other.LowZ;

        public Cells WithLow(int axis, int value) => axis switch
        {
            0 => this with { LowX = value },
            1 => this with { LowY = value },
            _ => this with { LowZ = value },
        };

        public Cells WithHigh(int axis, int value) => axis switch
        {
            0 => this with { HighX = value },
            1 => this with { HighY = value },
            _ => this with { HighZ = value },
        };
    }

    private sealed class Node
    {
        public Cells Cells { get; }
        public int Axis { get; }
        public int Middle { get; }
        public Node? Low { get; set; }
        public Node? High { get; set; }
        public List<int>? Items { get; set; }

        public Node(Cells cells)
        {
            Cells = cells;
            Items = [];
        }

        public Node(Cells cells, int axis, int middle)
        {
            Cells = cells;
            Axis = axis;
            Middle = middle;
            Items = [];
        }
    }
}
