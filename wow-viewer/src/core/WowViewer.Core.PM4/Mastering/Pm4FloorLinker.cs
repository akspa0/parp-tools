using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// Cohesive result of solving floor adjacency and portal pools for one tile or one WMO.
/// </summary>
public sealed record Pm4FloorLinkResult(
    IReadOnlyList<Pm4GenerationMslk> Mslk,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Mscn,
    IReadOnlyList<int> MslkStartPerPoly,
    IReadOnlyList<byte> MslkCountPerPoly);

/// <summary>
/// Portals a floor has accepted so far, used to reject later gap links whose middle is already
/// covered. Mirrors Titi's <c>CPathPortalCover</c>.
/// </summary>
public sealed class CPathPortalCover
{
    /// <summary>Maximum distance of a portal middle from the portal's edge plane (<c>LINK_COVER_DISTANCE</c>).</summary>
    public const float LinkCoverDistance = 0.05f;

    /// <summary>Allowed outward cross-product slack on a portal side (<c>LINK_COVER_TOLERANCE</c>).</summary>
    public const float LinkCoverTolerance = 0.01f;

    private readonly List<Portal> _portals = [];
    private readonly List<Side> _sides = [];

    /// <summary>Clears all recorded portals.</summary>
    public void Clear()
    {
        _portals.Clear();
        _sides.Clear();
    }

    /// <summary>Records a portal belonging to <paramref name="plane"/> that leads to <paramref name="target"/>.</summary>
    public void Add(IReadOnlyList<Vector3> portal, Pm4Plane plane, Pm4FloorNode target)
    {
        if (portal.Count < 3)
            return;

        bool isAlongX = MathF.Abs(plane.Normal.X) < MathF.Abs(plane.Normal.Y);
        int firstSide = _sides.Count;
        float turn = 0f;
        float u0 = GetU(portal[0], isAlongX);
        float z0 = portal[0].Z;

        for (int i = 0; i < portal.Count; i++)
        {
            Vector3 p = portal[i];
            Vector3 q = portal[(i + 1) % portal.Count];
            float u = GetU(p, isAlongX);
            float z = p.Z;
            float du = GetU(q, isAlongX) - u;
            float dz = q.Z - z;
            _sides.Add(new Side(u, z, du, dz));
            turn += ((u - u0) * dz) - ((z - z0) * du);
        }

        _portals.Add(new Portal(plane, target, isAlongX, turn >= 0f ? 1f : -1f, firstSide, portal.Count));
    }

    /// <summary>True when <paramref name="middle"/> lies inside any eligible recorded portal.</summary>
    public bool IsCovered(Vector3 middle, Pm4FloorNode from, Pm4FloorNode to)
    {
        bool isSameState = from.IsSameState(to);
        for (int i = 0; i < _portals.Count; i++)
        {
            Portal portal = _portals[i];
            if (!(MathF.Abs(portal.Plane.Distance(middle)) < LinkCoverDistance)
                || (isSameState && !portal.Target.IsSameState(from)))
                continue;

            float u = GetU(middle, portal.IsAlongX);
            int inside = 0;
            for (; inside < portal.SideCount; inside++)
            {
                Side side = _sides[portal.FirstSide + inside];
                float cross = (side.Du * (middle.Z - side.Z)) - (side.Dz * (u - side.U));
                if (!(portal.Sign * cross >= -LinkCoverTolerance))
                    break;
            }

            if (inside == portal.SideCount)
                return true;
        }

        return false;
    }

    private static float GetU(Vector3 p, bool isAlongX) => isAlongX ? p.X : p.Y;

    private readonly record struct Side(float U, float Z, float Du, float Dz);

    private readonly record struct Portal(
        Pm4Plane Plane,
        Pm4FloorNode Target,
        bool IsAlongX,
        float Sign,
        int FirstSide,
        int SideCount);
}

/// <summary>
/// Titi-faithful three-pass floor linker: shared edges, then collinear portals, then gap portals,
/// with <see cref="CPathPortalCover"/>, 16-yard sight occlusion, an <c>int</c> link cap inside
/// every inner candidate loop, and <see cref="DropOneWayLinks"/> symmetry enforcement.
/// </summary>
public static class Pm4FloorLinker
{
    /// <summary>Free height over a floor (<c>PATH_ROOM</c>).</summary>
    public const float RoomHeight = 2.0f;

    /// <summary>Free height over a liquid surface (<c>PATH_ROOM_OVER_LIQUID</c>).</summary>
    public const float RoomHeightOverLiquid = 0.5f;

    /// <summary>Collinear edge distance tolerance (<c>LINK_COLLINEAR_DISTANCE</c>).</summary>
    public const float LinkCollinearDistance = 0.1f;

    /// <summary>Maximum gap in front of an edge (<c>LINK_MAX_GAP</c>).</summary>
    public const float LinkMaxGap = 1.0f;

    /// <summary>Length of the perpendicular line projecting a gap portal onto the edge plane.</summary>
    public const float LinkLineLength = 10.0f;

    /// <summary>Margin on candidate floor boxes against rounding.</summary>
    public const float LinkBoxMargin = 0.05f;

    /// <summary>On-plane tolerance for portal clipping (<c>CLIP_EPSILON</c>).</summary>
    public const float ClipEpsilon = 0.01f;

    /// <summary>Step height threshold for MSLK flag <c>0x08</c> (<c>LINK_STEP_HEIGHT</c>).</summary>
    public const float LinkStepHeight = 2f / 3f;

    /// <summary>
    /// Maximum outgoing links per floor. Kept as an <c>int</c> bound inside the inner candidate
    /// loops so dense multi-story floors cannot wrap the byte <c>MSUR.AttributeMask</c> or explode.
    /// </summary>
    public const int MaxLinksPerFloor = 250;

    private const byte LinkSharedEdge = 0x01;
    private const byte LinkCollinear = 0x02;
    private const byte LinkGap = 0x04;
    private const byte LinkStepBit = 0x08;
    private const byte LinkBuilding = 0x10;

    /// <summary>
    /// Solves all links for <paramref name="floors"/> using <paramref name="tree"/> for candidate
    /// lookup and <paramref name="sight"/> for line-of-sight occlusion.
    /// </summary>
    public static Pm4FloorLinkResult MakeLinks(
        IReadOnlyList<Pm4FloorNode> floors,
        Pm4FloorTree tree,
        Pm4TileSight sight,
        uint targetTileId)
    {
        ArgumentNullException.ThrowIfNull(floors);
        ArgumentNullException.ThrowIfNull(tree);
        ArgumentNullException.ThrowIfNull(sight);

        Solver solver = new(floors, tree, sight, targetTileId);
        return solver.Run();
    }

    private sealed class Solver
    {
        private readonly IReadOnlyList<Pm4FloorNode> _floors;
        private readonly Pm4FloorTree _tree;
        private readonly Pm4TileSight _sight;
        private readonly uint _targetTileId;
        private readonly CPathPortalCover _cover = new();
        private readonly Pm4VertexPool _portalPool = new();
        private readonly List<Pm4FloorNode> _near = [];
        private readonly List<Pm4FloorNode> _atEdge = [];
        private readonly List<Pm4Plane> _front = [];
        private readonly List<Vector3> _portal = [];
        private readonly List<Vector3> _clipped = [];
        private readonly List<Pm4GenerationMslk> _mslk;
        private readonly List<Vector3> _mspv = [];
        private readonly List<uint> _mspi = [];
        private readonly List<Vector3> _mscn;
        private readonly List<int> _mslkStartPerPoly;
        private readonly List<byte> _mslkCountPerPoly;
        private readonly Dictionary<(int A, int B), uint> _pairConnIds = [];

        public Solver(
            IReadOnlyList<Pm4FloorNode> floors,
            Pm4FloorTree tree,
            Pm4TileSight sight,
            uint targetTileId)
        {
            _floors = floors;
            _tree = tree;
            _sight = sight;
            _targetTileId = targetTileId;
            _mslk = new List<Pm4GenerationMslk>(floors.Count * 4);
            _mscn = new List<Vector3>(floors.Count + 64);
            _mslkStartPerPoly = new List<int>(floors.Count);
            _mslkCountPerPoly = new List<byte>(floors.Count);

            // First len(MSUR) MSCN entries are the polygon graph points.
            for (int i = 0; i < floors.Count; i++)
                _mscn.Add(floors[i].GraphPoint);
        }

        public Pm4FloorLinkResult Run()
        {
            for (int i = 0; i < _floors.Count; i++)
                LinkFloor(_floors[i]);

            DropOneWayLinks();
            EmitLinks();
            return new Pm4FloorLinkResult(
                _mslk, _mspv, _mspi, _mscn, _mslkStartPerPoly, _mslkCountPerPoly);
        }

        private void LinkFloor(Pm4FloorNode from)
        {
            int count = from.Corners.Count;
            bool[] isShared = new bool[count];
            _tree.Find(from.Min, from.Max, _near);
            _cover.Clear();

            for (int i = _near.Count - 1; i >= 0; i--)
            {
                if (ReferenceEquals(_near[i], from))
                    _near.RemoveAt(i);
            }

            // Pass 1: shared edges first; their openings cover later portals.
            for (int edge = 0; edge < count; edge++)
            {
                Pm4Plane plane = from.EdgePlanes[edge];
                if (!plane.IsValid)
                    continue;

                FindFloorsAtEdge(plane);
                isShared[edge] = LinkSharedEdge(from, edge);

                if (isShared[edge])
                {
                    Vector3 a = from.Corners[edge];
                    Vector3 b = from.Corners[(edge + 1) % count];
                    _portal.Clear();
                    _portal.Add(a);
                    _portal.Add(b);
                    _portal.Add(new Vector3(b.X, b.Y, b.Z + RoomHeight));
                    _portal.Add(new Vector3(a.X, a.Y, a.Z + RoomHeight));
                    _cover.Add(_portal, plane, from); // to a floor of the same state
                }
            }

            // Floors with a shared edge take no other link.
            for (int i = _near.Count - 1; i >= 0; i--)
            {
                if (from.HasLinkTo(_near[i]))
                    _near.RemoveAt(i);
            }

            // Pass 2: collinear edges, then pass 3: links over a gap.
            for (int gap = 0; gap < 2; gap++)
            {
                for (int edge = 0; edge < count; edge++)
                {
                    Pm4Plane plane = from.EdgePlanes[edge];
                    if (!plane.IsValid || isShared[edge])
                        continue;

                    FindFloorsAtEdge(plane);
                    if (gap == 0)
                        LinkCollinearEdges(from, edge);
                    else
                        LinkOverGap(from, edge);
                }
            }
        }

        private void FindFloorsAtEdge(Pm4Plane plane)
        {
            _atEdge.Clear();
            for (int i = 0; i < _near.Count; i++)
            {
                Pm4FloorNode to = _near[i];
                Vector3 middle = new((to.Min.X + to.Max.X) * 0.5f, (to.Min.Y + to.Max.Y) * 0.5f, 0f);
                float reach = (MathF.Abs(plane.Normal.X) * (to.Max.X - to.Min.X) * 0.5f)
                    + (MathF.Abs(plane.Normal.Y) * (to.Max.Y - to.Min.Y) * 0.5f)
                    + LinkBoxMargin;
                float distance = plane.Distance(middle);
                if (distance - reach <= LinkCollinearDistance && distance + reach >= -LinkMaxGap)
                    _atEdge.Add(to);
            }
        }

        private bool LinkSharedEdge(Pm4FloorNode from, int edge)
        {
            Vector3 a = from.Corners[edge];
            Vector3 b = from.Corners[(edge + 1) % from.Corners.Count];

            for (int i = 0; i < _atEdge.Count && from.Links.Count < MaxLinksPerFloor; i++)
            {
                Pm4FloorNode to = _atEdge[i];
                if (!from.IsSameState(to))
                    continue;

                int otherCount = to.Corners.Count;
                for (int j = 0; j < otherCount; j++)
                {
                    if (!to.EdgePlanes[j].IsValid)
                        continue;
                    if (IsNearVertex(to.Corners[j], b, Pm4VertexPool.VertexMergeDistance)
                        && IsNearVertex(to.Corners[(j + 1) % otherCount], a, Pm4VertexPool.VertexMergeDistance))
                    {
                        // Two floors have one link, also when they share two edges.
                        if (!from.HasLinkTo(to))
                            AddLink(from, edge, to, Pm4FloorLinker.LinkSharedEdge, []);
                        return true;
                    }
                }
            }

            return false;
        }

        private void LinkCollinearEdges(Pm4FloorNode from, int edge)
        {
            Pm4Plane plane = from.EdgePlanes[edge];
            for (int i = 0; i < _atEdge.Count && from.Links.Count < MaxLinksPerFloor; i++)
            {
                Pm4FloorNode to = _atEdge[i];
                if (from.HasLinkTo(to))
                    continue;

                // Largest portal first; of equal ones the first edge's.
                List<List<Vector3>> portals = [];
                List<float> areas = [];
                for (int j = 0; j < to.EdgePlanes.Length; j++)
                {
                    Pm4Plane other = to.EdgePlanes[j];
                    if (!other.IsValid
                        || !((plane.Normal.X * other.Normal.X) + (plane.Normal.Y * other.Normal.Y) <= 1e-6f)
                        || !GetCollinearPortal(from, edge, to, j))
                        continue;

                    float area = PolygonArea3D(_portal);
                    int place = portals.Count;
                    portals.Add([]);
                    areas.Add(0f);
                    for (; place > 0 && areas[place - 1] < area; place--)
                    {
                        portals[place] = portals[place - 1];
                        areas[place] = areas[place - 1];
                    }

                    portals[place] = [.. _portal];
                    areas[place] = area;
                }

                for (int j = 0; j < portals.Count && from.Links.Count < MaxLinksPerFloor; j++)
                {
                    _portal.Clear();
                    _portal.AddRange(portals[j]);
                    if (TryPortal(from, edge, to, Pm4FloorLinker.LinkCollinear))
                        break;
                }
            }
        }

        private void LinkOverGap(Pm4FloorNode from, int edge)
        {
            Pm4Plane plane = from.EdgePlanes[edge];
            bool hasFront = false;

            for (int i = 0; i < _atEdge.Count && from.Links.Count < MaxLinksPerFloor; i++)
            {
                Pm4FloorNode to = _atEdge[i];
                if (from.HasLinkTo(to) || from.IsOtherState(to))
                    continue;

                int opposed = -1;
                float least = 0f;
                for (int j = 0; j < to.EdgePlanes.Length; j++)
                {
                    Pm4Plane other = to.EdgePlanes[j];
                    float dot = (plane.Normal.X * other.Normal.X) + (plane.Normal.Y * other.Normal.Y);
                    if (other.IsValid && dot < least)
                    {
                        least = dot;
                        opposed = j;
                    }
                }

                if (!(least < 0f) || opposed < 0)
                    continue;

                if (!hasFront)
                {
                    GetFrontPlanes(from, edge);
                    hasFront = true;
                }

                if (GetGapPortal(from, edge, to, opposed))
                    TryPortal(from, edge, to, Pm4FloorLinker.LinkGap);
            }
        }

        private bool GetCollinearPortal(Pm4FloorNode from, int edge, Pm4FloorNode to, int toEdge)
        {
            Pm4Plane plane = from.EdgePlanes[edge];
            IReadOnlyList<Vector3> other = to.Corners;
            if (!IsOnPlane(plane, other[toEdge]) || !IsOnPlane(plane, other[(toEdge + 1) % other.Count]))
                return false;

            int count = from.EdgePlanes.Length;
            Pm4Plane previous = from.EdgePlanes[edge > 0 ? edge - 1 : count - 1];
            Pm4Plane next = from.EdgePlanes[(edge + 1) % count];
            _portal.Clear();
            _portal.AddRange(to.GetWall(toEdge));

            if ((previous.IsValid && !ClipPortal(previous))
                || (next.IsValid && !ClipPortal(next))
                || !ClipPortalToRoom(from))
                return false;

            // The clip rounds the corners anew: they have to be on the plane, too.
            for (int i = 0; i < _portal.Count; i++)
            {
                if (!IsOnPlane(plane, _portal[i]))
                    return false;
            }

            return true;
        }

        private void GetFrontPlanes(Pm4FloorNode from, int edge)
        {
            Vector3 a = from.Corners[edge];
            Vector3 b = from.Corners[(edge + 1) % from.Corners.Count];
            Pm4Plane plane = from.EdgePlanes[edge];
            float x = plane.Normal.X * LinkMaxGap;
            float y = plane.Normal.Y * LinkMaxGap;
            List<Vector3> rectangle =
            [
                a,
                b,
                new Vector3(b.X - x, b.Y - y, b.Z),
                new Vector3(a.X - x, a.Y - y, a.Z),
            ];
            _front.Clear();
            _front.AddRange(Pm4FloorNode.GetEdgePlanes(rectangle, raisedCornerFirst: false));
        }

        private bool GetGapPortal(Pm4FloorNode from, int edge, Pm4FloorNode to, int toEdge)
        {
            Pm4Plane plane = from.EdgePlanes[edge];
            _portal.Clear();
            _portal.AddRange(to.GetWall(toEdge));

            for (int i = 0; i < _front.Count; i++)
            {
                if (_front[i].IsValid && !ClipPortal(_front[i]))
                    return false;
            }

            if (!ClipPortalToRoom(from))
                return false;

            // Project onto the edge plane along a 10-yard perpendicular line.
            for (int i = 0; i < _portal.Count; i++)
            {
                Vector3 p = _portal[i];
                Vector3 end = new(
                    p.X + (plane.Normal.X * LinkLineLength),
                    p.Y + (plane.Normal.Y * LinkLineLength),
                    p.Z);
                Vector3 crossing = GetCrossing(p, plane.Distance(p), end, plane.Distance(end));
                _portal[i] = new Vector3(crossing.X, crossing.Y, p.Z);
            }

            return true;
        }

        private bool ClipPortal(Pm4Plane plane)
        {
            int count = _portal.Count;
            if (count == 0)
                return false;

            float[] distances = new float[count];
            bool front = false;
            bool behind = false;
            for (int i = 0; i < count; i++)
            {
                float distance = plane.Distance(_portal[i]);
                if (distance < ClipEpsilon && distance > -ClipEpsilon)
                    distance = 0f;
                distances[i] = distance;
                front |= distance > 0f;
                behind |= distance < 0f;
            }

            // Titi's ClipPortal: a wall wholly in front of (or on) the plane stays whole; a wall
            // wholly behind it is dropped. Only a wall that straddles the plane is clipped.
            if (!behind || !front)
                return !behind;

            _clipped.Clear();
            for (int i = 0; i < count; i++)
            {
                int previous = i > 0 ? i - 1 : count - 1;
                if ((distances[i] > 0f && distances[previous] < 0f)
                    || (distances[i] < 0f && distances[previous] > 0f))
                {
                    _clipped.Add(GetCrossing(_portal[i], distances[i], _portal[previous], distances[previous]));
                }

                if (distances[i] >= 0f)
                    _clipped.Add(_portal[i]);
            }

            _portal.Clear();
            _portal.AddRange(_clipped);
            return true;
        }

        private bool ClipPortalToRoom(Pm4FloorNode from)
            => ClipPortal(from.FloorPlane)
            && ClipPortal(from.CeilingPlane)
            && _portal.Count >= 4;

        private bool TryPortal(Pm4FloorNode from, int edge, Pm4FloorNode to, byte kind)
        {
            Vector3 middle = GetPortalMiddle(_portal);
            if (kind == LinkGap && _cover.IsCovered(middle, from, to))
                return false;

            _sight.SetFloors(from, to);
            Vector3 eyeFrom = from.GraphPoint + new Vector3(0f, 0f, Pm4TileSight.LinkEyeHeight);
            if (_sight.IsBlocked(eyeFrom, middle))
                return false;
            Vector3 eyeTo = to.GraphPoint + new Vector3(0f, 0f, Pm4TileSight.LinkEyeHeight);
            if (_sight.IsBlocked(eyeTo, middle))
                return false;

            _cover.Add(_portal, from.EdgePlanes[edge], to);
            byte flags = (byte)(kind | (IsStep(from, _portal) ? Pm4FloorLinker.LinkStepBit : 0));
            AddLink(from, edge, to, flags, [.. _portal]);
            return true;
        }

        private void AddLink(Pm4FloorNode from, int edge, Pm4FloorNode to, byte flags, List<Vector3> portal)
        {
            if (from.IsBuilding && to.IsBuilding)
                flags |= Pm4FloorLinker.LinkBuilding;
            from.Links.Add(new Pm4FloorLinkRecord(flags, (byte)edge, to, portal));
        }

        /// <summary>
        /// Removes every link without a reciprocal, in one pass so a removed link cannot cascade
        /// into removing its counterpart. Mirrors Titi's <c>DropOneWayLinks</c> + <c>DropDeadLinks</c>.
        /// </summary>
        private void DropOneWayLinks()
        {
            HashSet<Pm4FloorLinkRecord> dead = [];
            for (int i = 0; i < _floors.Count; i++)
            {
                Pm4FloorNode floor = _floors[i];
                for (int j = 0; j < floor.Links.Count; j++)
                {
                    Pm4FloorLinkRecord link = floor.Links[j];
                    if (!link.Target.HasLinkTo(floor))
                        dead.Add(link);
                }
            }

            if (dead.Count == 0)
                return;

            for (int i = 0; i < _floors.Count; i++)
            {
                List<Pm4FloorLinkRecord> links = _floors[i].Links;
                for (int j = links.Count - 1; j >= 0; j--)
                {
                    if (dead.Contains(links[j]))
                        links.RemoveAt(j);
                }
            }
        }

        private void EmitLinks()
        {
            for (int i = 0; i < _floors.Count; i++)
            {
                Pm4FloorNode from = _floors[i];
                int start = _mslk.Count;
                int count = Math.Min(from.Links.Count, MaxLinksPerFloor);
                for (int k = 0; k < count; k++)
                {
                    Pm4FloorLinkRecord link = from.Links[k];
                    int j = link.Target.Index;
                    (int, int) key = i < j ? (i, j) : (j, i);
                    if (!_pairConnIds.TryGetValue(key, out uint connId))
                    {
                        connId = (uint)(_mscn.Count - _floors.Count);
                        _pairConnIds[key] = connId;
                        _mscn.Add(GetLinkPoint(from, link));
                    }

                    int mspiFirst = -1;
                    byte mspiCount = 0;
                    if (link.Portal.Count > 0)
                    {
                        mspiFirst = _mspi.Count;
                        for (int pv = 0; pv < link.Portal.Count; pv++)
                            _mspi.Add(_portalPool.GetOrAdd(link.Portal[pv], _mspv));
                        mspiCount = (byte)Math.Min(link.Portal.Count, byte.MaxValue);
                    }

                    _mslk.Add(new Pm4GenerationMslk(
                        TypeFlags: link.Flags,
                        Subtype: link.Edge,
                        Padding: 0,
                        GroupObjectId: connId,
                        MspiFirstIndex: mspiFirst,
                        MspiIndexCount: mspiCount,
                        LinkId: _targetTileId,
                        RefIndex: (ushort)j,
                        SystemFlag: 0x8000));
                }

                _mslkStartPerPoly.Add(start);
                _mslkCountPerPoly.Add((byte)count);
            }
        }

        private static Vector3 GetLinkPoint(Pm4FloorNode floor, Pm4FloorLinkRecord link)
        {
            if (link.Portal.Count == 0)
            {
                Vector3 a = floor.Corners[link.Edge];
                Vector3 b = floor.Corners[(link.Edge + 1) % floor.Corners.Count];
                Vector3 point = (a + b) * 0.5f;
                if (floor.IsUnderLiquid)
                    point.Z = (point.Z + floor.LiquidHeightLimit!.Value) * 0.5f;
                return point;
            }

            Vector3 sum = Vector3.Zero;
            for (int i = 0; i < link.Portal.Count; i++)
                sum += link.Portal[i];
            Vector3 middle = sum / link.Portal.Count;
            if (!floor.IsUnderLiquid)
                middle.Z = floor.FloorPlane.HeightAt(middle.X, middle.Y);
            return middle;
        }

        private static Vector3 GetPortalMiddle(IReadOnlyList<Vector3> portal)
        {
            Vector3 sum = Vector3.Zero;
            for (int i = portal.Count; i > 0; i--)
                sum += portal[i - 1];
            return sum / portal.Count;
        }

        private static bool IsStep(Pm4FloorNode from, IReadOnlyList<Vector3> portal)
        {
            int level = 0;
            for (int i = 0; i < portal.Count; i++)
            {
                Vector3 p = portal[i];
                if (MathF.Abs(p.Z - from.FloorPlane.HeightAt(p.X, p.Y)) <= LinkStepHeight)
                    level++;
            }

            return level < 2;
        }

        private static bool IsOnPlane(Pm4Plane plane, Vector3 p)
            => MathF.Abs(plane.Distance(p)) < LinkCollinearDistance;

        private static bool IsNearVertex(Vector3 a, Vector3 b, float tol)
            => MathF.Abs(a.X - b.X) <= tol
            && MathF.Abs(a.Y - b.Y) <= tol
            && MathF.Abs(a.Z - b.Z) <= tol;

        private static Vector3 GetCrossing(Vector3 p, float sp, Vector3 q, float sq)
        {
            float denom = sp - sq;
            float t = MathF.Abs(denom) > 1e-12f ? sp / denom : 0f;
            return p + ((q - p) * t);
        }

        private static float PolygonArea3D(IReadOnlyList<Vector3> ring)
        {
            if (ring.Count < 3)
                return 0f;
            float area = 0f;
            Vector3 a = ring[0];
            for (int i = 1; i < ring.Count - 1; i++)
                area += 0.5f * Vector3.Cross(ring[i] - a, ring[i + 1] - a).Length();
            return area;
        }
    }
}
