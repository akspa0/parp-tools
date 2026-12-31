using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>Integer axis-aligned box used by <see cref="LazyKdTree"/>.</summary>
internal readonly record struct KdBox(int MinX, int MinY, int MinZ, int MaxX, int MaxY, int MaxZ)
{
    public bool Overlaps(KdBox o)
        => MinX <= o.MaxX && MaxX >= o.MinX
        && MinY <= o.MaxY && MaxY >= o.MinY
        && MinZ <= o.MaxZ && MaxZ >= o.MinZ;
}

/// <summary>
/// Lazy-splitting k-d tree replacing the eager <c>2^16</c>-node allocation in Stage-1/Stage-2
/// floor clearance cutting. Splits a leaf only when it exceeds <see cref="SplitThreshold"/> items
/// and depth/span allow subdivision, cutting memory and allocation time by orders of magnitude on
/// large raid WMOs while preserving exact <see cref="Pm4TitiPlacementMath.SearchFindMax"/> results.
/// </summary>
internal sealed class LazyKdTree
{
    private const int SplitThreshold = 16;

    private readonly Node _root;
    private readonly int _maxDepth;
    private readonly int _leafSizeLimit;
    private readonly KdBox[] _itemBoxes;

    public LazyKdTree(KdBox rootBox, int maxDepth, int leafSizeLimit, int maxItems)
    {
        _root = new Node(rootBox);
        _maxDepth = maxDepth;
        _leafSizeLimit = leafSizeLimit;
        _itemBoxes = new KdBox[maxItems];
    }

    public void Insert(KdBox box, int itemIndex)
    {
        _itemBoxes[itemIndex] = box;
        InsertInto(_root, box, itemIndex, 0);
    }

    public void Query(KdBox query, int[] visitStamp, int stamp, List<int> results, int maxResults)
    {
        if (maxResults <= 0 || !_root.Box.Overlaps(query))
            return;

        QueryNode(_root, query, visitStamp, stamp, results, maxResults);
    }

    private void InsertInto(Node node, KdBox box, int itemIndex, int depth)
    {
        if (!node.Box.Overlaps(box))
            return;

        if (node.IsLeaf)
        {
            List<int> items = node.Items!;
            items.Add(itemIndex);
            if (items.Count > SplitThreshold && CanSplit(node.Box, depth, out int axis, out int mid))
            {
                SplitLeaf(node, axis, mid, depth);
            }
            return;
        }

        InsertInto(node.Low!, box, itemIndex, depth + 1);
        InsertInto(node.High!, box, itemIndex, depth + 1);
    }

    private bool CanSplit(KdBox box, int depth, out int axis, out int mid)
    {
        axis = 0;
        mid = 0;
        if (depth >= _maxDepth)
            return false;

        int dx = box.MaxX - box.MinX;
        int dy = box.MaxY - box.MinY;
        int dz = box.MaxZ - box.MinZ;

        if (_leafSizeLimit > 0 && dx <= _leafSizeLimit && dy <= _leafSizeLimit && dz <= _leafSizeLimit)
            return false;
        if (dx <= 0 && dy <= 0 && dz <= 0)
            return false;

        // Longest axis (ties: y / s1 before height / z before x / s0).
        int span = dx;
        if (dy >= span) { axis = 1; span = dy; }
        if (dz > span) { axis = 2; }

        if (axis == 1 && dy > 0) { mid = box.MinY + (dy >> 1); return true; }
        if (axis == 2 && dz > 0) { mid = box.MinZ + (dz >> 1); return true; }
        if (dx > 0) { axis = 0; mid = box.MinX + (dx >> 1); return true; }
        return false;
    }

    private void SplitLeaf(Node node, int axis, int mid, int depth)
    {
        KdBox b = node.Box;
        KdBox lowBox, highBox;
        if (axis == 1)
        {
            lowBox = b with { MaxY = mid };
            highBox = b with { MinY = mid + 1 };
        }
        else if (axis == 2)
        {
            lowBox = b with { MaxZ = mid };
            highBox = b with { MinZ = mid + 1 };
        }
        else
        {
            lowBox = b with { MaxX = mid };
            highBox = b with { MinX = mid + 1 };
        }

        Node low = new(lowBox);
        Node high = new(highBox);
        List<int> items = node.Items!;
        node.Items = null;
        node.Low = low;
        node.High = high;

        int nextDepth = depth + 1;
        for (int i = 0; i < items.Count; i++)
        {
            int idx = items[i];
            KdBox ib = _itemBoxes[idx];
            if (lowBox.Overlaps(ib))
                low.Items!.Add(idx);
            if (highBox.Overlaps(ib))
                high.Items!.Add(idx);
        }

        // Guard against infinite splitting when identical boxes all overlap both children.
        if (low.Items!.Count < items.Count && low.Items.Count > SplitThreshold && CanSplit(lowBox, nextDepth, out int la, out int lm))
            SplitLeaf(low, la, lm, nextDepth);
        if (high.Items!.Count < items.Count && high.Items.Count > SplitThreshold && CanSplit(highBox, nextDepth, out int ha, out int hm))
            SplitLeaf(high, ha, hm, nextDepth);
    }

    private static void QueryNode(Node node, KdBox query, int[] visitStamp, int stamp, List<int> results, int maxResults)
    {
        if (results.Count >= maxResults || !node.Box.Overlaps(query))
            return;

        if (node.IsLeaf)
        {
            List<int> items = node.Items!;
            for (int i = 0; i < items.Count; i++)
            {
                int id = items[i];
                if (visitStamp[id] != stamp)
                {
                    visitStamp[id] = stamp;
                    results.Add(id);
                    if (results.Count >= maxResults)
                        return;
                }
            }
            return;
        }

        QueryNode(node.Low!, query, visitStamp, stamp, results, maxResults);
        QueryNode(node.High!, query, visitStamp, stamp, results, maxResults);
    }

    private sealed class Node(KdBox box)
    {
        public KdBox Box { get; } = box;
        public Node? Low { get; set; }
        public Node? High { get; set; }
        public List<int>? Items { get; set; } = [];
        public bool IsLeaf => Low is null && High is null;
    }
}

/// <summary>
/// 2D XY spatial hash grid accelerating coplanar polygon merging and adjacency/portal construction
/// from O(N²) to near-linear time. Polygons spanning too many grid cells are placed in an overflow
/// list so giant ground slabs never flood the hash table.
/// </summary>
internal sealed class SpatialPolyGrid2D
{
    private const int MaxCellsPerPoly = 128;

    // Giant slabs (whole-tile floors) exceed MaxCellsPerPoly in the fine grid. They used to go
    // into one flat overflow list that every query scanned, which is O(N x overflow) on a dense
    // raid tile. They now go into a coarse 32-yd grid so a query only scans nearby slabs.
    private const float OverflowCellSize = 32f;

    private readonly float _invCellSize;
    private readonly float _invOverflowCellSize;
    private readonly Dictionary<long, List<int>> _cells;
    private readonly Dictionary<long, List<int>> _overflowCells;

    public SpatialPolyGrid2D(float cellSize = 4.0f, int initialCapacity = 64)
    {
        _invCellSize = 1f / MathF.Max(cellSize, 0.25f);
        _invOverflowCellSize = 1f / OverflowCellSize;
        _cells = new Dictionary<long, List<int>>(Math.Max(16, initialCapacity));
        _overflowCells = new Dictionary<long, List<int>>(Math.Max(16, initialCapacity / 8));
    }

    public void Insert(int polyIndex, Vector3 min, Vector3 max, float pad)
    {
        int x0 = (int)MathF.Floor((min.X - pad) * _invCellSize);
        int x1 = (int)MathF.Floor((max.X + pad) * _invCellSize);
        int y0 = (int)MathF.Floor((min.Y - pad) * _invCellSize);
        int y1 = (int)MathF.Floor((max.Y + pad) * _invCellSize);

        long span = (long)(x1 - x0 + 1) * (long)(y1 - y0 + 1);
        if (span > MaxCellsPerPoly)
        {
            InsertOverflow(polyIndex, min, max, pad);
            return;
        }

        for (int cy = y0; cy <= y1; cy++)
        {
            for (int cx = x0; cx <= x1; cx++)
            {
                long key = PackKey(cx, cy);
                if (!_cells.TryGetValue(key, out List<int>? bucket))
                {
                    bucket = new List<int>(4);
                    _cells[key] = bucket;
                }
                bucket.Add(polyIndex);
            }
        }
    }

    public void InsertExpandedIfChanged(int polyIndex, Vector3 oldMin, Vector3 oldMax, Vector3 newMin, Vector3 newMax, float pad)
    {
        int ox0 = (int)MathF.Floor((oldMin.X - pad) * _invCellSize);
        int ox1 = (int)MathF.Floor((oldMax.X + pad) * _invCellSize);
        int oy0 = (int)MathF.Floor((oldMin.Y - pad) * _invCellSize);
        int oy1 = (int)MathF.Floor((oldMax.Y + pad) * _invCellSize);

        int nx0 = (int)MathF.Floor((newMin.X - pad) * _invCellSize);
        int nx1 = (int)MathF.Floor((newMax.X + pad) * _invCellSize);
        int ny0 = (int)MathF.Floor((newMin.Y - pad) * _invCellSize);
        int ny1 = (int)MathF.Floor((newMax.Y + pad) * _invCellSize);

        if (nx0 >= ox0 && nx1 <= ox1 && ny0 >= oy0 && ny1 <= oy1)
            return;

        long span = (long)(nx1 - nx0 + 1) * (long)(ny1 - ny0 + 1);
        if (span > MaxCellsPerPoly)
        {
            InsertOverflow(polyIndex, newMin, newMax, pad);
            return;
        }

        for (int cy = ny0; cy <= ny1; cy++)
        {
            for (int cx = nx0; cx <= nx1; cx++)
            {
                if (cx >= ox0 && cx <= ox1 && cy >= oy0 && cy <= oy1)
                    continue;

                long key = PackKey(cx, cy);
                if (!_cells.TryGetValue(key, out List<int>? bucket))
                {
                    bucket = new List<int>(4);
                    _cells[key] = bucket;
                }
                bucket.Add(polyIndex);
            }
        }
    }

    public void QueryCandidates(Vector3 min, Vector3 max, float pad, int[] visitStamp, int stamp, List<int> output)
    {
        output.Clear();
        int x0 = (int)MathF.Floor((min.X - pad) * _invCellSize);
        int x1 = (int)MathF.Floor((max.X + pad) * _invCellSize);
        int y0 = (int)MathF.Floor((min.Y - pad) * _invCellSize);
        int y1 = (int)MathF.Floor((max.Y + pad) * _invCellSize);

        for (int cy = y0; cy <= y1; cy++)
        {
            for (int cx = x0; cx <= x1; cx++)
            {
                if (!_cells.TryGetValue(PackKey(cx, cy), out List<int>? bucket))
                    continue;

                for (int i = 0; i < bucket.Count; i++)
                {
                    int idx = bucket[i];
                    if (visitStamp[idx] != stamp)
                    {
                        visitStamp[idx] = stamp;
                        output.Add(idx);
                    }
                }
            }
        }

        int ox0 = (int)MathF.Floor((min.X - pad) * _invOverflowCellSize);
        int ox1 = (int)MathF.Floor((max.X + pad) * _invOverflowCellSize);
        int oy0 = (int)MathF.Floor((min.Y - pad) * _invOverflowCellSize);
        int oy1 = (int)MathF.Floor((max.Y + pad) * _invOverflowCellSize);

        for (int cy = oy0; cy <= oy1; cy++)
        {
            for (int cx = ox0; cx <= ox1; cx++)
            {
                if (!_overflowCells.TryGetValue(PackKey(cx, cy), out List<int>? bucket))
                    continue;

                for (int i = 0; i < bucket.Count; i++)
                {
                    int idx = bucket[i];
                    if (visitStamp[idx] != stamp)
                    {
                        visitStamp[idx] = stamp;
                        output.Add(idx);
                    }
                }
            }
        }
    }

    private void InsertOverflow(int polyIndex, Vector3 min, Vector3 max, float pad)
    {
        int x0 = (int)MathF.Floor((min.X - pad) * _invOverflowCellSize);
        int x1 = (int)MathF.Floor((max.X + pad) * _invOverflowCellSize);
        int y0 = (int)MathF.Floor((min.Y - pad) * _invOverflowCellSize);
        int y1 = (int)MathF.Floor((max.Y + pad) * _invOverflowCellSize);

        for (int cy = y0; cy <= y1; cy++)
        {
            for (int cx = x0; cx <= x1; cx++)
            {
                long key = PackKey(cx, cy);
                if (!_overflowCells.TryGetValue(key, out List<int>? bucket))
                {
                    bucket = new List<int>(4);
                    _overflowCells[key] = bucket;
                }

                if (!bucket.Contains(polyIndex))
                    bucket.Add(polyIndex);
            }
        }
    }

    private static long PackKey(int cx, int cy)
        => ((long)cy << 32) | (uint)cx;
}

/// <summary>
/// Pre-bins open MPRR leaves into the 16×16 ADT chunk grid so <c>BuildGroundContacts</c> inspects
/// only the 1–4 chunks overlapping each polygon instead of scanning 30,000+ MPRR nodes per polygon.
/// </summary>
internal sealed class MprrChunkLeafIndex
{
    private const int ChunksPerAxis = 16;
    private const int CellsPerChunk = 32;

    private readonly List<Pm4MprrNode16>?[] _buckets = new List<Pm4MprrNode16>?[ChunksPerAxis * ChunksPerAxis];

    public MprrChunkLeafIndex(IReadOnlyList<Pm4MprrNode16> nodes)
    {
        for (int i = 0; i < nodes.Count; i++)
        {
            Pm4MprrNode16 node = nodes[i];
            if (!node.IsLeaf || node.Type == Pm4MprrQuadtreeBuilder.TypeCovered)
                continue;

            int cx0 = Math.Clamp(node.MinX / CellsPerChunk, 0, ChunksPerAxis - 1);
            int cx1 = Math.Clamp(node.MaxX / CellsPerChunk, 0, ChunksPerAxis - 1);
            int cy0 = Math.Clamp(node.MinY / CellsPerChunk, 0, ChunksPerAxis - 1);
            int cy1 = Math.Clamp(node.MaxY / CellsPerChunk, 0, ChunksPerAxis - 1);

            for (int cy = cy0; cy <= cy1; cy++)
            {
                int row = cy * ChunksPerAxis;
                for (int cx = cx0; cx <= cx1; cx++)
                {
                    int slot = row + cx;
                    List<Pm4MprrNode16>? list = _buckets[slot];
                    if (list is null)
                        _buckets[slot] = list = new List<Pm4MprrNode16>(8);
                    list.Add(node);
                }
            }
        }
    }

    public List<Pm4MprrNode16>? GetChunkLeaves(int chunkX, int chunkY)
    {
        if ((uint)chunkX >= ChunksPerAxis || (uint)chunkY >= ChunksPerAxis)
            return null;
        return _buckets[(chunkY * ChunksPerAxis) + chunkX];
    }
}
