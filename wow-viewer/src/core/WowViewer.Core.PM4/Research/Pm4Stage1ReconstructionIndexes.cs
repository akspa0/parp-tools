using System.Numerics;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Welds vertices to canonical ids on a grid whose cell size equals the weld tolerance. A 3x3x3
/// neighbour search guarantees any two points within tolerance are compared; the nearest
/// representative wins. Deterministic for a fixed input order.
/// </summary>
internal sealed class VertexWelder
{
    private readonly double _tolerance;
    private readonly Dictionary<(long X, long Y, long Z), List<int>> _cells = new();
    private readonly List<Vector3> _points = new();

    public VertexWelder(double tolerance) => _tolerance = tolerance;

    public int Weld(Vector3 point)
    {
        long cx = (long)Math.Floor(point.X / _tolerance);
        long cy = (long)Math.Floor(point.Y / _tolerance);
        long cz = (long)Math.Floor(point.Z / _tolerance);
        int best = -1;
        double bestDistance = double.MaxValue;
        for (long dx = -1; dx <= 1; dx++)
        {
            for (long dy = -1; dy <= 1; dy++)
            {
                for (long dz = -1; dz <= 1; dz++)
                {
                    if (!_cells.TryGetValue((cx + dx, cy + dy, cz + dz), out List<int>? ids))
                        continue;
                    foreach (int id in ids)
                    {
                        double distance = Vector3.Distance(point, _points[id]);
                        if (distance <= _tolerance && distance < bestDistance)
                        {
                            bestDistance = distance;
                            best = id;
                        }
                    }
                }
            }
        }
        if (best >= 0)
            return best;

        int created = _points.Count;
        _points.Add(point);
        if (!_cells.TryGetValue((cx, cy, cz), out List<int>? cell))
            _cells[(cx, cy, cz)] = cell = [];
        cell.Add(created);
        return created;
    }
}

/// <summary>Uniform XY grid over cutter bounding boxes; oversized boxes go to an always-queried list.</summary>
internal sealed class CutterGrid
{
    private const int MaxCellsPerItem = 4096;
    private readonly Dictionary<(int X, int Y), List<int>> _cells = new();
    private readonly List<int> _large = new();
    private readonly double _cellSize;
    private readonly double _originX;
    private readonly double _originY;

    private CutterGrid(double cellSize, double originX, double originY)
    {
        _cellSize = cellSize;
        _originX = originX;
        _originY = originY;
    }

    public static CutterGrid Build(
        (double MinX, double MinY, double MaxX, double MaxY)[] bounds, bool[] valid)
    {
        double minX = double.MaxValue, minY = double.MaxValue;
        double maxX = double.MinValue, maxY = double.MinValue;
        int count = 0;
        for (int i = 0; i < bounds.Length; i++)
        {
            if (!valid[i])
                continue;
            count++;
            minX = Math.Min(minX, bounds[i].MinX);
            maxX = Math.Max(maxX, bounds[i].MaxX);
            minY = Math.Min(minY, bounds[i].MinY);
            maxY = Math.Max(maxY, bounds[i].MaxY);
        }
        if (count == 0)
            return new CutterGrid(1.0, 0.0, 0.0);

        double extent = Math.Max(Math.Max(maxX - minX, maxY - minY), 1e-6);
        int resolution = Math.Clamp((int)Math.Ceiling(Math.Sqrt(count)), 1, 128);
        var grid = new CutterGrid(Math.Max(extent / resolution, 1e-3), minX, minY);
        for (int i = 0; i < bounds.Length; i++)
            if (valid[i])
                grid.Insert(i, bounds[i]);
        return grid;
    }

    public void Query(
        (double MinX, double MinY, double MaxX, double MaxY) bounds, HashSet<int> result)
    {
        int x0 = CellX(bounds.MinX), x1 = CellX(bounds.MaxX);
        int y0 = CellY(bounds.MinY), y1 = CellY(bounds.MaxY);
        for (int x = x0; x <= x1; x++)
        {
            for (int y = y0; y <= y1; y++)
            {
                if (_cells.TryGetValue((x, y), out List<int>? list))
                    foreach (int index in list)
                        result.Add(index);
            }
        }
        foreach (int index in _large)
            result.Add(index);
    }

    private void Insert(int index, (double MinX, double MinY, double MaxX, double MaxY) bounds)
    {
        int x0 = CellX(bounds.MinX), x1 = CellX(bounds.MaxX);
        int y0 = CellY(bounds.MinY), y1 = CellY(bounds.MaxY);
        long cells = (long)(x1 - x0 + 1) * (y1 - y0 + 1);
        if (cells > MaxCellsPerItem)
        {
            _large.Add(index);
            return;
        }
        for (int x = x0; x <= x1; x++)
        {
            for (int y = y0; y <= y1; y++)
            {
                if (!_cells.TryGetValue((x, y), out List<int>? list))
                    _cells[(x, y)] = list = [];
                list.Add(index);
            }
        }
    }

    private int CellX(double x) => (int)Math.Floor((x - _originX) / _cellSize);

    private int CellY(double y) => (int)Math.Floor((y - _originY) / _cellSize);
}

/// <summary>
/// Centroid-cell index over PM4 model-space rings. A ring within <c>tolerance</c> of a query
/// has a centroid within <c>tolerance</c>, so a 3x3x3 neighbour lookup is complete: no true
/// match is missed. The canonical key is used as a fast equality check inside the bucket.
/// </summary>
internal sealed class RingMatchIndex
{
    private readonly Dictionary<(int Count, long X, long Y, long Z), List<IReadOnlyList<Vector3>>> _buckets = new();
    private readonly double _cell;

    public RingMatchIndex(IReadOnlyList<Pm4GeneratorStageRing> rings, double cell)
    {
        _cell = cell > 0 ? cell : 1e-6;
        foreach (Pm4GeneratorStageRing ring in rings)
        {
            IReadOnlyList<Vector3> corners = ring.ModelCorners;
            if (corners.Count < 3)
                continue;
            (long x, long y, long z) = Cell(Centroid(corners));
            var key = (corners.Count, x, y, z);
            if (!_buckets.TryGetValue(key, out List<IReadOnlyList<Vector3>>? list))
                _buckets[key] = list = [];
            list.Add(corners);
        }
    }

    public IEnumerable<IReadOnlyList<Vector3>> Candidates(IReadOnlyList<Vector3> ring)
    {
        if (ring.Count < 3)
            yield break;
        (long x, long y, long z) = Cell(Centroid(ring));
        for (long dx = -1; dx <= 1; dx++)
        {
            for (long dy = -1; dy <= 1; dy++)
            {
                for (long dz = -1; dz <= 1; dz++)
                {
                    if (!_buckets.TryGetValue((ring.Count, x + dx, y + dy, z + dz),
                            out List<IReadOnlyList<Vector3>>? list))
                        continue;
                    foreach (IReadOnlyList<Vector3> candidate in list)
                        yield return candidate;
                }
            }
        }
    }

    private (long X, long Y, long Z) Cell(Vector3 point)
        => ((long)Math.Floor(point.X / _cell),
            (long)Math.Floor(point.Y / _cell),
            (long)Math.Floor(point.Z / _cell));

    private static Vector3 Centroid(IReadOnlyList<Vector3> ring)
    {
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 v in ring)
            sum += v;
        return sum / ring.Count;
    }
}
