using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// O(1) 27-cell 3D spatial hash welding corners within
/// <see cref="Pm4TitiPlacementMath.CornerPoolRadiusYards"/> (10 mm) on every axis,
/// mirroring Titi's <c>CPathVertexPool</c> / <c>CPathVertexHash</c>.
/// </summary>
public sealed class Pm4VertexPool
{
    /// <summary>Vertex merge distance in yards (<c>VERTEX_MERGE_DISTANCE</c>).</summary>
    public const float VertexMergeDistance = Pm4TitiPlacementMath.CornerPoolRadiusYards;

    private readonly Dictionary<(int X, int Y, int Z), List<uint>> _buckets = [];
    private readonly float _invCell = 1f / VertexMergeDistance;

    /// <summary>
    /// Returns the index of an existing vertex within <see cref="VertexMergeDistance"/> on all
    /// three axes, or appends <paramref name="vertex"/> to <paramref name="vertices"/> and returns
    /// its new index.
    /// </summary>
    public uint GetOrAdd(Vector3 vertex, List<Vector3> vertices)
    {
        ArgumentNullException.ThrowIfNull(vertices);

        int bx = GetCell(vertex.X);
        int by = GetCell(vertex.Y);
        int bz = GetCell(vertex.Z);

        for (int dz = -1; dz <= 1; dz++)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    if (!_buckets.TryGetValue((bx + dx, by + dy, bz + dz), out List<uint>? bucket))
                        continue;

                    for (int i = 0; i < bucket.Count; i++)
                    {
                        uint idx = bucket[i];
                        Vector3 other = vertices[(int)idx];
                        if (MathF.Abs(other.X - vertex.X) <= VertexMergeDistance
                            && MathF.Abs(other.Y - vertex.Y) <= VertexMergeDistance
                            && MathF.Abs(other.Z - vertex.Z) <= VertexMergeDistance)
                            return idx;
                    }
                }
            }
        }

        uint newIdx = (uint)vertices.Count;
        vertices.Add(vertex);
        if (!_buckets.TryGetValue((bx, by, bz), out List<uint>? ownBucket))
        {
            ownBucket = [];
            _buckets[(bx, by, bz)] = ownBucket;
        }

        ownBucket.Add(newIdx);
        return newIdx;
    }

    private int GetCell(float value)
        => (int)MathF.Floor(value * _invCell);
}
