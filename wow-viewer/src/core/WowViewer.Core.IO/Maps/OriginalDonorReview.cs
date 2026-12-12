using System.Security.Cryptography;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.IO.Maps;

/// <summary>Read only the requested MCNK mesh from a digest-bound donor tile.</summary>
public sealed class OriginalDonorReview(MpqArchiveCatalog catalog, IReadOnlyDictionary<string, string> shaByVirtualPath)
{
    // Cache only elevations. 64 tiles occupy about 9 MiB plus array headers.
    private const int Capacity = 64;
    private readonly Dictionary<string, float[][]> _cache = new(StringComparer.OrdinalIgnoreCase);
    private readonly Queue<string> _order = new();

    public float[] Resolve(CellHit hit)
    {
        ArgumentNullException.ThrowIfNull(hit);
        if ((uint)hit.X >= 1024 || (uint)hit.Y >= 1024)
            throw new ArgumentOutOfRangeException(nameof(hit));
        int tx = hit.X / 16, ty = hit.Y / 16;
        string path = $@"World\Maps\{hit.Map}\{hit.Map}_{tx}_{ty}.adt";
        if (!_cache.TryGetValue(path, out var heights))
        {
            if (!shaByVirtualPath.TryGetValue(path, out var expected) ||
                catalog.ReadFile(path) is not { Length: > 0 } bytes ||
                !catalog.TryResolveFileSource(path, out string archive) || string.IsNullOrWhiteSpace(archive))
                throw new InvalidDataException($"Missing indexed donor or archive for {path}.");
            if (!Convert.ToHexString(SHA256.HashData(bytes)).Equals(expected, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Donor changed since indexing: {path}.");

            var chunks = LkAdtReader.Read(bytes, null, null, tx, ty).Chunks;
            if (chunks.Count != 256)
                throw new InvalidDataException($"Incomplete donor tile: {path}.");
            heights = new float[256][];
            for (int i = 0; i < chunks.Count; i++)
            {
                var chunk = chunks[i];
                if (chunk.IndexX != i % 16 || chunk.IndexY != i / 16 ||
                    chunk.Heights.Length != DonorHeight257Sampler.McvtFloatCount)
                    throw new InvalidDataException($"Invalid donor chunk {i} in {path}.");
                var mesh = heights[i] = new float[chunk.Heights.Length];
                for (int v = 0; v < mesh.Length; v++)
                {
                    mesh[v] = chunk.BaseHeight + chunk.Heights[v];
                    if (!float.IsFinite(mesh[v]))
                        throw new InvalidDataException($"Invalid elevation in {path} chunk {i} vertex {v}.");
                }
            }
            if (_cache.Count == Capacity)
                _cache.Remove(_order.Dequeue());
            _cache.Add(path, heights);
            _order.Enqueue(path);
        }
        return Transform(heights[(hit.Y % 16) * 16 + hit.X % 16], hit.Transform);
    }

    /// <summary>
    /// Resolve a scale/offset-aware candidate: the D4-transformed donor mesh mapped by
    /// <c>zScale * donor + zOffset</c>. Non-finite results are rejected.
    /// </summary>
    public float[] Resolve(CellCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        var mesh = Resolve(new CellHit(candidate.Map, candidate.X, candidate.Y, candidate.Transform));
        return ApplyScale(mesh, candidate.ZScale, candidate.ZOffset);
    }

    /// <summary>Apply the per-match affine Z map and reject non-finite elevations.</summary>
    public static float[] ApplyScale(float[] mesh, float zScale, float zOffset)
    {
        ArgumentNullException.ThrowIfNull(mesh);
        if (!float.IsFinite(zScale) || !float.IsFinite(zOffset))
            throw new ArgumentException("Z scale and offset must be finite.", nameof(zScale));
        var result = new float[mesh.Length];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = zScale * mesh[i] + zOffset;
            if (!float.IsFinite(result[i]))
                throw new InvalidDataException($"Non-finite scaled elevation at vertex {i}.");
        }
        return result;
    }

    /// <summary>The cell matcher supplies target-to-source coordinates for both vertex parities.</summary>
    public static float[] Transform(float[] source, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.Length != DonorHeight257Sampler.McvtFloatCount)
            throw new ArgumentException("Expected 145 MCVT vertices.", nameof(source));
        var result = new float[source.Length];
        for (int i = 0; i < result.Length; i++)
        {
            var (x, y) = DonorHeight257Sampler.McvtToLocalDense(i);
            var (sx, sy) = DonorHeight257Sampler.TransformDensePoint(x, y, transform, 16);
            result[i] = source[DonorHeight257Sampler.LocalDenseToMcvtIndex((int)sx, (int)sy)];
        }
        return result;
    }
}
