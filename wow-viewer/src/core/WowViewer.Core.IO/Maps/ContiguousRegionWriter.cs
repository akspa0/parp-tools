using System.Security.Cryptography;

namespace WowViewer.Core.IO.Maps;

/// <summary>Writer inputs for one rebuild run.</summary>
public sealed record RebuildWriteOptions(
    string BaseDir,
    string MinimapDir,
    string OutDir,
    string? ManifestPath);

/// <summary>Per-tile writer record (Spec 317 data-model section 8).</summary>
public sealed record TileWriteResult(
    int TileX,
    int TileY,
    string Action,
    int ChunksWritten,
    int MissingChunks,
    int DonorChunks,
    int EstimateChunks,
    int PriorChunks,
    float SeamMaxErrorYd,
    bool Mccv,
    bool Textures,
    string AdtSha256,
    string? BaseSha256);

/// <summary>
/// Spec 317 chunk writer. The output invariant is full chunk coverage: every one of the 256 chunks
/// in a rebuilt tile is written, pasted one chunk at a time from its assigned source, with the last
/// 8 cells of each chunk edge blended toward the neighbour (ADR 317 D12-D13, F4 option B).
///
/// This slice (T004) lands the plan validation and the public surface; the write path lands in T025.
/// </summary>
public static class ContiguousRegionWriter
{
    public const int ChunksPerTile = 256;
    public const int MinPatchExtentChunks = 4;

    /// <summary>
    /// Validate the plan against the coverage and patch rules. Returns named failures; an empty
    /// list means the plan is writable.
    /// </summary>
    public static IReadOnlyList<string> ValidatePlan(RegionPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var failures = new List<string>();
        var patches = plan.Patches.ToDictionary(patch => patch.PatchId, StringComparer.Ordinal);

        foreach (IGrouping<(int X, int Y), ChunkAssignment> tile in plan.Assignments.GroupBy(a => (a.TileX, a.TileY)))
        {
            string tileId = $"{tile.Key.X}_{tile.Key.Y}";
            var chunks = new HashSet<int>();
            foreach (ChunkAssignment assignment in tile)
            {
                if (assignment.Chunk is < 0 or >= ChunksPerTile)
                {
                    failures.Add($"bad_chunk:{tileId}:{assignment.Chunk}");
                    continue;
                }
                if (!chunks.Add(assignment.Chunk))
                    failures.Add($"duplicate_chunk:{tileId}:{assignment.Chunk}");
                if (assignment.DetailClass is < 0 or > 3)
                    failures.Add($"bad_detail_class:{tileId}:{assignment.Chunk}");
                if (assignment.Source != ChunkSource.Donor)
                    continue;
                if (string.IsNullOrWhiteSpace(assignment.DonorRef))
                    failures.Add($"donor_without_ref:{tileId}:{assignment.Chunk}");
                if (string.IsNullOrWhiteSpace(assignment.PatchId))
                {
                    failures.Add($"donor_without_patch:{tileId}:{assignment.Chunk}");
                    continue;
                }
                if (!patches.TryGetValue(assignment.PatchId!, out DonorPatch? patch))
                {
                    failures.Add($"unknown_patch:{tileId}:{assignment.Chunk}:{assignment.PatchId}");
                    continue;
                }
                if (patch.MinExtentChunks < MinPatchExtentChunks)
                    failures.Add($"patch_too_small:{patch.PatchId}:{patch.MinExtentChunks}");
                if (patch.DetailClass != assignment.DetailClass)
                    failures.Add($"detail_class_mismatch:{tileId}:{assignment.Chunk}");
            }

            if (chunks.Count != ChunksPerTile)
                failures.Add($"missing_chunks:{tileId}:{ChunksPerTile - chunks.Count}");
        }

        return failures;
    }

    /// <summary>Write one tile. Lands in T025.</summary>
    public static TileWriteResult WriteTile(
        RegionPlan plan,
        int tileX,
        int tileY,
        RebuildWriteOptions options)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(options);
        throw new NotSupportedException(
            "ContiguousRegionWriter.WriteTile lands in T025 (per-chunk paste + perimeter blend)");
    }

    /// <summary>SHA-256 of a file, lowercase hex.</summary>
    public static string FileSha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }
}
