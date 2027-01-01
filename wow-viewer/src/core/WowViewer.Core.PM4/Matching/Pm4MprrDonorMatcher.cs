using System.Buffers;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Core.PM4.Matching;

/// <summary>
/// Element of dihedral group D4 on a square grid (0..3 pure rotations; 4..7 horizontal flip then rotate CW).
/// </summary>
public enum Pm4D4Transform
{
    Rot0 = 0, Rot90 = 1, Rot180 = 2, Rot270 = 3,
    FlipRot0 = 4, FlipRot90 = 5, FlipRot180 = 6, FlipRot270 = 7,
}

public static class Pm4D4TransformExtensions
{
    public static bool IsReflection(this Pm4D4Transform t) => ((int)t & 4) != 0;

    public static (int X, int Y) TransformCoords(this Pm4D4Transform t, int x, int y, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Grid size must be positive.");

        int m = size - 1;
        return t switch
        {
            Pm4D4Transform.Rot0 => (x, y),
            Pm4D4Transform.Rot90 => (m - y, x),
            Pm4D4Transform.Rot180 => (m - x, m - y),
            Pm4D4Transform.Rot270 => (y, m - x),
            Pm4D4Transform.FlipRot0 => (m - x, y),
            Pm4D4Transform.FlipRot90 => (m - y, m - x),
            Pm4D4Transform.FlipRot180 => (x, m - y),
            Pm4D4Transform.FlipRot270 => (y, x),
            _ => throw new ArgumentOutOfRangeException(nameof(t), t, "Unknown D4 transform."),
        };
    }

    public static Pm4D4Transform Inverse(this Pm4D4Transform t) => t switch
    {
        Pm4D4Transform.Rot90 => Pm4D4Transform.Rot270,
        Pm4D4Transform.Rot270 => Pm4D4Transform.Rot90,
        Pm4D4Transform.Rot0 or Pm4D4Transform.Rot180 or
        Pm4D4Transform.FlipRot0 or Pm4D4Transform.FlipRot90 or
        Pm4D4Transform.FlipRot180 or Pm4D4Transform.FlipRot270 => t,
        _ => throw new ArgumentOutOfRangeException(nameof(t), t, "Unknown D4 transform."),
    };
}

/// <summary>
/// Four-channel downsampled structural representation of a tile (or stitched macro block)
/// extracted from Titi's 512x512 MPRR leaf type bytes.
/// </summary>
public sealed record Pm4MprrTileFeatures(
    string MapName, int TileX, int TileY, int Size,
    float[] Steep, float[] Liquid, float[] ObjectCover, float[] Walkable, float ActiveFraction)
{
    public const int MprrGridSize = 512;

    public static Pm4MprrTileFeatures FromMprrFlags(
        string mapName,
        int tileX,
        int tileY,
        ReadOnlySpan<byte> grid512Flags,
        int downsampleSize = 64)
    {
        ArgumentNullException.ThrowIfNull(mapName);
        if (grid512Flags.Length != MprrGridSize * MprrGridSize)
            throw new ArgumentException($"Expected {MprrGridSize * MprrGridSize} MPRR flag bytes, got {grid512Flags.Length}.", nameof(grid512Flags));
        if (downsampleSize <= 0 || downsampleSize > MprrGridSize)
            throw new ArgumentOutOfRangeException(nameof(downsampleSize), $"Downsample size must be in [1, {MprrGridSize}].");

        int cellCount = downsampleSize * downsampleSize;
        float[] steep = new float[cellCount];
        float[] liquid = new float[cellCount];
        float[] cover = new float[cellCount];
        float[] walkable = new float[cellCount];
        int activeTotal = 0;

        for (int dy = 0; dy < downsampleSize; dy++)
        {
            int y0 = (dy * MprrGridSize) / downsampleSize;
            int y1 = Math.Max(y0 + 1, ((dy + 1) * MprrGridSize) / downsampleSize);
            int dstRow = dy * downsampleSize;
            for (int dx = 0; dx < downsampleSize; dx++)
            {
                int x0 = (dx * MprrGridSize) / downsampleSize;
                int x1 = Math.Max(x0 + 1, ((dx + 1) * MprrGridSize) / downsampleSize);
                int sCount = 0, lCount = 0, cCount = 0, wCount = 0, n = 0;

                for (int sy = y0; sy < y1; sy++)
                {
                    int srcRow = sy * MprrGridSize;
                    for (int sx = x0; sx < x1; sx++)
                    {
                        byte type = grid512Flags[srcRow + sx];
                        bool isSteep = type == 0x05;
                        bool isLiquid = (type & 0x08) != 0;
                        bool isCover = (type & 0x10) != 0 || (type & 0x20) != 0;
                        if (isSteep) sCount++;
                        if (isLiquid) lCount++;
                        if (isCover) cCount++;
                        if (type == 0x03) wCount++;
                        if (isSteep || isLiquid || isCover) activeTotal++;
                        n++;
                    }
                }

                float inv = 1f / n;
                int dst = dstRow + dx;
                steep[dst] = sCount * inv;
                liquid[dst] = lCount * inv;
                cover[dst] = cCount * inv;
                walkable[dst] = wCount * inv;
            }
        }

        float activeFraction = activeTotal / (float)(MprrGridSize * MprrGridSize);
        return new Pm4MprrTileFeatures(mapName, tileX, tileY, downsampleSize, steep, liquid, cover, walkable, activeFraction);
    }

    public static Pm4MprrTileFeatures FromBlocks(
        string mapName,
        int tileX,
        int tileY,
        IEnumerable<MprrBlock16> blocks,
        int downsampleSize = 64)
    {
        ArgumentNullException.ThrowIfNull(mapName);
        ArgumentNullException.ThrowIfNull(blocks);

        const int totalCells = MprrGridSize * MprrGridSize;
        byte[] grid = ArrayPool<byte>.Shared.Rent(totalCells);
        try
        {
            Array.Clear(grid, 0, totalCells);
            foreach (MprrBlock16 block in blocks)
            {
                if (!block.IsLeaf || !block.BoundsOrdered)
                    continue;

                byte type = block.HighFlags;
                int spanWidth = block.MaxX - block.MinX + 1;
                for (int y = block.MinY; y <= block.MaxY; y++)
                    Array.Fill(grid, type, y * MprrGridSize + block.MinX, spanWidth);
            }

            return FromMprrFlags(mapName, tileX, tileY, grid.AsSpan(0, totalCells), downsampleSize);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(grid);
        }
    }
}

public sealed record Pm4MprrMatchOptions(
    int MacroBlockSize = 3, int MacroCellResolution = 16, int FineResolution = 64,
    int TopK = 5, float MinScore = 0.15f, float MinActiveFraction = 0.01f,
    float SteepWeight = 0.35f, float LiquidWeight = 0.30f, float CoverWeight = 0.25f, float WalkableWeight = 0.10f,
    bool AllowReflections = true);

public sealed record Pm4MprrDonorMatch(
    int TargetTileX, int TargetTileY, string DonorMap, int DonorTileX, int DonorTileY,
    Pm4D4Transform Transform, float Score, float SteepIoU, float LiquidIoU, float CoverIoU, float WalkableIoU,
    bool IsReflection, int Rank);

public sealed record Pm4MprrMacroRegionMatch(
    int TargetOriginX, int TargetOriginY, int WidthTiles, int HeightTiles,
    string DonorMap, int DonorOriginX, int DonorOriginY,
    Pm4D4Transform Transform, float Score, float SteepIoU, float LiquidIoU, float CoverIoU, float WalkableIoU,
    bool IsReflection, int Rank);

/// <summary>
/// Albedo-invariant MPRR structural similarity: weighted IoU plus a geometry-only score
/// over the active steep, object-cover, and liquid channels (walkable excluded).
/// </summary>
public sealed record Pm4MprrStructuralSimilarity(
    float Score,
    float SteepIoU,
    float LiquidIoU,
    float CoverIoU,
    float WalkableIoU,
    float GeometryScore);

/// <summary>
/// Consensus across macro-region matches sharing the same donor map, tile offset, and D4 transform.
/// </summary>
public sealed record Pm4MprrMacroOffsetConsensus(
    string DonorMap, int OffsetX, int OffsetY, Pm4D4Transform Transform,
    int RegionCount, float MeanScore, float ConsensusScore);

/// <summary>
/// Multi-channel structural D4 matcher comparing target and donor MPRR footprints
/// using soft weighted IoU across steep, liquid, object-cover, and walkable channels.
/// </summary>
public static class Pm4MprrDonorMatcher
{
    private const double EmptyChannelEpsilon = 1e-6;

    private static readonly Pm4D4Transform[] AllD4Transforms =
    [
        Pm4D4Transform.Rot0, Pm4D4Transform.Rot90, Pm4D4Transform.Rot180, Pm4D4Transform.Rot270,
        Pm4D4Transform.FlipRot0, Pm4D4Transform.FlipRot90, Pm4D4Transform.FlipRot180, Pm4D4Transform.FlipRot270,
    ];

    private static readonly Pm4D4Transform[] RotationOnlyTransforms =
    [
        Pm4D4Transform.Rot0, Pm4D4Transform.Rot90, Pm4D4Transform.Rot180, Pm4D4Transform.Rot270,
    ];

    /// <summary>
    /// Computes soft weighted IoU (<c>sum(min(a,b)) / sum(max(a,b))</c>) between <paramref name="target"/>
    /// and <paramref name="donor"/> mapped into target space by <paramref name="transform"/>.
    /// Empty channels (where both sides sum to zero) are excluded from the denominator.
    /// </summary>
    public static (float Score, float SteepIoU, float LiquidIoU, float CoverIoU, float WalkableIoU)
        ComputeWeightedScore(
            Pm4MprrTileFeatures target,
            Pm4MprrTileFeatures donor,
            Pm4D4Transform transform,
            Pm4MprrMatchOptions options)
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(donor);
        ArgumentNullException.ThrowIfNull(options);
        if (target.Size != donor.Size)
            throw new ArgumentException($"Tile feature sizes must match (target={target.Size}, donor={donor.Size}).");

        int size = target.Size;
        if (size <= 0)
            return (0f, 0f, 0f, 0f, 0f);

        Pm4D4Transform inv = transform.Inverse();
        double sMin = 0, sMax = 0, lMin = 0, lMax = 0, cMin = 0, cMax = 0, wMin = 0, wMax = 0;
        float[] tSteep = target.Steep, dSteep = donor.Steep, tLiquid = target.Liquid, dLiquid = donor.Liquid;
        float[] tCover = target.ObjectCover, dCover = donor.ObjectCover, tWalk = target.Walkable, dWalk = donor.Walkable;

        for (int ty = 0; ty < size; ty++)
        {
            int tRow = ty * size;
            for (int tx = 0; tx < size; tx++)
            {
                (int dx, int dy) = inv.TransformCoords(tx, ty, size);
                int ti = tRow + tx;
                int di = dy * size + dx;

                float ts = tSteep[ti], ds = dSteep[di];
                sMin += ts < ds ? ts : ds;
                sMax += ts > ds ? ts : ds;

                float tl = tLiquid[ti], dl = dLiquid[di];
                lMin += tl < dl ? tl : dl;
                lMax += tl > dl ? tl : dl;

                float tc = tCover[ti], dc = dCover[di];
                cMin += tc < dc ? tc : dc;
                cMax += tc > dc ? tc : dc;

                float tw = tWalk[ti], dw = dWalk[di];
                wMin += tw < dw ? tw : dw;
                wMax += tw > dw ? tw : dw;
            }
        }

        float weightSum = 0f, weightedSum = 0f;
        float steepIoU = AccumulateChannel(sMin, sMax, options.SteepWeight, ref weightSum, ref weightedSum);
        float liquidIoU = AccumulateChannel(lMin, lMax, options.LiquidWeight, ref weightSum, ref weightedSum);
        float coverIoU = AccumulateChannel(cMin, cMax, options.CoverWeight, ref weightSum, ref weightedSum);
        float walkableIoU = AccumulateChannel(wMin, wMax, options.WalkableWeight, ref weightSum, ref weightedSum);
        float score = weightSum > 1e-6f ? weightedSum / weightSum : 0f;
        return (score, steepIoU, liquidIoU, coverIoU, walkableIoU);
    }

    /// <summary>
    /// Exposes clean steep/cover/liquid structural similarity scores alongside the weighted score.
    /// <see cref="Pm4MprrStructuralSimilarity.GeometryScore"/> is the weighted mean IoU over the
    /// active steep (0.45), object-cover (0.35), and liquid (0.20) channels; walkable is excluded
    /// because it is albedo- and object-independent ground classification.
    /// </summary>
    public static Pm4MprrStructuralSimilarity ComputeStructuralSimilarity(
        Pm4MprrTileFeatures target,
        Pm4MprrTileFeatures donor,
        Pm4D4Transform transform,
        Pm4MprrMatchOptions? options = null)
    {
        options ??= new Pm4MprrMatchOptions();
        var (score, steepIoU, liquidIoU, coverIoU, walkableIoU) =
            ComputeWeightedScore(target, donor, transform, options);

        int size = target.Size;
        Pm4D4Transform inv = transform.Inverse();
        double sMax = 0, lMax = 0, cMax = 0;
        for (int ty = 0; ty < size; ty++)
        {
            int tRow = ty * size;
            for (int tx = 0; tx < size; tx++)
            {
                (int dx, int dy) = inv.TransformCoords(tx, ty, size);
                int ti = tRow + tx;
                int di = (dy * size) + dx;
                sMax += MathF.Max(target.Steep[ti], donor.Steep[di]);
                lMax += MathF.Max(target.Liquid[ti], donor.Liquid[di]);
                cMax += MathF.Max(target.ObjectCover[ti], donor.ObjectCover[di]);
            }
        }

        float weightSum = 0f, weightedSum = 0f;
        AccumulateActive(sMax, steepIoU, 0.45f, ref weightSum, ref weightedSum);
        AccumulateActive(cMax, coverIoU, 0.35f, ref weightSum, ref weightedSum);
        AccumulateActive(lMax, liquidIoU, 0.20f, ref weightSum, ref weightedSum);
        float geometryScore = weightSum > 1e-6f ? weightedSum / weightSum : 0f;
        return new Pm4MprrStructuralSimilarity(score, steepIoU, liquidIoU, coverIoU, walkableIoU, geometryScore);
    }

    /// <summary>
    /// Groups macro-region matches by (donor map, tile offset, D4 transform) and reports
    /// offset consensus. Consensus reaches the mean score once at least <paramref name="minRegions"/>
    /// independent regions agree on the same offset.
    /// </summary>
    public static IReadOnlyList<Pm4MprrMacroOffsetConsensus> ComputeMacroOffsetConsensus(
        IReadOnlyList<Pm4MprrMacroRegionMatch> matches,
        int minRegions = 2)
    {
        ArgumentNullException.ThrowIfNull(matches);
        if (matches.Count == 0)
            return [];

        minRegions = Math.Max(1, minRegions);
        Dictionary<(string Map, int OffsetX, int OffsetY, Pm4D4Transform Transform), (int Count, double ScoreSum)> groups = [];
        foreach (Pm4MprrMacroRegionMatch m in matches)
        {
            var key = (m.DonorMap, m.DonorOriginX - m.TargetOriginX, m.DonorOriginY - m.TargetOriginY, m.Transform);
            if (groups.TryGetValue(key, out var agg))
                groups[key] = (agg.Count + 1, agg.ScoreSum + m.Score);
            else
                groups[key] = (1, m.Score);
        }

        return groups
            .Select(kv =>
            {
                double mean = kv.Value.ScoreSum / kv.Value.Count;
                double confidence = Math.Min(1.0, kv.Value.Count / (double)minRegions);
                return new Pm4MprrMacroOffsetConsensus(
                    kv.Key.Map, kv.Key.OffsetX, kv.Key.OffsetY, kv.Key.Transform,
                    kv.Value.Count, (float)mean, (float)(mean * confidence));
            })
            .OrderByDescending(static c => c.ConsensusScore)
            .ThenBy(static c => c.DonorMap, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static c => c.OffsetX)
            .ThenBy(static c => c.OffsetY)
            .ThenBy(static c => c.Transform)
            .ToArray();
    }

    private static void AccumulateActive(double maxSum, float iou, float weight, ref float weightSum, ref float weightedSum)
    {
        if (maxSum >= EmptyChannelEpsilon && weight > 0f)
        {
            weightedSum += iou * weight;
            weightSum += weight;
        }
    }

    public static IReadOnlyList<Pm4MprrDonorMatch> MatchTilesFine(
        IReadOnlyList<Pm4MprrTileFeatures> targetTiles,
        IReadOnlyList<Pm4MprrTileFeatures> donorTiles,
        Pm4MprrMatchOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(targetTiles);
        ArgumentNullException.ThrowIfNull(donorTiles);

        options ??= new Pm4MprrMatchOptions();
        if (options.TopK <= 0 || targetTiles.Count == 0 || donorTiles.Count == 0)
            return [];

        int resolution = Math.Max(1, options.FineResolution);
        Pm4D4Transform[] transforms = options.AllowReflections ? AllD4Transforms : RotationOnlyTransforms;

        Pm4MprrTileFeatures[] targets = targetTiles
            .Where(t => t.ActiveFraction >= options.MinActiveFraction)
            .OrderBy(static t => t.TileY)
            .ThenBy(static t => t.TileX)
            .ThenBy(static t => t.MapName, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static t => t.MapName, StringComparer.Ordinal)
            .Select(t => Downsample(t, resolution))
            .ToArray();

        Pm4MprrTileFeatures[] donors = donorTiles
            .Where(d => d.ActiveFraction >= options.MinActiveFraction)
            .OrderBy(static d => d.MapName, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static d => d.MapName, StringComparer.Ordinal)
            .ThenBy(static d => d.TileY)
            .ThenBy(static d => d.TileX)
            .Select(d => Downsample(d, resolution))
            .ToArray();

        if (targets.Length == 0 || donors.Length == 0)
            return [];

        Pm4MprrDonorMatch[][] perTarget = new Pm4MprrDonorMatch[targets.Length][];
        RunIndexed(targets.Length, donors.Length, i =>
        {
            Pm4MprrTileFeatures target = targets[i];
            Pm4MprrTileFeatures[] alignedTargets = new Pm4MprrTileFeatures[transforms.Length];
            for (int t = 0; t < transforms.Length; t++)
                alignedTargets[t] = PreTransformTarget(target, transforms[t]);

            List<Pm4MprrDonorMatch> matches = [];
            foreach (Pm4MprrTileFeatures donor in donors)
            {
                if (!string.IsNullOrEmpty(target.MapName)
                    && string.Equals(target.MapName, donor.MapName, StringComparison.OrdinalIgnoreCase)
                    && target.TileX == donor.TileX
                    && target.TileY == donor.TileY)
                {
                    continue;
                }

                for (int t = 0; t < transforms.Length; t++)
                {
                    Pm4D4Transform transform = transforms[t];
                    var (score, sIoU, lIoU, cIoU, wIoU) = ComputeWeightedScoreAligned(alignedTargets[t], donor, options);
                    if (score >= options.MinScore)
                        matches.Add(new Pm4MprrDonorMatch(target.TileX, target.TileY, donor.MapName, donor.TileX, donor.TileY,
                            transform, score, sIoU, lIoU, cIoU, wIoU, transform.IsReflection(), 0));
                }
            }

            matches.Sort(static (a, b) => CompareMatchKeys(a.Score, a.DonorMap, a.DonorTileX, a.DonorTileY, a.Transform,
                b.Score, b.DonorMap, b.DonorTileX, b.DonorTileY, b.Transform));
            int take = Math.Min(options.TopK, matches.Count);
            Pm4MprrDonorMatch[] top = new Pm4MprrDonorMatch[take];
            for (int r = 0; r < take; r++)
                top[r] = matches[r] with { Rank = r + 1 };
            perTarget[i] = top;
        });

        List<Pm4MprrDonorMatch> result = [];
        for (int i = 0; i < perTarget.Length; i++)
            result.AddRange(perTarget[i]);
        return result;
    }

    /// <summary>
    /// Stitches contiguous <c>MacroBlockSize x MacroBlockSize</c> tile blocks at
    /// <see cref="Pm4MprrMatchOptions.MacroCellResolution"/> per tile across enabled D4 transforms,
    /// stepping down to smaller square blocks (down to 1x1) if fewer contiguous tiles exist.
    /// </summary>
    public static IReadOnlyList<Pm4MprrMacroRegionMatch> MatchMacroRegions(
        IReadOnlyList<Pm4MprrTileFeatures> targetTiles,
        IReadOnlyList<Pm4MprrTileFeatures> donorTiles,
        Pm4MprrMatchOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(targetTiles);
        ArgumentNullException.ThrowIfNull(donorTiles);

        options ??= new Pm4MprrMatchOptions();
        if (options.TopK <= 0 || targetTiles.Count == 0 || donorTiles.Count == 0)
            return [];

        int cellRes = Math.Max(1, options.MacroCellResolution);
        int requestedBlock = Math.Max(1, options.MacroBlockSize);
        Pm4D4Transform[] transforms = options.AllowReflections ? AllD4Transforms : RotationOnlyTransforms;

        Dictionary<(int X, int Y), Pm4MprrTileFeatures> targetGrid = [];
        foreach (Pm4MprrTileFeatures t in targetTiles)
            targetGrid[(t.TileX, t.TileY)] = Downsample(t, cellRes);

        Dictionary<string, Dictionary<(int X, int Y), Pm4MprrTileFeatures>> donorMaps = new(StringComparer.OrdinalIgnoreCase);
        foreach (Pm4MprrTileFeatures d in donorTiles)
        {
            if (!donorMaps.TryGetValue(d.MapName, out var grid))
                donorMaps[d.MapName] = grid = [];
            grid[(d.TileX, d.TileY)] = Downsample(d, cellRes);
        }

        string[] orderedDonorNames = donorMaps.Keys
            .OrderBy(static n => n, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static n => n, StringComparer.Ordinal)
            .ToArray();

        string targetMapName = targetTiles[0].MapName ?? string.Empty;
        int effectiveBlock = 0;
        List<Pm4MprrTileFeatures> targetBlocks = [];
        List<Pm4MprrTileFeatures> donorBlocks = [];
        for (int b = requestedBlock; b >= 1; b--)
        {
            List<Pm4MprrTileFeatures> tBlocks = BuildContiguousBlocks(targetGrid, targetMapName, b, cellRes, options.MinActiveFraction);
            if (tBlocks.Count == 0)
                continue;

            List<Pm4MprrTileFeatures> dBlocks = [];
            foreach (string mapName in orderedDonorNames)
                dBlocks.AddRange(BuildContiguousBlocks(donorMaps[mapName], mapName, b, cellRes, options.MinActiveFraction));
            if (dBlocks.Count == 0)
                continue;

            effectiveBlock = b;
            targetBlocks = tBlocks;
            donorBlocks = dBlocks;
            break;
        }

        if (effectiveBlock == 0)
            return [];

        Pm4MprrMacroRegionMatch[][] perBlock = new Pm4MprrMacroRegionMatch[targetBlocks.Count][];
        RunIndexed(targetBlocks.Count, donorBlocks.Count, i =>
        {
            Pm4MprrTileFeatures targetBlock = targetBlocks[i];
            Pm4MprrTileFeatures[] alignedTargets = new Pm4MprrTileFeatures[transforms.Length];
            for (int t = 0; t < transforms.Length; t++)
                alignedTargets[t] = PreTransformTarget(targetBlock, transforms[t]);

            List<Pm4MprrMacroRegionMatch> matches = [];
            foreach (Pm4MprrTileFeatures donorBlock in donorBlocks)
            {
                if (!string.IsNullOrEmpty(targetBlock.MapName)
                    && string.Equals(targetBlock.MapName, donorBlock.MapName, StringComparison.OrdinalIgnoreCase)
                    && Math.Abs(targetBlock.TileX - donorBlock.TileX) < effectiveBlock
                    && Math.Abs(targetBlock.TileY - donorBlock.TileY) < effectiveBlock)
                {
                    continue;
                }

                for (int t = 0; t < transforms.Length; t++)
                {
                    Pm4D4Transform transform = transforms[t];
                    var (score, sIoU, lIoU, cIoU, wIoU) = ComputeWeightedScoreAligned(alignedTargets[t], donorBlock, options);
                    if (score >= options.MinScore)
                        matches.Add(new Pm4MprrMacroRegionMatch(targetBlock.TileX, targetBlock.TileY, effectiveBlock, effectiveBlock,
                            donorBlock.MapName, donorBlock.TileX, donorBlock.TileY, transform, score, sIoU, lIoU, cIoU, wIoU,
                            transform.IsReflection(), 0));
                }
            }

            matches.Sort(static (a, b) => CompareMatchKeys(a.Score, a.DonorMap, a.DonorOriginX, a.DonorOriginY, a.Transform,
                b.Score, b.DonorMap, b.DonorOriginX, b.DonorOriginY, b.Transform));
            int take = Math.Min(options.TopK, matches.Count);
            Pm4MprrMacroRegionMatch[] top = new Pm4MprrMacroRegionMatch[take];
            for (int r = 0; r < take; r++)
                top[r] = matches[r] with { Rank = r + 1 };
            perBlock[i] = top;
        });

        List<Pm4MprrMacroRegionMatch> result = [];
        for (int i = 0; i < perBlock.Length; i++)
            result.AddRange(perBlock[i]);
        return result;
    }

    public static Pm4MprrTileFeatures Downsample(Pm4MprrTileFeatures tile, int targetSize)
    {
        ArgumentNullException.ThrowIfNull(tile);
        if (targetSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetSize), "Target size must be positive.");
        if (tile.Size == targetSize)
            return tile;

        int srcSize = tile.Size;
        int cellCount = targetSize * targetSize;
        float[] steep = new float[cellCount];
        float[] liquid = new float[cellCount];
        float[] cover = new float[cellCount];
        float[] walkable = new float[cellCount];

        if (targetSize < srcSize)
        {
            for (int dy = 0; dy < targetSize; dy++)
            {
                int y0 = (dy * srcSize) / targetSize;
                int y1 = Math.Max(y0 + 1, ((dy + 1) * srcSize) / targetSize);
                int dstRow = dy * targetSize;
                for (int dx = 0; dx < targetSize; dx++)
                {
                    int x0 = (dx * srcSize) / targetSize;
                    int x1 = Math.Max(x0 + 1, ((dx + 1) * srcSize) / targetSize);
                    float ss = 0f, sl = 0f, sc = 0f, sw = 0f;
                    int n = 0;
                    for (int sy = y0; sy < y1; sy++)
                    {
                        int srcRow = sy * srcSize;
                        for (int sx = x0; sx < x1; sx++)
                        {
                            int si = srcRow + sx;
                            ss += tile.Steep[si];
                            sl += tile.Liquid[si];
                            sc += tile.ObjectCover[si];
                            sw += tile.Walkable[si];
                            n++;
                        }
                    }

                    float inv = 1f / n;
                    int di = dstRow + dx;
                    steep[di] = ss * inv;
                    liquid[di] = sl * inv;
                    cover[di] = sc * inv;
                    walkable[di] = sw * inv;
                }
            }
        }
        else
        {
            for (int dy = 0; dy < targetSize; dy++)
            {
                int srcRow = ((dy * srcSize) / targetSize) * srcSize;
                int dstRow = dy * targetSize;
                for (int dx = 0; dx < targetSize; dx++)
                {
                    int si = srcRow + ((dx * srcSize) / targetSize);
                    int di = dstRow + dx;
                    steep[di] = tile.Steep[si];
                    liquid[di] = tile.Liquid[si];
                    cover[di] = tile.ObjectCover[si];
                    walkable[di] = tile.Walkable[si];
                }
            }
        }

        return new Pm4MprrTileFeatures(tile.MapName, tile.TileX, tile.TileY, targetSize, steep, liquid, cover, walkable, tile.ActiveFraction);
    }

    private static Pm4MprrTileFeatures PreTransformTarget(Pm4MprrTileFeatures target, Pm4D4Transform transform)
    {
        if (transform == Pm4D4Transform.Rot0)
            return target;

        int size = target.Size;
        int len = size * size;
        float[] steep = new float[len];
        float[] liquid = new float[len];
        float[] cover = new float[len];
        float[] walkable = new float[len];

        float[] tSteep = target.Steep, tLiquid = target.Liquid, tCover = target.ObjectCover, tWalk = target.Walkable;
        for (int dy = 0; dy < size; dy++)
        {
            int dstRow = dy * size;
            for (int dx = 0; dx < size; dx++)
            {
                (int tx, int ty) = transform.TransformCoords(dx, dy, size);
                int ti = (ty * size) + tx;
                int di = dstRow + dx;
                steep[di] = tSteep[ti];
                liquid[di] = tLiquid[ti];
                cover[di] = tCover[ti];
                walkable[di] = tWalk[ti];
            }
        }

        return new Pm4MprrTileFeatures(target.MapName, target.TileX, target.TileY, size, steep, liquid, cover, walkable, target.ActiveFraction);
    }

    private static (float Score, float SteepIoU, float LiquidIoU, float CoverIoU, float WalkableIoU)
        ComputeWeightedScoreAligned(
            Pm4MprrTileFeatures alignedTarget,
            Pm4MprrTileFeatures donor,
            Pm4MprrMatchOptions options)
    {
        int len = alignedTarget.Steep.Length;
        if (len == 0)
            return (0f, 0f, 0f, 0f, 0f);

        double sMin = 0, sMax = 0, lMin = 0, lMax = 0, cMin = 0, cMax = 0, wMin = 0, wMax = 0;
        float[] tSteep = alignedTarget.Steep, dSteep = donor.Steep, tLiquid = alignedTarget.Liquid, dLiquid = donor.Liquid;
        float[] tCover = alignedTarget.ObjectCover, dCover = donor.ObjectCover, tWalk = alignedTarget.Walkable, dWalk = donor.Walkable;

        for (int i = 0; i < len; i++)
        {
            float ts = tSteep[i], ds = dSteep[i];
            sMin += ts < ds ? ts : ds;
            sMax += ts > ds ? ts : ds;

            float tl = tLiquid[i], dl = dLiquid[i];
            lMin += tl < dl ? tl : dl;
            lMax += tl > dl ? tl : dl;

            float tc = tCover[i], dc = dCover[i];
            cMin += tc < dc ? tc : dc;
            cMax += tc > dc ? tc : dc;

            float tw = tWalk[i], dw = dWalk[i];
            wMin += tw < dw ? tw : dw;
            wMax += tw > dw ? tw : dw;
        }

        float weightSum = 0f, weightedSum = 0f;
        float steepIoU = AccumulateChannel(sMin, sMax, options.SteepWeight, ref weightSum, ref weightedSum);
        float liquidIoU = AccumulateChannel(lMin, lMax, options.LiquidWeight, ref weightSum, ref weightedSum);
        float coverIoU = AccumulateChannel(cMin, cMax, options.CoverWeight, ref weightSum, ref weightedSum);
        float walkableIoU = AccumulateChannel(wMin, wMax, options.WalkableWeight, ref weightSum, ref weightedSum);
        float score = weightSum > 1e-6f ? weightedSum / weightSum : 0f;
        return (score, steepIoU, liquidIoU, coverIoU, walkableIoU);
    }

    private static float AccumulateChannel(double minSum, double maxSum, float weight, ref float weightSum, ref float weightedSum)
    {
        if (maxSum < EmptyChannelEpsilon)
            return 0f;

        float iou = (float)(minSum / maxSum);
        if (weight > 0f)
        {
            weightedSum += iou * weight;
            weightSum += weight;
        }
        return iou;
    }

    private static void RunIndexed(int targetCount, int donorCount, Action<int> body)
    {
        if (targetCount > 1 && donorCount >= 8)
            Parallel.For(0, targetCount, body);
        else
        {
            for (int i = 0; i < targetCount; i++)
                body(i);
        }
    }

    private static List<Pm4MprrTileFeatures> BuildContiguousBlocks(
        Dictionary<(int X, int Y), Pm4MprrTileFeatures> grid,
        string mapName,
        int blockSize,
        int cellRes,
        float minActiveFraction)
    {
        List<Pm4MprrTileFeatures> blocks = [];
        int stitchedSide = blockSize * cellRes;
        int stitchedCells = stitchedSide * stitchedSide;

        foreach (var (ox, oy) in grid.Keys.OrderBy(static k => k.Y).ThenBy(static k => k.X))
        {
            bool complete = true;
            float activeSum = 0f;
            for (int by = 0; by < blockSize && complete; by++)
            {
                for (int bx = 0; bx < blockSize; bx++)
                {
                    if (!grid.TryGetValue((ox + bx, oy + by), out Pm4MprrTileFeatures? tile))
                    {
                        complete = false;
                        break;
                    }
                    activeSum += tile.ActiveFraction;
                }
            }

            if (!complete)
                continue;

            float avgActive = activeSum / (blockSize * blockSize);
            if (avgActive < minActiveFraction)
                continue;

            if (blockSize == 1)
            {
                Pm4MprrTileFeatures single = grid[(ox, oy)];
                blocks.Add(single.MapName == mapName ? single : single with { MapName = mapName });
                continue;
            }

            float[] steep = new float[stitchedCells];
            float[] liquid = new float[stitchedCells];
            float[] cover = new float[stitchedCells];
            float[] walkable = new float[stitchedCells];
            for (int by = 0; by < blockSize; by++)
            {
                for (int bx = 0; bx < blockSize; bx++)
                {
                    Pm4MprrTileFeatures tile = grid[(ox + bx, oy + by)];
                    for (int py = 0; py < cellRes; py++)
                    {
                        int srcOffset = py * cellRes;
                        int dstOffset = ((by * cellRes + py) * stitchedSide) + (bx * cellRes);
                        Array.Copy(tile.Steep, srcOffset, steep, dstOffset, cellRes);
                        Array.Copy(tile.Liquid, srcOffset, liquid, dstOffset, cellRes);
                        Array.Copy(tile.ObjectCover, srcOffset, cover, dstOffset, cellRes);
                        Array.Copy(tile.Walkable, srcOffset, walkable, dstOffset, cellRes);
                    }
                }
            }

            blocks.Add(new Pm4MprrTileFeatures(mapName, ox, oy, stitchedSide, steep, liquid, cover, walkable, avgActive));
        }

        return blocks;
    }

    private static int CompareMatchKeys(
        float scoreA, string mapA, int xA, int yA, Pm4D4Transform tA,
        float scoreB, string mapB, int xB, int yB, Pm4D4Transform tB)
    {
        int cmp = scoreB.CompareTo(scoreA);
        if (cmp != 0) return cmp;
        cmp = StringComparer.OrdinalIgnoreCase.Compare(mapA, mapB);
        if (cmp != 0) return cmp;
        cmp = StringComparer.Ordinal.Compare(mapA, mapB);
        if (cmp != 0) return cmp;
        cmp = xA.CompareTo(xB);
        if (cmp != 0) return cmp;
        cmp = yA.CompareTo(yB);
        if (cmp != 0) return cmp;
        return tA.CompareTo(tB);
    }
}
