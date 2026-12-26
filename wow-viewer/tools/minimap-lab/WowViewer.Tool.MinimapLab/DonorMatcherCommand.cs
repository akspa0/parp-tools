using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

public enum DonorMatchGranularity
{
    Tile,
    Chunk4,
    Chunk2,
    Both,
    Multi,
}

public sealed record DonorMatchOptions(
    string MapName,
    IReadOnlyList<string> ClientRoots,
    string? IndexPath = null,
    string? SaveIndexPath = null,
    string? GuideMapDir = null,
    string? PredDir = null,
    string? MinimapDir = null,
    string OutputManifestPath = "",
    IReadOnlyList<string>? DonorMapFilter = null,
    int TopK = 3,
    float MinCombinedScore = 0.72f,
    bool AllowD4Rotations = true,
    bool SkipRealAdts = true,
    DonorMatchGranularity Granularity = DonorMatchGranularity.Both,
    int ChunkStride = 4,
    IReadOnlyList<string>? ExcludeMaps = null,
    bool AllowSelfMap = false,
    bool IncludeFlatDonors = false);

public sealed record DonorCandidateMatch(
    string ClientRoot,
    string ClientTag,
    string DonorMap,
    string DonorFormat,
    int DonorTileX,
    int DonorTileY,
    string Transform,
    float HeightCorr,
    float HeightRmseYd,
    float ZScale,
    float ZOffset,
    float MinimapCorr,
    float AlbedoCorr,
    float CombinedScore,
    string Confidence);

public sealed record DonorChunkCandidateMatch(
    string ClientRoot,
    string ClientTag,
    string DonorMap,
    string DonorFormat,
    int DonorTileX,
    int DonorTileY,
    int DonorChunkX,
    int DonorChunkY,
    int SizeChunks,
    string Transform,
    float HeightCorr,
    float HeightRmseYd,
    float ZScale,
    float ZOffset,
    float MinimapCorr,
    float AlbedoCorr,
    float CombinedScore,
    string Confidence,
    int HeightChunks = 0);

public sealed record TargetChunkPatchMatchRow(
    int TargetChunkX,
    int TargetChunkY,
    int SizeChunks,
    bool HasTargetWdl,
    DonorChunkCandidateMatch? Best,
    IReadOnlyList<DonorChunkCandidateMatch> TopCandidates,
    int HeightChunks = 0);

public sealed record TargetDonorMatchRow(
    int TileX,
    int TileY,
    bool HasTargetWdl,
    bool HasTargetPred,
    bool HasTargetMinimap,
    DonorCandidateMatch? Best,
    IReadOnlyList<DonorCandidateMatch> TopCandidates,
    IReadOnlyList<TargetChunkPatchMatchRow>? ChunkPatches = null);

public sealed record DonorMatchManifest(
    int Version,
    string TargetMap,
    DateTimeOffset CreatedUtc,
    int TargetTileCount,
    int DonorPoolCount,
    int MatchedExactOrHigh,
    int MatchedMedium,
    IReadOnlyList<TargetDonorMatchRow> Tiles,
    string Granularity = "Both",
    int MatchedChunkPatches = 0);

/// <summary>
/// In-memory signal bundle for a single target tile used by <see cref="DonorMatcherCommand.MatchInMemory"/>.
/// </summary>
public sealed record TargetTileSignals(
    int TileX,
    int TileY,
    float[]? TargetWdl17 = null,
    float[]? TargetPredHeight17 = null,
    byte[]? TargetMinimap32Rgb = null,
    byte[]? TargetAlbedo32Rgb = null);

/// <summary>
/// Multi-signal (WDL/height relief + minimap/albedo RGB) D4-invariant donor tile, 4x4-chunk, and 2x2-chunk patch matcher.
/// Matches target tiles and sub-tile quadrants against indexed client donor tiles across all 8 dihedral orientations.
/// </summary>
public static partial class DonorMatcherCommand
{
    public const int CurrentManifestVersion = 2;
    public const int ChunkPatchSizeChunks = 4;
    public const int FineChunkPatchSizeChunks = 2;
    public const int WidePatchWidth = 8;
    public const int WidePatchHeight = 2;

    private const int MaxTileCoord = 63;
    private const int MaxChunkStart = TerrainVertexLattice.ChunksPerAxis - ChunkPatchSizeChunks;
    private const float FlatTargetHeightStd = 2.0f;
    private const float FlatTargetMinimapStd = 4.0f;
    private const float MinVectorNorm = DonorChunkMatcherKernel.MinVectorNorm;
    private const float MinZScale = DonorChunkMatcherKernel.MinZScale;
    private const float MaxZScale = DonorChunkMatcherKernel.MaxZScale;

    public static DonorMatchGranularity ParseGranularity(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return DonorMatchGranularity.Both;

        return raw.Trim().ToLowerInvariant() switch
        {
            "tile" => DonorMatchGranularity.Tile,
            "chunk4" => DonorMatchGranularity.Chunk4,
            "chunk2" => DonorMatchGranularity.Chunk2,
            "both" => DonorMatchGranularity.Both,
            "multi" => DonorMatchGranularity.Multi,
            _ => throw new ArgumentException(
                $"Invalid donor match granularity '{raw}'. Expected 'tile', 'chunk4', 'chunk2', 'both', or 'multi'.",
                nameof(raw)),
        };
    }

    private static readonly DonorDihedralTransform[] AllD4Transforms =
    [
        DonorDihedralTransform.Identity,
        DonorDihedralTransform.Rot90,
        DonorDihedralTransform.Rot180,
        DonorDihedralTransform.Rot270,
        DonorDihedralTransform.FlipX,
        DonorDihedralTransform.FlipY,
        DonorDihedralTransform.Transpose,
        DonorDihedralTransform.AntiTranspose,
    ];

    private static readonly DonorDihedralTransform[] IdentityOnlyTransforms =
    [
        DonorDihedralTransform.Identity,
    ];

    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = true,
    };

    public static DonorMatchManifest Match(
        DonorMatchOptions options,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapName);
        if (options.TopK <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"TopK must be >= 1, got {options.TopK}.");
        if (!float.IsFinite(options.MinCombinedScore) || options.MinCombinedScore < 0f || options.MinCombinedScore > 1f)
            throw new ArgumentOutOfRangeException(nameof(options), $"MinCombinedScore must be in [0, 1], got {options.MinCombinedScore}.");
        ValidateChunkStride(options.ChunkStride);

        TextWriter logOut = output ?? Console.Out;
        TextWriter logErr = error ?? Console.Error;

        string mapName = options.MapName.Trim();
        DonorIndexFile donorIndex = ResolveDonorIndex(options, logOut, logErr);

        IReadOnlyList<DonorTileDescriptor> donorPool = FilterDonorPool(
            donorIndex.Tiles, options.DonorMapFilter, options.ExcludeMaps, mapName, options.AllowSelfMap);
        logOut.WriteLine(
            $"Donor pool ready: {donorPool.Count} tile(s) (granularity={options.Granularity}, chunkStride={options.ChunkStride}, allowD4={options.AllowD4Rotations}, minScore={options.MinCombinedScore:F2}).");

        List<TargetTileSignals> targets = LoadTargetSignals(options, mapName, logOut, logErr);
        logOut.WriteLine($"Target tiles collected for '{mapName}': {targets.Count} tile(s).");

        DonorMatchManifest manifest = MatchInMemoryInternal(
            mapName,
            donorPool,
            targets,
            options.TopK,
            options.MinCombinedScore,
            options.AllowD4Rotations,
            options.Granularity,
            options.ChunkStride,
            logOut);

        if (!string.IsNullOrWhiteSpace(options.OutputManifestPath))
        {
            string fullOutPath = Path.GetFullPath(options.OutputManifestPath);
            string? outDir = Path.GetDirectoryName(fullOutPath);
            if (!string.IsNullOrEmpty(outDir))
                Directory.CreateDirectory(outDir);

            File.WriteAllText(fullOutPath, JsonSerializer.Serialize(manifest, ManifestJsonOptions));
            logOut.WriteLine($"Wrote donor match manifest: {fullOutPath}");
        }

        PrintSummaryTable(manifest, logOut);
        return manifest;
    }

    public static DonorMatchManifest MatchInMemory(
        string targetMap,
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        int topK = 3,
        float minCombinedScore = 0.72f,
        bool allowD4Rotations = true,
        DonorMatchGranularity granularity = DonorMatchGranularity.Both,
        int chunkStride = 4) =>
        MatchInMemoryInternal(
            targetMap,
            donorPool,
            targets,
            topK,
            minCombinedScore,
            allowD4Rotations,
            granularity,
            chunkStride,
            logOut: null);

    private static DonorMatchManifest MatchInMemoryInternal(
        string targetMap,
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        int topK,
        float minCombinedScore,
        bool allowD4Rotations,
        DonorMatchGranularity granularity,
        int chunkStride,
        TextWriter? logOut)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targetMap);
        ArgumentNullException.ThrowIfNull(donorPool);
        ArgumentNullException.ThrowIfNull(targets);
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), $"TopK must be >= 1, got {topK}.");
        ValidateChunkStride(chunkStride);

        DonorDihedralTransform[] transforms = allowD4Rotations ? AllD4Transforms : IdentityOnlyTransforms;

        List<TargetTileSignals> orderedTargets = targets
            .OrderBy(static t => t.TileY)
            .ThenBy(static t => t.TileX)
            .ToList();

        TargetDonorMatchRow?[] tileRows = new TargetDonorMatchRow?[orderedTargets.Count];
        if (granularity is DonorMatchGranularity.Tile or DonorMatchGranularity.Both or DonorMatchGranularity.Multi)
        {
            PreparedDonor[] preparedDonors = PrepareDonors(donorPool, transforms);
            Stopwatch tileSw = Stopwatch.StartNew();
            object logLock = new();
            int completed = 0;
            int totalTargets = orderedTargets.Count;

            Parallel.For(0, totalTargets, i =>
            {
                tileRows[i] = MatchSingleTarget(orderedTargets[i], preparedDonors, transforms, topK, minCombinedScore);

                int done = Interlocked.Increment(ref completed);
                if (logOut is not null && (done % 100 == 0 || done == totalTargets))
                {
                    double elapsedSec = Math.Max(1e-3, tileSw.Elapsed.TotalSeconds);
                    double rate = done / elapsedSec;
                    string etaSuffix = done < totalTargets && rate > 1e-6
                        ? $" | eta {(totalTargets - done) / rate:F1}s"
                        : string.Empty;
                    lock (logLock)
                    {
                        logOut.WriteLine(
                            $"  [tile {done}/{totalTargets} | {rate:F1} tiles/s | elapsed {elapsedSec:F1}s{etaSuffix}]");
                    }
                }
            });
        }

        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>>? chunk4MatchesByTile = null;
        Dictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>> coveredChunksByTile = new();
        if (granularity is DonorMatchGranularity.Chunk4 or DonorMatchGranularity.Both or DonorMatchGranularity.Multi)
        {
            List<TargetTileSignals> chunkTargets = new(orderedTargets.Count);
            for (int i = 0; i < orderedTargets.Count; i++)
            {
                if (granularity == DonorMatchGranularity.Chunk4 || tileRows[i]?.Best is null)
                    chunkTargets.Add(orderedTargets[i]);
            }

            if (chunkTargets.Count > 0)
            {
                chunk4MatchesByTile = MatchChunkPatchesInternal(
                    donorPool,
                    chunkTargets,
                    topK,
                    minCombinedScore,
                    allowD4Rotations,
                    chunkStride,
                    ChunkPatchSizeChunks,
                    coveredChunksByTile: null,
                    logOut: logOut);
                AccumulateCoveredChunks(chunk4MatchesByTile, coveredChunksByTile);
            }
        }

        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>>? wideMatchesByTile = null;
        if (granularity == DonorMatchGranularity.Multi)
        {
            List<TargetTileSignals> wideTargets = [];
            for (int i = 0; i < orderedTargets.Count; i++)
            {
                if (tileRows[i]?.Best is null)
                    wideTargets.Add(orderedTargets[i]);
            }

            if (wideTargets.Count > 0)
            {
                DonorDihedralTransform[] wideTransforms = allowD4Rotations ? AllD4Transforms : IdentityOnlyTransforms;
                wideMatchesByTile = WideChunkPatchMatcher.MatchWidePatches(
                    donorPool,
                    wideTargets,
                    wideTransforms,
                    topK,
                    minCombinedScore,
                    chunkStride,
                    coveredChunksByTile,
                    logOut);
                AccumulateCoveredChunks(wideMatchesByTile, coveredChunksByTile);
            }
        }

        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>>? chunk2MatchesByTile = null;
        if (granularity is DonorMatchGranularity.Chunk2 or DonorMatchGranularity.Multi)
        {
            List<TargetTileSignals> chunk2Targets = new(orderedTargets.Count);
            for (int i = 0; i < orderedTargets.Count; i++)
            {
                if (granularity == DonorMatchGranularity.Chunk2)
                {
                    chunk2Targets.Add(orderedTargets[i]);
                    continue;
                }

                if (tileRows[i]?.Best is not null)
                    continue;

                TargetTileSignals target = orderedTargets[i];
                (int TileX, int TileY) key = (target.TileX, target.TileY);
                if (coveredChunksByTile.TryGetValue(key, out HashSet<(int ChunkX, int ChunkY)>? covered) &&
                    covered.Count >= TerrainVertexLattice.ChunksPerAxis * TerrainVertexLattice.ChunksPerAxis)
                    continue;

                chunk2Targets.Add(target);
            }

            if (chunk2Targets.Count > 0)
            {
                chunk2MatchesByTile = MatchChunkPatchesInternal(
                    donorPool,
                    chunk2Targets,
                    topK,
                    minCombinedScore,
                    allowD4Rotations,
                    chunkStride,
                    FineChunkPatchSizeChunks,
                    granularity == DonorMatchGranularity.Multi ? coveredChunksByTile : null,
                    logOut: logOut);
            }
        }

        List<TargetDonorMatchRow> finalRows = new(orderedTargets.Count);
        int matchedExactOrHigh = 0;
        int matchedMedium = 0;
        int matchedChunkPatches = 0;

        for (int i = 0; i < orderedTargets.Count; i++)
        {
            TargetTileSignals target = orderedTargets[i];
            TargetDonorMatchRow? row = tileRows[i];
            (int TileX, int TileY) key = (target.TileX, target.TileY);

            IReadOnlyList<TargetChunkPatchMatchRow>? acceptedPatches = CombineChunkPatchLists(
                chunk4MatchesByTile is not null && chunk4MatchesByTile.TryGetValue(key, out var c4) ? c4 : null,
                wideMatchesByTile is not null && wideMatchesByTile.TryGetValue(key, out var wide) ? wide : null,
                chunk2MatchesByTile is not null && chunk2MatchesByTile.TryGetValue(key, out var c2) ? c2 : null);

            if (acceptedPatches is not null)
                matchedChunkPatches += acceptedPatches.Count;

            if (row is not null)
            {
                if (acceptedPatches is not null)
                    row = row with { ChunkPatches = acceptedPatches };

                finalRows.Add(row);
                if (row.Best is not null)
                {
                    if (row.Best.Confidence is "Exact" or "High")
                        matchedExactOrHigh++;
                    else if (row.Best.Confidence == "Medium")
                        matchedMedium++;
                }
            }
            else if (acceptedPatches is not null ||
                     (granularity is DonorMatchGranularity.Chunk4 or DonorMatchGranularity.Chunk2 && HasNonFlatTargetSignals(target)))
            {
                bool hasTargetWdl = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount };
                bool hasTargetPred = target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount };
                bool hasTargetMinimap = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb) is not null;

                finalRows.Add(new TargetDonorMatchRow(
                    TileX: target.TileX,
                    TileY: target.TileY,
                    HasTargetWdl: hasTargetWdl,
                    HasTargetPred: hasTargetPred,
                    HasTargetMinimap: hasTargetMinimap,
                    Best: null,
                    TopCandidates: [],
                    ChunkPatches: acceptedPatches));
            }
        }

        return new DonorMatchManifest(
            Version: CurrentManifestVersion,
            TargetMap: targetMap.Trim(),
            CreatedUtc: DateTimeOffset.UtcNow,
            TargetTileCount: finalRows.Count,
            DonorPoolCount: donorPool.Count,
            MatchedExactOrHigh: matchedExactOrHigh,
            MatchedMedium: matchedMedium,
            Tiles: finalRows,
            Granularity: granularity.ToString(),
            MatchedChunkPatches: matchedChunkPatches);
    }

    /// <summary>
    /// Sub-tile <paramref name="sizeChunks"/>x<paramref name="sizeChunks"/> chunk
    /// (<c>4x4</c>: <c>5x5</c> outer height + <c>8x8x3</c> RGB; <c>2x2</c>: <c>3x3</c> outer height + <c>4x4x3</c> RGB)
    /// D4-invariant donor matcher. Slices each target tile into non-overlapping patches and matches against sliding
    /// windows across all donor tiles in <paramref name="donorPool"/>.
    /// </summary>
    public static IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> MatchChunkPatchesInMemory(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        int topK = 3,
        float minCombinedScore = 0.72f,
        bool allowD4Rotations = true,
        int chunkStride = 4,
        int sizeChunks = ChunkPatchSizeChunks) =>
        MatchChunkPatchesInternal(
            donorPool,
            targets,
            topK,
            minCombinedScore,
            allowD4Rotations,
            chunkStride,
            sizeChunks,
            coveredChunksByTile: null);

    private static IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> MatchChunkPatchesInternal(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        int topK,
        float minCombinedScore,
        bool allowD4Rotations,
        int chunkStride,
        int sizeChunks,
        IReadOnlyDictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>>? coveredChunksByTile,
        TextWriter? logOut = null)
    {
        ArgumentNullException.ThrowIfNull(donorPool);
        ArgumentNullException.ThrowIfNull(targets);
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), $"TopK must be >= 1, got {topK}.");
        if (sizeChunks is not (ChunkPatchSizeChunks or FineChunkPatchSizeChunks))
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be {ChunkPatchSizeChunks} or {FineChunkPatchSizeChunks}, got {sizeChunks}.");
        ValidateChunkStride(chunkStride);

        DonorDihedralTransform[] transforms = allowD4Rotations ? AllD4Transforms : IdentityOnlyTransforms;
        return DonorChunkMatcherKernel.MatchChunkPatches(
            donorPool,
            targets,
            transforms,
            topK,
            minCombinedScore,
            chunkStride,
            sizeChunks,
            coveredChunksByTile,
            logOut);
    }

    private static void AccumulateCoveredChunks(
        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> matchesByTile,
        Dictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>> coveredChunksByTile)
    {
        foreach (((int TileX, int TileY) key, IReadOnlyList<TargetChunkPatchMatchRow> patches) in matchesByTile)
        {
            if (!coveredChunksByTile.TryGetValue(key, out HashSet<(int ChunkX, int ChunkY)>? covered))
            {
                covered = [];
                coveredChunksByTile[key] = covered;
            }
            foreach (TargetChunkPatchMatchRow patch in patches)
            {
                int height = patch.HeightChunks > 0 ? patch.HeightChunks : patch.SizeChunks;
                for (int sy = 0; sy < height; sy++)
                    for (int sx = 0; sx < patch.SizeChunks; sx++)
                        covered.Add((patch.TargetChunkX + sx, patch.TargetChunkY + sy));
            }
        }
    }

    private static IReadOnlyList<TargetChunkPatchMatchRow>? CombineChunkPatchLists(
        IReadOnlyList<TargetChunkPatchMatchRow>? chunk4,
        IReadOnlyList<TargetChunkPatchMatchRow>? wide,
        IReadOnlyList<TargetChunkPatchMatchRow>? chunk2)
    {
        bool has4 = chunk4 is { Count: > 0 };
        bool hasWide = wide is { Count: > 0 };
        bool has2 = chunk2 is { Count: > 0 };
        int total = (has4 ? chunk4!.Count : 0) + (hasWide ? wide!.Count : 0) + (has2 ? chunk2!.Count : 0);
        if (total == 0)
            return null;
        if (total == 1)
            return has4 ? chunk4 : (hasWide ? wide : chunk2);

        List<TargetChunkPatchMatchRow> combined = new(total);
        if (has4) combined.AddRange(chunk4!);
        if (hasWide) combined.AddRange(wide!);
        if (has2) combined.AddRange(chunk2!);
        return combined;
    }

    private static DonorIndexFile ResolveDonorIndex(DonorMatchOptions options, TextWriter logOut, TextWriter logErr)
    {
        if (!string.IsNullOrWhiteSpace(options.IndexPath) && File.Exists(options.IndexPath))
        {
            DonorIndexFile loaded = DonorClientIndex.Load(options.IndexPath);
            logOut.WriteLine($"Loaded donor index '{Path.GetFullPath(options.IndexPath)}': {loaded.Tiles.Count} tile(s).");
            return loaded;
        }

        if (options.ClientRoots is null || options.ClientRoots.Count == 0)
        {
            if (!string.IsNullOrWhiteSpace(options.IndexPath))
                throw new FileNotFoundException($"Donor index not found and no --client-root provided: '{Path.GetFullPath(options.IndexPath)}'.", options.IndexPath);

            return new DonorIndexFile(DonorClientIndex.CurrentVersion, DateTimeOffset.UtcNow, [], []);
        }

        DonorIndexFile built = DonorClientIndex.BuildFromClients(
            options.ClientRoots,
            options.DonorMapFilter,
            skipFlat: !options.IncludeFlatDonors,
            output: logOut,
            error: logErr);

        string? savePath = !string.IsNullOrWhiteSpace(options.SaveIndexPath)
            ? options.SaveIndexPath
            : null;
        if (!string.IsNullOrWhiteSpace(savePath))
        {
            DonorClientIndex.Save(savePath, built);
            logOut.WriteLine($"Saved donor index cache: {Path.GetFullPath(savePath)}");
        }

        return built;
    }

    private static IReadOnlyList<DonorTileDescriptor> FilterDonorPool(
        IReadOnlyList<DonorTileDescriptor> tiles,
        IReadOnlyList<string>? mapFilter,
        IReadOnlyList<string>? excludeMaps = null,
        string? targetMapName = null,
        bool allowSelfMap = false)
    {
        HashSet<string>? allowed = null;
        if (mapFilter is { Count: > 0 })
        {
            HashSet<string> set = new(StringComparer.OrdinalIgnoreCase);
            foreach (string item in mapFilter)
                if (!string.IsNullOrWhiteSpace(item)) set.Add(item.Trim());
            if (set.Count > 0) allowed = set;
        }
        HashSet<string> excluded = new(StringComparer.OrdinalIgnoreCase);
        if (excludeMaps is { Count: > 0 })
            foreach (string item in excludeMaps)
                if (!string.IsNullOrWhiteSpace(item)) excluded.Add(item.Trim());
        if (!allowSelfMap && !string.IsNullOrWhiteSpace(targetMapName) && (allowed is null || !allowed.Contains(targetMapName)))
            excluded.Add(targetMapName.Trim());
        return tiles.Where(t => (allowed is null || allowed.Contains(t.MapName)) && !excluded.Contains(t.MapName)).ToArray();
    }

    private static List<TargetTileSignals> LoadTargetSignals(
        DonorMatchOptions options,
        string mapName,
        TextWriter logOut,
        TextWriter logErr)
    {
        HashSet<(int X, int Y)> realAdtTiles = [];
        Dictionary<(int X, int Y), float[]> wdlByTile = [];
        Dictionary<(int X, int Y), float[]> predHeightByTile = [];
        Dictionary<(int X, int Y), byte[]> minimapByTile = [];
        Dictionary<(int X, int Y), byte[]> albedoByTile = [];

        if (!string.IsNullOrWhiteSpace(options.GuideMapDir) && Directory.Exists(options.GuideMapDir))
        {
            string fullGuideDir = Path.GetFullPath(options.GuideMapDir);

            if (options.SkipRealAdts)
            {
                Regex adtPattern = new(
                    $"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.adt$",
                    RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

                foreach (string path in Directory.EnumerateFiles(fullGuideDir, "*.adt", SearchOption.TopDirectoryOnly))
                {
                    Match m = adtPattern.Match(Path.GetFileName(path));
                    if (m.Success && TryParseCoordPair(m.Groups["x"].Value, m.Groups["y"].Value, out int tx, out int ty))
                        realAdtTiles.Add((tx, ty));
                }
            }

            string expectedWdlName = $"{mapName}.wdl";
            string exactWdlPath = Path.Combine(fullGuideDir, expectedWdlName);
            string? wdlPath = File.Exists(exactWdlPath)
                ? exactWdlPath
                : Directory.EnumerateFiles(fullGuideDir, "*.wdl", SearchOption.TopDirectoryOnly)
                    .FirstOrDefault(p => string.Equals(Path.GetFileName(p), expectedWdlName, StringComparison.OrdinalIgnoreCase));

            if (wdlPath is not null)
            {
                try
                {
                    WdlSummary wdl = WdlSummaryReader.Read(wdlPath);
                    foreach (WdlTileSummary tile in wdl.Tiles)
                    {
                        float[] outer17 = new float[DonorClientIndex.OuterHeightCount];
                        for (int i = 0; i < outer17.Length; i++)
                            outer17[i] = tile.OuterHeights[i];
                        wdlByTile[(tile.TileX, tile.TileY)] = outer17;
                    }
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException)
                {
                    logErr.WriteLine($"Warning: failed to read target WDL '{wdlPath}': {ex.Message}");
                }
            }
        }

        if (!string.IsNullOrWhiteSpace(options.PredDir) && Directory.Exists(options.PredDir))
        {
            LoadPredictionDirectorySignals(
                Path.GetFullPath(options.PredDir),
                mapName,
                predHeightByTile,
                minimapByTile,
                albedoByTile,
                logErr);
        }

        if (!string.IsNullOrWhiteSpace(options.MinimapDir) && Directory.Exists(options.MinimapDir))
        {
            LoadMinimapDirectorySignals(
                Path.GetFullPath(options.MinimapDir),
                mapName,
                minimapByTile);
        }

        HashSet<(int X, int Y)> allCoords = [];
        foreach (var k in wdlByTile.Keys) allCoords.Add(k);
        foreach (var k in predHeightByTile.Keys) allCoords.Add(k);
        foreach (var k in minimapByTile.Keys) allCoords.Add(k);
        foreach (var k in albedoByTile.Keys) allCoords.Add(k);

        if (options.SkipRealAdts && realAdtTiles.Count > 0)
        {
            int skippedReal = allCoords.RemoveWhere(realAdtTiles.Contains);
            if (skippedReal > 0)
                logOut.WriteLine($"Skipped {skippedReal} tile(s) with real root ADTs in guide directory.");
        }

        List<TargetTileSignals> targets = new(allCoords.Count);
        foreach ((int tx, int ty) coord in allCoords.OrderBy(static c => c.Y).ThenBy(static c => c.X))
        {
            wdlByTile.TryGetValue(coord, out float[]? wdl17);
            predHeightByTile.TryGetValue(coord, out float[]? pred17);
            minimapByTile.TryGetValue(coord, out byte[]? mm16);
            albedoByTile.TryGetValue(coord, out byte[]? alb16);
            targets.Add(new TargetTileSignals(coord.tx, coord.ty, wdl17, pred17, mm16, alb16));
        }

        return targets;
    }

    private static void LoadPredictionDirectorySignals(
        string fullPredDir,
        string mapName,
        Dictionary<(int X, int Y), float[]> predHeightByTile,
        Dictionary<(int X, int Y), byte[]> minimapByTile,
        Dictionary<(int X, int Y), byte[]> albedoByTile,
        TextWriter logErr)
    {
        List<string> directories = [fullPredDir];
        directories.AddRange(Directory.EnumerateDirectories(fullPredDir, "*", SearchOption.AllDirectories));
        directories.Sort(StringComparer.OrdinalIgnoreCase);

        foreach (string dir in directories)
        {
            if (!TryResolvePredFolderIdentity(dir, out int tx, out int ty, out string? folderMap))
                continue;

            if (!MatchesMapName(fullPredDir, dir, folderMap, mapName))
                continue;

            (int X, int Y) coord = (tx, ty);

            string? heightPath = SelectFirstExisting(dir, "h_mcvt_pred.npy", "h_mcvt.npy");
            if (heightPath is not null && !predHeightByTile.ContainsKey(coord))
            {
                try
                {
                    float[,] h257 = NpyReader.Read2DFloat32(heightPath);
                    if (h257.GetLength(0) == DonorClientIndex.DenseGridSize &&
                        h257.GetLength(1) == DonorClientIndex.DenseGridSize)
                    {
                        predHeightByTile[coord] = DonorClientIndex.DownsampleHeight257ToOuter17(h257);
                    }
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException)
                {
                    logErr.WriteLine($"Warning: skipping unreadable prediction height '{heightPath}': {ex.Message}");
                }
            }

            string? minimapPath = SelectFirstExisting(dir, "i_input.png", "i_real.png", "i_clean.png");
            if (minimapPath is not null && !minimapByTile.ContainsKey(coord))
            {
                byte[]? thumb = DonorClientIndex.LoadImageToThumb32Rgb(minimapPath, out _);
                if (thumb is not null)
                    minimapByTile[coord] = thumb;
            }

            string? albedoPath = SelectFirstExisting(dir, "a_albedo_pred.png", "a_albedo.png");
            if (albedoPath is not null && !albedoByTile.ContainsKey(coord))
            {
                byte[]? thumb = DonorClientIndex.LoadImageToThumb32Rgb(albedoPath, out _);
                if (thumb is not null)
                    albedoByTile[coord] = thumb;
            }
        }
    }

    private static void LoadMinimapDirectorySignals(
        string fullMinimapDir,
        string mapName,
        Dictionary<(int X, int Y), byte[]> minimapByTile)
    {
        List<string> searchDirs = [fullMinimapDir];
        string nestedMapDir = Path.Combine(fullMinimapDir, mapName);
        if (Directory.Exists(nestedMapDir))
            searchDirs.Add(nestedMapDir);

        foreach (string dir in searchDirs)
        {
            foreach (string file in Directory.EnumerateFiles(dir, "*", SearchOption.TopDirectoryOnly)
                         .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
            {
                string ext = Path.GetExtension(file);
                bool isBlp = string.Equals(ext, ".blp", StringComparison.OrdinalIgnoreCase);
                bool isImage = string.Equals(ext, ".png", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(ext, ".jpg", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(ext, ".jpeg", StringComparison.OrdinalIgnoreCase);

                if (!isBlp && !isImage)
                    continue;

                string stem = Path.GetFileNameWithoutExtension(file);
                if (!TryParseMinimapStem(stem, mapName, out int tx, out int ty))
                    continue;

                byte[]? thumb = isBlp
                    ? TryReadAndDecodeBlpThumb(file)
                    : DonorClientIndex.LoadImageToThumb32Rgb(file, out _);

                if (thumb is not null)
                    minimapByTile[(tx, ty)] = thumb;
            }
        }
    }

    private static byte[]? TryReadAndDecodeBlpThumb(string filePath)
    {
        try
        {
            byte[] bytes = File.ReadAllBytes(filePath);
            return DonorClientIndex.DecodeBlpToThumb32Rgb(bytes, out _);
        }
        catch
        {
            return null;
        }
    }

    private static PreparedDonor[] PrepareDonors(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        DonorDihedralTransform[] transforms)
    {
        PreparedDonor[] prepared = new PreparedDonor[donorPool.Count];
        int tCount = transforms.Length;

        Parallel.For(0, donorPool.Count, i =>
        {
            DonorTileDescriptor d = donorPool[i];
            float[]?[] heightUnits = new float[]?[tCount];
            float heightMean = 0f;
            float heightStd = 0f;
            bool hasHeight = false;

            if (d.Outer17 is { Length: DonorClientIndex.OuterHeightCount })
            {
                DonorClientIndex.ComputeHeightStats(d.Outer17, out heightMean, out heightStd);
                if (heightStd >= MinVectorNorm)
                {
                    hasHeight = true;
                    for (int t = 0; t < tCount; t++)
                    {
                        float[] transformed = DonorClientIndex.TransformGrid17(d.Outer17, transforms[t]);
                        heightUnits[t] = BuildUnitCenteredVector(transformed, out _, out _);
                    }
                }
            }

            float[]?[] visualUnits = new float[]?[tCount];
            bool hasVisual = false;
            float visualStd = 0f;
            byte[]? thumb32 = DonorClientIndex.ResolveThumb32Rgb(d);
            if (thumb32 is { Length: DonorClientIndex.ThumbRgbByteCount })
            {
                visualStd = DonorClientIndex.ComputeThumbLumaStd(thumb32);
                float[]? baseUnit = BuildUnitCenteredRgbVector(thumb32);
                if (baseUnit is not null)
                {
                    hasVisual = true;
                    for (int t = 0; t < tCount; t++)
                    {
                        byte[] transformed = DonorClientIndex.TransformThumb32(thumb32, transforms[t]);
                        visualUnits[t] = BuildUnitCenteredRgbVector(transformed);
                    }
                }
            }

            prepared[i] = new PreparedDonor(d, hasHeight, heightMean, heightStd, heightUnits, hasVisual, visualStd, visualUnits);
        });

        return prepared;
    }

    private static TargetDonorMatchRow? MatchSingleTarget(
        TargetTileSignals target,
        PreparedDonor[] donors,
        DonorDihedralTransform[] transforms,
        int topK,
        float minCombinedScore)
    {
        bool hasTargetWdl = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount };
        bool hasTargetPred = target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount };
        byte[]? targetMm32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb);
        byte[]? targetAlb32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetAlbedo32Rgb);
        bool hasTargetMinimap = targetMm32 is not null;
        bool hasTargetAlbedo = targetAlb32 is not null;

        float[]? targetHeight17 = hasTargetWdl ? target.TargetWdl17 : target.TargetPredHeight17;
        float targetHeightMean = 0f;
        float targetHeightStd = 0f;
        float[]? targetHeightUnit = null;
        if (targetHeight17 is not null)
        {
            targetHeightUnit = BuildUnitCenteredVector(targetHeight17, out targetHeightMean, out targetHeightStd);
        }

        float targetMmLumaStd = hasTargetMinimap
            ? DonorClientIndex.ComputeThumbLumaStd(targetMm32!)
            : 0f;
        float targetAlbLumaStd = hasTargetAlbedo
            ? DonorClientIndex.ComputeThumbLumaStd(targetAlb32!)
            : 0f;
        float targetVisStd = MathF.Max(targetMmLumaStd, targetAlbLumaStd);

        // Skip completely flat / featureless target tiles.
        if (targetHeightStd < FlatTargetHeightStd && targetVisStd < FlatTargetMinimapStd)
            return null;

        float[]? targetMmUnit = hasTargetMinimap ? BuildUnitCenteredRgbVector(targetMm32!) : null;
        float[]? targetAlbUnit = hasTargetAlbedo ? BuildUnitCenteredRgbVector(targetAlb32!) : null;
        bool targetHasVisual = targetMmUnit is not null || targetAlbUnit is not null;

        if (targetHeightUnit is null && !targetHasVisual)
            return null;

        List<DonorCandidateMatch> bestCandidates = new(topK + 1);
        int tCount = transforms.Length;

        for (int di = 0; di < donors.Length; di++)
        {
            PreparedDonor donor = donors[di];

            // Flat-donor guard: a donor with neither height relief nor visual relief can never
            // be a valid match (blank thumbnails otherwise correlate ~0.999 and score "Exact").
            if (donor.HeightStd < FlatTargetHeightStd && donor.VisualStd < FlatTargetMinimapStd)
                continue;

            bool canCompareHeight = targetHeightUnit is not null && donor.HasHeight;
            bool canCompareMm = targetMmUnit is not null && donor.HasVisual;
            bool canCompareAlb = targetAlbUnit is not null && donor.HasVisual;
            bool canCompareVis = canCompareMm || canCompareAlb;

            if (!canCompareHeight && !canCompareVis)
                continue;

            // When the target carries height signal, a height-less donor is visual-only and
            // must not be allowed to claim a high-confidence whole-tile match.
            if (targetHeightUnit is not null && !canCompareHeight)
                continue;

            DonorCandidateMatch? bestForDonor = null;

            for (int ti = 0; ti < tCount; ti++)
            {
                float heightCorr = 0f;
                float heightRmseYd = 0f;
                float shiftRmseYd = 0f;
                float zScale = 1f;
                float zOffset = 0f;

                if (canCompareHeight)
                {
                    float[]? dUnit = donor.HeightUnits[ti];
                    if (dUnit is not null)
                    {
                        heightCorr = Math.Clamp(DotProduct(targetHeightUnit!, dUnit), -1f, 1f);
                        if (heightCorr <= 0f)
                            continue;
                        float rawScale = donor.HeightStd > MinVectorNorm
                            ? heightCorr * (targetHeightStd / donor.HeightStd)
                            : 1f;
                        zScale = Math.Clamp(rawScale, MinZScale, MaxZScale);
                        zOffset = targetHeightMean - (zScale * donor.HeightMean);

                        float varT = targetHeightStd * targetHeightStd;
                        float varD = donor.HeightStd * donor.HeightStd;
                        float cross = 2f * heightCorr * targetHeightStd * donor.HeightStd;

                        float fitMse = varT + (zScale * zScale * varD) - (zScale * cross);
                        heightRmseYd = fitMse > 0f ? MathF.Sqrt(fitMse) : 0f;

                        float shiftMse = varT + varD - cross;
                        shiftRmseYd = shiftMse > 0f ? MathF.Sqrt(shiftMse) : 0f;
                    }
                }

                float minimapCorr = 0f;
                float albedoCorr = 0f;
                if (canCompareVis)
                {
                    float[]? dVis = donor.VisualUnits[ti];
                    if (dVis is not null)
                    {
                        if (canCompareMm)
                            minimapCorr = Math.Clamp(DotProduct(targetMmUnit!, dVis), -1f, 1f);
                        if (canCompareAlb)
                            albedoCorr = Math.Clamp(DotProduct(targetAlbUnit!, dVis), -1f, 1f);
                    }
                }

                float visualCorr = (canCompareMm && canCompareAlb)
                    ? MathF.Max(minimapCorr, albedoCorr)
                    : (canCompareMm ? minimapCorr : albedoCorr);

                float combinedScore = ComputeCombinedScore(
                    hasTargetWdl,
                    targetHasVisual,
                    canCompareHeight,
                    canCompareVis,
                    heightCorr,
                    shiftRmseYd,
                    visualCorr);

                string confidence = ClassifyConfidence(
                    hasTargetWdl,
                    canCompareHeight,
                    canCompareVis,
                    heightCorr,
                    shiftRmseYd,
                    combinedScore,
                    minCombinedScore);

                DonorCandidateMatch candidate = new(
                    ClientRoot: donor.Descriptor.ClientRoot,
                    ClientTag: donor.Descriptor.ClientTag,
                    DonorMap: donor.Descriptor.MapName,
                    DonorFormat: donor.Descriptor.Format,
                    DonorTileX: donor.Descriptor.TileX,
                    DonorTileY: donor.Descriptor.TileY,
                    Transform: transforms[ti].ToString(),
                    HeightCorr: heightCorr,
                    HeightRmseYd: heightRmseYd,
                    ZScale: zScale,
                    ZOffset: zOffset,
                    MinimapCorr: minimapCorr,
                    AlbedoCorr: albedoCorr,
                    CombinedScore: combinedScore,
                    Confidence: confidence);

                if (bestForDonor is null || IsBetterCandidate(candidate, bestForDonor))
                    bestForDonor = candidate;
            }

            if (bestForDonor is not null)
                InsertTopK(bestCandidates, bestForDonor, topK);
        }

        DonorCandidateMatch? best = bestCandidates.Count > 0 && bestCandidates[0].Confidence != "None"
            ? bestCandidates[0]
            : null;

        return new TargetDonorMatchRow(
            TileX: target.TileX,
            TileY: target.TileY,
            HasTargetWdl: hasTargetWdl,
            HasTargetPred: hasTargetPred,
            HasTargetMinimap: hasTargetMinimap,
            Best: best,
            TopCandidates: bestCandidates);
    }

    private static float ComputeCombinedScore(
        bool hasTargetWdl,
        bool targetHasVisual,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float visualCorr)
    {
        float posHeightCorr = Math.Clamp(heightCorr, 0f, 1f);
        float posVisCorr = Math.Clamp(visualCorr, 0f, 1f);

        if (!canCompareHeight)
        {
            // Visual-only matches can never reach Exact/High confidence; cap below 0.82.
            return canCompareVis ? (0.80f * posVisCorr) : 0f;
        }

        if (posHeightCorr <= 0f)
            return 0f;

        if (hasTargetWdl)
        {
            if (canCompareVis)
            {
                float heightScore = posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
                return (0.65f * heightScore) + (0.35f * posVisCorr);
            }

            float wdlOnly = posHeightCorr * MathF.Exp(-shiftRmseYd / 45.0f);
            // If the target has visual data but this donor lacks a minimap (e.g. Alpha 0.5.3),
            // apply a mild 5% discount so confirmed height+visual donors break ties cleanly.
            return targetHasVisual ? (0.95f * wdlOnly) : wdlOnly;
        }

        if (canCompareVis)
        {
            return (0.60f * posVisCorr) + (0.40f * posHeightCorr);
        }

        return posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
    }

    private static string ClassifyConfidence(
        bool hasTargetWdl,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float combinedScore,
        float minCombinedScore)
    {
        if (!canCompareHeight)
            return canCompareVis && combinedScore >= minCombinedScore ? "Medium" : "None";

        if (heightCorr <= 0f)
            return "None";

        if ((hasTargetWdl && canCompareHeight && heightCorr >= 0.985f && shiftRmseYd <= 3.0f) ||
            combinedScore >= 0.92f)
        {
            return "Exact";
        }

        if (combinedScore >= 0.82f)
            return "High";

        if (combinedScore >= minCombinedScore)
            return "Medium";

        return "None";
    }

    private static bool IsBetterCandidate(DonorCandidateMatch a, DonorCandidateMatch b)
    {
        int confRankA = ConfidenceRank(a.Confidence);
        int confRankB = ConfidenceRank(b.Confidence);
        if (confRankA != confRankB && (confRankA == 3 || confRankB == 3))
        {
            // An Exact match always ranks ahead of non-Exact.
            return confRankA > confRankB;
        }

        if (MathF.Abs(a.CombinedScore - b.CombinedScore) > 1e-6f)
            return a.CombinedScore > b.CombinedScore;

        if (MathF.Abs(a.HeightCorr - b.HeightCorr) > 1e-6f)
            return a.HeightCorr > b.HeightCorr;

        if (MathF.Abs(a.HeightRmseYd - b.HeightRmseYd) > 1e-5f)
            return a.HeightRmseYd < b.HeightRmseYd;

        int mapCmp = string.Compare(a.DonorMap, b.DonorMap, StringComparison.OrdinalIgnoreCase);
        if (mapCmp != 0)
            return mapCmp < 0;

        if (a.DonorTileY != b.DonorTileY)
            return a.DonorTileY < b.DonorTileY;

        return a.DonorTileX < b.DonorTileX;
    }

    private static int ConfidenceRank(string confidence) =>
        DonorChunkMatcherKernel.ConfidenceRank(confidence);

    private static bool HasNonFlatTargetSignals(TargetTileSignals target)
    {
        float[]? h17 = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount }
            ? target.TargetWdl17
            : (target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount } ? target.TargetPredHeight17 : null);
        if (h17 is not null)
        {
            DonorClientIndex.ComputeHeightStats(h17, out _, out float hStd);
            if (hStd >= FlatTargetHeightStd)
                return true;
        }

        byte[]? mm32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb);
        if (mm32 is not null && DonorClientIndex.ComputeThumbLumaStd(mm32) >= FlatTargetMinimapStd)
            return true;

        byte[]? alb32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetAlbedo32Rgb);
        if (alb32 is not null && DonorClientIndex.ComputeThumbLumaStd(alb32) >= FlatTargetMinimapStd)
            return true;

        return false;
    }

    private static void ValidateChunkStride(int chunkStride)
    {
        if (chunkStride <= 0 || chunkStride > MaxChunkStart || (MaxChunkStart % chunkStride) != 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(chunkStride),
                $"ChunkStride must divide {MaxChunkStart} evenly (e.g. 2 or 4), got {chunkStride}.");
        }
    }

    private static void InsertTopK(List<DonorCandidateMatch> list, DonorCandidateMatch candidate, int topK)
    {
        int insertAt = list.Count;
        for (int i = 0; i < list.Count; i++)
        {
            if (IsBetterCandidate(candidate, list[i]))
            {
                insertAt = i;
                break;
            }
        }

        if (insertAt >= topK)
            return;

        list.Insert(insertAt, candidate);
        if (list.Count > topK)
            list.RemoveAt(list.Count - 1);
    }

    private static float[]? BuildUnitCenteredVector(ReadOnlySpan<float> values, out float mean, out float std) =>
        DonorChunkMatcherKernel.BuildUnitCenteredVector(values, out mean, out std);

    private static float[]? BuildUnitCenteredRgbVector(ReadOnlySpan<byte> rgbBytes) =>
        DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(rgbBytes);

    private static float DotProduct(float[] a, float[] b) =>
        DonorChunkMatcherKernel.DotProduct(a, b);

    private static void PrintSummaryTable(DonorMatchManifest manifest, TextWriter logOut)
    {
        int exactCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "Exact");
        int highCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "High");
        int mediumCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "Medium");
        int noneCount = manifest.Tiles.Count - (exactCount + highCount + mediumCount);

        int chunkTiles = 0;
        int chunk4Count = 0;
        int chunk8x2Count = 0;
        int chunk2Count = 0;
        int chunkExact = 0;
        int chunkHigh = 0;
        int chunkMedium = 0;
        List<SummaryMatchEntry> unifiedEntries = [];

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            if (row.Best is { } b)
            {
                unifiedEntries.Add(new SummaryMatchEntry(
                    TargetLabel: $"{row.TileX:D2}_{row.TileY:D2}",
                    DonorLabel: $"[{b.ClientTag}] {b.DonorMap} {b.DonorTileX:D2}_{b.DonorTileY:D2}",
                    Transform: b.Transform,
                    HeightCorr: b.HeightCorr,
                    HeightRmseYd: b.HeightRmseYd,
                    ZOffset: b.ZOffset,
                    VisualCorr: MathF.Max(b.MinimapCorr, b.AlbedoCorr),
                    CombinedScore: b.CombinedScore,
                    Confidence: b.Confidence));
            }

            if (row.ChunkPatches is { Count: > 0 } patches)
            {
                bool anyAccepted = false;
                foreach (TargetChunkPatchMatchRow patch in patches)
                {
                    if (patch.Best is not { } cb)
                        continue;

                    anyAccepted = true;
                    if (patch.SizeChunks == FineChunkPatchSizeChunks) chunk2Count++;
                    else if (patch.SizeChunks == WidePatchWidth && patch.HeightChunks == WidePatchHeight) chunk8x2Count++;
                    else chunk4Count++;

                    if (cb.Confidence == "Exact") chunkExact++;
                    else if (cb.Confidence == "High") chunkHigh++;
                    else if (cb.Confidence == "Medium") chunkMedium++;

                    string sizeTag = patch.SizeChunks == FineChunkPatchSizeChunks
                        ? "2"
                        : (patch.SizeChunks == WidePatchWidth && patch.HeightChunks == WidePatchHeight ? "8x2" : "");
                    unifiedEntries.Add(new SummaryMatchEntry(
                        TargetLabel: $"{row.TileX:D2}_{row.TileY:D2} c{patch.TargetChunkX:D2}_{patch.TargetChunkY:D2}{sizeTag}",
                        DonorLabel: $"[{cb.ClientTag}] {cb.DonorMap} {cb.DonorTileX:D2}_{cb.DonorTileY:D2} c{cb.DonorChunkX:D2}_{cb.DonorChunkY:D2}",
                        Transform: cb.Transform,
                        HeightCorr: cb.HeightCorr,
                        HeightRmseYd: cb.HeightRmseYd,
                        ZOffset: cb.ZOffset,
                        VisualCorr: MathF.Max(cb.MinimapCorr, cb.AlbedoCorr),
                        CombinedScore: cb.CombinedScore,
                        Confidence: cb.Confidence));
                }

                if (anyAccepted)
                    chunkTiles++;
            }
        }

        int totalChunks = chunkExact + chunkHigh + chunkMedium;

        logOut.WriteLine();
        logOut.WriteLine(
            $"Donor match summary for '{manifest.TargetMap}' (granularity={manifest.Granularity}): targets={manifest.TargetTileCount}, pool={manifest.DonorPoolCount} | WholeTile: Exact={exactCount}, High={highCount}, Medium={mediumCount}, None={noneCount} | ChunkPatches: total={totalChunks} (4x4={chunk4Count}, 8x2={chunk8x2Count}, 2x2={chunk2Count}, tiles={chunkTiles}, Exact={chunkExact}, High={chunkHigh}, Medium={chunkMedium})");

        List<SummaryMatchEntry> topMatches = unifiedEntries
            .OrderByDescending(static e => e.CombinedScore)
            .ThenByDescending(static e => e.HeightCorr)
            .Take(15)
            .ToList();

        if (topMatches.Count == 0)
            return;

        logOut.WriteLine();
        logOut.WriteLine($"{"Target",-15} {"Donor",-38} {"Xform",-13} {"HCorr",6} {"RMSE",6} {"ZOff",7} {"VCorr",6} {"Score",6} {"Conf",-6}");
        logOut.WriteLine(new string('-', 111));

        foreach (SummaryMatchEntry entry in topMatches)
        {
            string donorLabel = entry.DonorLabel.Length > 38 ? entry.DonorLabel[..38] : entry.DonorLabel;
            logOut.WriteLine(
                $"{entry.TargetLabel,-15} {donorLabel,-38} {entry.Transform,-13} {entry.HeightCorr,6:F3} {entry.HeightRmseYd,6:F1} {entry.ZOffset,7:F1} {entry.VisualCorr,6:F3} {entry.CombinedScore,6:F3} {entry.Confidence,-6}");
        }
    }

    private static bool TryResolvePredFolderIdentity(string dir, out int tileX, out int tileY, out string? mapName)
    {
        tileX = 0;
        tileY = 0;
        mapName = null;

        string metaPath = Path.Combine(dir, "meta.json");
        if (File.Exists(metaPath))
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metaPath));
                JsonElement root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    if (root.TryGetProperty("map", out JsonElement mapElem) && mapElem.ValueKind == JsonValueKind.String)
                        mapName = mapElem.GetString();

                    if (root.TryGetProperty("tile_x", out JsonElement xElem) && xElem.TryGetInt32(out int mx) &&
                        root.TryGetProperty("tile_y", out JsonElement yElem) && yElem.TryGetInt32(out int my) &&
                        IsValidTileCoord(mx) && IsValidTileCoord(my))
                    {
                        tileX = mx;
                        tileY = my;
                        return true;
                    }
                }
            }
            catch (Exception ex) when (ex is JsonException or IOException)
            {
                // Fall back to folder name parsing.
            }
        }

        string folderName = Path.GetFileName(dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (WdlBuilderCommand.TryParseTileCoordsFromName(folderName, out int fx, out int fy, out string? folderMap))
        {
            tileX = fx;
            tileY = fy;
            mapName ??= folderMap;
            return true;
        }

        return false;
    }

    private static bool MatchesMapName(string fullPredDir, string tileDir, string? explicitMapName, string targetMapName)
    {
        if (!string.IsNullOrWhiteSpace(explicitMapName))
            return string.Equals(explicitMapName.Trim(), targetMapName, StringComparison.OrdinalIgnoreCase);

        string relative = Path.GetRelativePath(fullPredDir, tileDir);
        if (relative == ".")
            return true;

        string[] segments = relative.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
        if (segments.Length <= 1)
            return true;

        for (int i = 0; i < segments.Length - 1; i++)
        {
            if (string.Equals(segments[i], targetMapName, StringComparison.OrdinalIgnoreCase))
                return true;
        }

        return false;
    }

    private static bool TryParseMinimapStem(string stem, string mapName, out int tileX, out int tileY)
    {
        tileX = 0;
        tileY = 0;

        Match bare = BareCoordRegex().Match(stem);
        if (bare.Success && TryParseCoordPair(bare.Groups["x"].Value, bare.Groups["y"].Value, out tileX, out tileY))
            return true;

        Match mapBlp = MapBlpCoordRegex().Match(stem);
        if (mapBlp.Success && TryParseCoordPair(mapBlp.Groups["x"].Value, mapBlp.Groups["y"].Value, out tileX, out tileY))
            return true;

        if (WdlBuilderCommand.TryParseTileCoordsFromName(stem, out int px, out int py, out string? prefix))
        {
            if (string.IsNullOrWhiteSpace(prefix) ||
                string.Equals(prefix.Trim(), mapName, StringComparison.OrdinalIgnoreCase))
            {
                tileX = px;
                tileY = py;
                return true;
            }
        }

        return false;
    }

    private static string? SelectFirstExisting(string dir, params string[] fileNames)
    {
        foreach (string name in fileNames)
        {
            string candidate = Path.Combine(dir, name);
            if (File.Exists(candidate))
                return candidate;
        }

        return null;
    }

    private static bool TryParseCoordPair(string rawX, string rawY, out int tileX, out int tileY)
    {
        if (int.TryParse(rawX, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(rawY, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            IsValidTileCoord(tileX) && IsValidTileCoord(tileY))
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static bool IsValidTileCoord(int value) => value >= 0 && value <= MaxTileCoord;

    private sealed record PreparedDonor(
        DonorTileDescriptor Descriptor,
        bool HasHeight,
        float HeightMean,
        float HeightStd,
        float[]?[] HeightUnits,
        bool HasVisual,
        float VisualStd,
        float[]?[] VisualUnits);

    private readonly record struct SummaryMatchEntry(
        string TargetLabel,
        string DonorLabel,
        string Transform,
        float HeightCorr,
        float HeightRmseYd,
        float ZOffset,
        float VisualCorr,
        float CombinedScore,
        string Confidence);

    [GeneratedRegex(@"^(?<x>\d{1,2})_(?<y>\d{1,2})$", RegexOptions.CultureInvariant)]
    private static partial Regex BareCoordRegex();

    [GeneratedRegex(@"^map(?<x>\d{1,2})_(?<y>\d{1,2})$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MapBlpCoordRegex();
}
