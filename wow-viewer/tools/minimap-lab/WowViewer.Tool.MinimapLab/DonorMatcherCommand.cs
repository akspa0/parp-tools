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
    bool AllowSelfMap = false);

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
    string Confidence);

public sealed record TargetChunkPatchMatchRow(
    int TargetChunkX,
    int TargetChunkY,
    int SizeChunks,
    bool HasTargetWdl,
    DonorChunkCandidateMatch? Best,
    IReadOnlyList<DonorChunkCandidateMatch> TopCandidates);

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

    private const int MaxTileCoord = 63;
    private const int MaxChunkStart = TerrainVertexLattice.ChunksPerAxis - ChunkPatchSizeChunks;
    private const float FlatTargetHeightStd = 2.0f;
    private const float FlatTargetMinimapStd = 4.0f;
    private const float FlatChunkHeightStd = 2.0f;
    private const float FlatChunkVisualStd = 5.0f;
    private const float ChunkHeightOnlyMinCorr = 0.88f;
    private const float Chunk2HeightOnlyMinCorr = 0.93f;
    private const float Chunk2HeightOnlyMinStd = 4.0f;
    private const float Chunk2VisualHeightMinHeightCorr = 0.50f;
    private const float Chunk2VisualHeightMinVisualCorr = 0.35f;
    private const float Chunk2VisualOnlyMinCorr = 0.85f;
    private const float MinVectorNorm = 1e-4f;
    private const float MinZScale = 0.5f;
    private const float MaxZScale = 2.0f;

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

        DonorMatchManifest manifest = MatchInMemory(
            mapName,
            donorPool,
            targets,
            options.TopK,
            options.MinCombinedScore,
            options.AllowD4Rotations,
            options.Granularity,
            options.ChunkStride);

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
        int chunkStride = 4)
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
            Parallel.For(0, orderedTargets.Count, i =>
            {
                tileRows[i] = MatchSingleTarget(orderedTargets[i], preparedDonors, transforms, topK, minCombinedScore);
            });
        }

        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>>? chunk4MatchesByTile = null;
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
                    excludeChunk4ByTile: null);
            }
        }

        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>>? chunk2MatchesByTile = null;
        if (granularity is DonorMatchGranularity.Chunk2 or DonorMatchGranularity.Multi)
        {
            List<TargetTileSignals> chunk2Targets = new(orderedTargets.Count);
            Dictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>>? excludeChunk4ByTile =
                granularity == DonorMatchGranularity.Multi ? new() : null;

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
                HashSet<(int ChunkX, int ChunkY)>? matchedQuads = null;
                if (chunk4MatchesByTile is not null &&
                    chunk4MatchesByTile.TryGetValue(key, out IReadOnlyList<TargetChunkPatchMatchRow>? c4Patches) &&
                    c4Patches.Count > 0)
                {
                    // If all 16 4x4 quadrants already matched, no 2x2 subdivision is needed.
                    if (c4Patches.Count >= 16)
                        continue;

                    matchedQuads = [];
                    foreach (TargetChunkPatchMatchRow patch in c4Patches)
                        matchedQuads.Add((patch.TargetChunkX, patch.TargetChunkY));
                    excludeChunk4ByTile![key] = matchedQuads;
                }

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
                    excludeChunk4ByTile);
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
            excludeChunk4ByTile: null);

    private static IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> MatchChunkPatchesInternal(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        int topK,
        float minCombinedScore,
        bool allowD4Rotations,
        int chunkStride,
        int sizeChunks,
        IReadOnlyDictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>>? excludeChunk4ByTile)
    {
        ArgumentNullException.ThrowIfNull(donorPool);
        ArgumentNullException.ThrowIfNull(targets);
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), $"TopK must be >= 1, got {topK}.");
        if (sizeChunks is not (ChunkPatchSizeChunks or FineChunkPatchSizeChunks))
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be {ChunkPatchSizeChunks} or {FineChunkPatchSizeChunks}, got {sizeChunks}.");
        ValidateChunkStride(chunkStride);

        Dictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> result = new();
        if (donorPool.Count == 0 || targets.Count == 0)
            return result;

        DonorDihedralTransform[] transforms = allowD4Rotations ? AllD4Transforms : IdentityOnlyTransforms;
        DonorDihedralTransform[] inverseTransforms = new DonorDihedralTransform[transforms.Length];
        for (int i = 0; i < transforms.Length; i++)
            inverseTransforms[i] = DonorClientIndex.GetInverseTransform(transforms[i]);

        PreparedDonorChunk[] preparedChunks = PrepareDonorChunks(donorPool, chunkStride, sizeChunks);
        if (preparedChunks.Length == 0)
            return result;

        List<TargetTileSignals> orderedTargets = targets
            .OrderBy(static t => t.TileY)
            .ThenBy(static t => t.TileX)
            .ToList();

        List<TargetChunkPatchMatchRow>?[] matchedPerTarget = new List<TargetChunkPatchMatchRow>?[orderedTargets.Count];

        Parallel.For(0, orderedTargets.Count, i =>
        {
            TargetTileSignals target = orderedTargets[i];
            HashSet<(int ChunkX, int ChunkY)>? excludedQuads = null;
            excludeChunk4ByTile?.TryGetValue((target.TileX, target.TileY), out excludedQuads);

            List<TargetChunkPatchMatchRow> patches = MatchTargetChunkPatches(
                target,
                preparedChunks,
                transforms,
                inverseTransforms,
                topK,
                minCombinedScore,
                sizeChunks,
                excludedQuads);
            if (patches.Count > 0)
                matchedPerTarget[i] = patches;
        });

        for (int i = 0; i < orderedTargets.Count; i++)
        {
            if (matchedPerTarget[i] is { Count: > 0 } patches)
                result[(orderedTargets[i].TileX, orderedTargets[i].TileY)] = patches;
        }

        return result;
    }

    private static IReadOnlyList<TargetChunkPatchMatchRow>? CombineChunkPatchLists(
        IReadOnlyList<TargetChunkPatchMatchRow>? chunk4,
        IReadOnlyList<TargetChunkPatchMatchRow>? chunk2)
    {
        bool has4 = chunk4 is { Count: > 0 };
        bool has2 = chunk2 is { Count: > 0 };
        if (!has4 && !has2)
            return null;
        if (has4 && !has2)
            return chunk4;
        if (!has4 && has2)
            return chunk2;

        List<TargetChunkPatchMatchRow> combined = new(chunk4!.Count + chunk2!.Count);
        combined.AddRange(chunk4);
        combined.AddRange(chunk2);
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
            skipFlat: true,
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
            byte[]? thumb32 = DonorClientIndex.ResolveThumb32Rgb(d);
            if (thumb32 is { Length: DonorClientIndex.ThumbRgbByteCount })
            {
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

            prepared[i] = new PreparedDonor(d, hasHeight, heightMean, heightStd, heightUnits, hasVisual, visualUnits);
        });

        return prepared;
    }

    private static PreparedDonorChunk[] PrepareDonorChunks(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        int chunkStride,
        int sizeChunks)
    {
        int maxStart = TerrainVertexLattice.ChunksPerAxis - sizeChunks;
        int effectiveStride = sizeChunks == FineChunkPatchSizeChunks
            ? Math.Min(chunkStride, FineChunkPatchSizeChunks)
            : chunkStride;
        float minHeightOnlyStd = sizeChunks == FineChunkPatchSizeChunks ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;
        List<PreparedDonorChunk>[] perTile = new List<PreparedDonorChunk>[donorPool.Count];

        Parallel.For(0, donorPool.Count, i =>
        {
            DonorTileDescriptor d = donorPool[i];
            bool tileHasHeight = d.Outer17 is { Length: DonorClientIndex.OuterHeightCount };
            byte[]? thumb32 = DonorClientIndex.ResolveThumb32Rgb(d);
            bool tileHasThumb = thumb32 is { Length: DonorClientIndex.ThumbRgbByteCount };

            if (!tileHasHeight && !tileHasThumb)
            {
                perTile[i] = [];
                return;
            }

            List<PreparedDonorChunk> tileChunks = [];
            for (int dcy = 0; dcy <= maxStart; dcy += effectiveStride)
            {
                for (int dcx = 0; dcx <= maxStart; dcx += effectiveStride)
                {
                    float[]? heightPatch = tileHasHeight
                        ? DonorClientIndex.ExtractOuterSubGrid(d.Outer17!, dcx, dcy, sizeChunks)
                        : null;
                    float hMean = 0f;
                    float hStd = 0f;
                    if (heightPatch is not null)
                        DonorClientIndex.ComputeHeightStats(heightPatch, out hMean, out hStd);

                    byte[]? thumbPatch = tileHasThumb
                        ? DonorClientIndex.ExtractThumbSubPatch(thumb32!, DonorClientIndex.ThumbSize, dcx, dcy, sizeChunks)
                        : null;
                    float thumbStd = thumbPatch is not null
                        ? DonorClientIndex.ComputeThumbLumaStd(thumbPatch)
                        : 0f;

                    if (thumbPatch is null && hStd < minHeightOnlyStd)
                        continue;
                    if (hStd < FlatChunkHeightStd && thumbStd < FlatChunkVisualStd)
                        continue;

                    float[]? heightUnit = heightPatch is not null && hStd >= MinVectorNorm
                        ? BuildUnitCenteredVector(heightPatch, out hMean, out hStd)
                        : null;
                    float[]? visualUnit = thumbPatch is not null
                        ? BuildUnitCenteredRgbVector(thumbPatch)
                        : null;

                    if (heightUnit is null && visualUnit is null)
                        continue;

                    tileChunks.Add(new PreparedDonorChunk(
                        Descriptor: d,
                        DonorChunkX: dcx,
                        DonorChunkY: dcy,
                        HasHeight: heightUnit is not null,
                        HeightMean: hMean,
                        HeightStd: hStd,
                        HeightUnit: heightUnit,
                        HasVisual: visualUnit is not null,
                        VisualUnit: visualUnit));
                }
            }

            perTile[i] = tileChunks;
        });

        int total = 0;
        for (int i = 0; i < perTile.Length; i++)
            total += perTile[i].Count;

        PreparedDonorChunk[] flattened = new PreparedDonorChunk[total];
        int offset = 0;
        for (int i = 0; i < perTile.Length; i++)
        {
            List<PreparedDonorChunk> list = perTile[i];
            for (int j = 0; j < list.Count; j++)
                flattened[offset++] = list[j];
        }

        return flattened;
    }

    private static List<TargetChunkPatchMatchRow> MatchTargetChunkPatches(
        TargetTileSignals target,
        PreparedDonorChunk[] donorChunks,
        DonorDihedralTransform[] transforms,
        DonorDihedralTransform[] inverseTransforms,
        int topK,
        float minCombinedScore,
        int sizeChunks,
        HashSet<(int ChunkX, int ChunkY)>? matchedChunk4Quadrants)
    {
        bool hasTargetWdl = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount };
        bool hasTargetPred = target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount };
        float[]? targetHeight17 = hasTargetWdl ? target.TargetWdl17 : (hasTargetPred ? target.TargetPredHeight17 : null);
        byte[]? targetMm32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb);
        byte[]? targetAlb32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetAlbedo32Rgb);

        if (targetHeight17 is null && targetMm32 is null && targetAlb32 is null)
            return [];

        int maxStart = TerrainVertexLattice.ChunksPerAxis - sizeChunks;
        int heightSide = sizeChunks + 1;
        int thumbSide = sizeChunks * (DonorClientIndex.ThumbSize / TerrainVertexLattice.ChunksPerAxis);
        float minHeightOnlyCorr = sizeChunks == FineChunkPatchSizeChunks ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = sizeChunks == FineChunkPatchSizeChunks ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;
        int tCount = transforms.Length;
        List<TargetChunkPatchMatchRow> acceptedRows = [];

        for (int tcy = 0; tcy <= maxStart; tcy += sizeChunks)
        {
            for (int tcx = 0; tcx <= maxStart; tcx += sizeChunks)
            {
                if (sizeChunks == FineChunkPatchSizeChunks && matchedChunk4Quadrants is not null)
                {
                    int parentQx = (tcx / ChunkPatchSizeChunks) * ChunkPatchSizeChunks;
                    int parentQy = (tcy / ChunkPatchSizeChunks) * ChunkPatchSizeChunks;
                    if (matchedChunk4Quadrants.Contains((parentQx, parentQy)))
                        continue;
                }

                float[]? targetPatchH = targetHeight17 is not null
                    ? DonorClientIndex.ExtractOuterSubGrid(targetHeight17, tcx, tcy, sizeChunks)
                    : null;
                float targetHMean = 0f;
                float targetHStd = 0f;
                if (targetPatchH is not null)
                    DonorClientIndex.ComputeHeightStats(targetPatchH, out targetHMean, out targetHStd);

                byte[]? targetPatchMm = targetMm32 is not null
                    ? DonorClientIndex.ExtractThumbSubPatch(targetMm32, DonorClientIndex.ThumbSize, tcx, tcy, sizeChunks)
                    : null;
                byte[]? targetPatchAlb = targetAlb32 is not null
                    ? DonorClientIndex.ExtractThumbSubPatch(targetAlb32, DonorClientIndex.ThumbSize, tcx, tcy, sizeChunks)
                    : null;

                float targetMmStd = targetPatchMm is not null ? DonorClientIndex.ComputeThumbLumaStd(targetPatchMm) : 0f;
                float targetAlbStd = targetPatchAlb is not null ? DonorClientIndex.ComputeThumbLumaStd(targetPatchAlb) : 0f;
                float targetVisStd = MathF.Max(targetMmStd, targetAlbStd);

                if (targetHStd < FlatChunkHeightStd && targetVisStd < FlatChunkVisualStd)
                    continue;

                // Precompute target vectors across all inverse D4 orientations once:
                // dot(target, T(donor)) == dot(T^-1(target), donor) because D4 is an orthogonal permutation group.
                float[]?[]? targetHeightUnits = null;
                if (targetPatchH is not null && targetHStd >= MinVectorNorm)
                {
                    targetHeightUnits = new float[]?[tCount];
                    for (int ti = 0; ti < tCount; ti++)
                    {
                        float[] oriented = DonorClientIndex.TransformFlatGrid(targetPatchH, heightSide, inverseTransforms[ti]);
                        targetHeightUnits[ti] = BuildUnitCenteredVector(oriented, out _, out _);
                    }
                }

                float[]?[]? targetMmUnits = null;
                if (targetPatchMm is not null)
                {
                    float[]? probe = BuildUnitCenteredRgbVector(targetPatchMm);
                    if (probe is not null)
                    {
                        targetMmUnits = new float[]?[tCount];
                        for (int ti = 0; ti < tCount; ti++)
                        {
                            byte[] oriented = DonorClientIndex.TransformThumb(targetPatchMm, thumbSide, inverseTransforms[ti]);
                            targetMmUnits[ti] = BuildUnitCenteredRgbVector(oriented);
                        }
                    }
                }

                float[]?[]? targetAlbUnits = null;
                if (targetPatchAlb is not null)
                {
                    float[]? probe = BuildUnitCenteredRgbVector(targetPatchAlb);
                    if (probe is not null)
                    {
                        targetAlbUnits = new float[]?[tCount];
                        for (int ti = 0; ti < tCount; ti++)
                        {
                            byte[] oriented = DonorClientIndex.TransformThumb(targetPatchAlb, thumbSide, inverseTransforms[ti]);
                            targetAlbUnits[ti] = BuildUnitCenteredRgbVector(oriented);
                        }
                    }
                }

                bool targetHasVisual = targetMmUnits is not null || targetAlbUnits is not null;
                if (targetHeightUnits is null && !targetHasVisual)
                    continue;

                List<DonorChunkCandidateMatch> bestCandidates = new(topK + 1);
                float varT = targetHStd * targetHStd;

                for (int di = 0; di < donorChunks.Length; di++)
                {
                    PreparedDonorChunk donor = donorChunks[di];
                    bool canCompareHeight = targetHeightUnits is not null && donor.HasHeight;
                    bool canCompareMm = targetMmUnits is not null && donor.HasVisual;
                    bool canCompareAlb = targetAlbUnits is not null && donor.HasVisual;
                    bool canCompareVis = canCompareMm || canCompareAlb;

                    if (!canCompareHeight && !canCompareVis)
                        continue;

                    // Early skip for height-only pairs where either side lacks sufficient patch relief.
                    if (!canCompareVis && (targetHStd < minHeightOnlyStd || donor.HeightStd < minHeightOnlyStd))
                        continue;

                    DonorChunkCandidateMatch? bestForPatch = null;
                    float varD = donor.HeightStd * donor.HeightStd;

                    for (int ti = 0; ti < tCount; ti++)
                    {
                        float heightCorr = 0f;
                        float heightRmseYd = 0f;
                        float shiftRmseYd = 0f;
                        float zScale = 1f;
                        float zOffset = 0f;

                        if (canCompareHeight)
                        {
                            float[]? tUnit = targetHeightUnits![ti];
                            if (tUnit is not null && donor.HeightUnit is not null)
                            {
                                heightCorr = Math.Clamp(DotProduct(tUnit, donor.HeightUnit), -1f, 1f);
                                if (!canCompareVis && heightCorr < minHeightOnlyCorr)
                                    continue;

                                float rawScale = donor.HeightStd > MinVectorNorm
                                    ? heightCorr * (targetHStd / donor.HeightStd)
                                    : 1f;
                                zScale = Math.Clamp(rawScale, MinZScale, MaxZScale);
                                zOffset = targetHMean - (zScale * donor.HeightMean);

                                float cross = 2f * heightCorr * targetHStd * donor.HeightStd;
                                float fitMse = varT + (zScale * zScale * varD) - (zScale * cross);
                                heightRmseYd = fitMse > 0f ? MathF.Sqrt(fitMse) : 0f;

                                float shiftMse = varT + varD - cross;
                                shiftRmseYd = shiftMse > 0f ? MathF.Sqrt(shiftMse) : 0f;
                            }
                        }

                        float minimapCorr = 0f;
                        float albedoCorr = 0f;
                        if (canCompareVis && donor.VisualUnit is not null)
                        {
                            if (canCompareMm && targetMmUnits![ti] is { } tMm)
                                minimapCorr = Math.Clamp(DotProduct(tMm, donor.VisualUnit), -1f, 1f);
                            if (canCompareAlb && targetAlbUnits![ti] is { } tAlb)
                                albedoCorr = Math.Clamp(DotProduct(tAlb, donor.VisualUnit), -1f, 1f);
                        }

                        float visualCorr = (canCompareMm && canCompareAlb)
                            ? MathF.Max(minimapCorr, albedoCorr)
                            : (canCompareMm ? minimapCorr : albedoCorr);

                        float combinedScore = ComputeChunkCombinedScore(
                            hasTargetWdl,
                            targetHasVisual,
                            canCompareHeight,
                            canCompareVis,
                            heightCorr,
                            shiftRmseYd,
                            visualCorr,
                            targetHStd,
                            donor.HeightStd,
                            sizeChunks);

                        string confidence = ClassifyChunkConfidence(
                            hasTargetWdl,
                            canCompareHeight,
                            canCompareVis,
                            heightCorr,
                            shiftRmseYd,
                            combinedScore,
                            minCombinedScore,
                            targetHStd,
                            donor.HeightStd,
                            sizeChunks);

                        DonorChunkCandidateMatch candidate = new(
                            ClientRoot: donor.Descriptor.ClientRoot,
                            ClientTag: donor.Descriptor.ClientTag,
                            DonorMap: donor.Descriptor.MapName,
                            DonorFormat: donor.Descriptor.Format,
                            DonorTileX: donor.Descriptor.TileX,
                            DonorTileY: donor.Descriptor.TileY,
                            DonorChunkX: donor.DonorChunkX,
                            DonorChunkY: donor.DonorChunkY,
                            SizeChunks: sizeChunks,
                            Transform: transforms[ti].ToString(),
                            HeightCorr: heightCorr,
                            HeightRmseYd: heightRmseYd,
                            ZScale: zScale,
                            ZOffset: zOffset,
                            MinimapCorr: minimapCorr,
                            AlbedoCorr: albedoCorr,
                            CombinedScore: combinedScore,
                            Confidence: confidence);

                        if (bestForPatch is null || IsBetterChunkCandidate(candidate, bestForPatch))
                            bestForPatch = candidate;
                    }

                    if (bestForPatch is not null)
                        InsertTopKChunk(bestCandidates, bestForPatch, topK);
                }

                if (bestCandidates.Count > 0 && bestCandidates[0].Confidence != "None")
                {
                    acceptedRows.Add(new TargetChunkPatchMatchRow(
                        TargetChunkX: tcx,
                        TargetChunkY: tcy,
                        SizeChunks: sizeChunks,
                        HasTargetWdl: hasTargetWdl,
                        Best: bestCandidates[0],
                        TopCandidates: bestCandidates));
                }
            }
        }

        return acceptedRows;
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
            bool canCompareHeight = targetHeightUnit is not null && donor.HasHeight;
            bool canCompareMm = targetMmUnit is not null && donor.HasVisual;
            bool canCompareAlb = targetAlbUnit is not null && donor.HasVisual;
            bool canCompareVis = canCompareMm || canCompareAlb;

            if (!canCompareHeight && !canCompareVis)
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

        if (hasTargetWdl && canCompareHeight)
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

        if (canCompareVis && canCompareHeight)
        {
            return (0.60f * posVisCorr) + (0.40f * posHeightCorr);
        }

        if (canCompareVis)
        {
            return posVisCorr;
        }

        if (canCompareHeight)
        {
            return posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
        }

        return 0f;
    }

    private static string ClassifyConfidence(
        bool hasTargetWdl,
        bool canCompareHeight,
        float heightCorr,
        float shiftRmseYd,
        float combinedScore,
        float minCombinedScore)
    {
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

    private static int ConfidenceRank(string confidence) => confidence switch
    {
        "Exact" => 3,
        "High" => 2,
        "Medium" => 1,
        _ => 0,
    };

    private static float ComputeChunkCombinedScore(
        bool hasTargetWdl,
        bool targetHasVisual,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float visualCorr,
        float targetHeightStd,
        float donorHeightStd,
        int sizeChunks)
    {
        float posHeightCorr = Math.Clamp(heightCorr, 0f, 1f);
        float posVisCorr = Math.Clamp(visualCorr, 0f, 1f);
        bool isFine2 = sizeChunks == FineChunkPatchSizeChunks;
        float minHeightOnlyCorr = isFine2 ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = isFine2 ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;

        if (hasTargetWdl && canCompareHeight)
        {
            if (canCompareVis)
            {
                if (isFine2 && (posHeightCorr < Chunk2VisualHeightMinHeightCorr || posVisCorr < Chunk2VisualHeightMinVisualCorr))
                    return 0f;

                float heightScore = posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
                return isFine2
                    ? (0.55f * heightScore) + (0.45f * posVisCorr)
                    : (0.60f * heightScore) + (0.40f * posVisCorr);
            }

            // Stricter false-positive guard on height-only patches (25 pts for 4x4, 9 pts for 2x2).
            if (heightCorr < minHeightOnlyCorr ||
                targetHeightStd < minHeightOnlyStd ||
                donorHeightStd < minHeightOnlyStd)
            {
                return 0f;
            }

            float wdlOnly = posHeightCorr * MathF.Exp(-shiftRmseYd / 45.0f);
            return targetHasVisual ? (0.95f * wdlOnly) : wdlOnly;
        }

        if (canCompareVis && canCompareHeight)
        {
            if (isFine2)
            {
                if (posHeightCorr < Chunk2VisualHeightMinHeightCorr || posVisCorr < Chunk2VisualHeightMinVisualCorr)
                    return 0f;
                return (0.55f * posHeightCorr) + (0.45f * posVisCorr);
            }

            return (0.60f * posVisCorr) + (0.40f * posHeightCorr);
        }

        if (canCompareVis)
        {
            if (isFine2 && posVisCorr < Chunk2VisualOnlyMinCorr)
                return 0f;
            return posVisCorr;
        }

        if (canCompareHeight)
        {
            if (heightCorr < minHeightOnlyCorr ||
                targetHeightStd < minHeightOnlyStd ||
                donorHeightStd < minHeightOnlyStd)
            {
                return 0f;
            }

            return posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
        }

        return 0f;
    }

    private static string ClassifyChunkConfidence(
        bool hasTargetWdl,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float combinedScore,
        float minCombinedScore,
        float targetHeightStd,
        float donorHeightStd,
        int sizeChunks)
    {
        bool isFine2 = sizeChunks == FineChunkPatchSizeChunks;
        float minHeightOnlyCorr = isFine2 ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = isFine2 ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;

        if (!canCompareVis && canCompareHeight &&
            (heightCorr < minHeightOnlyCorr ||
             targetHeightStd < minHeightOnlyStd ||
             donorHeightStd < minHeightOnlyStd))
        {
            return "None";
        }

        if ((hasTargetWdl && canCompareHeight &&
             heightCorr >= 0.985f && shiftRmseYd <= 3.0f &&
             targetHeightStd >= minHeightOnlyStd && donorHeightStd >= minHeightOnlyStd &&
             combinedScore >= minCombinedScore) ||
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

    private static bool IsBetterChunkCandidate(DonorChunkCandidateMatch a, DonorChunkCandidateMatch b)
    {
        int confRankA = ConfidenceRank(a.Confidence);
        int confRankB = ConfidenceRank(b.Confidence);
        if (confRankA != confRankB && (confRankA == 3 || confRankB == 3))
            return confRankA > confRankB;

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

        if (a.DonorTileX != b.DonorTileX)
            return a.DonorTileX < b.DonorTileX;

        if (a.DonorChunkY != b.DonorChunkY)
            return a.DonorChunkY < b.DonorChunkY;

        return a.DonorChunkX < b.DonorChunkX;
    }

    private static void InsertTopKChunk(List<DonorChunkCandidateMatch> list, DonorChunkCandidateMatch candidate, int topK)
    {
        int insertAt = list.Count;
        for (int i = 0; i < list.Count; i++)
        {
            if (IsBetterChunkCandidate(candidate, list[i]))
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

    private static float[]? BuildUnitCenteredVector(ReadOnlySpan<float> values, out float mean, out float std)
    {
        DonorClientIndex.ComputeHeightStats(values, out mean, out std);
        if (std < MinVectorNorm)
            return null;

        float[] unit = new float[values.Length];
        double normSq = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            float centered = (float.IsFinite(values[i]) ? values[i] : mean) - mean;
            unit[i] = centered;
            normSq += (double)centered * centered;
        }

        float invNorm = normSq > 1e-12 ? (float)(1.0 / Math.Sqrt(normSq)) : 0f;
        if (invNorm == 0f)
            return null;

        for (int i = 0; i < unit.Length; i++)
            unit[i] *= invNorm;

        return unit;
    }

    private static float[]? BuildUnitCenteredRgbVector(ReadOnlySpan<byte> rgbBytes)
    {
        if (rgbBytes.Length == 0)
            return null;

        double sum = 0.0;
        for (int i = 0; i < rgbBytes.Length; i++)
            sum += rgbBytes[i];

        float mean = (float)(sum / rgbBytes.Length);
        float[] unit = new float[rgbBytes.Length];
        double normSq = 0.0;
        for (int i = 0; i < rgbBytes.Length; i++)
        {
            float c = rgbBytes[i] - mean;
            unit[i] = c;
            normSq += (double)c * c;
        }

        if (normSq < 1e-4)
            return null;

        float invNorm = (float)(1.0 / Math.Sqrt(normSq));
        for (int i = 0; i < unit.Length; i++)
            unit[i] *= invNorm;

        return unit;
    }

    private static float DotProduct(float[] a, float[] b)
    {
        int len = a.Length;
        int simdLen = Vector<float>.Count;
        int i = 0;
        Vector<float> acc = Vector<float>.Zero;

        for (; i <= len - simdLen; i += simdLen)
        {
            Vector<float> va = new(a, i);
            Vector<float> vb = new(b, i);
            acc += va * vb;
        }

        float sum = Vector.Sum(acc);
        for (; i < len; i++)
            sum += a[i] * b[i];

        return sum;
    }

    private static void PrintSummaryTable(DonorMatchManifest manifest, TextWriter logOut)
    {
        int exactCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "Exact");
        int highCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "High");
        int mediumCount = manifest.Tiles.Count(static t => t.Best?.Confidence == "Medium");
        int noneCount = manifest.Tiles.Count - (exactCount + highCount + mediumCount);

        int chunkTiles = 0;
        int chunk4Count = 0;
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
                    else chunk4Count++;

                    if (cb.Confidence == "Exact") chunkExact++;
                    else if (cb.Confidence == "High") chunkHigh++;
                    else if (cb.Confidence == "Medium") chunkMedium++;

                    string sizeTag = patch.SizeChunks == FineChunkPatchSizeChunks ? "2" : "";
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
            $"Donor match summary for '{manifest.TargetMap}' (granularity={manifest.Granularity}): targets={manifest.TargetTileCount}, pool={manifest.DonorPoolCount} | WholeTile: Exact={exactCount}, High={highCount}, Medium={mediumCount}, None={noneCount} | ChunkPatches: total={totalChunks} (4x4={chunk4Count}, 2x2={chunk2Count}, tiles={chunkTiles}, Exact={chunkExact}, High={chunkHigh}, Medium={chunkMedium})");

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
        float[]?[] VisualUnits);

    private sealed record PreparedDonorChunk(
        DonorTileDescriptor Descriptor,
        int DonorChunkX,
        int DonorChunkY,
        bool HasHeight,
        float HeightMean,
        float HeightStd,
        float[]? HeightUnit,
        bool HasVisual,
        float[]? VisualUnit);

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
