using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Serialization;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Options for <see cref="Pm4ModelMatcherCommand.Run"/>.
/// </summary>
public sealed record Pm4ModelMatchOptions(
    string MapName,
    string GuideMapDir,
    IReadOnlyList<string> ClientRoots,
    string OutputManifestPath,
    string? LoadWmoIndexPath = null,
    string? SaveWmoIndexPath = null,
    float MinScore = 0.58f,
    int TopK = 5,
    bool IncludeAuthoredTiles = false,
    bool VerifyAgainstObj0 = false,
    bool IncludeM2 = false,
    bool UsePd4 = false,
    string? SavePd4Dir = null,
    string? LoadPd4Dir = null);

/// <summary>
/// Single matched WMO/M2 placement entry using the exact JSON field schema consumed by
/// <c>build-map --pm4-placements</c> / <c>MapObjectTransferService</c>.
/// </summary>
public sealed record Pm4MatchManifestRecord(
    int TileX,
    int TileY,
    string ModelPath,
    string AssetKind,
    float PositionX,
    float PositionY,
    float PositionZ,
    float RotationX,
    float RotationY,
    float RotationZ,
    float Scale,
    float BoundsMinX,
    float BoundsMinY,
    float BoundsMinZ,
    float BoundsMaxX,
    float BoundsMaxY,
    float BoundsMaxZ,
    float Score,
    ushort DoodadSet,
    ushort NameSet,
    uint Pm4Ck24);

/// <summary>
/// Top-level JSON placement manifest emitted by <see cref="Pm4ModelMatcherCommand"/>.
/// Wire-identical to <c>Pm4MatchedPlacementManifest</c> consumed by <c>build-map --pm4-placements</c>.
/// </summary>
public sealed record Pm4MatchManifestFile(
    string TargetMap,
    int TotalEntries,
    IReadOnlyList<Pm4MatchManifestRecord> Entries);

/// <summary>
/// Extracted 3D PM4 object hull ready for in-memory matching against a <see cref="WmoGeometrySignature"/> library.
/// When <see cref="HasExactModfZ"/> is <c>true</c> (ordinary WMO <c>MSUR</c> class <c>0x10</c> without <c>0x04</c>),
/// <see cref="ExactModfZ"/> holds the bit-exact <c>MODF.PositionZ</c> from <c>MSUR+0x1C</c>.
/// </summary>
public sealed record Pm4HullCandidate(
    int TileX,
    int TileY,
    uint Ck24,
    int TriangleCount,
    WmoGeometrySignature Signature,
    bool HasExactModfZ = false,
    float ExactModfZ = 0f,
    byte SurfaceClass = 0)
{
    public float LocalMinZ => HasExactModfZ ? Signature.BoundsMinZ - ExactModfZ : 0f;

    public float LocalMaxZ => HasExactModfZ ? Signature.BoundsMaxZ - ExactModfZ : Signature.SpanZ;
}

/// <summary>
/// Scored Stage 2 candidate match for one PM4 hull, including solved yaw and world placement origin.
/// </summary>
public sealed record Pm4ModelMatchCandidate(
    WmoGeometrySignature Asset,
    float Score,
    float ChamferScore,
    float ChamferDistanceYd,
    float NormalHistSim,
    float ZSliceSim,
    float SolvedYawDegrees,
    Vector3 SolvedPosition,
    Vector3 SolvedBoundsMin,
    Vector3 SolvedBoundsMax);

/// <summary>
/// Full matching output for a single PM4 object hull.
/// </summary>
public sealed record Pm4HullMatchResult(
    Pm4HullCandidate Hull,
    Pm4ModelMatchCandidate? Best,
    IReadOnlyList<Pm4ModelMatchCandidate> TopCandidates);

/// <summary>
/// Self-check metrics comparing PM4-matched models against authentic <c>_obj0.adt</c> <c>MODF</c> placements.
/// </summary>
public sealed record Pm4Obj0VerificationSummary(
    int TilesVerified,
    int GroundTruthPlacements,
    int MatchedHullsEvaluated,
    int Top1Hits,
    int Top5Hits,
    float Top1Rate,
    float Top5Rate,
    float MedianYawErrorDeg,
    float MedianPositionErrorYd);

/// <summary>
/// Summary returned by <see cref="Pm4ModelMatcherCommand.Run"/>.
/// </summary>
public sealed record Pm4ModelMatchRunResult(
    Pm4MatchManifestFile Manifest,
    int TilesScanned,
    int TilesSkippedAuthored,
    int HullsExtracted,
    int HullsMatched,
    Pm4Obj0VerificationSummary? Verification = null,
    int HullsSkippedTier1Overlap = 0);

/// <summary>
/// Two-stage 3D geometric matcher that maps PM4 <c>MSUR</c>/<c>MSVT</c> object hulls to real WoW client
/// WMO models using Stage 1 normal-pitch + Z-slice + dimension filtering and Stage 2 yaw sweep +
/// bidirectional 3D Chamfer distance, emitting a JSON placement manifest ready for <c>build-map</c>.
/// </summary>
public static class Pm4ModelMatcherCommand
{
    private const int Stage1TopN = 16;
    private const int CoarseYawSteps = 16;
    private const float CoarseYawStepDeg = 360f / CoarseYawSteps;
    private const float FineYawHalfSpanDeg = 7.5f;
    private const float FineYawStepDeg = 2.5f;

    private const int MinHullTriangles = 12;
    private const float MinHullHorizontalSpanYd = 2.0f;
    private const float SameModfZMergeGapXY = 4.0f;
    private const float SameModfZMergeGapZ = 48.0f;
    private const float Obj0VerifyRadiusYd = 20.0f;
    private const int TileProgressInterval = 25;

    // Titi's verified MSUR+0x00 class flag bits (PM4.md):
    // 0x10 = WMO surface, 0x04 = under-WMO-liquid (0x1C holds liquid surface Z, not MODF.Z), 0x03 = M2 doodad.
    private const byte MsurClassWmoBit = 0x10;
    private const byte MsurClassUnderLiquidBit = 0x04;
    private const byte MsurClassM2 = 0x03;

    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = true,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    /// <summary>
    /// End-to-end command entry point: builds or loads the WMO 3D geometry library, scans PM4 tiles
    /// under <see cref="Pm4ModelMatchOptions.GuideMapDir"/>, runs two-stage 3D matching in parallel,
    /// optionally verifies against authentic <c>_obj0.adt</c> MODF ground truth, and writes the JSON manifest.
    /// </summary>
    public static Pm4ModelMatchRunResult Run(
        Pm4ModelMatchOptions options,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.GuideMapDir);

        TextWriter logOut = output ?? Console.Out;
        TextWriter logErr = error ?? Console.Error;

        string mapName = options.MapName.Trim();
        string fullGuideDir = Path.GetFullPath(options.GuideMapDir.Trim());
        if (!Directory.Exists(fullGuideDir))
            throw new DirectoryNotFoundException($"Guide map directory not found: '{fullGuideDir}'.");

        Pm4ModelLibraryFile library = Pm4ModelLibraryIndex.BuildOrLoadIndex(
            options.ClientRoots,
            options.LoadWmoIndexPath,
            options.SaveWmoIndexPath,
            logOut,
            logErr,
            includeM2: options.IncludeM2,
            usePd4: options.UsePd4 || !string.IsNullOrWhiteSpace(options.SavePd4Dir),
            savePd4Dir: options.SavePd4Dir,
            loadPd4Dir: options.LoadPd4Dir);

        WmoGeometrySignature[] wmoLibrary = library.Assets
            .Where(static a => !string.Equals(a.AssetKind, "M2", StringComparison.OrdinalIgnoreCase))
            .ToArray();
        WmoGeometrySignature[] m2Library = options.IncludeM2
            ? library.Assets
                .Where(static a => string.Equals(a.AssetKind, "M2", StringComparison.OrdinalIgnoreCase))
                .ToArray()
            : [];

        PreparedSignature[] preparedLibrary = PrepareLibrary(wmoLibrary);
        logOut.WriteLine($"[pm4-match] Prepared {preparedLibrary.Length} library WMO signatures for '{mapName}'.");
        if (options.IncludeM2)
        {
            logOut.WriteLine($"[pm4-match] Prepared {m2Library.Length} library M2 signatures for '{mapName}'.");
            if (m2Library.Length == 0)
                logErr.WriteLine("Warning: --include-m2 was set, but the loaded library contains 0 M2 assets. Rebuild the index without --load-wmo-index to include M2 collision geometry.");
        }

        List<Pm4TileWorkItem> tiles = DiscoverPm4Tiles(fullGuideDir, mapName);
        int tilesSkippedAuthored = 0;

        Dictionary<(int TileX, int TileY), List<(Vector3 Min, Vector3 Max)>>? authenticWmoBoundsByTile = null;
        if (!options.IncludeAuthoredTiles)
        {
            authenticWmoBoundsByTile = MapObjectTransferService.LoadAuthenticWmoBoundsByTouchedTile(fullGuideDir, mapName, logErr);
            if (authenticWmoBoundsByTile.Count > 0)
            {
                logOut.WriteLine(
                    $"[pm4-match] Indexed authentic Tier 1 WMO 3D AABBs touching {authenticWmoBoundsByTile.Count} tile(s) for cross-tile hull exclusion.");
            }
        }

        List<Pm4TileWorkItem> activeTiles = new(tiles.Count);
        foreach (Pm4TileWorkItem tile in tiles)
        {
            bool isAuthored = tile.Obj0Path is not null;
            if (isAuthored && !options.IncludeAuthoredTiles && !options.VerifyAgainstObj0)
            {
                tilesSkippedAuthored++;
                continue;
            }

            if (isAuthored && !options.IncludeAuthoredTiles)
                tilesSkippedAuthored++;

            activeTiles.Add(tile);
        }

        ConcurrentBag<Pm4MatchManifestRecord> emittedEntries = [];
        ConcurrentBag<Obj0TileVerificationRecord> verifyRecords = [];

        Stopwatch sw = Stopwatch.StartNew();
        int tilesProcessed = 0;
        int totalHullsExtracted = 0;
        int totalHullsMatched = 0;
        int totalHullsSkippedTier1Overlap = 0;

        Parallel.For(
            0,
            activeTiles.Count,
            new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
            idx =>
            {
                Pm4TileWorkItem tile = activeTiles[idx];
                IReadOnlyList<Pm4HullCandidate> hulls;
                try
                {
                    hulls = ExtractPm4HullsFromFile(tile.Pm4Path, tile.TileX, tile.TileY, includeM2Hulls: options.IncludeM2);
                }
                catch (Exception ex)
                {
                    lock (logErr)
                    {
                        logErr.WriteLine($"Warning: failed to read PM4 '{tile.Pm4Path}': {ex.Message}");
                    }
                    hulls = [];
                }

                Interlocked.Add(ref totalHullsExtracted, hulls.Count);

                if (!options.IncludeAuthoredTiles &&
                    tile.Obj0Path is null &&
                    hulls.Count > 0 &&
                    authenticWmoBoundsByTile is not null &&
                    authenticWmoBoundsByTile.TryGetValue((tile.TileX, tile.TileY), out List<(Vector3 Min, Vector3 Max)>? protectedBounds) &&
                    protectedBounds.Count > 0)
                {
                    List<Pm4HullCandidate> filtered = new(hulls.Count);
                    int skippedOnTile = 0;
                    for (int h = 0; h < hulls.Count; h++)
                    {
                        Pm4HullCandidate hull = hulls[h];
                        Vector3 hMin = new(hull.Signature.BoundsMinX, hull.Signature.BoundsMinY, hull.Signature.BoundsMinZ);
                        Vector3 hMax = new(hull.Signature.BoundsMaxX, hull.Signature.BoundsMaxY, hull.Signature.BoundsMaxZ);
                        Vector3 hCentroid = 0.5f * (hMin + hMax);
                        if (MapObjectTransferService.ConflictsWithProtectedWmo(hCentroid, hMin, hMax, protectedBounds))
                        {
                            skippedOnTile++;
                            continue;
                        }

                        filtered.Add(hull);
                    }

                    if (skippedOnTile > 0)
                    {
                        Interlocked.Add(ref totalHullsSkippedTier1Overlap, skippedOnTile);
                        hulls = filtered;
                    }
                }

                IReadOnlyList<Pm4HullCandidate> wmoHulls = options.IncludeM2
                    ? hulls.Where(static h => h.SurfaceClass != MsurClassM2).ToArray()
                    : hulls;
                IReadOnlyList<Pm4HullCandidate> m2Hulls = options.IncludeM2
                    ? hulls.Where(static h => h.SurfaceClass == MsurClassM2).ToArray()
                    : [];

                IReadOnlyList<Pm4HullMatchResult> results = wmoHulls.Count > 0 && preparedLibrary.Length > 0
                    ? MatchPrepared(wmoHulls, preparedLibrary, options.MinScore, options.TopK)
                    : [];

                bool emitThisTile = options.IncludeAuthoredTiles || tile.Obj0Path is null;
                int matchedOnTile = 0;

                for (int r = 0; r < results.Count; r++)
                {
                    Pm4HullMatchResult result = results[r];
                    if (result.Best is null)
                        continue;

                    matchedOnTile++;
                    if (emitThisTile)
                        emittedEntries.Add(ToManifestRecord(result.Hull, result.Best));
                }

                if (options.IncludeM2 && emitThisTile && m2Hulls.Count > 0 && m2Library.Length > 0)
                {
                    List<Pm4MatchManifestRecord> m2Matches = Pm4M2LibraryMatcher.MatchM2Hulls(
                        m2Hulls, m2Library, options.MinScore, options.TopK);
                    matchedOnTile += m2Matches.Count;
                    for (int m = 0; m < m2Matches.Count; m++)
                        emittedEntries.Add(m2Matches[m]);
                }

                if (emitThisTile)
                    Interlocked.Add(ref totalHullsMatched, matchedOnTile);

                if (options.VerifyAgainstObj0 && tile.Obj0Path is not null && results.Count > 0)
                {
                    Obj0TileVerificationRecord? tileVerify = EvaluateTileAgainstObj0(tile.Obj0Path, results, logErr);
                    if (tileVerify is not null)
                        verifyRecords.Add(tileVerify);
                }

                int done = Interlocked.Increment(ref tilesProcessed);
                if (done % TileProgressInterval == 0 || done == activeTiles.Count)
                {
                    double elapsed = Math.Max(0.001, sw.Elapsed.TotalSeconds);
                    int matchedSoFar = Volatile.Read(ref totalHullsMatched);
                    lock (logOut)
                    {
                        logOut.WriteLine(
                            $"[pm4-match {done}/{activeTiles.Count} | matched={matchedSoFar} | elapsed {elapsed:F1}s]");
                    }
                }
            });

        Pm4MatchManifestRecord[] orderedEntries = emittedEntries
            .OrderBy(static e => e.TileY)
            .ThenBy(static e => e.TileX)
            .ThenByDescending(static e => e.Score)
            .ThenBy(static e => e.Pm4Ck24)
            .ToArray();

        Pm4MatchManifestFile manifest = new(
            TargetMap: mapName,
            TotalEntries: orderedEntries.Length,
            Entries: orderedEntries);

        if (!options.IncludeAuthoredTiles)
        {
            logOut.WriteLine(
                $"[pm4-match] Skipped {totalHullsSkippedTier1Overlap} clipped/overlapping PM4 hull(s) covered by neighboring authentic Tier 1 WMO AABBs.");
        }

        if (!string.IsNullOrWhiteSpace(options.OutputManifestPath))
        {
            string fullOutPath = Path.GetFullPath(options.OutputManifestPath.Trim());
            SaveManifest(fullOutPath, manifest);
            logOut.WriteLine(
                $"[pm4-match] Wrote {manifest.TotalEntries} matched object placements to '{fullOutPath}'.");
        }

        Pm4Obj0VerificationSummary? verification = null;
        if (options.VerifyAgainstObj0)
        {
            verification = AggregateVerification(verifyRecords.ToArray());
            logOut.WriteLine(
                $"[pm4-verify] Tiles={verification.TilesVerified} | GT MODFs={verification.GroundTruthPlacements} | Evaluated={verification.MatchedHullsEvaluated} | " +
                $"Top-1={verification.Top1Hits}/{verification.MatchedHullsEvaluated} ({verification.Top1Rate * 100f:F1}%) | " +
                $"Top-5={verification.Top5Hits}/{verification.MatchedHullsEvaluated} ({verification.Top5Rate * 100f:F1}%) | " +
                $"MedianYawErr={verification.MedianYawErrorDeg:F2} deg | MedianPosErr={verification.MedianPositionErrorYd:F2} yd");
        }

        return new Pm4ModelMatchRunResult(
            Manifest: manifest,
            TilesScanned: activeTiles.Count,
            TilesSkippedAuthored: tilesSkippedAuthored,
            HullsExtracted: totalHullsExtracted,
            HullsMatched: totalHullsMatched,
            Verification: verification,
            HullsSkippedTier1Overlap: totalHullsSkippedTier1Overlap);
    }

    /// <summary>
    /// Pure in-memory two-stage 3D matching entry point for unit tests and library callers.
    /// </summary>
    public static IReadOnlyList<Pm4HullMatchResult> MatchInMemory(
        IReadOnlyList<Pm4HullCandidate> hulls,
        IReadOnlyList<WmoGeometrySignature> library,
        float minScore = 0.58f,
        int topK = 5)
    {
        ArgumentNullException.ThrowIfNull(hulls);
        ArgumentNullException.ThrowIfNull(library);

        if (hulls.Count == 0)
            return [];

        PreparedSignature[] preparedLibrary = PrepareLibrary(library);
        return MatchPrepared(hulls, preparedLibrary, minScore, topK);
    }

    /// <summary>
    /// Convenience overload matching a single PM4 hull <see cref="WmoGeometrySignature"/> against an in-memory library.
    /// </summary>
    public static Pm4HullMatchResult MatchInMemory(
        WmoGeometrySignature hullSignature,
        IReadOnlyList<WmoGeometrySignature> library,
        int tileX = 0,
        int tileY = 0,
        uint ck24 = 0,
        float minScore = 0.58f,
        int topK = 5,
        bool hasExactModfZ = false,
        float exactModfZ = 0f)
    {
        ArgumentNullException.ThrowIfNull(hullSignature);
        Pm4HullCandidate candidate = new(
            tileX,
            tileY,
            ck24,
            MinHullTriangles,
            hullSignature,
            HasExactModfZ: hasExactModfZ,
            ExactModfZ: exactModfZ,
            SurfaceClass: hasExactModfZ ? MsurClassWmoBit : (byte)0);
        return MatchInMemory([candidate], library, minScore, topK)[0];
    }

    /// <summary>
    /// Extracts distinct 3D PM4 object hulls from a <c>.pm4</c> file on disk using
    /// <see cref="Pm4ResearchReader.ReadFile"/> and <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement(Vector3)"/>.
    /// </summary>
    public static IReadOnlyList<Pm4HullCandidate> ExtractPm4HullsFromFile(
        string pm4Path,
        int tileX,
        int tileY,
        bool includeM2Hulls = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Path);
        Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
        return ExtractPm4Hulls(doc, tileX, tileY, includeM2Hulls);
    }

    /// <summary>
    /// Extracts distinct 3D PM4 object hulls from a parsed <see cref="Pm4ResearchDocument"/>.
    /// Ordinary WMO floors (<c>(MSUR+0x00 &amp; 0x10) != 0</c> and <c>(MSUR+0x00 &amp; 0x04) == 0</c>)
    /// are grouped by exact 32-bit <c>MSUR+0x1C</c> (<c>MODF.PositionZ</c>) and connected components,
    /// anchoring sample Z directly to the WMO local origin (<c>worldZ - modfZ</c>). Under-liquid WMO
    /// surfaces (<c>0x04</c>) are excluded because their <c>0x1C</c> stores liquid height rather than
    /// <c>MODF.Z</c>. M2 doodad surfaces (<c>0x03</c>) are skipped by default for WMO matching unless
    /// <paramref name="includeM2Hulls"/> is <c>true</c>.
    /// </summary>
    public static IReadOnlyList<Pm4HullCandidate> ExtractPm4Hulls(
        Pm4ResearchDocument document,
        int tileX,
        int tileY,
        bool includeM2Hulls = false)
    {
        ArgumentNullException.ThrowIfNull(document);

        Pm4KnownChunkSet chunks = document.KnownChunks;
        IReadOnlyList<Vector3> rawMsvt = chunks.Msvt;
        IReadOnlyList<uint> msvi = chunks.Msvi;
        IReadOnlyList<Pm4MsurEntry> msur = chunks.Msur;
        IReadOnlyList<Pm4MslkEntry> mslk = chunks.Mslk;

        if (rawMsvt.Count == 0 || msvi.Count < 3 || msur.Count == 0)
            return [];

        // Transform MSVT vertices once into WoW ADT placement world coordinates.
        Vector3[] worldVertices = new Vector3[rawMsvt.Count];
        for (int i = 0; i < rawMsvt.Count; i++)
            worldVertices[i] = Pm4CoordinateService.Pm4LocalToAdtPlacement(rawMsvt[i]);

        uint sameTileLinkId = 0xFFFF_0000u | ((uint)(tileY & 0xFF) << 8) | (uint)(tileX & 0xFF);

        // Group ordinary WMO floors by exact bit-identical MSUR+0x1C (MODF.PositionZ).
        Dictionary<uint, List<int>> wmoSurfacesByModfZBits = [];
        List<int>? m2Surfaces = includeM2Hulls ? [] : null;

        for (int sIdx = 0; sIdx < msur.Count; sIdx++)
        {
            Pm4MsurEntry s = msur[sIdx];
            if (s.IndexCount < 3)
                continue;
            if ((long)s.MsviFirstIndex + s.IndexCount > msvi.Count)
                continue;

            byte classByte = s.GroupKey;
            bool isWmo = (classByte & MsurClassWmoBit) != 0;
            bool isUnderLiquid = (classByte & MsurClassUnderLiquidBit) != 0;

            if (isWmo)
            {
                // Skip 0x04 under-WMO-liquid surfaces (0x1C is MODF.Z + MLIQ.height, not MODF.Z,
                // and steep underwater walls can be included).
                if (isUnderLiquid)
                    continue;

                uint rawModfZBits = s.PackedParams;
                if (rawModfZBits == 0x8000_0000u)
                    rawModfZBits = 0u; // Canonicalize -0.0f to +0.0f.

                float modfZ = BitConverter.UInt32BitsToSingle(rawModfZBits);
                if (!float.IsFinite(modfZ))
                    continue;

                if (!wmoSurfacesByModfZBits.TryGetValue(rawModfZBits, out List<int>? list))
                {
                    list = [];
                    wmoSurfacesByModfZBits[rawModfZBits] = list;
                }

                list.Add(sIdx);
            }
            else if (includeM2Hulls && classByte == MsurClassM2)
            {
                m2Surfaces!.Add(sIdx);
            }
        }

        List<Pm4HullCandidate> hulls = [];
        foreach (KeyValuePair<uint, List<int>> kv in wmoSurfacesByModfZBits.OrderBy(static p => p.Key))
        {
            uint modfZBits = kv.Key;
            float exactModfZ = BitConverter.UInt32BitsToSingle(modfZBits);
            uint ck24 = (modfZBits >> 8) & 0x00FF_FFFFu;
            List<int> groupSurfaces = kv.Value;

            List<List<int>> components = SplitIntoConnectedObjectComponents(
                groupSurfaces,
                msur,
                msvi,
                mslk,
                worldVertices,
                sameTileLinkId,
                mergeNearbySameModfZ: true);

            for (int c = 0; c < components.Count; c++)
            {
                Pm4HullCandidate? hull = BuildHullCandidate(
                    tileX,
                    tileY,
                    ck24,
                    hasExactModfZ: true,
                    exactModfZ: exactModfZ,
                    surfaceClass: msur[components[c][0]].GroupKey,
                    assetKind: "PM4",
                    components[c],
                    msur,
                    msvi,
                    worldVertices);

                if (hull is not null)
                    hulls.Add(hull);
            }
        }

        if (m2Surfaces is { Count: > 0 })
        {
            List<List<int>> m2Components = SplitIntoConnectedObjectComponents(
                m2Surfaces,
                msur,
                msvi,
                mslk,
                worldVertices,
                sameTileLinkId,
                mergeNearbySameModfZ: false);

            for (int c = 0; c < m2Components.Count; c++)
            {
                Pm4HullCandidate? hull = BuildHullCandidate(
                    tileX,
                    tileY,
                    ck24: 0u,
                    hasExactModfZ: false,
                    exactModfZ: 0f,
                    surfaceClass: MsurClassM2,
                    assetKind: "M2",
                    m2Components[c],
                    msur,
                    msvi,
                    worldVertices);

                if (hull is not null)
                    hulls.Add(hull);
            }
        }

        return hulls;
    }

    /// <summary>
    /// Serializes <paramref name="manifest"/> atomically to disk.
    /// </summary>
    public static void SaveManifest(string manifestPath, Pm4MatchManifestFile manifest)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(manifestPath);
        ArgumentNullException.ThrowIfNull(manifest);

        string fullPath = Path.GetFullPath(manifestPath);
        string? dir = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);

        string tempPath = $"{fullPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (FileStream stream = File.Create(tempPath))
            {
                JsonSerializer.Serialize(stream, manifest, ManifestJsonOptions);
            }

            File.Move(tempPath, fullPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                try { File.Delete(tempPath); }
                catch { }
            }
        }
    }

    /// <summary>
    /// Deserializes a <see cref="Pm4MatchManifestFile"/> from disk.
    /// </summary>
    public static Pm4MatchManifestFile LoadManifest(string manifestPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(manifestPath);
        string fullPath = Path.GetFullPath(manifestPath);
        using FileStream stream = File.OpenRead(fullPath);
        return JsonSerializer.Deserialize<Pm4MatchManifestFile>(stream, ManifestJsonOptions)
            ?? throw new InvalidDataException($"Failed to deserialize PM4 placement manifest '{fullPath}'.");
    }

    /// <summary>
    /// Serializes a <see cref="Pm4MatchManifestFile"/> to JSON text.
    /// </summary>
    public static string SerializeManifest(Pm4MatchManifestFile manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        return JsonSerializer.Serialize(manifest, ManifestJsonOptions);
    }

    /// <summary>
    /// Deserializes a <see cref="Pm4MatchManifestFile"/> from JSON text.
    /// </summary>
    public static Pm4MatchManifestFile DeserializeManifest(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        return JsonSerializer.Deserialize<Pm4MatchManifestFile>(json, ManifestJsonOptions)
            ?? throw new InvalidDataException("Failed to deserialize PM4 placement manifest JSON.");
    }

    internal static Vector3 RotateZ(Vector3 point, float yawRadians)
    {
        float cos = MathF.Cos(yawRadians);
        float sin = MathF.Sin(yawRadians);
        return new Vector3(
            (point.X * cos) - (point.Y * sin),
            (point.X * sin) + (point.Y * cos),
            point.Z);
    }

    internal static float NormalizeAngle360(float degrees)
    {
        float wrapped = degrees % 360f;
        return wrapped < 0f ? wrapped + 360f : wrapped;
    }

    internal static float AngularDifferenceDegrees(float aDeg, float bDeg)
    {
        float diff = MathF.Abs(NormalizeAngle360(aDeg) - NormalizeAngle360(bDeg));
        return diff > 180f ? 360f - diff : diff;
    }

    private static IReadOnlyList<Pm4HullMatchResult> MatchPrepared(
        IReadOnlyList<Pm4HullCandidate> hulls,
        PreparedSignature[] preparedLibrary,
        float minScore,
        int topK)
    {
        int clampedTopK = Math.Max(1, topK);
        Pm4HullMatchResult[] results = new Pm4HullMatchResult[hulls.Count];

        for (int h = 0; h < hulls.Count; h++)
        {
            Pm4HullCandidate hull = hulls[h];
            PreparedSignature? preparedHull = TryPrepareSignature(
                hull.Signature,
                hasExactModfZ: hull.HasExactModfZ,
                exactModfZ: hull.ExactModfZ);
            if (preparedHull is null || preparedLibrary.Length == 0)
            {
                results[h] = new Pm4HullMatchResult(hull, null, []);
                continue;
            }

            // Stage 1: Coarse filter by dimensions + normal-pitch + Z-slice histograms.
            List<Stage1Candidate> stage1 = RunStage1Filter(preparedHull, preparedLibrary);
            if (stage1.Count == 0)
            {
                results[h] = new Pm4HullMatchResult(hull, null, []);
                continue;
            }

            // Stage 2: Yaw sweep (16 coarse yaws + +-7.5 deg fine 2.5 deg + +-1 deg micro refinement)
            // + exact bidirectional 3D Chamfer distance.
            List<Pm4ModelMatchCandidate> stage2 = new(stage1.Count);
            float hullDiag = MathF.Max(preparedHull.Diag, 1.0f);

            for (int c = 0; c < stage1.Count; c++)
            {
                Stage1Candidate cand = stage1[c];
                Pm4ModelMatchCandidate evaluated = EvaluateStage2Candidate(
                    preparedHull,
                    cand.Asset,
                    cand.NormalHistSim,
                    cand.ZSliceSim,
                    hullDiag);
                stage2.Add(evaluated);
            }

            stage2.Sort(static (a, b) => b.Score.CompareTo(a.Score));
            int keepCount = Math.Min(clampedTopK, stage2.Count);
            Pm4ModelMatchCandidate[] topCandidates = new Pm4ModelMatchCandidate[keepCount];
            for (int i = 0; i < keepCount; i++)
                topCandidates[i] = stage2[i];

            Pm4ModelMatchCandidate? best = topCandidates.Length > 0 && topCandidates[0].Score >= minScore
                ? topCandidates[0]
                : null;

            results[h] = new Pm4HullMatchResult(hull, best, topCandidates);
        }

        return results;
    }

    private static List<Stage1Candidate> RunStage1Filter(
        PreparedSignature hull,
        PreparedSignature[] library)
    {
        if (hull.MajorSpan < 1e-3f)
            return [];

        float hullMinorClamped = MathF.Max(hull.MinorSpan, 0.5f);
        float hullSpanZClamped = MathF.Max(hull.SpanZ, 0.5f);
        bool hullIsM2 = string.Equals(hull.Signature.AssetKind, "M2", StringComparison.OrdinalIgnoreCase);
        List<Stage1Candidate> candidates = new(Stage1TopN + 1);

        for (int i = 0; i < library.Length; i++)
        {
            PreparedSignature asset = library[i];
            if (asset.MajorSpan < 1e-3f)
                continue;

            bool assetIsM2 = string.Equals(asset.Signature.AssetKind, "M2", StringComparison.OrdinalIgnoreCase);
            if (hullIsM2 != assetIsM2)
                continue;

            float majorRatio = hull.MajorSpan / asset.MajorSpan;
            if (majorRatio < 0.65f || majorRatio > 1.55f)
                continue;

            float assetMinorClamped = MathF.Max(asset.MinorSpan, 0.5f);
            float minorRatio = hullMinorClamped / assetMinorClamped;
            if (minorRatio < 0.55f || minorRatio > 1.80f)
                continue;

            float assetSpanZClamped = MathF.Max(asset.SpanZ, 0.5f);
            float zRatio = hullSpanZClamped / assetSpanZClamped;
            if (zRatio < 0.55f || zRatio > 1.80f)
                continue;

            float originZSim = 1f;
            if (hull.HasExactModfZ)
            {
                float spanZRef = MathF.Max(hull.SpanZ, asset.SpanZ);
                float zTol = MathF.Max(4.0f, 0.35f * spanZRef);
                float minZDiff = MathF.Abs(hull.LocalMinZ - asset.LocalMinZ);
                float maxZDiff = MathF.Abs(hull.LocalMaxZ - asset.LocalMaxZ);
                if (minZDiff > zTol || maxZDiff > zTol)
                    continue;

                float meanZErr = 0.5f * (minZDiff + maxZDiff);
                originZSim = MathF.Exp(-meanZErr / MathF.Max(2.0f, 0.25f * spanZRef));
            }

            float normalHistSim = Dot8(hull.Signature.NormalPitchHist8, asset.Signature.NormalPitchHist8);
            float zSliceSim = Dot8(hull.Signature.ZSliceHist8, asset.Signature.ZSliceHist8);

            float sizeSim = (
                MinMaxRatio(hull.MajorSpan, asset.MajorSpan) +
                MinMaxRatio(hullMinorClamped, assetMinorClamped) +
                MinMaxRatio(hullSpanZClamped, assetSpanZClamped)) * (1f / 3f);

            float coarse = hull.HasExactModfZ
                ? (0.35f * normalHistSim) + (0.25f * zSliceSim) + (0.20f * sizeSim) + (0.20f * originZSim)
                : (0.45f * normalHistSim) + (0.35f * zSliceSim) + (0.20f * sizeSim);

            if (candidates.Count < Stage1TopN)
            {
                candidates.Add(new Stage1Candidate(asset, coarse, normalHistSim, zSliceSim));
                if (candidates.Count == Stage1TopN)
                    candidates.Sort(static (a, b) => b.CoarseScore.CompareTo(a.CoarseScore));
            }
            else if (coarse > candidates[Stage1TopN - 1].CoarseScore)
            {
                candidates[Stage1TopN - 1] = new Stage1Candidate(asset, coarse, normalHistSim, zSliceSim);
                // Keep sorted descending via insertion step.
                int pos = Stage1TopN - 1;
                while (pos > 0 && candidates[pos].CoarseScore > candidates[pos - 1].CoarseScore)
                {
                    (candidates[pos - 1], candidates[pos]) = (candidates[pos], candidates[pos - 1]);
                    pos--;
                }
            }
        }

        if (candidates.Count < Stage1TopN)
            candidates.Sort(static (a, b) => b.CoarseScore.CompareTo(a.CoarseScore));

        return candidates;
    }

    private static Pm4ModelMatchCandidate EvaluateStage2Candidate(
        PreparedSignature hull,
        PreparedSignature asset,
        float normalHistSim,
        float zSliceSim,
        float hullDiag)
    {
        // When MSUR+0x1C gives exact MODF.PositionZ, compare origin-relative Z directly (zero Z drift);
        // otherwise fall back to minZ-aligned Z comparison.
        bool useOriginZ = hull.HasExactModfZ;
        ReadOnlySpan<float> pPts = useOriginZ ? hull.CenteredPointsOriginZ : hull.CenteredPointsMinZ;
        ReadOnlySpan<float> qPts = useOriginZ ? asset.CenteredPointsOriginZ : asset.CenteredPointsMinZ;
        int pointCount = hull.PointCount;

        // 1. Coarse 16-yaw sweep (0, 22.5, ..., 337.5 deg).
        float bestYawDeg = 0f;
        float bestChamfer = float.MaxValue;
        float secondYawDeg = 0f;
        float secondChamfer = float.MaxValue;

        for (int step = 0; step < CoarseYawSteps; step++)
        {
            float yawDeg = step * CoarseYawStepDeg;
            float yawRad = yawDeg * (MathF.PI / 180f);
            float chamfer = ComputeBidirectionalChamfer(
                pPts,
                qPts,
                pointCount,
                MathF.Cos(yawRad),
                MathF.Sin(yawRad));

            if (chamfer < bestChamfer)
            {
                secondChamfer = bestChamfer;
                secondYawDeg = bestYawDeg;
                bestChamfer = chamfer;
                bestYawDeg = yawDeg;
            }
            else if (chamfer < secondChamfer)
            {
                secondChamfer = chamfer;
                secondYawDeg = yawDeg;
            }
        }

        // 2. Fine +-7.5 deg sweep at 2.5 deg step around best (and runner-up) coarse yaws.
        RefineYawWindow(pPts, qPts, pointCount, bestYawDeg, FineYawHalfSpanDeg, FineYawStepDeg, ref bestYawDeg, ref bestChamfer);
        if (secondChamfer < bestChamfer * 1.15f)
            RefineYawWindow(pPts, qPts, pointCount, secondYawDeg, FineYawHalfSpanDeg, FineYawStepDeg, ref bestYawDeg, ref bestChamfer);

        // 3. Final +-1.5 deg micro refinement at 0.75 deg step.
        RefineYawWindow(pPts, qPts, pointCount, bestYawDeg, 1.5f, 0.75f, ref bestYawDeg, ref bestChamfer);

        // bestWorldYawDeg is the total XY rotation in ADT placement space:
        //   v_world.XY = RotateZ(v_local, bestWorldYawRad).XY + Position.XY
        // Per WorldPlacementTransform.Build (CreateRotationZ(PI) * CreateRotationZ(modfYaw))
        // and Titi's bit-exact PM4.md placement law (msvt = RotateZ(v_local, modfYaw) + rawPos,
        // world = MapOrigin - msvt = Position - RotateZ(v_local, modfYaw) = Position + RotateZ(v_local, modfYaw + PI)),
        // the MODF Euler yaw (Rotation.Z / MODF+0x18) is shifted by exactly 180 deg from world yaw.
        float bestWorldYawDeg = NormalizeAngle360(bestYawDeg);
        float bestWorldYawRad = bestWorldYawDeg * (MathF.PI / 180f);
        float solvedModfYawDeg = NormalizeAngle360(bestWorldYawDeg + 180f);

        float chamferScore = MathF.Exp(-3.5f * bestChamfer / hullDiag);
        float combinedScore = (0.65f * chamferScore) + (0.20f * normalHistSim) + (0.15f * zSliceSim);

        // Recover exact world origin of the WMO local coordinate frame:
        //   v_world.XY = RotateZ(v_local, bestWorldYawRad).XY + Position.XY
        //   When HasExactModfZ is true, Position.Z is bit-exact MODF.PositionZ from MSUR+0x1C;
        //   otherwise fall back to minZ-anchored Position.Z.
        Vector3 solvedPosition;
        if (useOriginZ)
        {
            Vector3 rotatedWmoCentroid = RotateZ(asset.ReferenceCentroidOriginZ, bestWorldYawRad);
            solvedPosition = new Vector3(
                hull.ReferenceCentroidOriginZ.X - rotatedWmoCentroid.X,
                hull.ReferenceCentroidOriginZ.Y - rotatedWmoCentroid.Y,
                hull.ExactModfZ);
        }
        else
        {
            Vector3 rotatedWmoCentroid = RotateZ(asset.ReferenceCentroidMinZ, bestWorldYawRad);
            solvedPosition = hull.ReferenceCentroidMinZ - rotatedWmoCentroid;
        }

        (Vector3 worldMin, Vector3 worldMax) = ComputeRotatedWorldBounds(
            asset.Signature,
            bestWorldYawRad,
            solvedPosition);

        return new Pm4ModelMatchCandidate(
            Asset: asset.Signature,
            Score: combinedScore,
            ChamferScore: chamferScore,
            ChamferDistanceYd: bestChamfer,
            NormalHistSim: normalHistSim,
            ZSliceSim: zSliceSim,
            SolvedYawDegrees: solvedModfYawDeg,
            SolvedPosition: solvedPosition,
            SolvedBoundsMin: worldMin,
            SolvedBoundsMax: worldMax);
    }

    private static void RefineYawWindow(
        ReadOnlySpan<float> pPts,
        ReadOnlySpan<float> qPts,
        int pointCount,
        float centerYawDeg,
        float halfSpanDeg,
        float stepDeg,
        ref float bestYawDeg,
        ref float bestChamfer)
    {
        for (float delta = -halfSpanDeg; delta <= halfSpanDeg + 1e-4f; delta += stepDeg)
        {
            if (MathF.Abs(delta) < 1e-4f)
                continue;

            float yawDeg = NormalizeAngle360(centerYawDeg + delta);
            float yawRad = yawDeg * (MathF.PI / 180f);
            float chamfer = ComputeBidirectionalChamfer(
                pPts,
                qPts,
                pointCount,
                MathF.Cos(yawRad),
                MathF.Sin(yawRad));

            if (chamfer < bestChamfer)
            {
                bestChamfer = chamfer;
                bestYawDeg = yawDeg;
            }
        }
    }

    /// <summary>
    /// Zero-allocation bidirectional 3D Chamfer distance between <paramref name="pPts"/> (PM4 hull)
    /// and Z-rotated <paramref name="qPts"/> (candidate WMO).
    /// </summary>
    private static float ComputeBidirectionalChamfer(
        ReadOnlySpan<float> pPts,
        ReadOnlySpan<float> qPts,
        int count,
        float cosYaw,
        float sinYaw)
    {
        Span<float> rotQ = stackalloc float[Pm4ModelLibraryIndex.SampleFloatCount];
        Span<float> minDistSqQ = stackalloc float[Pm4ModelLibraryIndex.SamplePointCount];

        for (int j = 0; j < count; j++)
        {
            int o = j * 3;
            float qx = qPts[o];
            float qy = qPts[o + 1];
            rotQ[o] = (qx * cosYaw) - (qy * sinYaw);
            rotQ[o + 1] = (qx * sinYaw) + (qy * cosYaw);
            rotQ[o + 2] = qPts[o + 2];
            minDistSqQ[j] = float.MaxValue;
        }

        double sumP = 0.0;
        for (int i = 0; i < count; i++)
        {
            int io = i * 3;
            float px = pPts[io];
            float py = pPts[io + 1];
            float pz = pPts[io + 2];

            float minP = float.MaxValue;
            for (int j = 0; j < count; j++)
            {
                int jo = j * 3;
                float dx = px - rotQ[jo];
                float dy = py - rotQ[jo + 1];
                float dz = pz - rotQ[jo + 2];
                float d2 = (dx * dx) + (dy * dy) + (dz * dz);

                if (d2 < minP)
                    minP = d2;
                if (d2 < minDistSqQ[j])
                    minDistSqQ[j] = d2;
            }

            sumP += Math.Sqrt(minP);
        }

        double sumQ = 0.0;
        for (int j = 0; j < count; j++)
            sumQ += Math.Sqrt(minDistSqQ[j]);

        return (float)(0.5 * ((sumP + sumQ) / count));
    }

    private static (Vector3 WorldMin, Vector3 WorldMax) ComputeRotatedWorldBounds(
        WmoGeometrySignature asset,
        float yawRad,
        Vector3 position)
    {
        float cos = MathF.Cos(yawRad);
        float sin = MathF.Sin(yawRad);

        float minX = float.PositiveInfinity;
        float minY = float.PositiveInfinity;
        float maxX = float.NegativeInfinity;
        float maxY = float.NegativeInfinity;

        ReadOnlySpan<float> xs = [asset.BoundsMinX, asset.BoundsMaxX];
        ReadOnlySpan<float> ys = [asset.BoundsMinY, asset.BoundsMaxY];

        for (int ix = 0; ix < 2; ix++)
        {
            for (int iy = 0; iy < 2; iy++)
            {
                float lx = xs[ix];
                float ly = ys[iy];
                float wx = ((lx * cos) - (ly * sin)) + position.X;
                float wy = ((lx * sin) + (ly * cos)) + position.Y;
                if (wx < minX) minX = wx;
                if (wx > maxX) maxX = wx;
                if (wy < minY) minY = wy;
                if (wy > maxY) maxY = wy;
            }
        }

        return (
            new Vector3(minX, minY, asset.BoundsMinZ + position.Z),
            new Vector3(maxX, maxY, asset.BoundsMaxZ + position.Z));
    }

    private static PreparedSignature[] PrepareLibrary(IReadOnlyList<WmoGeometrySignature> library)
    {
        List<PreparedSignature> prepared = new(library.Count);
        for (int i = 0; i < library.Count; i++)
        {
            PreparedSignature? item = TryPrepareSignature(library[i]);
            if (item is not null)
                prepared.Add(item);
        }
        return prepared.ToArray();
    }

    private static PreparedSignature? TryPrepareSignature(
        WmoGeometrySignature sig,
        bool hasExactModfZ = false,
        float exactModfZ = 0f)
    {
        if (sig.SampledPoints3D is null ||
            sig.SampledPoints3D.Length != Pm4ModelLibraryIndex.SampleFloatCount ||
            sig.NormalPitchHist8 is null ||
            sig.NormalPitchHist8.Length != Pm4ModelLibraryIndex.HistogramBins ||
            sig.ZSliceHist8 is null ||
            sig.ZSliceHist8.Length != Pm4ModelLibraryIndex.HistogramBins)
        {
            return null;
        }

        int count = Pm4ModelLibraryIndex.SamplePointCount;
        float[] src = sig.SampledPoints3D;

        // Compute horizontal area-weighted sample mean (rotation-invariant centroid offset from AABB center).
        double sumX = 0.0;
        double sumY = 0.0;
        for (int i = 0; i < count; i++)
        {
            int o = i * 3;
            sumX += src[o];
            sumY += src[o + 1];
        }

        float meanX = (float)(sumX / count);
        float meanY = (float)(sumY / count);

        float localMinZ = hasExactModfZ ? sig.BoundsMinZ - exactModfZ : sig.BoundsMinZ;
        float localMaxZ = hasExactModfZ ? sig.BoundsMaxZ - exactModfZ : sig.BoundsMaxZ;

        float[] centeredOriginZ = new float[Pm4ModelLibraryIndex.SampleFloatCount];
        float[] centeredMinZ = new float[Pm4ModelLibraryIndex.SampleFloatCount];
        double covXX = 0.0;
        double covXY = 0.0;
        double covYY = 0.0;

        for (int i = 0; i < count; i++)
        {
            int o = i * 3;
            float cx = src[o] - meanX;
            float cy = src[o + 1] - meanY;
            float srcZ = src[o + 2];

            float zOrigin;
            float zMinAligned;
            if (sig.HasOriginRelativeZ)
            {
                zOrigin = srcZ;
                zMinAligned = srcZ - localMinZ;
            }
            else
            {
                zMinAligned = srcZ;
                zOrigin = srcZ + localMinZ;
            }

            centeredOriginZ[o] = cx;
            centeredOriginZ[o + 1] = cy;
            centeredOriginZ[o + 2] = zOrigin;

            centeredMinZ[o] = cx;
            centeredMinZ[o + 1] = cy;
            centeredMinZ[o + 2] = zMinAligned;

            covXX += (double)cx * cx;
            covXY += (double)cx * cy;
            covYY += (double)cy * cy;
        }

        // Compute rotation-invariant horizontal OBB major/minor spans along the 2D principal axes.
        double angle = 0.5 * Math.Atan2(2.0 * covXY, covXX - covYY);
        float ax = (float)Math.Cos(angle);
        float ay = (float)Math.Sin(angle);

        float minU = float.PositiveInfinity;
        float maxU = float.NegativeInfinity;
        float minV = float.PositiveInfinity;
        float maxV = float.NegativeInfinity;

        for (int i = 0; i < count; i++)
        {
            int o = i * 3;
            float cx = centeredOriginZ[o];
            float cy = centeredOriginZ[o + 1];
            float u = (cx * ax) + (cy * ay);
            float v = (-cx * ay) + (cy * ax);
            if (u < minU) minU = u;
            if (u > maxU) maxU = u;
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }

        float spanU = maxU - minU;
        float spanV = maxV - minV;
        float majorSpan = MathF.Max(spanU, spanV);
        float minorSpan = MathF.Min(spanU, spanV);

        if (majorSpan < 1e-4f)
        {
            majorSpan = MathF.Max(sig.SpanX, sig.SpanY);
            minorSpan = MathF.Min(sig.SpanX, sig.SpanY);
        }

        float aabbMidX = 0.5f * (sig.BoundsMinX + sig.BoundsMaxX);
        float aabbMidY = 0.5f * (sig.BoundsMinY + sig.BoundsMaxY);
        Vector3 referenceCentroidMinZ = new(aabbMidX + meanX, aabbMidY + meanY, sig.BoundsMinZ);
        Vector3 referenceCentroidOriginZ = new(aabbMidX + meanX, aabbMidY + meanY, 0f);

        float diag = MathF.Sqrt((sig.SpanX * sig.SpanX) + (sig.SpanY * sig.SpanY) + (sig.SpanZ * sig.SpanZ));
        return new PreparedSignature(
            sig,
            centeredOriginZ,
            centeredMinZ,
            count,
            majorSpan,
            minorSpan,
            sig.SpanZ,
            diag,
            hasExactModfZ,
            exactModfZ,
            localMinZ,
            localMaxZ,
            referenceCentroidMinZ,
            referenceCentroidOriginZ);
    }

    private static List<List<int>> SplitIntoConnectedObjectComponents(
        List<int> surfaceIndices,
        IReadOnlyList<Pm4MsurEntry> msur,
        IReadOnlyList<uint> msvi,
        IReadOnlyList<Pm4MslkEntry> mslk,
        Vector3[] worldVertices,
        uint sameTileLinkId,
        bool mergeNearbySameModfZ)
    {
        int n = surfaceIndices.Count;
        if (n == 0)
            return [];

        int[] parent = new int[n];
        for (int i = 0; i < n; i++)
            parent[i] = i;

        Dictionary<int, int> globalToLocal = new(n);
        for (int i = 0; i < n; i++)
            globalToLocal[surfaceIndices[i]] = i;

        // 1. Union surfaces sharing any MSVT vertex index.
        Dictionary<uint, int> firstSurfaceByVertex = [];
        for (int i = 0; i < n; i++)
        {
            Pm4MsurEntry s = msur[surfaceIndices[i]];
            int first = checked((int)s.MsviFirstIndex);
            int end = first + s.IndexCount;
            for (int k = first; k < end; k++)
            {
                uint vi = msvi[k];
                if (firstSurfaceByVertex.TryGetValue(vi, out int otherLocal))
                    Union(parent, i, otherLocal);
                else
                    firstSurfaceByVertex[vi] = i;
            }
        }

        // 2. Union same-tile surfaces linked via MSLK adjacency window (_0x18 .. _0x18 + AttributeMask).
        for (int i = 0; i < n; i++)
        {
            Pm4MsurEntry s = msur[surfaceIndices[i]];
            long linkStart = s._0x18;
            long linkEnd = linkStart + s.AttributeMask;
            if (linkStart < 0 || linkEnd > mslk.Count)
                continue;

            for (int k = (int)linkStart; k < (int)linkEnd; k++)
            {
                Pm4MslkEntry link = mslk[k];
                // Skip cross-tile links whose RefIndex indexes the neighbouring tile's MSUR.
                if (link.LinkId != 0u && link.LinkId != sameTileLinkId)
                    continue;

                int neighborGlobal = link.RefIndex;
                if (globalToLocal.TryGetValue(neighborGlobal, out int neighborLocal))
                    Union(parent, i, neighborLocal);
            }
        }

        // Collect initial connected components.
        Dictionary<int, List<int>> compMap = [];
        for (int i = 0; i < n; i++)
        {
            int root = Find(parent, i);
            if (!compMap.TryGetValue(root, out List<int>? list))
            {
                list = [];
                compMap[root] = list;
            }
            list.Add(surfaceIndices[i]);
        }

        List<List<int>> components = compMap.Values.ToList();
        if (!mergeNearbySameModfZ || components.Count <= 1)
            return components;

        // 3. For bit-identical MODF.PositionZ, merge disconnected floors/roofs belonging to the
        // same building whose XY footprints lie within SameModfZMergeGapXY (allowing stacked
        // stories/roofs separated vertically by up to SameModfZMergeGapZ since PM4 omits walls).
        int cCount = components.Count;
        (Vector3 Min, Vector3 Max)[] compBounds = new (Vector3, Vector3)[cCount];
        for (int c = 0; c < cCount; c++)
            compBounds[c] = ComputeSurfacesBounds(components[c], msur, msvi, worldVertices);

        int[] compParent = new int[cCount];
        for (int c = 0; c < cCount; c++)
            compParent[c] = c;

        for (int a = 0; a < cCount; a++)
        {
            for (int b = a + 1; b < cCount; b++)
            {
                if (BoxesWithinGap(
                    compBounds[a].Min,
                    compBounds[a].Max,
                    compBounds[b].Min,
                    compBounds[b].Max,
                    SameModfZMergeGapXY,
                    SameModfZMergeGapZ))
                {
                    Union(compParent, a, b);
                }
            }
        }

        Dictionary<int, List<int>> merged = [];
        for (int c = 0; c < cCount; c++)
        {
            int root = Find(compParent, c);
            if (!merged.TryGetValue(root, out List<int>? list))
            {
                list = [];
                merged[root] = list;
            }
            list.AddRange(components[c]);
        }

        return merged.Values.ToList();
    }

    private static Pm4HullCandidate? BuildHullCandidate(
        int tileX,
        int tileY,
        uint ck24,
        bool hasExactModfZ,
        float exactModfZ,
        byte surfaceClass,
        string assetKind,
        List<int> surfaceIndices,
        IReadOnlyList<Pm4MsurEntry> msur,
        IReadOnlyList<uint> msvi,
        Vector3[] worldVertices)
    {
        List<(int A, int B, int C)> triangles = [];
        int vertCount = worldVertices.Length;

        for (int s = 0; s < surfaceIndices.Count; s++)
        {
            Pm4MsurEntry surface = msur[surfaceIndices[s]];
            int first = checked((int)surface.MsviFirstIndex);
            int count = surface.IndexCount;
            if (count < 3 || first + count > msvi.Count)
                continue;

            int v0 = checked((int)msvi[first]);
            if ((uint)v0 >= (uint)vertCount)
                continue;

            for (int k = 1; k + 1 < count; k++)
            {
                int v1 = checked((int)msvi[first + k]);
                int v2 = checked((int)msvi[first + k + 1]);
                if ((uint)v1 >= (uint)vertCount || (uint)v2 >= (uint)vertCount)
                    continue;

                triangles.Add((v0, v1, v2));
            }
        }

        if (triangles.Count < MinHullTriangles)
            return null;

        WmoGeometrySignature? sig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            clientRoot: string.Empty,
            clientTag: "pm4",
            modelPath: $"pm4_{tileX:D2}_{tileY:D2}_ck{ck24:X6}",
            vertices: worldVertices,
            triangles: triangles,
            mopyFlags: null,
            assetKind: assetKind,
            useOriginRelativeZ: hasExactModfZ,
            zOrigin: exactModfZ,
            filterWalkable: true);

        if (sig is null)
            return null;

        if (MathF.Max(sig.SpanX, sig.SpanY) < MinHullHorizontalSpanYd)
            return null;

        return new Pm4HullCandidate(
            tileX,
            tileY,
            ck24,
            triangles.Count,
            sig,
            HasExactModfZ: hasExactModfZ,
            ExactModfZ: exactModfZ,
            SurfaceClass: surfaceClass);
    }

    private static (Vector3 Min, Vector3 Max) ComputeSurfacesBounds(
        List<int> surfaceIndices,
        IReadOnlyList<Pm4MsurEntry> msur,
        IReadOnlyList<uint> msvi,
        Vector3[] worldVertices)
    {
        Vector3 min = new(float.PositiveInfinity);
        Vector3 max = new(float.NegativeInfinity);
        int vertCount = worldVertices.Length;

        for (int i = 0; i < surfaceIndices.Count; i++)
        {
            Pm4MsurEntry s = msur[surfaceIndices[i]];
            int first = checked((int)s.MsviFirstIndex);
            int end = Math.Min(first + s.IndexCount, msvi.Count);
            for (int k = first; k < end; k++)
            {
                int vi = checked((int)msvi[k]);
                if ((uint)vi >= (uint)vertCount)
                    continue;
                Vector3 v = worldVertices[vi];
                min = Vector3.Min(min, v);
                max = Vector3.Max(max, v);
            }
        }

        return (min, max);
    }

    private static bool BoxesWithinGap(
        Vector3 minA,
        Vector3 maxA,
        Vector3 minB,
        Vector3 maxB,
        float gapXY,
        float gapZ)
    {
        return (minA.X - gapXY <= maxB.X && maxA.X + gapXY >= minB.X)
            && (minA.Y - gapXY <= maxB.Y && maxA.Y + gapXY >= minB.Y)
            && (minA.Z - gapZ <= maxB.Z && maxA.Z + gapZ >= minB.Z);
    }

    private static List<Pm4TileWorkItem> DiscoverPm4Tiles(string guideMapDir, string mapName)
    {
        string[] files = Directory.GetFiles(guideMapDir, "*.pm4", SearchOption.TopDirectoryOnly);
        List<Pm4TileWorkItem> tiles = [];

        foreach (string pm4Path in files)
        {
            string fileName = Path.GetFileName(pm4Path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileName, out int tileX, out int tileY))
                continue;

            if (!fileName.StartsWith(mapName + "_", StringComparison.OrdinalIgnoreCase))
                continue;

            string? obj0Path = Pm4CoordinateService.TryGetObj0PathForPm4(pm4Path);
            tiles.Add(new Pm4TileWorkItem(tileX, tileY, pm4Path, obj0Path));
        }

        tiles.Sort(static (a, b) =>
        {
            int cmpY = a.TileY.CompareTo(b.TileY);
            return cmpY != 0 ? cmpY : a.TileX.CompareTo(b.TileX);
        });

        return tiles;
    }

    private static Pm4MatchManifestRecord ToManifestRecord(Pm4HullCandidate hull, Pm4ModelMatchCandidate match)
    {
        return new Pm4MatchManifestRecord(
            TileX: hull.TileX,
            TileY: hull.TileY,
            ModelPath: match.Asset.ModelPath,
            AssetKind: match.Asset.AssetKind,
            PositionX: match.SolvedPosition.X,
            PositionY: match.SolvedPosition.Y,
            PositionZ: match.SolvedPosition.Z,
            RotationX: 0f,
            RotationY: 0f,
            RotationZ: match.SolvedYawDegrees,
            Scale: 1.0f,
            BoundsMinX: match.SolvedBoundsMin.X,
            BoundsMinY: match.SolvedBoundsMin.Y,
            BoundsMinZ: match.SolvedBoundsMin.Z,
            BoundsMaxX: match.SolvedBoundsMax.X,
            BoundsMaxY: match.SolvedBoundsMax.Y,
            BoundsMaxZ: match.SolvedBoundsMax.Z,
            Score: match.Score,
            DoodadSet: 0,
            NameSet: 0,
            Pm4Ck24: hull.Ck24);
    }

    private static Obj0TileVerificationRecord? EvaluateTileAgainstObj0(
        string obj0Path,
        IReadOnlyList<Pm4HullMatchResult> results,
        TextWriter logErr)
    {
        AdtPlacementCatalog catalog;
        try
        {
            catalog = AdtPlacementReader.Read(obj0Path);
        }
        catch (Exception ex)
        {
            lock (logErr)
            {
                logErr.WriteLine($"Warning: failed to read obj0 '{obj0Path}' for verification: {ex.Message}");
            }
            return null;
        }

        IReadOnlyList<AdtWorldModelPlacement> modfs = catalog.WorldModelPlacements;
        if (modfs.Count == 0)
            return null;

        int evaluated = 0;
        int top1Hits = 0;
        int top5Hits = 0;
        List<float> yawErrors = [];
        List<float> posErrors = [];

        for (int i = 0; i < results.Count; i++)
        {
            Pm4HullMatchResult result = results[i];
            if (result.TopCandidates.Count == 0)
                continue;

            Pm4ModelMatchCandidate top1 = result.TopCandidates[0];
            WmoGeometrySignature hullSig = result.Hull.Signature;
            Vector3 hullCenter = new(
                0.5f * (hullSig.BoundsMinX + hullSig.BoundsMaxX),
                0.5f * (hullSig.BoundsMinY + hullSig.BoundsMaxY),
                0.5f * (hullSig.BoundsMinZ + hullSig.BoundsMaxZ));

            AdtWorldModelPlacement? nearest = null;
            float nearestDist = float.MaxValue;

            for (int m = 0; m < modfs.Count; m++)
            {
                AdtWorldModelPlacement modf = modfs[m];
                Vector3 modfCenter = 0.5f * (modf.BoundsMin + modf.BoundsMax);
                float dCenter = Vector3.Distance(hullCenter, modfCenter);
                float dOrigin = Vector3.Distance(top1.SolvedPosition, modf.Position);
                float dist = MathF.Min(dCenter, dOrigin);
                if (dist < nearestDist)
                {
                    nearestDist = dist;
                    nearest = modf;
                }
            }

            if (nearest is null || nearestDist > Obj0VerifyRadiusYd)
                continue;

            evaluated++;
            string gtFileName = CanonicalModelFileName(nearest.ModelPath);

            bool isTop1 = string.Equals(CanonicalModelFileName(top1.Asset.ModelPath), gtFileName, StringComparison.OrdinalIgnoreCase);
            if (isTop1)
            {
                top1Hits++;
                yawErrors.Add(AngularDifferenceDegrees(top1.SolvedYawDegrees, nearest.Rotation.Z));
                posErrors.Add(Vector3.Distance(top1.SolvedPosition, nearest.Position));
            }

            bool isTop5 = isTop1;
            if (!isTop5)
            {
                int limit = Math.Min(5, result.TopCandidates.Count);
                for (int k = 1; k < limit; k++)
                {
                    if (string.Equals(CanonicalModelFileName(result.TopCandidates[k].Asset.ModelPath), gtFileName, StringComparison.OrdinalIgnoreCase))
                    {
                        isTop5 = true;
                        break;
                    }
                }
            }

            if (isTop5)
                top5Hits++;
        }

        return new Obj0TileVerificationRecord(modfs.Count, evaluated, top1Hits, top5Hits, yawErrors, posErrors);
    }

    private static Pm4Obj0VerificationSummary AggregateVerification(Obj0TileVerificationRecord[] tiles)
    {
        int gtCount = 0;
        int evaluated = 0;
        int top1Hits = 0;
        int top5Hits = 0;
        List<float> allYawErrs = [];
        List<float> allPosErrs = [];

        for (int i = 0; i < tiles.Length; i++)
        {
            Obj0TileVerificationRecord t = tiles[i];
            gtCount += t.GroundTruthPlacements;
            evaluated += t.Evaluated;
            top1Hits += t.Top1Hits;
            top5Hits += t.Top5Hits;
            allYawErrs.AddRange(t.YawErrors);
            allPosErrs.AddRange(t.PosErrors);
        }

        float top1Rate = evaluated > 0 ? (float)top1Hits / evaluated : 0f;
        float top5Rate = evaluated > 0 ? (float)top5Hits / evaluated : 0f;

        return new Pm4Obj0VerificationSummary(
            TilesVerified: tiles.Length,
            GroundTruthPlacements: gtCount,
            MatchedHullsEvaluated: evaluated,
            Top1Hits: top1Hits,
            Top5Hits: top5Hits,
            Top1Rate: top1Rate,
            Top5Rate: top5Rate,
            MedianYawErrorDeg: ComputeMedian(allYawErrs),
            MedianPositionErrorYd: ComputeMedian(allPosErrs));
    }

    private static string CanonicalModelFileName(string modelPath)
    {
        string normalized = modelPath.Replace('\\', '/');
        string fileName = Path.GetFileName(normalized);
        int dotWmo = fileName.LastIndexOf(".wmo", StringComparison.OrdinalIgnoreCase);
        if (dotWmo > 0)
        {
            int dotV = fileName.LastIndexOf(".v", dotWmo, StringComparison.OrdinalIgnoreCase);
            if (dotV > 0)
                return fileName[..dotV] + fileName[dotWmo..];
        }
        return fileName;
    }

    private static float ComputeMedian(List<float> values)
    {
        if (values.Count == 0)
            return 0f;
        values.Sort();
        int mid = values.Count / 2;
        return (values.Count & 1) == 1
            ? values[mid]
            : 0.5f * (values[mid - 1] + values[mid]);
    }

    private static float Dot8(float[] a, float[] b)
    {
        float sum =
            (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]) + (a[3] * b[3]) +
            (a[4] * b[4]) + (a[5] * b[5]) + (a[6] * b[6]) + (a[7] * b[7]);
        return Math.Clamp(sum, 0f, 1f);
    }

    private static float MinMaxRatio(float a, float b)
    {
        float max = MathF.Max(a, b);
        return max > 1e-6f ? MathF.Min(a, b) / max : 0f;
    }

    private static int Find(int[] parent, int x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    private static void Union(int[] parent, int a, int b)
    {
        int ra = Find(parent, a);
        int rb = Find(parent, b);
        if (ra != rb)
            parent[rb] = ra;
    }

    private sealed record Pm4TileWorkItem(int TileX, int TileY, string Pm4Path, string? Obj0Path);

    private sealed record PreparedSignature(
        WmoGeometrySignature Signature,
        float[] CenteredPointsOriginZ,
        float[] CenteredPointsMinZ,
        int PointCount,
        float MajorSpan,
        float MinorSpan,
        float SpanZ,
        float Diag,
        bool HasExactModfZ,
        float ExactModfZ,
        float LocalMinZ,
        float LocalMaxZ,
        Vector3 ReferenceCentroidMinZ,
        Vector3 ReferenceCentroidOriginZ);

    private readonly record struct Stage1Candidate(
        PreparedSignature Asset,
        float CoarseScore,
        float NormalHistSim,
        float ZSliceSim);

    private sealed record Obj0TileVerificationRecord(
        int GroundTruthPlacements,
        int Evaluated,
        int Top1Hits,
        int Top5Hits,
        List<float> YawErrors,
        List<float> PosErrors);
}
