using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

public sealed record LooseFactorExportOptions(
    string MapDir,
    string MinimapDir,
    string MapName,
    string OutputDir,
    bool RequireRealAdt = true,
    bool RequireMinimap = true,
    bool SkipWhiteplates = true,
    bool SkipFlatAdts = true,
    float MinHeightRangeYd = 1.0f,
    bool SkipExisting = false,
    string? DonorManifestPath = null,
    float DonorMinScore = 0.65f,
    float DonorVerbatimScore = 0.82f);

public sealed record LooseFactorExportResult(
    string OutputDir,
    int ExportedTiles,
    int SkippedExisting,
    int SkippedNoAdt,
    int SkippedNoMinimap,
    int SkippedWhiteplate,
    int SkippedFlat,
    int TilesWithWdl,
    int TilesWithMprr,
    int TilesWithWl,
    int TilesWithDonor = 0);

public sealed record DonorGuideTileData(
    float[,] DonorHeight257,
    float[,] DonorMask256,
    float Coverage,
    float BestScore);

/// <summary>
/// Exports loose WoW map directories (root ADTs, WDL, PM4 MPRR masks, WL* liquid bodies, and loose minimap PNGs)
/// into Stage 2 / Stage 3C per-tile factor packs purely in C# via <see cref="WowViewer.Core.IO"/>.
/// </summary>
public static class LooseFactorExportCommand
{
    public const int TileImageSize = 256;
    public const int VertexGridSize = 257;

    private const int MaxTileCoord = 63;
    private const int RequiredAdtChunks = 256;
    private const int MinimumMcnrBytes = TerrainVertexLattice.SamplesPerChunk * 3;
    private const double WhiteplateMaxStd = 0.005;
    private const double WhiteplateHighMean = 0.95;
    private const double WhiteplateLowMean = 0.05;
    private const int DonorBorderFeatherPixels = 4;
    private const float DonorWlSubmergedOffsetYd = 2.7f;
    private const float DonorCoverageMaskThreshold = 0.05f;
    private const float DonorMinZScale = 0.5f;
    private const float DonorMaxZScale = 2.0f;

    private static readonly string[] WlFileExtensions = [".wlw", ".wlm", ".wlq", ".wll"];

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    private static readonly JsonSerializerOptions ManifestReadJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    public static LooseFactorExportResult Export(
        LooseFactorExportOptions options,
        TextWriter? output = null,
        TextWriter? error = null)
        => Export(options, wholeTileLoader: null, chunkPatchLoader: null, output, error);

    internal static LooseFactorExportResult Export(
        LooseFactorExportOptions options,
        Func<DonorCandidateMatch, float[,]?>? wholeTileLoader,
        Func<DonorChunkCandidateMatch, float[,]?>? chunkPatchLoader,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputDir);

        if (!float.IsFinite(options.MinHeightRangeYd) || options.MinHeightRangeYd < 0f)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                $"MinHeightRangeYd must be finite and >= 0, got {options.MinHeightRangeYd}.");
        }

        if (!float.IsFinite(options.DonorMinScore) || options.DonorMinScore < 0f || options.DonorMinScore > 1f)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                $"DonorMinScore must be finite and in [0, 1], got {options.DonorMinScore}.");
        }

        if (!float.IsFinite(options.DonorVerbatimScore) || options.DonorVerbatimScore < 0f || options.DonorVerbatimScore > 1f)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                $"DonorVerbatimScore must be finite and in [0, 1], got {options.DonorVerbatimScore}.");
        }

        string fullMapDir = Path.GetFullPath(options.MapDir);
        if (!Directory.Exists(fullMapDir))
            throw new DirectoryNotFoundException($"Map directory not found: '{fullMapDir}'.");

        string? fullMinimapDir = null;
        if (!string.IsNullOrWhiteSpace(options.MinimapDir))
        {
            fullMinimapDir = Path.GetFullPath(options.MinimapDir);
            if (!Directory.Exists(fullMinimapDir))
            {
                if (options.RequireMinimap)
                    throw new DirectoryNotFoundException($"Minimap directory not found: '{fullMinimapDir}'.");
                fullMinimapDir = null;
            }
        }
        else if (options.RequireMinimap)
        {
            throw new ArgumentException("MinimapDir is required when RequireMinimap is true.", nameof(options));
        }

        string mapName = options.MapName.Trim();
        string fullOutDir = Path.GetFullPath(options.OutputDir);
        string mapOutDir = Path.Combine(fullOutDir, mapName);
        Directory.CreateDirectory(mapOutDir);

        TextWriter rawLogOut = output ?? Console.Out;
        TextWriter rawLogErr = error ?? Console.Error;
        TextWriter logOut = ReferenceEquals(rawLogOut, TextWriter.Null) ? rawLogOut : TextWriter.Synchronized(rawLogOut);
        TextWriter logErr = ReferenceEquals(rawLogErr, TextWriter.Null) ? rawLogErr : TextWriter.Synchronized(rawLogErr);

        Dictionary<(int TileX, int TileY), string> rootAdtPaths = ScanRootAdts(fullMapDir, mapName);
        WdlSummary? wdl = TryLoadWdl(fullMapDir, mapName, logErr);
        Dictionary<(int TileX, int TileY), string> pm4Paths = ScanPm4Files(fullMapDir, mapName);
        Dictionary<(int TileX, int TileY), List<WlFileDocument>> wlBuckets = LoadWlBuckets(fullMapDir, logErr, out int wlFileCount);
        Dictionary<(int TileX, int TileY), string> minimapPaths = fullMinimapDir is not null
            ? ScanMinimapPngs(fullMinimapDir, mapName)
            : [];
        Dictionary<(int TileX, int TileY), TargetDonorMatchRow> donorRowsByTile =
            !string.IsNullOrWhiteSpace(options.DonorManifestPath)
                ? LoadAndIndexDonorManifest(options.DonorManifestPath, options.DonorMinScore, logOut)
                : [];

        HashSet<(int TileX, int TileY)> candidateCoords = [];
        foreach ((int, int) c in rootAdtPaths.Keys) candidateCoords.Add(c);
        foreach ((int, int) c in minimapPaths.Keys) candidateCoords.Add(c);
        if (wdl is not null)
        {
            foreach (WdlTileSummary tile in wdl.Tiles)
                candidateCoords.Add((tile.TileX, tile.TileY));
        }
        foreach ((int, int) c in pm4Paths.Keys) candidateCoords.Add(c);
        foreach ((int, int) c in wlBuckets.Keys) candidateCoords.Add(c);
        foreach ((int, int) c in donorRowsByTile.Keys) candidateCoords.Add(c);

        List<(int TileX, int TileY)> orderedCoords = candidateCoords
            .OrderBy(static c => c.TileY)
            .ThenBy(static c => c.TileX)
            .ToList();

        logOut.WriteLine(
            $"LooseFactorExport [{mapName}]: candidates={orderedCoords.Count} (adts={rootAdtPaths.Count}, minimaps={minimapPaths.Count}, wdl={wdl?.TileCount ?? 0}, pm4={pm4Paths.Count}, wlFiles={wlFileCount}, wlTiles={wlBuckets.Count}, donorRows={donorRowsByTile.Count})");

        int exportedTiles = 0;
        int skippedExisting = 0;
        int skippedNoAdt = 0;
        int skippedNoMinimap = 0;
        int skippedWhiteplate = 0;
        int skippedFlat = 0;
        int tilesWithWdl = 0;
        int tilesWithMprr = 0;
        int tilesWithWl = 0;
        int tilesWithDonor = 0;

        DonorSessionPool? donorSessions = donorRowsByTile.Count > 0 && (wholeTileLoader is null || chunkPatchLoader is null)
            ? new DonorSessionPool(logErr)
            : null;

        Stopwatch exportSw = Stopwatch.StartNew();

        try
        {
            Func<DonorCandidateMatch, float[,]?> resolvedWholeLoader = wholeTileLoader
                ?? (match => LoadWholeDonorFromSession(donorSessions!, match, logErr));
            Func<DonorChunkCandidateMatch, float[,]?> resolvedChunkLoader = chunkPatchLoader
                ?? (match => LoadChunkDonorFromSession(donorSessions!, match, logErr));

            Parallel.ForEach(
                orderedCoords,
                new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                coord =>
                {
                    string tileOutDir = Path.Combine(mapOutDir, $"{coord.TileX:D2}_{coord.TileY:D2}");
                    string metaPath = Path.Combine(tileOutDir, "meta.json");

                    bool hasAdtFile = rootAdtPaths.TryGetValue(coord, out string? adtPath);
                    if (options.RequireRealAdt && !hasAdtFile)
                    {
                        Interlocked.Increment(ref skippedNoAdt);
                        return;
                    }

                    if (options.SkipExisting && File.Exists(metaPath))
                    {
                        Interlocked.Increment(ref skippedExisting);
                        return;
                    }

                    // 1. Validate and read real root ADT (skipping 0-byte stubs or ADTs with < 256 MCNK chunks).
                    LkAdtData? realAdt = null;
                    if (hasAdtFile && adtPath is not null)
                        realAdt = TryReadValidRootAdt(adtPath, coord.TileX, coord.TileY, logErr);

                    if (options.RequireRealAdt && realAdt is null)
                    {
                        Interlocked.Increment(ref skippedNoAdt);
                        return;
                    }

                    // 2. Load minimap PNG (optional when RequireMinimap == false).
                    minimapPaths.TryGetValue(coord, out string? minimapPath);
                    if (minimapPath is null && options.RequireMinimap)
                    {
                        Interlocked.Increment(ref skippedNoMinimap);
                        return;
                    }

                    Image<Rgb24>? minimapImage = null;
                    try
                    {
                        if (minimapPath is not null)
                        {
                            minimapImage = TryLoadMinimap256(minimapPath, logErr);
                            if (minimapImage is null && options.RequireMinimap)
                            {
                                Interlocked.Increment(ref skippedNoMinimap);
                                return;
                            }
                        }

                        if (minimapImage is not null && options.SkipWhiteplates && IsWhiteplate(minimapImage))
                        {
                            Interlocked.Increment(ref skippedWhiteplate);
                            return;
                        }

                        // 3. Decode real ADT heightmap and normals.
                        float[,]? height257 = null;
                        float[,,]? normals257 = null;
                        float? heightMin = null;
                        float? heightMax = null;

                        if (realAdt is not null)
                        {
                            height257 = AssembleDenseAdtHeight257(realAdt, out float adtMin, out float adtMax);
                            if (!float.IsFinite(adtMin) || !float.IsFinite(adtMax))
                            {
                                if (options.RequireRealAdt)
                                {
                                    Interlocked.Increment(ref skippedNoAdt);
                                    return;
                                }

                                realAdt = null;
                                height257 = null;
                            }
                            else
                            {
                                if (options.RequireRealAdt && options.SkipFlatAdts && (adtMax - adtMin) < options.MinHeightRangeYd)
                                {
                                    Interlocked.Increment(ref skippedFlat);
                                    return;
                                }

                                normals257 = AssembleDenseAdtNormals257(realAdt);
                                heightMin = adtMin;
                                heightMax = adtMax;
                            }
                        }

                        // 4. Expand WDL heightmap (257x257) if present for this tile.
                        float[,]? wdl257 = null;
                        if (wdl is not null && wdl.TryGetTile(coord.TileX, coord.TileY, out WdlTileSummary? wdlTile) && wdlTile is not null)
                        {
                            wdl257 = ExpandWdl257(wdlTile, out float wdlMin, out float wdlMax);
                            if (!heightMin.HasValue && float.IsFinite(wdlMin) && float.IsFinite(wdlMax))
                            {
                                heightMin = wdlMin;
                                heightMax = wdlMax;
                            }
                        }

                        // 5. Build PM4 MPRR 256x256x4 masks if PM4 MPRR exists for this tile.
                        float[,,]? mprrMasks256 = null;
                        bool hasPm4Liquid = false;
                        if (pm4Paths.TryGetValue(coord, out string? pm4Path))
                        {
                            MprrTerrainGrid? mprrGrid = TryLoadMprrGrid(pm4Path, logErr);
                            if (mprrGrid is not null)
                                mprrMasks256 = DownsampleMprrMasks256(mprrGrid, out hasPm4Liquid);
                        }

                        // 6. Rasterize WL* liquid surface height (256x256, NaN where uncovered) if present for this tile.
                        float[,]? wlMask256 = null;
                        float[,]? wlHeight256 = null;
                        bool hasWl = false;
                        if (wlBuckets.TryGetValue(coord, out List<WlFileDocument>? wlDocs) && wlDocs.Count > 0)
                        {
                            if (WlLiquidRasterizer.TryRasterize(
                                    wlDocs,
                                    coord.TileX,
                                    coord.TileY,
                                    out float[,]? rawMask,
                                    out float[,]? rawHeights,
                                    out _,
                                    resolution: TileImageSize)
                                && rawMask is not null
                                && rawHeights is not null)
                            {
                                wlHeight256 = BuildWlHeightGrid256(rawMask, rawHeights, out int coveredCount);
                                if (coveredCount > 0)
                                {
                                    wlMask256 = rawMask;
                                    hasWl = true;
                                }
                                else
                                {
                                    wlHeight256 = null;
                                }
                            }
                        }

                        // 7. Bake matched Blizzard donor terrain height + confidence mask if present for this tile.
                        DonorGuideTileData? donorGuide = null;
                        if (donorRowsByTile.TryGetValue(coord, out TargetDonorMatchRow? donorRow))
                        {
                            donorGuide = BuildDonorGuideForTile(
                                donorRow,
                                wdl257,
                                wlHeight256,
                                options.DonorMinScore,
                                options.DonorVerbatimScore,
                                resolvedWholeLoader,
                                resolvedChunkLoader);
                        }

                        bool hasRealAdt = realAdt is not null && height257 is not null && normals257 is not null;
                        bool hasWdl = wdl257 is not null;
                        bool hasMprr = mprrMasks256 is not null;
                        bool hasRealMinimap = minimapImage is not null;
                        bool hasDonor = donorGuide is not null;

                        // In inference mode without any remaining valid asset (e.g. only a 0-byte stub ADT existed), skip empty folder.
                        if (!hasRealAdt && !hasRealMinimap && !hasWdl && !hasMprr && !hasWl && !hasDonor)
                        {
                            Interlocked.Increment(ref skippedNoAdt);
                            return;
                        }

                        // 8. Write tile factor pack files.
                        Directory.CreateDirectory(tileOutDir);

                        if (hasRealMinimap && minimapImage is not null)
                            minimapImage.SaveAsPng(Path.Combine(tileOutDir, "i_real.png"));

                        if (hasRealAdt && height257 is not null && normals257 is not null)
                        {
                            NpyWriter.Write(Path.Combine(tileOutDir, "h_mcvt.npy"), height257);
                            NpyWriter.Write(Path.Combine(tileOutDir, "n_mcnr.npy"), normals257);
                        }

                        if (hasWdl && wdl257 is not null)
                        {
                            NpyWriter.Write(Path.Combine(tileOutDir, "h_wdl_257.npy"), wdl257);
                            Interlocked.Increment(ref tilesWithWdl);
                        }

                        if (hasMprr && mprrMasks256 is not null)
                        {
                            NpyWriter.Write(Path.Combine(tileOutDir, "mprr_masks_256.npy"), mprrMasks256);
                            Interlocked.Increment(ref tilesWithMprr);
                        }

                        if (hasWl && wlHeight256 is not null)
                        {
                            NpyWriter.Write(Path.Combine(tileOutDir, "wl_height_256.npy"), wlHeight256);
                            Interlocked.Increment(ref tilesWithWl);
                        }

                        if (hasDonor && donorGuide is not null)
                        {
                            NpyWriter.Write(Path.Combine(tileOutDir, "donor_height_257.npy"), donorGuide.DonorHeight257);
                            NpyWriter.Write(Path.Combine(tileOutDir, "donor_mask_256.npy"), donorGuide.DonorMask256);
                            Interlocked.Increment(ref tilesWithDonor);
                        }

                        if (hasWl || hasPm4Liquid)
                        {
                            using Image<L8> waterMask = BuildCombinedWaterMask256(mprrMasks256, wlMask256);
                            waterMask.SaveAsPng(Path.Combine(tileOutDir, "m_water.png"));
                        }

                        var meta = new
                        {
                            map = mapName,
                            tile_x = coord.TileX,
                            tile_y = coord.TileY,
                            has_real_adt = hasRealAdt,
                            has_wdl = hasWdl,
                            has_mprr = hasMprr,
                            has_wl = hasWl,
                            has_real_minimap = hasRealMinimap,
                            has_donor = hasDonor,
                            donor_coverage = hasDonor ? donorGuide!.Coverage : 0f,
                            donor_best_score = hasDonor ? donorGuide!.BestScore : 0f,
                            height_min = heightMin,
                            height_max = heightMax,
                            source_adt = hasRealAdt ? adtPath : null,
                            source_minimap = hasRealMinimap ? minimapPath : null,
                        };

                        File.WriteAllText(metaPath, JsonSerializer.Serialize(meta, JsonOptions));
                        int done = Interlocked.Increment(ref exportedTiles);

                        if (done % 100 == 0)
                        {
                            double elapsedSec = Math.Max(1e-3, exportSw.Elapsed.TotalSeconds);
                            double rate = done / elapsedSec;
                            logOut.WriteLine(
                                $"  exported {done} tiles ({rate:F1} tiles/s | elapsed {elapsedSec:F1}s | wdl={Volatile.Read(ref tilesWithWdl)}, mprr={Volatile.Read(ref tilesWithMprr)}, wl={Volatile.Read(ref tilesWithWl)}, donor={Volatile.Read(ref tilesWithDonor)})...");
                        }
                    }
                    finally
                    {
                        minimapImage?.Dispose();
                    }
                });
        }
        finally
        {
            donorSessions?.Dispose();
        }

        double totalSec = Math.Max(1e-3, exportSw.Elapsed.TotalSeconds);
        logOut.WriteLine(
            $"LooseFactorExport complete [{mapName}]: exported={exportedTiles} in {totalSec:F1}s ({exportedTiles / totalSec:F1} tiles/s), skippedExisting={skippedExisting}, skippedNoAdt={skippedNoAdt}, skippedNoMinimap={skippedNoMinimap}, skippedWhiteplate={skippedWhiteplate}, skippedFlat={skippedFlat}, wdl={tilesWithWdl}, mprr={tilesWithMprr}, wl={tilesWithWl}, donor={tilesWithDonor}, out={fullOutDir}");

        return new LooseFactorExportResult(
            OutputDir: fullOutDir,
            ExportedTiles: exportedTiles,
            SkippedExisting: skippedExisting,
            SkippedNoAdt: skippedNoAdt,
            SkippedNoMinimap: skippedNoMinimap,
            SkippedWhiteplate: skippedWhiteplate,
            SkippedFlat: skippedFlat,
            TilesWithWdl: tilesWithWdl,
            TilesWithMprr: tilesWithMprr,
            TilesWithWl: tilesWithWl,
            TilesWithDonor: tilesWithDonor);
    }

    /// <summary>
    /// Builds per-tile donor terrain guidance (<c>257x257</c> Z-aligned height and <c>256x256</c> confidence mask)
    /// from accepted whole-tile, <c>4x4</c>-chunk, and <c>2x2</c>-chunk donor matches.
    /// </summary>
    public static DonorGuideTileData? BuildDonorGuideForTile(
        TargetDonorMatchRow row,
        float[,]? wdl257,
        float[,]? wlHeight256,
        float donorMinScore,
        float donorVerbatimScore,
        Func<DonorCandidateMatch, float[,]?> loadWholeTile,
        Func<DonorChunkCandidateMatch, float[,]?> loadChunkPatch)
    {
        ArgumentNullException.ThrowIfNull(row);
        ArgumentNullException.ThrowIfNull(loadWholeTile);
        ArgumentNullException.ThrowIfNull(loadChunkPatch);

        bool hasWholeCandidate = row.Best is not null && row.Best.CombinedScore >= donorMinScore;
        List<TargetChunkPatchMatchRow> acceptedPatches = [];
        if (row.ChunkPatches is { Count: > 0 })
        {
            foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
            {
                if (patch.Best is null || patch.Best.CombinedScore < donorMinScore)
                    continue;
                if (patch.SizeChunks is not (DonorMatcherCommand.ChunkPatchSizeChunks or DonorMatcherCommand.FineChunkPatchSizeChunks))
                    continue;
                if (patch.TargetChunkX < 0 || patch.TargetChunkY < 0
                    || patch.TargetChunkX + patch.SizeChunks > TerrainVertexLattice.ChunksPerAxis
                    || patch.TargetChunkY + patch.SizeChunks > TerrainVertexLattice.ChunksPerAxis)
                {
                    continue;
                }

                acceptedPatches.Add(patch);
            }
        }

        if (!hasWholeCandidate && acceptedPatches.Count == 0)
            return null;

        float[,] donorHeight257 = new float[VertexGridSize, VertexGridSize];
        if (wdl257 is not null && wdl257.GetLength(0) == VertexGridSize && wdl257.GetLength(1) == VertexGridSize)
        {
            for (int y = 0; y < VertexGridSize; y++)
            {
                for (int x = 0; x < VertexGridSize; x++)
                {
                    float z = wdl257[y, x];
                    donorHeight257[y, x] = float.IsFinite(z) ? z : 0f;
                }
            }
        }

        float[,] donorMask256 = new float[TileImageSize, TileImageSize];
        float[,] vertexConf257 = new float[VertexGridSize, VertexGridSize];
        float[,] vertexScore257 = new float[VertexGridSize, VertexGridSize];
        float[,] maskScore256 = new float[TileImageSize, TileImageSize];

        bool anyStamped = false;
        float bestScore = 0f;

        // 1. Whole-tile donor match.
        if (hasWholeCandidate && row.Best is { } wholeBest)
        {
            float[,]? rawWhole = loadWholeTile(wholeBest);
            if (rawWhole is not null
                && rawWhole.GetLength(0) == VertexGridSize
                && rawWhole.GetLength(1) == VertexGridSize)
            {
                float conf = ComputeDonorConfidence(wholeBest.CombinedScore, donorMinScore, donorVerbatimScore);
                float zScale = ResolveDonorZScale(wholeBest.ZScale);
                float zOffset = ComputeDonorAlignmentOffset(
                    rawWhole,
                    zScale,
                    wholeBest.ZOffset,
                    dstX0: 0,
                    dstY0: 0,
                    wdl257,
                    wlHeight256);

                for (int y = 0; y < VertexGridSize; y++)
                {
                    for (int x = 0; x < VertexGridSize; x++)
                    {
                        float raw = rawWhole[y, x];
                        if (!float.IsFinite(raw))
                            continue;

                        float aligned = (raw * zScale) + zOffset;
                        if (!float.IsFinite(aligned))
                            continue;

                        donorHeight257[y, x] = aligned;
                        vertexConf257[y, x] = conf;
                        vertexScore257[y, x] = wholeBest.CombinedScore;
                    }
                }

                for (int y = 0; y < TileImageSize; y++)
                {
                    for (int x = 0; x < TileImageSize; x++)
                    {
                        donorMask256[y, x] = conf;
                        maskScore256[y, x] = wholeBest.CombinedScore;
                    }
                }

                anyStamped = true;
                bestScore = MathF.Max(bestScore, wholeBest.CombinedScore);
            }
        }

        // 2. Sub-tile 4x4 and 2x2 chunk patches (sorted ascending by CombinedScore so stronger patches take priority).
        acceptedPatches.Sort(static (a, b) =>
        {
            int cmp = a.Best!.CombinedScore.CompareTo(b.Best!.CombinedScore);
            if (cmp != 0) return cmp;
            cmp = b.SizeChunks.CompareTo(a.SizeChunks);
            if (cmp != 0) return cmp;
            cmp = a.TargetChunkY.CompareTo(b.TargetChunkY);
            if (cmp != 0) return cmp;
            return a.TargetChunkX.CompareTo(b.TargetChunkX);
        });

        foreach (TargetChunkPatchMatchRow patch in acceptedPatches)
        {
            DonorChunkCandidateMatch patchBest = patch.Best!;
            int expectedSubDim = (patch.SizeChunks * 16) + 1;
            float[,]? rawSub = loadChunkPatch(patchBest);
            if (rawSub is null
                || rawSub.GetLength(0) != expectedSubDim
                || rawSub.GetLength(1) != expectedSubDim)
            {
                continue;
            }

            int dstX0 = patch.TargetChunkX * 16;
            int dstY0 = patch.TargetChunkY * 16;
            int pxDim = patch.SizeChunks * 16;

            float patchConf = ComputeDonorConfidence(patchBest.CombinedScore, donorMinScore, donorVerbatimScore);
            float zScale = ResolveDonorZScale(patchBest.ZScale);
            float zOffset = ComputeDonorAlignmentOffset(
                rawSub,
                zScale,
                patchBest.ZOffset,
                dstX0,
                dstY0,
                wdl257,
                wlHeight256);

            bool touchesLeft = dstX0 == 0;
            bool touchesRight = (dstX0 + pxDim) == TileImageSize;
            bool touchesTop = dstY0 == 0;
            bool touchesBottom = (dstY0 + pxDim) == TileImageSize;

            // Stamp 257x257 vertex heights with 4-vertex raised-cosine internal border feathering.
            for (int sy = 0; sy < expectedSubDim; sy++)
            {
                int dy = dstY0 + sy;
                float fy = ComputeInternalBorderFeather(sy, expectedSubDim, DonorBorderFeatherPixels, touchesTop, touchesBottom);
                for (int sx = 0; sx < expectedSubDim; sx++)
                {
                    int dx = dstX0 + sx;
                    float fx = ComputeInternalBorderFeather(sx, expectedSubDim, DonorBorderFeatherPixels, touchesLeft, touchesRight);
                    float feather = fx * fy;
                    if (feather <= 0f)
                        continue;

                    float raw = rawSub[sy, sx];
                    if (!float.IsFinite(raw))
                        continue;

                    float aligned = (raw * zScale) + zOffset;
                    if (!float.IsFinite(aligned))
                        continue;

                    float existingConf = vertexConf257[dy, dx];
                    float existingScore = vertexScore257[dy, dx];
                    if (patchConf > existingConf || (MathF.Abs(patchConf - existingConf) < 1e-6f && patchBest.CombinedScore >= existingScore))
                    {
                        donorHeight257[dy, dx] = donorHeight257[dy, dx] + (feather * (aligned - donorHeight257[dy, dx]));
                        vertexConf257[dy, dx] = existingConf + (feather * (patchConf - existingConf));
                        vertexScore257[dy, dx] = MathF.Max(existingScore, patchBest.CombinedScore);
                    }
                }
            }

            // Stamp 256x256 confidence mask with 4-pixel raised-cosine internal border feathering.
            for (int ly = 0; ly < pxDim; ly++)
            {
                int py = dstY0 + ly;
                float fy = ComputeInternalBorderFeather(ly, pxDim, DonorBorderFeatherPixels, touchesTop, touchesBottom);
                for (int lx = 0; lx < pxDim; lx++)
                {
                    int px = dstX0 + lx;
                    float fx = ComputeInternalBorderFeather(lx, pxDim, DonorBorderFeatherPixels, touchesLeft, touchesRight);
                    float feather = fx * fy;
                    if (feather <= 0f)
                        continue;

                    float existingMask = donorMask256[py, px];
                    float existingScore = maskScore256[py, px];
                    if (patchConf > existingMask || (MathF.Abs(patchConf - existingMask) < 1e-6f && patchBest.CombinedScore >= existingScore))
                    {
                        donorMask256[py, px] = Math.Clamp(existingMask + (feather * (patchConf - existingMask)), 0f, 1f);
                        maskScore256[py, px] = MathF.Max(existingScore, patchBest.CombinedScore);
                    }
                }
            }

            anyStamped = true;
            bestScore = MathF.Max(bestScore, patchBest.CombinedScore);
        }

        if (!anyStamped)
            return null;

        int coveredPixels = 0;
        for (int y = 0; y < TileImageSize; y++)
        {
            for (int x = 0; x < TileImageSize; x++)
            {
                float m = donorMask256[y, x];
                if (!float.IsFinite(m))
                {
                    m = 0f;
                    donorMask256[y, x] = 0f;
                }
                else
                {
                    m = Math.Clamp(m, 0f, 1f);
                    donorMask256[y, x] = m;
                }

                if (m > DonorCoverageMaskThreshold)
                    coveredPixels++;
            }
        }

        if (coveredPixels == 0)
            return null;

        for (int y = 0; y < VertexGridSize; y++)
        {
            for (int x = 0; x < VertexGridSize; x++)
            {
                if (!float.IsFinite(donorHeight257[y, x]))
                    donorHeight257[y, x] = 0f;
            }
        }

        float coverage = coveredPixels / (float)(TileImageSize * TileImageSize);
        return new DonorGuideTileData(donorHeight257, donorMask256, coverage, bestScore);
    }

    internal static float ComputeDonorConfidence(float score, float donorMinScore, float donorVerbatimScore)
    {
        if (!float.IsFinite(score) || score < donorMinScore)
            return 0f;
        if (score >= donorVerbatimScore)
            return 1.0f;

        float span = MathF.Max(0.05f, donorVerbatimScore - donorMinScore);
        float t = Math.Clamp((score - donorMinScore) / span, 0f, 1f);
        return 0.35f + (0.60f * t);
    }

    internal static float ComputeInternalBorderFeather(
        int coord,
        int dim,
        int featherWidth,
        bool touchesLowTileEdge,
        bool touchesHighTileEdge)
    {
        int distLow = touchesLowTileEdge ? featherWidth : coord;
        int distHigh = touchesHighTileEdge ? featherWidth : (dim - 1) - coord;
        int dist = Math.Min(distLow, distHigh);
        if (dist <= 0)
            return 0f;
        if (dist >= featherWidth)
            return 1f;
        return 0.5f * (1f - MathF.Cos(MathF.PI * dist / featherWidth));
    }

    private static float ResolveDonorZScale(float rawScale)
        => float.IsFinite(rawScale) && rawScale > 0f
            ? Math.Clamp(rawScale, DonorMinZScale, DonorMaxZScale)
            : 1.0f;

    private static float ComputeDonorAlignmentOffset(
        float[,] donorGrid,
        float zScale,
        float fallbackZOffset,
        int dstX0,
        int dstY0,
        float[,]? wdl257,
        float[,]? wlHeight256)
    {
        int subH = donorGrid.GetLength(0);
        int subW = donorGrid.GetLength(1);

        if (wdl257 is not null && wdl257.GetLength(0) == VertexGridSize && wdl257.GetLength(1) == VertexGridSize)
        {
            double diffSum = 0.0;
            int count = 0;
            for (int sy = 0; sy < subH; sy++)
            {
                int dy = dstY0 + sy;
                if ((uint)dy >= VertexGridSize) continue;
                for (int sx = 0; sx < subW; sx++)
                {
                    int dx = dstX0 + sx;
                    if ((uint)dx >= VertexGridSize) continue;
                    float w = wdl257[dy, dx];
                    float d = donorGrid[sy, sx];
                    if (!float.IsFinite(w) || !float.IsFinite(d)) continue;
                    diffSum += w - (d * zScale);
                    count++;
                }
            }

            if (count > 0)
                return (float)(diffSum / count);
        }

        if (wlHeight256 is not null && wlHeight256.GetLength(0) == TileImageSize && wlHeight256.GetLength(1) == TileImageSize)
        {
            int pxH = Math.Min(subH - 1, TileImageSize - dstY0);
            int pxW = Math.Min(subW - 1, TileImageSize - dstX0);
            double diffSum = 0.0;
            int count = 0;
            for (int ly = 0; ly < pxH; ly++)
            {
                int py = dstY0 + ly;
                if ((uint)py >= TileImageSize) continue;
                for (int lx = 0; lx < pxW; lx++)
                {
                    int px = dstX0 + lx;
                    if ((uint)px >= TileImageSize) continue;
                    float wlZ = wlHeight256[py, px];
                    float d = donorGrid[ly, lx];
                    if (!float.IsFinite(wlZ) || !float.IsFinite(d)) continue;
                    diffSum += (wlZ - DonorWlSubmergedOffsetYd) - (d * zScale);
                    count++;
                }
            }

            if (count > 0)
                return (float)(diffSum / count);
        }

        return float.IsFinite(fallbackZOffset) ? fallbackZOffset : 0f;
    }

    private static Dictionary<(int TileX, int TileY), TargetDonorMatchRow> LoadAndIndexDonorManifest(
        string manifestPath,
        float donorMinScore,
        TextWriter logOut)
    {
        string fullPath = Path.GetFullPath(manifestPath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"Donor manifest not found: '{fullPath}'.", fullPath);

        DonorMatchManifest manifest = JsonSerializer.Deserialize<DonorMatchManifest>(
            File.ReadAllText(fullPath),
            ManifestReadJsonOptions)
            ?? throw new InvalidDataException($"Failed to parse donor manifest '{fullPath}'.");

        Dictionary<(int TileX, int TileY), TargetDonorMatchRow> byTile = new();
        int acceptedWhole = 0;
        int acceptedPatchTiles = 0;
        int acceptedPatches = 0;

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            if ((uint)row.TileX > MaxTileCoord || (uint)row.TileY > MaxTileCoord)
                continue;

            bool hasWhole = row.Best is not null && row.Best.CombinedScore >= donorMinScore;
            int patchCount = 0;
            if (row.ChunkPatches is { Count: > 0 })
            {
                foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
                {
                    if (patch.Best is not null
                        && patch.Best.CombinedScore >= donorMinScore
                        && patch.SizeChunks is DonorMatcherCommand.ChunkPatchSizeChunks or DonorMatcherCommand.FineChunkPatchSizeChunks)
                    {
                        patchCount++;
                    }
                }
            }

            if (!hasWhole && patchCount == 0)
                continue;

            if (byTile.TryAdd((row.TileX, row.TileY), row))
            {
                if (hasWhole) acceptedWhole++;
                if (patchCount > 0)
                {
                    acceptedPatchTiles++;
                    acceptedPatches += patchCount;
                }
            }
        }

        logOut.WriteLine(
            $"Donor manifest '{fullPath}': indexed {byTile.Count} tile(s) (whole={acceptedWhole}, patchTiles={acceptedPatchTiles}, patches={acceptedPatches}, minScore={donorMinScore:F2}).");
        return byTile;
    }

    private static float[,]? LoadWholeDonorFromSession(
        DonorSessionPool sessions,
        DonorCandidateMatch match,
        TextWriter logErr)
    {
        ViewerClientSession? session = sessions.TryGetSession(match.ClientRoot);
        if (session is null)
            return null;

        if (!DonorHeight257Sampler.TryParseTransform(match.Transform, out DonorDihedralTransform transform))
            transform = DonorDihedralTransform.Identity;

        float[,]? h257 = DonorClientIndex.LoadDonorHeight257(
            session,
            match.DonorMap,
            match.DonorFormat,
            match.DonorTileX,
            match.DonorTileY,
            transform);

        if (h257 is null)
        {
            logErr.WriteLine(
                $"Warning: failed to load donor mesh {match.DonorMap}_{match.DonorTileX}_{match.DonorTileY} from '{match.ClientRoot}'.");
        }

        return h257;
    }

    private static float[,]? LoadChunkDonorFromSession(
        DonorSessionPool sessions,
        DonorChunkCandidateMatch match,
        TextWriter logErr)
    {
        ViewerClientSession? session = sessions.TryGetSession(match.ClientRoot);
        if (session is null)
            return null;

        if (!DonorHeight257Sampler.TryParseTransform(match.Transform, out DonorDihedralTransform transform))
            transform = DonorDihedralTransform.Identity;

        float[,]? sub = DonorClientIndex.LoadDonorChunkPatch(
            session,
            match.DonorMap,
            match.DonorFormat,
            match.DonorTileX,
            match.DonorTileY,
            match.DonorChunkX,
            match.DonorChunkY,
            match.SizeChunks,
            transform);

        if (sub is null)
        {
            logErr.WriteLine(
                $"Warning: failed to load donor chunk patch {match.DonorMap}_{match.DonorTileX}_{match.DonorTileY}[{match.DonorChunkX},{match.DonorChunkY}] ({match.SizeChunks}x{match.SizeChunks}) from '{match.ClientRoot}'.");
        }

        return sub;
    }

    private sealed class DonorSessionPool : IDisposable
    {
        private readonly ConcurrentDictionary<string, ViewerClientSession?> _sessions = new(StringComparer.OrdinalIgnoreCase);
        private readonly object _createLock = new();
        private readonly TextWriter _logErr;

        public DonorSessionPool(TextWriter logErr)
        {
            _logErr = logErr;
        }

        public ViewerClientSession? TryGetSession(string? clientRoot)
        {
            if (string.IsNullOrWhiteSpace(clientRoot))
                return null;

            string key = clientRoot.Trim();
            if (_sessions.TryGetValue(key, out ViewerClientSession? existing))
                return existing;

            lock (_createLock)
            {
                if (_sessions.TryGetValue(key, out existing))
                    return existing;

                if (!Directory.Exists(key))
                {
                    _logErr.WriteLine($"Warning: donor client root '{key}' does not exist; skipping its donor matches.");
                    _sessions[key] = null;
                    return null;
                }

                try
                {
                    ViewerClientSession opened = new(key);
                    _sessions[key] = opened;
                    return opened;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or ArgumentException)
                {
                    _logErr.WriteLine($"Warning: failed to open donor client root '{key}': {ex.Message}");
                    _sessions[key] = null;
                    return null;
                }
            }
        }

        public void Dispose()
        {
            foreach (ViewerClientSession? session in _sessions.Values)
                session?.Dispose();
            _sessions.Clear();
        }
    }

    private static Dictionary<(int TileX, int TileY), string> ScanRootAdts(string mapDir, string mapName)
    {
        Dictionary<(int TileX, int TileY), string> result = new();
        Regex pattern = new(
            $"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.adt$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        foreach (string path in Directory.EnumerateFiles(mapDir, "*.adt", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);
            Match match = pattern.Match(fileName);
            if (!match.Success || !TryParseTilePair(match.Groups["x"].Value, match.Groups["y"].Value, out int tx, out int ty))
                continue;

            result.TryAdd((tx, ty), Path.GetFullPath(path));
        }

        return result;
    }

    private static Dictionary<(int TileX, int TileY), string> ScanPm4Files(string mapDir, string mapName)
    {
        Dictionary<(int TileX, int TileY), string> result = new();
        Regex pattern = new(
            $"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.pm4$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        foreach (string path in Directory.EnumerateFiles(mapDir, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);
            Match match = pattern.Match(fileName);
            if (!match.Success || !TryParseTilePair(match.Groups["x"].Value, match.Groups["y"].Value, out int tx, out int ty))
                continue;

            result.TryAdd((tx, ty), Path.GetFullPath(path));
        }

        return result;
    }

    private static Dictionary<(int TileX, int TileY), string> ScanMinimapPngs(string minimapDir, string mapName)
    {
        Dictionary<(int TileX, int TileY), string> result = new();
        Regex pattern = new(
            $"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.png$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        void ScanDirectory(string dir)
        {
            foreach (string path in Directory.EnumerateFiles(dir, "*.png", SearchOption.TopDirectoryOnly)
                .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
            {
                string fileName = Path.GetFileName(path);
                Match match = pattern.Match(fileName);
                if (!match.Success || !TryParseTilePair(match.Groups["x"].Value, match.Groups["y"].Value, out int tx, out int ty))
                    continue;

                result.TryAdd((tx, ty), Path.GetFullPath(path));
            }
        }

        ScanDirectory(minimapDir);
        if (result.Count == 0)
        {
            string subDir = Path.Combine(minimapDir, mapName);
            if (Directory.Exists(subDir))
                ScanDirectory(subDir);
        }

        return result;
    }

    private static WdlSummary? TryLoadWdl(string mapDir, string mapName, TextWriter logErr)
    {
        string expectedName = $"{mapName}.wdl";
        string exactPath = Path.Combine(mapDir, expectedName);
        string? resolved = File.Exists(exactPath)
            ? exactPath
            : Directory.EnumerateFiles(mapDir, "*.wdl", SearchOption.TopDirectoryOnly)
                .FirstOrDefault(p => string.Equals(Path.GetFileName(p), expectedName, StringComparison.OrdinalIgnoreCase));

        if (resolved is null)
            return null;

        try
        {
            return WdlSummaryReader.Read(resolved);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
        {
            logErr.WriteLine($"Warning: failed to read WDL '{resolved}': {ex.Message}");
            return null;
        }
    }

    private static Dictionary<(int TileX, int TileY), List<WlFileDocument>> LoadWlBuckets(
        string mapDir,
        TextWriter logErr,
        out int wlFileCount)
    {
        wlFileCount = 0;
        Dictionary<(int TileX, int TileY), List<WlFileDocument>> buckets = new();

        IEnumerable<string> wlPaths = Directory.EnumerateFiles(mapDir, "*.*", SearchOption.TopDirectoryOnly)
            .Where(static p => WlFileExtensions.Any(ext => string.Equals(Path.GetExtension(p), ext, StringComparison.OrdinalIgnoreCase)))
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase);

        float maxMapCoord = (MaxTileCoord + 1) * WlLiquidRasterizer.TileWorldSize;

        foreach (string path in wlPaths)
        {
            WlFileDocument doc;
            try
            {
                doc = WlFileReader.Read(path);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException or EndOfStreamException)
            {
                logErr.WriteLine($"Warning: failed to read WL* '{Path.GetFileName(path)}': {ex.Message}");
                continue;
            }

            wlFileCount++;
            if (doc.Blocks.Count == 0)
                continue;

            HashSet<(int TileX, int TileY)> touchedTiles = [];
            foreach (WlBlockRecord block in doc.Blocks)
            {
                if (block.Vertices.Length < 16)
                    continue;

                float minX = float.MaxValue;
                float maxX = float.MinValue;
                float minY = float.MaxValue;
                float maxY = float.MinValue;
                int finite = 0;

                foreach (Vector3 v in block.Vertices)
                {
                    if (!float.IsFinite(v.X) || !float.IsFinite(v.Y) || !float.IsFinite(v.Z))
                        continue;

                    float tsX = WlLiquidRasterizer.MapOrigin - v.Y;
                    float tsY = WlLiquidRasterizer.MapOrigin - v.X;
                    minX = MathF.Min(minX, tsX);
                    maxX = MathF.Max(maxX, tsX);
                    minY = MathF.Min(minY, tsY);
                    maxY = MathF.Max(maxY, tsY);
                    finite++;
                }

                if (finite == 0 || maxX < 0f || minX > maxMapCoord || maxY < 0f || minY > maxMapCoord)
                    continue;

                int tx0 = Math.Clamp((int)MathF.Floor((minX - 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int tx1 = Math.Clamp((int)MathF.Floor((maxX + 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int ty0 = Math.Clamp((int)MathF.Floor((minY - 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int ty1 = Math.Clamp((int)MathF.Floor((maxY + 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);

                for (int ty = ty0; ty <= ty1; ty++)
                {
                    for (int tx = tx0; tx <= tx1; tx++)
                    {
                        if (WlLiquidRasterizer.BelongsToTile(block, tx, ty))
                            touchedTiles.Add((tx, ty));
                    }
                }
            }

            foreach ((int TileX, int TileY) key in touchedTiles)
            {
                if (!buckets.TryGetValue(key, out List<WlFileDocument>? list))
                {
                    list = [];
                    buckets[key] = list;
                }

                list.Add(doc);
            }
        }

        return buckets;
    }

    private static LkAdtData? TryReadValidRootAdt(string adtPath, int tileX, int tileY, TextWriter logErr)
    {
        try
        {
            FileInfo info = new(adtPath);
            if (!info.Exists || info.Length == 0)
                return null;

            byte[] bytes = File.ReadAllBytes(adtPath);
            if (bytes.Length == 0)
                return null;

            LkAdtData adt = LkAdtReader.Read(bytes, null, null, tileX, tileY);
            if (adt.Chunks.Count < RequiredAdtChunks)
                return null;

            return adt;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException or EndOfStreamException)
        {
            logErr.WriteLine($"Warning: failed to read root ADT '{Path.GetFileName(adtPath)}': {ex.Message}");
            return null;
        }
    }

    private static Image<Rgb24>? TryLoadMinimap256(string path, TextWriter logErr)
    {
        try
        {
            Image<Rgb24> image = Image.Load<Rgb24>(path);
            if (image.Width != TileImageSize || image.Height != TileImageSize)
                image.Mutate(ctx => ctx.Resize(TileImageSize, TileImageSize));
            return image;
        }
        catch (Exception ex) when (ex is IOException or UnknownImageFormatException or InvalidImageContentException)
        {
            logErr.WriteLine($"Warning: failed to decode minimap '{Path.GetFileName(path)}': {ex.Message}");
            return null;
        }
    }

    internal static bool IsWhiteplate(Image<Rgb24> image)
    {
        long sampleCount = (long)image.Width * image.Height * 3L;
        if (sampleCount == 0)
            return true;

        const double inv255 = 1.0 / 255.0;
        double sum = 0.0;
        double sumSq = 0.0;

        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < accessor.Height; y++)
            {
                Span<Rgb24> row = accessor.GetRowSpan(y);
                for (int x = 0; x < row.Length; x++)
                {
                    Rgb24 px = row[x];
                    double r = px.R * inv255;
                    double g = px.G * inv255;
                    double b = px.B * inv255;
                    sum += r + g + b;
                    sumSq += (r * r) + (g * g) + (b * b);
                }
            }
        });

        double mean = sum / sampleCount;
        double variance = Math.Max(0.0, (sumSq / sampleCount) - (mean * mean));
        double std = Math.Sqrt(variance);
        return std < WhiteplateMaxStd && (mean > WhiteplateHighMean || mean < WhiteplateLowMean);
    }

    private static float[,] AssembleDenseAdtHeight257(LkAdtData adt, out float minHeight, out float maxHeight)
    {
        float[,] dense = new float[VertexGridSize, VertexGridSize];
        bool[,] filled = new bool[VertexGridSize, VertexGridSize];
        minHeight = float.PositiveInfinity;
        maxHeight = float.NegativeInfinity;

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= TerrainVertexLattice.ChunksPerAxis
                || (uint)chunk.IndexY >= TerrainVertexLattice.ChunksPerAxis
                || chunk.Heights is not { Length: > 0 })
            {
                continue;
            }

            float baseZ = float.IsFinite(chunk.BaseHeight) ? chunk.BaseHeight : 0f;
            int count = Math.Min(chunk.Heights.Length, TerrainVertexLattice.SamplesPerChunk);
            for (int i = 0; i < count; i++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                float z = float.IsFinite(chunk.Heights[i]) ? baseZ + chunk.Heights[i] : baseZ;
                dense[sy, sx] = z;
                filled[sy, sx] = true;
                if (z < minHeight) minHeight = z;
                if (z > maxHeight) maxHeight = z;
            }
        }

        // Fill half-step non-vertex positions by linear edge midpoints between adjacent outer vertices.
        for (int y = 0; y < VertexGridSize; y++)
        {
            bool yEven = (y & 1) == 0;
            for (int x = 0; x < VertexGridSize; x++)
            {
                if (filled[y, x])
                    continue;

                bool xEven = (x & 1) == 0;
                if (yEven && !xEven && x > 0 && x < VertexGridSize - 1 && filled[y, x - 1] && filled[y, x + 1])
                {
                    dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]);
                    filled[y, x] = true;
                }
                else if (!yEven && xEven && y > 0 && y < VertexGridSize - 1 && filled[y - 1, x] && filled[y + 1, x])
                {
                    dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]);
                    filled[y, x] = true;
                }
            }
        }

        for (int pass = 0; pass < 4; pass++)
        {
            bool anyMissing = false;
            for (int y = 0; y < VertexGridSize; y++)
            {
                for (int x = 0; x < VertexGridSize; x++)
                {
                    if (filled[y, x])
                        continue;

                    float sum = 0f;
                    int cnt = 0;
                    if (x > 0 && filled[y, x - 1]) { sum += dense[y, x - 1]; cnt++; }
                    if (x < VertexGridSize - 1 && filled[y, x + 1]) { sum += dense[y, x + 1]; cnt++; }
                    if (y > 0 && filled[y - 1, x]) { sum += dense[y - 1, x]; cnt++; }
                    if (y < VertexGridSize - 1 && filled[y + 1, x]) { sum += dense[y + 1, x]; cnt++; }

                    if (cnt > 0)
                    {
                        dense[y, x] = sum / cnt;
                        filled[y, x] = true;
                    }
                    else
                    {
                        anyMissing = true;
                    }
                }
            }

            if (!anyMissing)
                break;
        }

        return dense;
    }

    private static float[,,] AssembleDenseAdtNormals257(LkAdtData adt)
    {
        float[,,] normals = new float[VertexGridSize, VertexGridSize, 3];
        bool[,] filled = new bool[VertexGridSize, VertexGridSize];

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= TerrainVertexLattice.ChunksPerAxis
                || (uint)chunk.IndexY >= TerrainVertexLattice.ChunksPerAxis
                || chunk.Normals is not { Length: >= MinimumMcnrBytes })
            {
                continue;
            }

            byte[] raw = chunk.Normals;
            for (int i = 0; i < TerrainVertexLattice.SamplesPerChunk; i++)
            {
                int off = i * 3;
                // Exact match to AdtTensorPackBuilder.AssembleNormals: raw (b0, b1, b2) as (sbyte)b / 127f, unit-normalized.
                float nx = unchecked((sbyte)raw[off + 0]) / 127f;
                float ny = unchecked((sbyte)raw[off + 1]) / 127f;
                float nz = unchecked((sbyte)raw[off + 2]) / 127f;
                Vector3 n = new(nx, ny, nz);
                n = n.LengthSquared() > 1e-6f ? Vector3.Normalize(n) : Vector3.UnitZ;

                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                normals[sy, sx, 0] = n.X;
                normals[sy, sx, 1] = n.Y;
                normals[sy, sx, 2] = n.Z;
                filled[sy, sx] = true;
            }
        }

        // Fill half-step non-vertex positions by normalized midpoint of adjacent outer vertex normals.
        for (int y = 0; y < VertexGridSize; y++)
        {
            bool yEven = (y & 1) == 0;
            for (int x = 0; x < VertexGridSize; x++)
            {
                if (filled[y, x])
                    continue;

                bool xEven = (x & 1) == 0;
                Vector3 acc = Vector3.Zero;
                bool matched = false;
                if (yEven && !xEven && x > 0 && x < VertexGridSize - 1 && filled[y, x - 1] && filled[y, x + 1])
                {
                    acc = ReadNormal(normals, y, x - 1) + ReadNormal(normals, y, x + 1);
                    matched = true;
                }
                else if (!yEven && xEven && y > 0 && y < VertexGridSize - 1 && filled[y - 1, x] && filled[y + 1, x])
                {
                    acc = ReadNormal(normals, y - 1, x) + ReadNormal(normals, y + 1, x);
                    matched = true;
                }

                if (matched)
                {
                    Vector3 unit = acc.LengthSquared() > 1e-6f ? Vector3.Normalize(acc) : Vector3.UnitZ;
                    normals[y, x, 0] = unit.X;
                    normals[y, x, 1] = unit.Y;
                    normals[y, x, 2] = unit.Z;
                    filled[y, x] = true;
                }
            }
        }

        for (int y = 0; y < VertexGridSize; y++)
        {
            for (int x = 0; x < VertexGridSize; x++)
            {
                if (filled[y, x])
                    continue;

                Vector3 acc = Vector3.Zero;
                if (x > 0 && filled[y, x - 1]) acc += ReadNormal(normals, y, x - 1);
                if (x < VertexGridSize - 1 && filled[y, x + 1]) acc += ReadNormal(normals, y, x + 1);
                if (y > 0 && filled[y - 1, x]) acc += ReadNormal(normals, y - 1, x);
                if (y < VertexGridSize - 1 && filled[y + 1, x]) acc += ReadNormal(normals, y + 1, x);

                Vector3 unit = acc.LengthSquared() > 1e-6f ? Vector3.Normalize(acc) : Vector3.UnitZ;
                normals[y, x, 0] = unit.X;
                normals[y, x, 1] = unit.Y;
                normals[y, x, 2] = unit.Z;
            }
        }

        return normals;
    }

    private static Vector3 ReadNormal(float[,,] normals, int y, int x)
        => new(normals[y, x, 0], normals[y, x, 1], normals[y, x, 2]);

    private static float[,] ExpandWdl257(WdlTileSummary tile, out float minHeight, out float maxHeight)
    {
        float[] flat = OriginalWdlTerrain.Expand(tile);
        float[,] grid = new float[VertexGridSize, VertexGridSize];
        minHeight = float.PositiveInfinity;
        maxHeight = float.NegativeInfinity;

        for (int y = 0; y < VertexGridSize; y++)
        {
            int rowOffset = y * VertexGridSize;
            for (int x = 0; x < VertexGridSize; x++)
            {
                float z = flat[rowOffset + x];
                grid[y, x] = z;
                if (float.IsFinite(z))
                {
                    if (z < minHeight) minHeight = z;
                    if (z > maxHeight) maxHeight = z;
                }
            }
        }

        return grid;
    }

    private static MprrTerrainGrid? TryLoadMprrGrid(string pm4Path, TextWriter logErr)
    {
        try
        {
            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
            Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (mprrChunk is not { Payload.Length: >= 16 })
                return null;

            MprrTerrainGrid grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload));
            return grid.LeafCount > 0 ? grid : null;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
        {
            logErr.WriteLine($"Warning: failed to read PM4 '{Path.GetFileName(pm4Path)}': {ex.Message}");
            return null;
        }
    }

    private static float[,,] DownsampleMprrMasks256(MprrTerrainGrid grid, out bool hasAnyLiquid)
    {
        float[,,] masks = new float[TileImageSize, TileImageSize, 4];
        hasAnyLiquid = false;

        for (int y = 0; y < TileImageSize; y++)
        {
            int cy0 = y * 2;
            for (int x = 0; x < TileImageSize; x++)
            {
                int cx0 = x * 2;
                float steep = 0f;
                float walkable = 0f;
                float liquid = 0f;
                float obj = 0f;

                for (int dy = 0; dy < 2; dy++)
                {
                    int cy = cy0 + dy;
                    for (int dx = 0; dx < 2; dx++)
                    {
                        MprrTerrainCell cell = grid[cx0 + dx, cy];
                        // Channel 0: steep (0x05)
                        if (cell.IsSteep)
                            steep += 0.25f;
                        // Channel 1: walkable (0x03 — exact mask 0x03 so 0x05/0x09/0x11/0x19/0x29 are excluded)
                        if ((cell.TypeFlags & 0x03) == 0x03)
                            walkable += 0.25f;
                        // Channel 2: liquid (HasLiquid or liquid type bit 0x08: 0x09 / 0x19 / 0x29)
                        if (cell.HasLiquid || (cell.TypeFlags & 0x08) != 0)
                            liquid += 0.25f;
                        // Channel 3: object-covered (0x11 / 0x19 / 0x29)
                        if (cell.IsObjectCovered || cell.TypeFlags == 0x29)
                            obj += 0.25f;
                    }
                }

                masks[y, x, 0] = steep;
                masks[y, x, 1] = walkable;
                masks[y, x, 2] = liquid;
                masks[y, x, 3] = obj;
                if (liquid > 0f)
                    hasAnyLiquid = true;
            }
        }

        return masks;
    }

    private static float[,] BuildWlHeightGrid256(float[,] wlMask, float[,] wlHeights, out int coveredCount)
    {
        float[,] grid = new float[TileImageSize, TileImageSize];
        coveredCount = 0;

        for (int y = 0; y < TileImageSize; y++)
        {
            for (int x = 0; x < TileImageSize; x++)
            {
                if (wlMask[y, x] > 0f && float.IsFinite(wlHeights[y, x]))
                {
                    grid[y, x] = wlHeights[y, x];
                    coveredCount++;
                }
                else
                {
                    grid[y, x] = float.NaN;
                }
            }
        }

        return grid;
    }

    private static Image<L8> BuildCombinedWaterMask256(float[,,]? mprrMasks256, float[,]? wlMask256)
    {
        Image<L8> image = new(TileImageSize, TileImageSize);

        for (int y = 0; y < TileImageSize; y++)
        {
            for (int x = 0; x < TileImageSize; x++)
            {
                float pm4Liq = mprrMasks256 is not null ? mprrMasks256[y, x, 2] : 0f;
                float wlLiq = wlMask256 is not null && wlMask256[y, x] > 0f ? Math.Clamp(wlMask256[y, x], 0f, 1f) : 0f;
                float combined = MathF.Max(pm4Liq, wlLiq);
                byte level = (byte)Math.Clamp((int)MathF.Round(combined * 255f), 0, 255);
                image[x, y] = new L8(level);
            }
        }

        return image;
    }

    private static bool TryParseTilePair(string rawX, string rawY, out int tileX, out int tileY)
    {
        if (int.TryParse(rawX, NumberStyles.None, CultureInfo.InvariantCulture, out tileX)
            && int.TryParse(rawY, NumberStyles.None, CultureInfo.InvariantCulture, out tileY)
            && tileX is >= 0 and <= MaxTileCoord
            && tileY is >= 0 and <= MaxTileCoord)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }
}
