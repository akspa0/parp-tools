using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

public enum MccvSourceMode
{
    Albedo,
    Minimap,
    None,
}

public sealed record MapBuilderOptions(
    string PredDir,
    string MapName,
    string OutputDir,
    string? BaseTexture = null,
    MccvSourceMode MccvSource = MccvSourceMode.Albedo,
    float MccvGain = 1.0f,
    float MccvSharpen = 0.35f,
    float HeightScale = 1.0f,
    bool BuildWdl = true,
    string? HeightFileName = null,
    string? GuideMapDir = null,
    bool PreserveRealAdts = true,
    bool IncludeGuideOnlyTiles = true,
    float DetailWeight = 1.0f,
    float SteepBoost = 0.35f,
    float? ExplicitHeightScale = null,
    string? GuideReportPath = null,
    string? DonorManifestPath = null,
    float DonorMinScore = 0.82f,
    bool CopyGuideOverlays = true,
    float DonorDetailMinScore = 0.68f,
    float DonorDetailStrength = 0.75f,
    bool TransferObjects = true,
    float DonorObjectMinScore = 0.85f,
    string? Pm4PlacementsPath = null,
    float WdlTrust = 1.0f,
    bool TransferSurfaces = true,
    float DonorSurfaceMinScore = 0.82f);

public sealed record MapBuilderResult(
    string MapDirectory,
    string WdtPath,
    string? WdlPath,
    int TilesWritten,
    int MccvTilesWritten,
    int SkippedCount,
    float MinHeight,
    float MaxHeight,
    GuidedFusionResult? GuidedFusion = null,
    float MaxMccvSeamDiff = 0f,
    int CopiedPm4Overlays = 0,
    int CopiedWlOverlays = 0,
    MapObjectTransferReport? ObjectTransfer = null,
    MapSurfaceTransferReport? SurfaceTransfer = null);

/// <summary>
/// Builds a playable/viewable LK v18 WoW loose map directory (<c>World/Maps/&lt;map&gt;</c>)
/// with <c>&lt;map&gt;.wdt</c>, optional <c>&lt;map&gt;.wdl</c>, and <c>&lt;map&gt;_&lt;x&gt;_&lt;y&gt;.adt</c> tiles
/// from Stage 3B predicted heightmaps, normals, and albedo/minimap PNGs (painted into calibrated BGRA MCCV).
/// </summary>
public static class MapBuilderCommand
{
    public const int ExpectedHeightGridSize = 257;
    private const int MaxTileCoord = 63;
    private const int ChunksPerAxis = TerrainVertexLattice.ChunksPerAxis;
    private const int SamplesPerChunk = TerrainVertexLattice.SamplesPerChunk;
    private const int McnrByteCount = 448;
    private const int MccvByteCount = SamplesPerChunk * 4;
    private const int MccvSeamBlendWidth = 4;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = 33.3333333f;

    public static MapBuilderResult Build(
        MapBuilderOptions options,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.PredDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputDir);

        if (!float.IsFinite(options.MccvGain) || options.MccvGain < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"MccvGain must be finite and >= 0, got {options.MccvGain}.");
        if (!float.IsFinite(options.MccvSharpen) || options.MccvSharpen < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"MccvSharpen must be finite and >= 0, got {options.MccvSharpen}.");
        if (!float.IsFinite(options.HeightScale))
            throw new ArgumentOutOfRangeException(nameof(options), $"HeightScale must be finite, got {options.HeightScale}.");
        if (!float.IsFinite(options.DetailWeight) || options.DetailWeight < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DetailWeight must be finite and >= 0, got {options.DetailWeight}.");
        if (!float.IsFinite(options.SteepBoost) || options.SteepBoost < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"SteepBoost must be finite and >= 0, got {options.SteepBoost}.");
        if (options.ExplicitHeightScale.HasValue && !float.IsFinite(options.ExplicitHeightScale.Value))
            throw new ArgumentOutOfRangeException(nameof(options), $"ExplicitHeightScale must be finite, got {options.ExplicitHeightScale.Value}.");
        if (!float.IsFinite(options.DonorDetailMinScore) || options.DonorDetailMinScore < 0f || options.DonorDetailMinScore > 1f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DonorDetailMinScore must be in [0, 1], got {options.DonorDetailMinScore}.");
        if (!float.IsFinite(options.DonorDetailStrength) || options.DonorDetailStrength < 0f || options.DonorDetailStrength > 1f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DonorDetailStrength must be in [0, 1], got {options.DonorDetailStrength}.");
        if (!float.IsFinite(options.DonorObjectMinScore) || options.DonorObjectMinScore < 0f || options.DonorObjectMinScore > 1f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DonorObjectMinScore must be in [0, 1], got {options.DonorObjectMinScore}.");
        if (!float.IsFinite(options.DonorSurfaceMinScore) || options.DonorSurfaceMinScore < 0f || options.DonorSurfaceMinScore > 1f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DonorSurfaceMinScore must be in [0, 1], got {options.DonorSurfaceMinScore}.");
        if (!float.IsFinite(options.WdlTrust) || options.WdlTrust < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"WdlTrust must be finite and >= 0, got {options.WdlTrust}.");

        TextWriter logOut = output ?? Console.Out;
        TextWriter logErr = error ?? Console.Error;

        string fullPredDir = Path.GetFullPath(options.PredDir);
        if (!Directory.Exists(fullPredDir))
            throw new DirectoryNotFoundException($"Prediction directory not found: '{fullPredDir}'.");

        string mapName = options.MapName.Trim();
        string fullOutDir = Path.GetFullPath(options.OutputDir);
        string mapDir = Path.Combine(fullOutDir, "World", "Maps", mapName);
        Directory.CreateDirectory(mapDir);

        List<TilePredictionCandidate> candidates = DiscoverTileFolders(fullPredDir, mapName, options);

        Dictionary<(int TileX, int TileY), TilePredictionCandidate> deduplicated = new();
        int skipped = 0;

        foreach (TilePredictionCandidate candidate in candidates)
        {
            (int TileX, int TileY) key = (candidate.TileX, candidate.TileY);
            if (!deduplicated.TryAdd(key, candidate))
            {
                skipped++;
                logErr.WriteLine(
                    $"Warning: duplicate tile folder for {candidate.TileX:D2}_{candidate.TileY:D2} at '{candidate.TileDir}'; keeping '{deduplicated[key].TileDir}'.");
            }
        }

        List<TilePredictionCandidate> ordered = deduplicated.Values
            .OrderBy(static c => c.TileY)
            .ThenBy(static c => c.TileX)
            .ToList();

        HashSet<(int tileX, int tileY)> existingTiles = [];
        List<WdlHeightTile> wdlTiles = options.BuildWdl ? new(ordered.Count) : [];

        IReadOnlyList<string> textureNames = string.IsNullOrWhiteSpace(options.BaseTexture)
            ? []
            : [options.BaseTexture.Trim()];
        IReadOnlyList<LkMclyEntry> chunkLayers = textureNames.Count > 0
            ? [new LkMclyEntry(0u, 0u, 0u, 0u)]
            : [];

        if (!string.IsNullOrWhiteSpace(options.GuideMapDir))
        {
            return BuildGuided(
                options,
                fullPredDir,
                mapName,
                mapDir,
                ordered,
                deduplicated,
                skipped,
                textureNames,
                chunkLayers,
                logOut,
                logErr);
        }

        int tilesWritten = 0;
        int mccvTilesWritten = 0;
        float globalMinHeight = float.PositiveInfinity;
        float globalMaxHeight = float.NegativeInfinity;
        bool usePredictedNormals = MathF.Abs(options.HeightScale - 1.0f) < 1e-4f;

        // Preload and cross-tile harmonize MCCV grids so shared tile borders have 0.000 vertex color jump.
        Dictionary<(int TileX, int TileY), ushort[]> mccvByTile = LoadMccvTiles(
            ordered.Select(static c => ((c.TileX, c.TileY), c.MccvImagePath)),
            options.MccvSource,
            options.MccvSharpen,
            logErr);
        float maxMccvSeamDiff = HarmonizeCrossTileMccv(mccvByTile, options.MccvGain, MccvSeamBlendWidth);

        Dictionary<(int TileX, int TileY), TileObjectPlacements>? nonGuidedObjects = null;
        MapObjectTransferReport? nonGuidedObjectReport = null;
        if (options.TransferObjects && !string.IsNullOrWhiteSpace(options.Pm4PlacementsPath))
        {
            nonGuidedObjects = new();
            Pm4MatchedPlacementManifest pm4Manifest = MapObjectTransferService.LoadPm4PlacementManifest(options.Pm4PlacementsPath);
            int tier3Tiles = MapObjectTransferService.MergeTier3Pm4Manifest(
                pm4Manifest,
                ordered.Select(static c => (c.TileX, c.TileY)),
                nonGuidedObjects);
            int totalMddf = nonGuidedObjects.Values.Sum(static p => p.ModelPlacements.Count);
            int totalModf = nonGuidedObjects.Values.Sum(static p => p.WorldModelPlacements.Count);
            nonGuidedObjectReport = new MapObjectTransferReport(0, 0, tier3Tiles, totalMddf, totalModf, 0);
        }

        foreach (TilePredictionCandidate candidate in ordered)
        {
            float[,] rawHeight257;
            try
            {
                rawHeight257 = NpyReader.Read2DFloat32(candidate.HeightPath);
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                skipped++;
                logErr.WriteLine($"Warning: skipping unreadable heightmap '{candidate.HeightPath}': {ex.Message}");
                continue;
            }

            if (rawHeight257.GetLength(0) != ExpectedHeightGridSize || rawHeight257.GetLength(1) != ExpectedHeightGridSize)
            {
                skipped++;
                logErr.WriteLine(
                    $"Warning: skipping '{candidate.HeightPath}' with shape ({rawHeight257.GetLength(0)}, {rawHeight257.GetLength(1)}); expected ({ExpectedHeightGridSize}, {ExpectedHeightGridSize}).");
                continue;
            }

            float[,] scaledHeight257 = ScaleHeightGrid(rawHeight257, options.HeightScale, ref globalMinHeight, ref globalMaxHeight);

            float[,,]? normals257 = null;
            if (usePredictedNormals && !string.IsNullOrWhiteSpace(candidate.NormalPath))
            {
                try
                {
                    float[,,] loadedNormals = NpyReader.Read3DFloat32(candidate.NormalPath);
                    if (loadedNormals.GetLength(0) == ExpectedHeightGridSize &&
                        loadedNormals.GetLength(1) == ExpectedHeightGridSize &&
                        loadedNormals.GetLength(2) == 3)
                    {
                        normals257 = loadedNormals;
                    }
                    else
                    {
                        logErr.WriteLine(
                            $"Warning: ignoring normal grid '{candidate.NormalPath}' with shape ({loadedNormals.GetLength(0)}, {loadedNormals.GetLength(1)}, {loadedNormals.GetLength(2)}); computing central-difference normals instead.");
                    }
                }
                catch (Exception ex) when (ex is InvalidDataException or IOException)
                {
                    logErr.WriteLine($"Warning: ignoring unreadable normal grid '{candidate.NormalPath}': {ex.Message}");
                }
            }

            normals257 ??= ComputeCentralDifferenceNormals(scaledHeight257);

            mccvByTile.Remove((candidate.TileX, candidate.TileY), out ushort[]? mccvDense257);
            TileObjectPlacements? tileObjects = nonGuidedObjects is not null &&
                nonGuidedObjects.TryGetValue((candidate.TileX, candidate.TileY), out TileObjectPlacements? obj)
                ? obj
                : null;

            LkAdtData adt = BuildLkAdt(
                mapName,
                candidate.TileX,
                candidate.TileY,
                scaledHeight257,
                normals257,
                mccvDense257,
                options.MccvGain,
                textureNames,
                chunkLayers,
                tileObjects);

            string adtPath = Path.Combine(mapDir, $"{mapName}_{candidate.TileX}_{candidate.TileY}.adt");
            LkAdtWriter.Write(adtPath, adt, MapConversionTargetFormat.LkAdtV18);

            existingTiles.Add((candidate.TileX, candidate.TileY));
            tilesWritten++;
            if (mccvDense257 is not null)
                mccvTilesWritten++;

            if (options.BuildWdl)
                wdlTiles.Add(WdlWriter.ExtractTileHeightsFromAlpha(scaledHeight257, candidate.TileX, candidate.TileY));

            if (tilesWritten % 100 == 0)
            {
                logOut.WriteLine($"  built {tilesWritten}/{ordered.Count} tiles (mccv={mccvTilesWritten})...");
            }
        }

        if (tilesWritten == 0)
        {
            throw new InvalidOperationException(
                $"No valid 257x257 float32 heightmap tiles found under '{fullPredDir}' for map '{mapName}'.");
        }

        string wdtPath = Path.Combine(mapDir, $"{mapName}.wdt");
        LkWdtWriter.Write(
            wdtPath,
            existingTiles,
            new LkWdtWriteOptions
            {
                HasMccv = mccvTilesWritten > 0,
                HasBigAlpha = true,
            });

        string? wdlPath = null;
        if (options.BuildWdl)
        {
            wdlPath = Path.Combine(mapDir, $"{mapName}.wdl");
            WdlWriter.Write(wdlPath, wdlTiles);
        }

        string skippedSuffix = skipped > 0 ? $", skipped={skipped}" : string.Empty;
        string wdlDisplay = wdlPath ?? "none";
        logOut.WriteLine(
            $"Map built: tiles={tilesWritten}, mccv={mccvTilesWritten}{skippedSuffix}, maxMccvSeamDiff={maxMccvSeamDiff:F3}, height=[{globalMinHeight:F2}, {globalMaxHeight:F2}], wdt={wdtPath}, wdl={wdlDisplay}");

        return new MapBuilderResult(
            MapDirectory: mapDir,
            WdtPath: wdtPath,
            WdlPath: wdlPath,
            TilesWritten: tilesWritten,
            MccvTilesWritten: mccvTilesWritten,
            SkippedCount: skipped,
            MinHeight: globalMinHeight,
            MaxHeight: globalMaxHeight,
            GuidedFusion: null,
            MaxMccvSeamDiff: maxMccvSeamDiff,
            ObjectTransfer: nonGuidedObjectReport);
    }

    private static LkAdtData BuildLkAdt(
        string mapName,
        int tileX,
        int tileY,
        float[,] height257,
        float[,,] normals257,
        ushort[]? mccvDense257,
        float mccvGain,
        IReadOnlyList<string> textureNames,
        IReadOnlyList<LkMclyEntry> chunkLayers,
        TileObjectPlacements? objectPlacements = null,
        TileSurfaceData? tileSurface = null)
    {
        List<int>[]? doodadRefsByChunk = null;
        List<int>[]? wmoRefsByChunk = null;
        if (objectPlacements is not null &&
            (objectPlacements.ModelPlacements.Count > 0 || objectPlacements.WorldModelPlacements.Count > 0))
        {
            (doodadRefsByChunk, wmoRefsByChunk) = MapObjectTransferService.AssignChunkObjectRefs(
                tileX,
                tileY,
                objectPlacements.ModelPlacements,
                objectPlacements.WorldModelPlacements);
        }

        bool tileHasSurfaceTextures = tileSurface is { TextureNames.Count: > 0 };
        IReadOnlyList<string> effectiveTextures = tileHasSurfaceTextures ? tileSurface!.TextureNames : textureNames;
        List<LkMcnkData> chunks = new(ChunksPerAxis * ChunksPerAxis);
        float[] absZ = new float[SamplesPerChunk];
        const float invUShortMax = 1f / 65535f;

        for (int chunkY = 0; chunkY < ChunksPerAxis; chunkY++)
        {
            for (int chunkX = 0; chunkX < ChunksPerAxis; chunkX++)
            {
                float posX = MapOrigin - (tileY * TileSize) - (chunkY * ChunkSize);
                float posY = MapOrigin - (tileX * TileSize) - (chunkX * ChunkSize);

                float baseHeight = float.PositiveInfinity;
                for (int i = 0; i < SamplesPerChunk; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(chunkX, chunkY, i, out int sampleX, out int sampleY);
                    float z = height257[sampleY, sampleX];
                    absZ[i] = z;
                    if (z < baseHeight)
                        baseHeight = z;
                }

                int chunkIdx = (chunkY * ChunksPerAxis) + chunkX;
                TileChunkSurface? cs = tileSurface?.Chunks[chunkIdx];
                bool hasSurfTex = cs is { HasTextureData: true };
                bool hasAuthenticMccv = cs?.AuthenticMccvColors is { Length: >= MccvByteCount };
                bool encodePredictedMccv = !hasAuthenticMccv && !hasSurfTex && mccvDense257 is not null;

                float[] relHeights = new float[SamplesPerChunk];
                byte[] normals = new byte[McnrByteCount];
                byte[]? mccv = hasAuthenticMccv ? cs!.AuthenticMccvColors : (encodePredictedMccv ? new byte[MccvByteCount] : null);

                for (int i = 0; i < SamplesPerChunk; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(chunkX, chunkY, i, out int sampleX, out int sampleY);
                    relHeights[i] = absZ[i] - baseHeight;

                    EncodeNormal(
                        normals257[sampleY, sampleX, 0],
                        normals257[sampleY, sampleX, 1],
                        normals257[sampleY, sampleX, 2],
                        out sbyte nxByte,
                        out sbyte nyByte,
                        out sbyte nzByte);

                    int nOff = i * 3;
                    normals[nOff + 0] = unchecked((byte)nxByte);
                    normals[nOff + 1] = unchecked((byte)nyByte);
                    normals[nOff + 2] = unchecked((byte)nzByte);

                    if (encodePredictedMccv && mccv is not null && mccvDense257 is not null)
                    {
                        int rgbOff = ((sampleY * ExpectedHeightGridSize) + sampleX) * 3;
                        float r = mccvDense257[rgbOff + 0] * invUShortMax;
                        float g = mccvDense257[rgbOff + 1] * invUShortMax;
                        float b = mccvDense257[rgbOff + 2] * invUShortMax;
                        int cOff = i * 4;
                        // MCCV is stored in BGRA order with ~127.5 neutral (shader multiplies by 2.0).
                        mccv[cOff + 0] = EncodeMccvChannel(b, mccvGain);
                        mccv[cOff + 1] = EncodeMccvChannel(g, mccvGain);
                        mccv[cOff + 2] = EncodeMccvChannel(r, mccvGain);
                        mccv[cOff + 3] = 255;
                    }
                }

                IReadOnlyList<LkMclyEntry> layers = hasSurfTex ? cs!.Layers : (tileHasSurfaceTextures ? [] : chunkLayers);
                chunks.Add(new LkMcnkData
                {
                    IndexX = chunkX,
                    IndexY = chunkY,
                    Flags = hasSurfTex ? (cs?.Flags ?? 0) : ((cs?.Flags ?? 0) & ~0x01),
                    AreaId = cs?.AreaId ?? 0,
                    NLayers = layers.Count,
                    HoleMask = cs?.HoleMask ?? 0,
                    BaseHeight = baseHeight,
                    Heights = relHeights,
                    Normals = normals,
                    ShadowMap = hasSurfTex ? cs!.ShadowMap : null,
                    AlphaMapData = hasSurfTex ? cs!.AlphaMapData : null,
                    AlphaMapSize = hasSurfTex ? (cs!.AlphaMapData?.Length ?? 0) : 0,
                    Layers = layers,
                    DoodadRefs = doodadRefsByChunk is not null ? doodadRefsByChunk[chunkIdx] : [],
                    WorldModelRefs = wmoRefsByChunk is not null ? wmoRefsByChunk[chunkIdx] : [],
                    LiquidData = cs?.LiquidData,
                    MccvColors = mccv,
                    MclvLighting = cs?.MclvLighting,
                    McseData = cs?.McseData,
                    PosX = posX,
                    PosY = posY,
                    PosZ = baseHeight,
                });
            }
        }

        return new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = effectiveTextures,
            ModelNames = objectPlacements?.ModelNames ?? (IReadOnlyList<string>)[],
            WorldModelNames = objectPlacements?.WorldModelNames ?? (IReadOnlyList<string>)[],
            ModelPlacements = objectPlacements?.ModelPlacements ?? (IReadOnlyList<LkMddfEntry>)[],
            WorldModelPlacements = objectPlacements?.WorldModelPlacements ?? (IReadOnlyList<LkModfEntry>)[],
            Chunks = chunks,
            MhdrFlags = tileSurface?.MhdrFlags ?? 0u,
            MfboFlightBounds = tileSurface?.MfboFlightBounds,
        };
    }

    private static float[,] ScaleHeightGrid(
        float[,] rawHeight257,
        float heightScale,
        ref float globalMin,
        ref float globalMax)
    {
        float[,] scaled = new float[ExpectedHeightGridSize, ExpectedHeightGridSize];
        for (int y = 0; y < ExpectedHeightGridSize; y++)
        {
            for (int x = 0; x < ExpectedHeightGridSize; x++)
            {
                float raw = rawHeight257[y, x];
                float value = float.IsFinite(raw) ? raw * heightScale : 0f;
                scaled[y, x] = value;
                if (value < globalMin) globalMin = value;
                if (value > globalMax) globalMax = value;
            }
        }

        return scaled;
    }

    private static MapBuilderResult BuildGuided(
        MapBuilderOptions options,
        string fullPredDir,
        string mapName,
        string mapDir,
        List<TilePredictionCandidate> ordered,
        Dictionary<(int TileX, int TileY), TilePredictionCandidate> candidatesByTile,
        int skipped,
        IReadOnlyList<string> textureNames,
        IReadOnlyList<LkMclyEntry> chunkLayers,
        TextWriter logOut,
        TextWriter logErr)
    {
        (Dictionary<(int TileX, int TileY), float[,]> predictedHeights,
         Dictionary<(int TileX, int TileY), float[,,]> predictedNormals,
         Dictionary<(int TileX, int TileY), float[,]> predictedObjectMasks,
         int loadedSkipped) = LoadPredictedTileMaps(ordered, logErr);
        skipped += loadedSkipped;
        if (predictedObjectMasks.Count > 0)
            logOut.WriteLine($"Loaded predicted object masks: objMaskTiles={predictedObjectMasks.Count}");

        float? explicitScale = options.ExplicitHeightScale
            ?? (MathF.Abs(options.HeightScale - 1.0f) > 1e-6f ? options.HeightScale : null);

        GuidedFusionOptions fusionOptions = new(
            GuideMapDir: options.GuideMapDir!,
            MapName: mapName,
            PreserveRealAdts: options.PreserveRealAdts,
            IncludeGuideOnlyTiles: options.IncludeGuideOnlyTiles,
            ExplicitHeightScale: explicitScale,
            DetailWeight: options.DetailWeight,
            SteepBoost: options.SteepBoost,
            WdlTrust: options.WdlTrust);

        Dictionary<(int TileX, int TileY), GuidedDonorTile>? donorTiles = null;
        int donorDetailPatchesLoaded = 0;
        int rejectedVoidSpikePatches = 0;
        if (!string.IsNullOrWhiteSpace(options.DonorManifestPath))
        {
            WdlSummary? targetWdl = TryLoadTargetWdlSummary(options.GuideMapDir!, mapName, logErr);
            donorTiles = LoadDonorTilesFromManifest(
                options.DonorManifestPath,
                options.DonorMinScore,
                options.DonorDetailMinScore,
                options.DonorDetailStrength,
                logOut,
                logErr,
                out donorDetailPatchesLoaded,
                out rejectedVoidSpikePatches,
                targetWdl);
        }

        GuidedFusionResult fusion = GuidedTerrainFusionService.Fuse(
            predictedHeights,
            fusionOptions,
            logOut,
            logErr,
            predictedNormals,
            donorTiles,
            predictedObjectMasks.Count > 0 ? predictedObjectMasks : null);

        if (fusion.Tiles.Count == 0)
        {
            throw new InvalidOperationException(
                $"No valid terrain tiles produced under '{fullPredDir}' with guide '{options.GuideMapDir}' for map '{mapName}'.");
        }

        Dictionary<(int TileX, int TileY), TileObjectPlacements>? placementsByTile = null;
        MapObjectTransferReport? objectTransferReport = null;
        if (options.TransferObjects)
            (placementsByTile, objectTransferReport) = MapObjectTransferService.TransferAll(
                mapName, options.GuideMapDir, fusion.Tiles, options.DonorManifestPath,
                options.DonorObjectMinScore, options.Pm4PlacementsPath, options.PreserveRealAdts, logOut, logErr);

        Dictionary<(int TileX, int TileY), TileSurfaceData>? surfacesByTile = null;
        MapSurfaceTransferReport? surfaceTransferReport = null;
        if (options.TransferSurfaces)
            (surfacesByTile, surfaceTransferReport) = MapSurfaceTransferService.TransferAll(
                mapName, options.GuideMapDir, fusion.Tiles, options.DonorManifestPath, options.DonorSurfaceMinScore, logOut, logErr);

        List<GuidedTileHeight> orderedFused = fusion.Tiles.Values
            .OrderBy(static t => t.TileY)
            .ThenBy(static t => t.TileX)
            .ToList();

        // Preload and cross-tile harmonize MCCV grids so shared tile borders have 0.000 vertex color jump.
        Dictionary<(int TileX, int TileY), ushort[]> mccvByTile = LoadMccvTiles(
            orderedFused.Select(t =>
            {
                string? imgPath = candidatesByTile.TryGetValue((t.TileX, t.TileY), out TilePredictionCandidate? c)
                    ? c.MccvImagePath
                    : null;
                return ((t.TileX, t.TileY), imgPath);
            }),
            options.MccvSource,
            options.MccvSharpen,
            logErr);
        float maxMccvSeamDiff = HarmonizeCrossTileMccv(mccvByTile, options.MccvGain, MccvSeamBlendWidth);

        HashSet<(int tileX, int tileY)> existingTiles = [];
        List<WdlHeightTile> wdlTiles = options.BuildWdl ? new(orderedFused.Count) : [];

        int tilesWritten = 0;
        int mccvTilesWritten = 0;
        float globalMinHeight = float.PositiveInfinity;
        float globalMaxHeight = float.NegativeInfinity;

        foreach (GuidedTileHeight tile in orderedFused)
        {
            float[,] h = tile.Height257;
            for (int y = 0; y < ExpectedHeightGridSize; y++)
            {
                for (int x = 0; x < ExpectedHeightGridSize; x++)
                {
                    float z = h[y, x];
                    if (z < globalMinHeight) globalMinHeight = z;
                    if (z > globalMaxHeight) globalMaxHeight = z;
                }
            }

            fusion.Tiles.TryGetValue((tile.TileX - 1, tile.TileY), out GuidedTileHeight? leftTile);
            fusion.Tiles.TryGetValue((tile.TileX + 1, tile.TileY), out GuidedTileHeight? rightTile);
            fusion.Tiles.TryGetValue((tile.TileX, tile.TileY - 1), out GuidedTileHeight? topTile);
            fusion.Tiles.TryGetValue((tile.TileX, tile.TileY + 1), out GuidedTileHeight? bottomTile);
            fusion.Tiles.TryGetValue((tile.TileX - 1, tile.TileY - 1), out GuidedTileHeight? topLeftTile);
            fusion.Tiles.TryGetValue((tile.TileX + 1, tile.TileY - 1), out GuidedTileHeight? topRightTile);
            fusion.Tiles.TryGetValue((tile.TileX - 1, tile.TileY + 1), out GuidedTileHeight? bottomLeftTile);
            fusion.Tiles.TryGetValue((tile.TileX + 1, tile.TileY + 1), out GuidedTileHeight? bottomRightTile);

            float[,,] normals257 = ComputeCentralDifferenceNormals(
                h,
                leftTile?.Height257,
                rightTile?.Height257,
                topTile?.Height257,
                bottomTile?.Height257,
                topLeftTile?.Height257,
                topRightTile?.Height257,
                bottomLeftTile?.Height257,
                bottomRightTile?.Height257);

            mccvByTile.Remove((tile.TileX, tile.TileY), out ushort[]? mccvDense257);
            TileObjectPlacements? tileObjects = placementsByTile is not null && placementsByTile.TryGetValue((tile.TileX, tile.TileY), out TileObjectPlacements? obj) ? obj : null;
            TileSurfaceData? tileSurface = surfacesByTile is not null && surfacesByTile.TryGetValue((tile.TileX, tile.TileY), out TileSurfaceData? surf) ? surf : null;

            LkAdtData adt = BuildLkAdt(
                mapName, tile.TileX, tile.TileY, h, normals257, mccvDense257,
                options.MccvGain, textureNames, chunkLayers, tileObjects, tileSurface);

            string adtPath = Path.Combine(mapDir, $"{mapName}_{tile.TileX}_{tile.TileY}.adt");
            LkAdtWriter.Write(adtPath, adt, MapConversionTargetFormat.LkAdtV18);

            existingTiles.Add((tile.TileX, tile.TileY));
            tilesWritten++;
            if (adt.Chunks.Any(static c => c.MccvColors is { Length: >= MccvByteCount }))
                mccvTilesWritten++;

            if (options.BuildWdl)
                wdlTiles.Add(WdlWriter.ExtractTileHeightsFromAlpha(h, tile.TileX, tile.TileY));

            if (tilesWritten % 100 == 0)
            {
                logOut.WriteLine($"  built {tilesWritten}/{orderedFused.Count} guided tiles (mccv={mccvTilesWritten})...");
            }
        }

        string wdtPath = Path.Combine(mapDir, $"{mapName}.wdt");
        LkWdtWriter.Write(
            wdtPath,
            existingTiles,
            new LkWdtWriteOptions
            {
                HasMccv = mccvTilesWritten > 0,
                HasBigAlpha = true,
            });

        string? wdlPath = null;
        if (options.BuildWdl)
        {
            wdlPath = Path.Combine(mapDir, $"{mapName}.wdl");
            WdlWriter.Write(wdlPath, wdlTiles);
        }

        int copiedPm4Overlays = 0;
        int copiedWlOverlays = 0;
        if (options.CopyGuideOverlays)
        {
            CopyGuideOverlayFiles(options.GuideMapDir!, mapDir, logOut, logErr, out copiedPm4Overlays, out copiedWlOverlays);
        }

        logOut.WriteLine(
            $"Guided fusion: Tier 1 (Real ADT)={fusion.RealAdtCount}, Tier 1.5 (Donor ADT)={fusion.DonorAdtCount}, Tier 2 (WDL+Minimap)={fusion.WdlPlusMinimapCount}, Tier 2b (Guide-Only)={fusion.GuideOnlyCount}, Tier 3 (PM4+Minimap)={fusion.Pm4PlusMinimapCount}, Tier 4 (Minimap-Only)={fusion.MinimapOnlyCount} | wlFiles={fusion.WlFileCount} wlTiles={fusion.WlTileCount} wlGrounded={fusion.WlGroundedTileCount} | scale={fusion.AppliedHeightScale:F4} (n={fusion.CalibrationSampleCount}) | anchoredComp={fusion.AnchoredComponentTiles} isolated={fusion.IsolatedComponentTiles} | maxSeamErr={fusion.MaxPostStitchSeamError:F5} yd | seamKink={fusion.MedianTileSeamKink:F3} chunkCrease={fusion.MedianChunkCreaseRatio:F3} innerDev={fusion.MedianInnerDevRatio:F3} mccvSeam={maxMccvSeamDiff:F3} | wdlErr(n={fusion.WdlEvaluatedTileCount}): mae={fusion.WdlMeanAbsErrorYards:F2} p95={fusion.WdlP95AbsErrorYards:F2} max={fusion.WdlMaxAbsErrorYards:F2} yd");

        if (objectTransferReport is not null)
            logOut.WriteLine($"Object transfer: tier1={objectTransferReport.Tier1AuthoredTiles}, tier2={objectTransferReport.Tier2DonorTiles}, tier3={objectTransferReport.Tier3Pm4Tiles}, mddf={objectTransferReport.TotalMddf}, modf={objectTransferReport.TotalModf}, skippedMirrored={objectTransferReport.SkippedMirroredDonors}");
        if (surfaceTransferReport is not null)
            logOut.WriteLine($"Surface transfer: tier1Tex={surfaceTransferReport.Tier1TexturedTiles}, tier1Liq={surfaceTransferReport.Tier1LiquidTiles}, tier2Whole={surfaceTransferReport.Tier2WholeTiles}, tier2Patch={surfaceTransferReport.Tier2PatchTiles}, texChunks={surfaceTransferReport.TotalTexturedChunks}, liqChunks={surfaceTransferReport.TotalLiquidChunks}, skippedZeroTex={surfaceTransferReport.SkippedZeroTextureDonors}");

        string skippedSuffix = skipped > 0 ? $", skipped={skipped}" : string.Empty;
        string wdlDisplay = wdlPath ?? "none";
        logOut.WriteLine(
            $"Map built: tiles={tilesWritten}, mccv={mccvTilesWritten}{skippedSuffix}, maxMccvSeamDiff={maxMccvSeamDiff:F3}, height=[{globalMinHeight:F2}, {globalMaxHeight:F2}], wdt={wdtPath}, wdl={wdlDisplay}");

        if (!string.IsNullOrWhiteSpace(options.GuideReportPath))
        {
            string fullReportPath = Path.GetFullPath(options.GuideReportPath);
            string? reportDir = Path.GetDirectoryName(fullReportPath);
            if (!string.IsNullOrEmpty(reportDir))
                Directory.CreateDirectory(reportDir);

            var report = new
            {
                map = mapName,
                pred_dir = fullPredDir,
                guide_map_dir = Path.GetFullPath(options.GuideMapDir!),
                output_map_dir = mapDir,
                wdt_path = wdtPath,
                wdl_path = wdlPath,
                tiles_written = tilesWritten,
                mccv_tiles_written = mccvTilesWritten,
                skipped_count = skipped,
                min_height = globalMinHeight,
                max_height = globalMaxHeight,
                applied_height_scale = fusion.AppliedHeightScale,
                calibration_sample_count = fusion.CalibrationSampleCount,
                tier1_real_adt_count = fusion.RealAdtCount,
                tier1_5_donor_adt_count = fusion.DonorAdtCount,
                donor_detail_patches_loaded = donorDetailPatchesLoaded,
                rejected_void_spike_patches = rejectedVoidSpikePatches,
                tier2_wdl_plus_minimap_count = fusion.WdlPlusMinimapCount,
                tier2b_guide_only_count = fusion.GuideOnlyCount,
                tier3_pm4_plus_minimap_count = fusion.Pm4PlusMinimapCount,
                tier4_minimap_only_count = fusion.MinimapOnlyCount,
                wl_file_count = fusion.WlFileCount,
                wl_tile_count = fusion.WlTileCount,
                wl_grounded_tile_count = fusion.WlGroundedTileCount,
                copied_pm4_overlays = copiedPm4Overlays,
                copied_wl_overlays = copiedWlOverlays,
                object_transfer = objectTransferReport is null ? null : new
                {
                    tier1_authored_tiles = objectTransferReport.Tier1AuthoredTiles, tier2_donor_tiles = objectTransferReport.Tier2DonorTiles,
                    tier3_pm4_tiles = objectTransferReport.Tier3Pm4Tiles, total_mddf = objectTransferReport.TotalMddf,
                    total_modf = objectTransferReport.TotalModf, skipped_mirrored_donors = objectTransferReport.SkippedMirroredDonors,
                },
                surface_transfer = surfaceTransferReport is null ? null : new
                {
                    tier1_textured_tiles = surfaceTransferReport.Tier1TexturedTiles, tier1_liquid_tiles = surfaceTransferReport.Tier1LiquidTiles,
                    tier2_whole_tiles = surfaceTransferReport.Tier2WholeTiles, tier2_patch_tiles = surfaceTransferReport.Tier2PatchTiles,
                    total_textured_chunks = surfaceTransferReport.TotalTexturedChunks, total_liquid_chunks = surfaceTransferReport.TotalLiquidChunks,
                    skipped_zero_texture_donors = surfaceTransferReport.SkippedZeroTextureDonors,
                },
                anchored_component_tiles = fusion.AnchoredComponentTiles,
                isolated_component_tiles = fusion.IsolatedComponentTiles,
                max_post_stitch_seam_error = fusion.MaxPostStitchSeamError,
                median_tile_seam_kink = fusion.MedianTileSeamKink,
                median_chunk_crease_ratio = fusion.MedianChunkCreaseRatio,
                median_inner_dev_ratio = fusion.MedianInnerDevRatio,
                max_mccv_seam_diff = maxMccvSeamDiff,
                wdl_evaluated_tile_count = fusion.WdlEvaluatedTileCount,
                wdl_mean_abs_error_yards = fusion.WdlMeanAbsErrorYards,
                wdl_p95_abs_error_yards = fusion.WdlP95AbsErrorYards,
                wdl_max_abs_error_yards = fusion.WdlMaxAbsErrorYards,
                options = new
                {
                    preserve_real_adts = options.PreserveRealAdts,
                    include_guide_only_tiles = options.IncludeGuideOnlyTiles,
                    detail_weight = options.DetailWeight,
                    steep_boost = options.SteepBoost,
                    wdl_trust = options.WdlTrust,
                    explicit_height_scale = explicitScale,
                    donor_manifest_path = options.DonorManifestPath,
                    donor_min_score = options.DonorMinScore,
                    donor_detail_min_score = options.DonorDetailMinScore,
                    donor_detail_strength = options.DonorDetailStrength,
                    copy_guide_overlays = options.CopyGuideOverlays,
                    transfer_objects = options.TransferObjects,
                    donor_object_min_score = options.DonorObjectMinScore,
                    pm4_placements_path = options.Pm4PlacementsPath,
                    transfer_surfaces = options.TransferSurfaces,
                    donor_surface_min_score = options.DonorSurfaceMinScore,
                },
            };

            File.WriteAllText(
                fullReportPath,
                JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            logOut.WriteLine($"Wrote guided fusion report: {fullReportPath}");
        }

        return new MapBuilderResult(
            MapDirectory: mapDir, WdtPath: wdtPath, WdlPath: wdlPath,
            TilesWritten: tilesWritten, MccvTilesWritten: mccvTilesWritten, SkippedCount: skipped,
            MinHeight: globalMinHeight, MaxHeight: globalMaxHeight, GuidedFusion: fusion,
            MaxMccvSeamDiff: maxMccvSeamDiff, CopiedPm4Overlays: copiedPm4Overlays, CopiedWlOverlays: copiedWlOverlays,
            ObjectTransfer: objectTransferReport, SurfaceTransfer: surfaceTransferReport);
    }

    private static (
        Dictionary<(int TileX, int TileY), float[,]> Heights,
        Dictionary<(int TileX, int TileY), float[,,]> Normals,
        Dictionary<(int TileX, int TileY), float[,]> ObjectMasks,
        int Skipped) LoadPredictedTileMaps(List<TilePredictionCandidate> ordered, TextWriter logErr)
    {
        float[,]?[] heights = new float[,]?[ordered.Count];
        float[,,]?[] normals = new float[,,]?[ordered.Count];
        float[,]?[] objMasks = new float[,]?[ordered.Count];
        bool[] skippedArr = new bool[ordered.Count];
        List<string>?[] warnings = new List<string>?[ordered.Count];

        Parallel.For(0, ordered.Count, i =>
        {
            TilePredictionCandidate c = ordered[i];
            List<string>? w = null;
            float[,] rawH;
            try { rawH = NpyReader.Read2DFloat32(c.HeightPath); }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            { skippedArr[i] = true; warnings[i] = [$"Warning: skipping unreadable heightmap '{c.HeightPath}': {ex.Message}"]; return; }

            if (rawH.GetLength(0) != ExpectedHeightGridSize || rawH.GetLength(1) != ExpectedHeightGridSize)
            { skippedArr[i] = true; warnings[i] = [$"Warning: skipping '{c.HeightPath}' with shape ({rawH.GetLength(0)}, {rawH.GetLength(1)}); expected ({ExpectedHeightGridSize}, {ExpectedHeightGridSize})."]; return; }

            heights[i] = rawH;
            if (!string.IsNullOrWhiteSpace(c.NormalPath))
            {
                try
                {
                    float[,,] n = NpyReader.Read3DFloat32(c.NormalPath);
                    if (n.GetLength(0) == ExpectedHeightGridSize && n.GetLength(1) == ExpectedHeightGridSize && n.GetLength(2) == 3) normals[i] = n;
                    else (w ??= []).Add($"Warning: ignoring normal grid '{c.NormalPath}' with shape ({n.GetLength(0)}, {n.GetLength(1)}, {n.GetLength(2)}); deriving gradients from heightmap instead.");
                }
                catch (Exception ex) when (ex is InvalidDataException or IOException)
                { (w ??= []).Add($"Warning: ignoring unreadable normal grid '{c.NormalPath}': {ex.Message}"); }
            }

            if (!string.IsNullOrWhiteSpace(c.ObjectMaskPath))
            {
                try { objMasks[i] = LoadObjectMask256(c.ObjectMaskPath); }
                catch (Exception ex) when (ex is IOException or UnknownImageFormatException or InvalidImageContentException)
                { (w ??= []).Add($"Warning: ignoring unreadable object mask '{c.ObjectMaskPath}': {ex.Message}"); }
            }
            warnings[i] = w;
        });

        Dictionary<(int TileX, int TileY), float[,]> hDict = new(ordered.Count);
        Dictionary<(int TileX, int TileY), float[,,]> nDict = new(ordered.Count);
        Dictionary<(int TileX, int TileY), float[,]> oDict = new();
        int skippedCount = 0;
        for (int i = 0; i < ordered.Count; i++)
        {
            if (warnings[i] is { Count: > 0 } ws) foreach (string msg in ws) logErr.WriteLine(msg);
            if (skippedArr[i]) { skippedCount++; continue; }
            (int TileX, int TileY) key = (ordered[i].TileX, ordered[i].TileY);
            if (heights[i] is not null) hDict[key] = heights[i]!;
            if (normals[i] is not null) nDict[key] = normals[i]!;
            if (objMasks[i] is not null) oDict[key] = objMasks[i]!;
        }
        return (hDict, nDict, oDict, skippedCount);
    }

    private static float[,] LoadObjectMask256(string imagePath)
    {
        using Image<L8> img = Image.Load<L8>(imagePath);
        int w = img.Width, h = img.Height;
        float[,] raw = new float[h, w];
        img.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < h; y++)
            {
                Span<L8> row = accessor.GetRowSpan(y);
                for (int x = 0; x < w; x++) raw[y, x] = row[x].PackedValue / 255f;
            }
        });
        if (w == 256 && h == 256) return raw;
        float[,] resized = new float[256, 256];
        for (int y = 0; y < 256; y++)
        {
            int sy = Math.Clamp((y * h) / 256, 0, h - 1);
            for (int x = 0; x < 256; x++) resized[y, x] = raw[sy, Math.Clamp((x * w) / 256, 0, w - 1)];
        }
        return resized;
    }

    private static void CopyGuideOverlayFiles(
        string guideMapDir,
        string mapDir,
        TextWriter logOut,
        TextWriter logErr,
        out int copiedPm4,
        out int copiedWl)
    {
        copiedPm4 = 0;
        copiedWl = 0;
        int skippedUnchanged = 0;

        string fullGuideDir = Path.GetFullPath(guideMapDir);
        string fullMapDir = Path.GetFullPath(mapDir);
        if (!Directory.Exists(fullGuideDir) || string.Equals(fullGuideDir, fullMapDir, StringComparison.OrdinalIgnoreCase))
            return;

        foreach (string srcPath in Directory.EnumerateFiles(fullGuideDir, "*.*", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string ext = Path.GetExtension(srcPath);
            bool isPm4 = string.Equals(ext, ".pm4", StringComparison.OrdinalIgnoreCase);
            bool isWl = !isPm4 && (
                string.Equals(ext, ".wlw", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(ext, ".wlm", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(ext, ".wlq", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(ext, ".wll", StringComparison.OrdinalIgnoreCase));

            if (!isPm4 && !isWl)
                continue;

            try
            {
                FileInfo srcInfo = new(srcPath);
                string dstPath = Path.Combine(fullMapDir, srcInfo.Name);
                if (File.Exists(dstPath))
                {
                    FileInfo dstInfo = new(dstPath);
                    if (dstInfo.Length == srcInfo.Length && dstInfo.LastWriteTimeUtc == srcInfo.LastWriteTimeUtc)
                    {
                        skippedUnchanged++;
                        continue;
                    }
                }

                File.Copy(srcPath, dstPath, overwrite: true);
                File.SetLastWriteTimeUtc(dstPath, srcInfo.LastWriteTimeUtc);
                if (isPm4) copiedPm4++;
                else copiedWl++;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                logErr.WriteLine($"Warning: failed to copy guide overlay '{Path.GetFileName(srcPath)}': {ex.Message}");
            }
        }

        string unchangedSuffix = skippedUnchanged > 0 ? $" (unchanged={skippedUnchanged})" : string.Empty;
        logOut.WriteLine($"Copied guide overlays: pm4={copiedPm4}, wl={copiedWl}{unchangedSuffix}");
    }

    private static WdlSummary? TryLoadTargetWdlSummary(string guideMapDir, string mapName, TextWriter logErr)
    {
        if (string.IsNullOrWhiteSpace(guideMapDir) || !Directory.Exists(guideMapDir))
            return null;

        string fullGuideDir = Path.GetFullPath(guideMapDir);
        string expectedName = $"{mapName}.wdl";
        string exactPath = Path.Combine(fullGuideDir, expectedName);
        string? resolved = File.Exists(exactPath)
            ? exactPath
            : Directory.EnumerateFiles(fullGuideDir, "*.wdl", SearchOption.TopDirectoryOnly)
                .FirstOrDefault(p => string.Equals(Path.GetFileName(p), expectedName, StringComparison.OrdinalIgnoreCase));
        if (resolved is null)
            return null;

        try
        {
            return WdlSummaryReader.Read(resolved);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException)
        {
            logErr.WriteLine($"Warning: failed to read target WDL '{resolved}' for donor void-spike filtering: {ex.Message}");
            return null;
        }
    }

    private static Dictionary<(int TileX, int TileY), GuidedDonorTile> LoadDonorTilesFromManifest(
        string manifestPath,
        float minScore,
        float detailMinScore,
        float detailStrength,
        TextWriter logOut,
        TextWriter logErr,
        out int detailPatchesLoaded,
        out int rejectedVoidSpikePatches,
        WdlSummary? targetWdl = null)
    {
        detailPatchesLoaded = 0;
        rejectedVoidSpikePatches = 0;

        Dictionary<(int TileX, int TileY), float[,]?> targetWdl257Cache = new();
        float[,]? GetTargetWdl257((int TileX, int TileY) coord)
        {
            if (targetWdl is null) return null;
            if (targetWdl257Cache.TryGetValue(coord, out float[,]? cached)) return cached;
            float[,]? expanded = targetWdl.TryGetTile(coord.TileX, coord.TileY, out WdlTileSummary? tileSummary) && tileSummary is not null
                ? GuidedTerrainFusionService.ExpandWdlSummary(tileSummary)
                : null;
            targetWdl257Cache[coord] = expanded;
            return expanded;
        }

        string fullPath = Path.GetFullPath(manifestPath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"Donor manifest not found: '{fullPath}'.", fullPath);

        DonorMatchManifest manifest = JsonSerializer.Deserialize<DonorMatchManifest>(
            File.ReadAllText(fullPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidDataException($"Failed to parse donor manifest '{fullPath}'.");

        bool enableDetailGrafting = detailStrength > 0f && detailMinScore < minScore;
        float detailBandSpan = MathF.Max(0.05f, minScore - detailMinScore);

        List<TargetDonorMatchRow> wholeAccepted = manifest.Tiles
            .Where(row => row.Best is not null && row.Best.CombinedScore >= minScore)
            .ToList();

        HashSet<(int TileX, int TileY)> wholeTileSet = wholeAccepted
            .Select(static r => (r.TileX, r.TileY))
            .ToHashSet();

        List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> patchAccepted = [];
        List<TargetDonorMatchRow> wholeDetailAccepted = [];
        List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> patchDetailAccepted = [];

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            if (wholeTileSet.Contains((row.TileX, row.TileY)))
                continue;

            if (enableDetailGrafting &&
                row.Best is not null &&
                row.Best.CombinedScore >= detailMinScore &&
                row.Best.CombinedScore < minScore)
            {
                wholeDetailAccepted.Add(row);
            }

            if (row.ChunkPatches is not { Count: > 0 })
                continue;

            foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
            {
                if (patch.Best is null)
                    continue;

                if (patch.Best.CombinedScore >= minScore)
                    patchAccepted.Add((row, patch));
                else if (enableDetailGrafting && patch.Best.CombinedScore >= detailMinScore)
                    patchDetailAccepted.Add((row, patch));
            }
        }

        Dictionary<(int TileX, int TileY), GuidedDonorTile> result = new(
            wholeAccepted.Count + patchAccepted.Count + wholeDetailAccepted.Count + patchDetailAccepted.Count);
        if (wholeAccepted.Count == 0 && patchAccepted.Count == 0 &&
            wholeDetailAccepted.Count == 0 && patchDetailAccepted.Count == 0)
        {
            logOut.WriteLine(
                $"Donor manifest '{fullPath}': 0 verbatim tile(s)/patch(es) (>= {minScore:F2}) and 0 micro-relief patch(es) ([{detailMinScore:F2}, {minScore:F2})).");
            return result;
        }

        // Open each unique donor client root once across verbatim and micro-relief detail loads.
        HashSet<string> clientRoots = new(StringComparer.OrdinalIgnoreCase);
        foreach (TargetDonorMatchRow r in wholeAccepted) clientRoots.Add(r.Best!.ClientRoot);
        foreach ((_, TargetChunkPatchMatchRow p) in patchAccepted) clientRoots.Add(p.Best!.ClientRoot);
        foreach (TargetDonorMatchRow r in wholeDetailAccepted) clientRoots.Add(r.Best!.ClientRoot);
        foreach ((_, TargetChunkPatchMatchRow p) in patchDetailAccepted) clientRoots.Add(p.Best!.ClientRoot);

        Dictionary<(int TileX, int TileY), GuidedDonorTileAccumulator> accumulators = new();
        HashSet<(int TileX, int TileY)> partialTileKeys = [];
        HashSet<(int TileX, int TileY)> detailTileKeys = [];
        GuidedDonorTileAccumulator GetOrCreateAccumulator((int TileX, int TileY) key)
        {
            if (!accumulators.TryGetValue(key, out GuidedDonorTileAccumulator? acc))
            {
                acc = new GuidedDonorTileAccumulator();
                accumulators[key] = acc;
            }
            return acc;
        }

        int wholeLoaded = 0, patchLoaded = 0, wholeDetailLoaded = 0, patchDetailLoaded = 0, failed = 0;
        int totalDonorItems = wholeAccepted.Count + patchAccepted.Count + wholeDetailAccepted.Count + patchDetailAccepted.Count;
        int processedDonorItems = 0;
        var donorWatch = System.Diagnostics.Stopwatch.StartNew();
        logOut.WriteLine($"Loading {totalDonorItems} donor item(s) across {clientRoots.Count} client root(s) (whole={wholeAccepted.Count}, patch={patchAccepted.Count}, wholeDetail={wholeDetailAccepted.Count}, patchDetail={patchDetailAccepted.Count})...");

        foreach (string clientRoot in clientRoots.OrderBy(static c => c, StringComparer.OrdinalIgnoreCase))
        {
            var clientWhole = wholeAccepted.Where(r => string.Equals(r.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase)).ToList();
            var clientPatches = patchAccepted.Where(x => string.Equals(x.Patch.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase)).ToList();
            var clientWholeDetail = wholeDetailAccepted.Where(r => string.Equals(r.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase)).ToList();
            var clientPatchDetail = patchDetailAccepted.Where(x => string.Equals(x.Patch.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase)).ToList();
            logOut.WriteLine($"  Donor client '{Path.GetFileName(clientRoot.TrimEnd('\\', '/'))}': {clientWhole.Count + clientPatches.Count + clientWholeDetail.Count + clientPatchDetail.Count} item(s)...");

            if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            {
                int skipCount = clientWhole.Count + clientPatches.Count + clientWholeDetail.Count + clientPatchDetail.Count;
                logErr.WriteLine($"Warning: donor client root '{clientRoot}' does not exist; skipping {skipCount} donor item(s).");
                failed += skipCount;
                continue;
            }

            using ViewerClientSession session = new(clientRoot);

            foreach (TargetDonorMatchRow row in clientWhole)
            {
                DonorCandidateMatch best = row.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? h257 = DonorClientIndex.LoadDonorHeight257(
                    session,
                    best.DonorMap,
                    best.DonorFormat,
                    best.DonorTileX,
                    best.DonorTileY,
                    transform);

                if (h257 is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor mesh {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY} from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                float zScale = row.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float patchWeight = float.IsFinite(best.CombinedScore) && best.CombinedScore > 0f ? best.CombinedScore : 1.0f;
                (int TileX, int TileY) wholeKey = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(wholeKey).AddVerbatimPatch(
                    h257, dstChunkX: 0, dstChunkY: 0, sizeChunks: ChunksPerAxis, zScale: zScale, weight: patchWeight, targetWdl257: GetTargetWdl257(wholeKey)))
                {
                    wholeLoaded++;
                }
                else
                {
                    rejectedVoidSpikePatches++;
                }
                if (++processedDonorItems % 500 == 0)
                    logOut.WriteLine($"    donor load {processedDonorItems}/{totalDonorItems} ({donorWatch.Elapsed.TotalSeconds:F1}s)...");
            }

            foreach ((TargetDonorMatchRow row, TargetChunkPatchMatchRow patch) in clientPatches)
            {
                DonorChunkCandidateMatch best = patch.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? sub = DonorClientIndex.LoadDonorChunkPatch(
                    session,
                    best.DonorMap,
                    best.DonorFormat,
                    best.DonorTileX,
                    best.DonorTileY,
                    best.DonorChunkX,
                    best.DonorChunkY,
                    best.SizeChunks,
                    transform);

                if (sub is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor chunk patch {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY}[{best.DonorChunkX},{best.DonorChunkY}] from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                int subDim = (patch.SizeChunks * 16) + 1;
                if (sub.GetLength(0) != subDim || sub.GetLength(1) != subDim)
                {
                    failed++;
                    continue;
                }

                float zScale = patch.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float patchWeight = float.IsFinite(best.CombinedScore) && best.CombinedScore > 0f ? best.CombinedScore : 1.0f;
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(key).AddVerbatimPatch(
                    sub, patch.TargetChunkX, patch.TargetChunkY, patch.SizeChunks, zScale: zScale, weight: patchWeight, targetWdl257: GetTargetWdl257(key)))
                {
                    partialTileKeys.Add(key);
                    patchLoaded++;
                }
                else
                {
                    rejectedVoidSpikePatches++;
                }
                if (++processedDonorItems % 500 == 0)
                    logOut.WriteLine($"    donor load {processedDonorItems}/{totalDonorItems} ({donorWatch.Elapsed.TotalSeconds:F1}s)...");
            }

            foreach (TargetDonorMatchRow row in clientWholeDetail)
            {
                DonorCandidateMatch best = row.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? h257 = DonorClientIndex.LoadDonorHeight257(
                    session,
                    best.DonorMap,
                    best.DonorFormat,
                    best.DonorTileX,
                    best.DonorTileY,
                    transform);

                if (h257 is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor detail tile {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY} from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                float zScale = row.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float confidenceWeight = GuidedDonorGeometryBuilder.ComputeDonorDetailConfidenceWeight(
                    best.CombinedScore, detailMinScore, detailBandSpan, detailStrength);
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(key).AddDetailPatch(
                    h257, dstX0: 0, dstY0: 0, zScale: zScale, confidenceWeight: confidenceWeight, targetWdl257: GetTargetWdl257(key)))
                {
                    detailTileKeys.Add(key);
                    wholeDetailLoaded++;
                }
                else
                {
                    rejectedVoidSpikePatches++;
                }
                if (++processedDonorItems % 500 == 0)
                    logOut.WriteLine($"    donor load {processedDonorItems}/{totalDonorItems} ({donorWatch.Elapsed.TotalSeconds:F1}s)...");
            }

            foreach ((TargetDonorMatchRow row, TargetChunkPatchMatchRow patch) in clientPatchDetail)
            {
                DonorChunkCandidateMatch best = patch.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? sub = DonorClientIndex.LoadDonorChunkPatch(
                    session,
                    best.DonorMap,
                    best.DonorFormat,
                    best.DonorTileX,
                    best.DonorTileY,
                    best.DonorChunkX,
                    best.DonorChunkY,
                    best.SizeChunks,
                    transform);

                if (sub is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor detail patch {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY}[{best.DonorChunkX},{best.DonorChunkY}] from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                int subDim = (patch.SizeChunks * 16) + 1;
                if (sub.GetLength(0) != subDim || sub.GetLength(1) != subDim)
                {
                    failed++;
                    continue;
                }

                float zScale = patch.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float confidenceWeight = GuidedDonorGeometryBuilder.ComputeDonorDetailConfidenceWeight(
                    best.CombinedScore, detailMinScore, detailBandSpan, detailStrength);
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(key).AddDetailPatch(
                    sub, patch.TargetChunkX * 16, patch.TargetChunkY * 16, zScale: zScale, confidenceWeight: confidenceWeight, targetWdl257: GetTargetWdl257(key)))
                {
                    detailTileKeys.Add(key);
                    patchDetailLoaded++;
                }
                else
                {
                    rejectedVoidSpikePatches++;
                }
                if (++processedDonorItems % 500 == 0)
                    logOut.WriteLine($"    donor load {processedDonorItems}/{totalDonorItems} ({donorWatch.Elapsed.TotalSeconds:F1}s)...");
            }
        }

        // All manifest-loaded donor tiles are Z-floating (HasTargetWdlAnchor = false, AnchoredMask257 = null)
        // so target-map Real ADTs, WDL, WL*, MPRL, and continent-wide neighbor seams govern absolute elevation.
        foreach (((int TileX, int TileY) key, GuidedDonorTileAccumulator acc) in accumulators)
        {
            if (acc.HasAnyData)
                result[key] = acc.Build();
        }

        detailPatchesLoaded = wholeDetailLoaded + patchDetailLoaded;
        logOut.WriteLine(
            $"Donor manifest '{fullPath}': verbatim={wholeLoaded}/{wholeAccepted.Count} whole + {patchLoaded}/{patchAccepted.Count} chunk patch(es) ({partialTileKeys.Count} partial tile(s), >= {minScore:F2}) | micro-relief={wholeDetailLoaded}/{wholeDetailAccepted.Count} whole + {patchDetailLoaded}/{patchDetailAccepted.Count} chunk patch(es) ({detailTileKeys.Count} tile(s), [{detailMinScore:F2}, {minScore:F2}), strength={detailStrength:F2}) | rejectedVoidSpikePatches={rejectedVoidSpikePatches} | failed={failed}.");
        return result;
    }

    internal static float[,,] ComputeCentralDifferenceNormals(
        float[,] height257,
        float[,]? leftNeighbor = null,
        float[,]? rightNeighbor = null,
        float[,]? topNeighbor = null,
        float[,]? bottomNeighbor = null,
        float[,]? topLeftNeighbor = null,
        float[,]? topRightNeighbor = null,
        float[,]? bottomLeftNeighbor = null,
        float[,]? bottomRightNeighbor = null)
    {
        int rows = height257.GetLength(0);
        int cols = height257.GetLength(1);
        float dx = TileSize / (cols - 1);
        float dy = TileSize / (rows - 1);
        float[,,] normals = new float[rows, cols, 3];

        for (int y = 0; y < rows; y++)
        {
            for (int x = 0; x < cols; x++)
            {
                float dhDrow;
                if (y == 0)
                {
                    float? northSample = topNeighbor is not null
                        ? topNeighbor[rows - 2, x]
                        : (x == 0 && topLeftNeighbor is not null)
                            ? topLeftNeighbor[rows - 2, cols - 1]
                            : (x == cols - 1 && topRightNeighbor is not null)
                                ? topRightNeighbor[rows - 2, 0]
                                : null;

                    dhDrow = northSample.HasValue
                        ? (height257[1, x] - northSample.Value) / (2f * dy)
                        : (height257[1, x] - height257[0, x]) / dy;
                }
                else if (y == rows - 1)
                {
                    float? southSample = bottomNeighbor is not null
                        ? bottomNeighbor[1, x]
                        : (x == 0 && bottomLeftNeighbor is not null)
                            ? bottomLeftNeighbor[1, cols - 1]
                            : (x == cols - 1 && bottomRightNeighbor is not null)
                                ? bottomRightNeighbor[1, 0]
                                : null;

                    dhDrow = southSample.HasValue
                        ? (southSample.Value - height257[rows - 2, x]) / (2f * dy)
                        : (height257[rows - 1, x] - height257[rows - 2, x]) / dy;
                }
                else
                {
                    dhDrow = (height257[y + 1, x] - height257[y - 1, x]) / (2f * dy);
                }

                float dhDcol;
                if (x == 0)
                {
                    float? westSample = leftNeighbor is not null
                        ? leftNeighbor[y, cols - 2]
                        : (y == 0 && topLeftNeighbor is not null)
                            ? topLeftNeighbor[rows - 1, cols - 2]
                            : (y == rows - 1 && bottomLeftNeighbor is not null)
                                ? bottomLeftNeighbor[0, cols - 2]
                                : null;

                    dhDcol = westSample.HasValue
                        ? (height257[y, 1] - westSample.Value) / (2f * dx)
                        : (height257[y, 1] - height257[y, 0]) / dx;
                }
                else if (x == cols - 1)
                {
                    float? eastSample = rightNeighbor is not null
                        ? rightNeighbor[y, 1]
                        : (y == 0 && topRightNeighbor is not null)
                            ? topRightNeighbor[rows - 1, 1]
                            : (y == rows - 1 && bottomRightNeighbor is not null)
                                ? bottomRightNeighbor[0, 1]
                                : null;

                    dhDcol = eastSample.HasValue
                        ? (eastSample.Value - height257[y, cols - 2]) / (2f * dx)
                        : (height257[y, cols - 1] - height257[y, cols - 2]) / dx;
                }
                else
                {
                    dhDcol = (height257[y, x + 1] - height257[y, x - 1]) / (2f * dx);
                }

                // ADT normal convention matching height_recovery.py:
                // dh/drow = +nx/nz, dh/dcol = +ny/nz, nz > 0.
                float nx = dhDrow;
                float ny = dhDcol;
                float nz = 1.0f;
                float len = MathF.Sqrt((nx * nx) + (ny * ny) + (nz * nz));
                if (len > 1e-6f && float.IsFinite(len))
                {
                    normals[y, x, 0] = nx / len;
                    normals[y, x, 1] = ny / len;
                    normals[y, x, 2] = nz / len;
                }
                else
                {
                    normals[y, x, 0] = 0f;
                    normals[y, x, 1] = 0f;
                    normals[y, x, 2] = 1f;
                }
            }
        }

        return normals;
    }

    private static void EncodeNormal(
        float rawNx,
        float rawNy,
        float rawNz,
        out sbyte nxByte,
        out sbyte nyByte,
        out sbyte nzByte)
    {
        float nx = float.IsFinite(rawNx) ? rawNx : 0f;
        float ny = float.IsFinite(rawNy) ? rawNy : 0f;
        float nz = float.IsFinite(rawNz) ? rawNz : 1f;
        float len = MathF.Sqrt((nx * nx) + (ny * ny) + (nz * nz));
        if (len > 1e-6f && float.IsFinite(len))
        {
            nx /= len;
            ny /= len;
            nz /= len;
        }
        else
        {
            nx = 0f;
            ny = 0f;
            nz = 1f;
        }

        nxByte = (sbyte)Math.Clamp((int)MathF.Round(nx * 127f), -127, 127);
        nyByte = (sbyte)Math.Clamp((int)MathF.Round(ny * 127f), -127, 127);
        nzByte = (sbyte)Math.Clamp((int)MathF.Round(nz * 127f), -127, 127);
    }

    private static byte EncodeMccvChannel(float value, float gain)
    {
        float scaled = Math.Clamp(value, 0f, 1f) * 127.5f * gain;
        return (byte)Math.Clamp((int)MathF.Round(scaled), 0, 255);
    }

    private static float[,,] LoadPreparedRgbImage(string imagePath, float sharpenAmount)
    {
        using Image<Rgba32> image = Image.Load<Rgba32>(imagePath);
        int width = image.Width;
        int height = image.Height;
        float[,,] rgb = new float[height, width, 3];

        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < height; y++)
            {
                Span<Rgba32> row = accessor.GetRowSpan(y);
                for (int x = 0; x < width; x++)
                {
                    Rgba32 px = row[x];
                    rgb[y, x, 0] = px.R / 255f;
                    rgb[y, x, 1] = px.G / 255f;
                    rgb[y, x, 2] = px.B / 255f;
                }
            }
        });

        if (sharpenAmount <= 0f || width < 2 || height < 2)
            return rgb;

        float[,,] sharpened = new float[height, width, 3];
        for (int y = 0; y < height; y++)
        {
            int y0 = Math.Max(0, y - 1);
            int y2 = Math.Min(height - 1, y + 1);

            for (int x = 0; x < width; x++)
            {
                int x0 = Math.Max(0, x - 1);
                int x2 = Math.Min(width - 1, x + 1);

                for (int c = 0; c < 3; c++)
                {
                    float sum =
                        rgb[y0, x0, c] + rgb[y0, x, c] + rgb[y0, x2, c] +
                        rgb[y, x0, c] + rgb[y, x, c] + rgb[y, x2, c] +
                        rgb[y2, x0, c] + rgb[y2, x, c] + rgb[y2, x2, c];
                    float blur = sum / 9f;
                    float orig = rgb[y, x, c];
                    sharpened[y, x, c] = Math.Clamp(orig + (sharpenAmount * (orig - blur)), 0f, 1f);
                }
            }
        }

        return sharpened;
    }

    private static void SampleBilinearRgb(float[,,] rgb, int sampleX, int sampleY, out float r, out float g, out float b)
    {
        int height = rgb.GetLength(0);
        int width = rgb.GetLength(1);

        float px = width > 1 ? (sampleX / 256f) * (width - 1) : 0f;
        float py = height > 1 ? (sampleY / 256f) * (height - 1) : 0f;

        int x0 = Math.Clamp((int)MathF.Floor(px), 0, width - 1);
        int y0 = Math.Clamp((int)MathF.Floor(py), 0, height - 1);
        int x1 = Math.Min(x0 + 1, width - 1);
        int y1 = Math.Min(y0 + 1, height - 1);

        float fx = px - x0;
        float fy = py - y0;
        float w00 = (1f - fx) * (1f - fy);
        float w10 = fx * (1f - fy);
        float w01 = (1f - fx) * fy;
        float w11 = fx * fy;

        r = (rgb[y0, x0, 0] * w00) + (rgb[y0, x1, 0] * w10) + (rgb[y1, x0, 0] * w01) + (rgb[y1, x1, 0] * w11);
        g = (rgb[y0, x0, 1] * w00) + (rgb[y0, x1, 1] * w10) + (rgb[y1, x0, 1] * w01) + (rgb[y1, x1, 1] * w11);
        b = (rgb[y0, x0, 2] * w00) + (rgb[y0, x1, 2] * w10) + (rgb[y1, x0, 2] * w01) + (rgb[y1, x1, 2] * w11);
    }

    private static Dictionary<(int TileX, int TileY), ushort[]> LoadMccvTiles(
        IEnumerable<((int TileX, int TileY) Coord, string? ImagePath)> items,
        MccvSourceMode mccvSource,
        float sharpenAmount,
        TextWriter logErr)
    {
        Dictionary<(int TileX, int TileY), ushort[]> result = new();
        if (mccvSource == MccvSourceMode.None)
            return result;

        List<((int TileX, int TileY) Coord, string ImagePath)> toLoad = [];
        foreach (((int TileX, int TileY) coord, string? path) in items)
        {
            if (!string.IsNullOrWhiteSpace(path))
                toLoad.Add((coord, path));
        }
        if (toLoad.Count == 0)
            return result;

        ushort[]?[] loaded = new ushort[]?[toLoad.Count];
        string?[] errors = new string?[toLoad.Count];

        Parallel.For(0, toLoad.Count, i =>
        {
            string imgPath = toLoad[i].ImagePath;
            try
            {
                float[,,] rgb = LoadPreparedRgbImage(imgPath, sharpenAmount);
                ushort[] dense = new ushort[ExpectedHeightGridSize * ExpectedHeightGridSize * 3];
                for (int y = 0; y < ExpectedHeightGridSize; y++)
                {
                    int rowBase = y * ExpectedHeightGridSize * 3;
                    for (int x = 0; x < ExpectedHeightGridSize; x++)
                    {
                        SampleBilinearRgb(rgb, x, y, out float r, out float g, out float b);
                        int off = rowBase + (x * 3);
                        dense[off + 0] = (ushort)Math.Clamp((int)MathF.Round(r * 65535f), 0, 65535);
                        dense[off + 1] = (ushort)Math.Clamp((int)MathF.Round(g * 65535f), 0, 65535);
                        dense[off + 2] = (ushort)Math.Clamp((int)MathF.Round(b * 65535f), 0, 65535);
                    }
                }
                loaded[i] = dense;
            }
            catch (Exception ex) when (ex is IOException or UnknownImageFormatException or InvalidImageContentException)
            {
                errors[i] = $"Warning: ignoring unreadable MCCV image '{imgPath}': {ex.Message}";
            }
        });

        for (int i = 0; i < toLoad.Count; i++)
        {
            if (errors[i] is not null)
                logErr.WriteLine(errors[i]);
            else if (loaded[i] is not null)
                result[toLoad[i].Coord] = loaded[i]!;
        }

        return result;
    }

    internal static float HarmonizeCrossTileMccv(
        Dictionary<(int TileX, int TileY), ushort[]> mccvByTile,
        float mccvGain,
        int blendWidth = MccvSeamBlendWidth)
    {
        if (mccvByTile.Count < 2)
            return 0f;

        const int last = ExpectedHeightGridSize - 1; // 256
        const float invUShort = 1f / 65535f;

        // 1. Resolve exact averaged shared corners across all touching tiles.
        Dictionary<(int gx, int gy), (float R, float G, float B)> sharedCorners = new();
        HashSet<(int gx, int gy)> candidateCorners = [];
        foreach ((int tx, int ty) in mccvByTile.Keys)
        {
            candidateCorners.Add((tx, ty));
            candidateCorners.Add((tx + 1, ty));
            candidateCorners.Add((tx, ty + 1));
            candidateCorners.Add((tx + 1, ty + 1));
        }

        foreach ((int gx, int gy) in candidateCorners)
        {
            float sr = 0f, sg = 0f, sb = 0f;
            int cnt = 0;
            AccumMccvPixel(mccvByTile, gx - 1, gy - 1, last, last, ref sr, ref sg, ref sb, ref cnt);
            AccumMccvPixel(mccvByTile, gx, gy - 1, last, 0, ref sr, ref sg, ref sb, ref cnt);
            AccumMccvPixel(mccvByTile, gx - 1, gy, 0, last, ref sr, ref sg, ref sb, ref cnt);
            AccumMccvPixel(mccvByTile, gx, gy, 0, 0, ref sr, ref sg, ref sb, ref cnt);
            if (cnt >= 2)
                sharedCorners[(gx, gy)] = (sr / cnt, sg / cnt, sb / cnt);
        }

        // 2. Build averaged vertical & horizontal seam target profiles.
        Dictionary<(int tx, int ty), float[]> verticalSeams = new();
        Dictionary<(int tx, int ty), float[]> horizontalSeams = new();

        foreach (((int tx, int ty), ushort[] tile) in mccvByTile)
        {
            if (mccvByTile.TryGetValue((tx + 1, ty), out ushort[]? right))
            {
                float[] seam = new float[ExpectedHeightGridSize * 3];
                (float r0, float g0, float b0) = sharedCorners[(tx + 1, ty)];
                (float r1, float g1, float b1) = sharedCorners[(tx + 1, ty + 1)];
                seam[0] = r0; seam[1] = g0; seam[2] = b0;
                seam[(last * 3) + 0] = r1; seam[(last * 3) + 1] = g1; seam[(last * 3) + 2] = b1;
                for (int y = 1; y < last; y++)
                {
                    int offA = ((y * ExpectedHeightGridSize) + last) * 3;
                    int offB = (y * ExpectedHeightGridSize) * 3;
                    int sOff = y * 3;
                    seam[sOff + 0] = 0.5f * (tile[offA + 0] + right[offB + 0]) * invUShort;
                    seam[sOff + 1] = 0.5f * (tile[offA + 1] + right[offB + 1]) * invUShort;
                    seam[sOff + 2] = 0.5f * (tile[offA + 2] + right[offB + 2]) * invUShort;
                }
                verticalSeams[(tx, ty)] = seam;
            }

            if (mccvByTile.TryGetValue((tx, ty + 1), out ushort[]? bottom))
            {
                float[] seam = new float[ExpectedHeightGridSize * 3];
                (float r0, float g0, float b0) = sharedCorners[(tx, ty + 1)];
                (float r1, float g1, float b1) = sharedCorners[(tx + 1, ty + 1)];
                seam[0] = r0; seam[1] = g0; seam[2] = b0;
                seam[(last * 3) + 0] = r1; seam[(last * 3) + 1] = g1; seam[(last * 3) + 2] = b1;
                for (int x = 1; x < last; x++)
                {
                    int offA = ((last * ExpectedHeightGridSize) + x) * 3;
                    int offB = x * 3;
                    int sOff = x * 3;
                    seam[sOff + 0] = 0.5f * (tile[offA + 0] + bottom[offB + 0]) * invUShort;
                    seam[sOff + 1] = 0.5f * (tile[offA + 1] + bottom[offB + 1]) * invUShort;
                    seam[sOff + 2] = 0.5f * (tile[offA + 2] + bottom[offB + 2]) * invUShort;
                }
                horizontalSeams[(tx, ty)] = seam;
            }
        }

        // 3. Feather smoothly into each tile over blendWidth dense vertices & pin exact shared borders/corners.
        float[] ramp = new float[ExpectedHeightGridSize];
        int effectiveBlend = Math.Clamp(blendWidth, 1, 32);
        for (int d = 0; d < effectiveBlend; d++)
            ramp[d] = 0.5f * (1f + MathF.Cos(MathF.PI * d / effectiveBlend));

        KeyValuePair<(int TileX, int TileY), ushort[]>[] tileEntries = mccvByTile.ToArray();
        Parallel.For(0, tileEntries.Length, i =>
        {
            (int tx, int ty) = tileEntries[i].Key;
            ushort[] pix = tileEntries[i].Value;

            bool hasL = verticalSeams.TryGetValue((tx - 1, ty), out float[]? lSeam);
            bool hasR = verticalSeams.TryGetValue((tx, ty), out float[]? rSeam);
            bool hasT = horizontalSeams.TryGetValue((tx, ty - 1), out float[]? tSeam);
            bool hasB = horizontalSeams.TryGetValue((tx, ty), out float[]? bSeam);
            bool hasC00 = sharedCorners.TryGetValue((tx, ty), out var c00);
            bool hasC10 = sharedCorners.TryGetValue((tx + 1, ty), out var c10);
            bool hasC01 = sharedCorners.TryGetValue((tx, ty + 1), out var c01);
            bool hasC11 = sharedCorners.TryGetValue((tx + 1, ty + 1), out var c11);
            if (!hasL && !hasR && !hasT && !hasB && !hasC00 && !hasC10 && !hasC01 && !hasC11)
                return;

            float[] dL = new float[ExpectedHeightGridSize * 3];
            float[] dR = new float[ExpectedHeightGridSize * 3];
            float[] dT = new float[ExpectedHeightGridSize * 3];
            float[] dB = new float[ExpectedHeightGridSize * 3];

            if (hasL)
                for (int y = 0; y < ExpectedHeightGridSize; y++)
                {
                    int off = (y * ExpectedHeightGridSize) * 3, s = y * 3;
                    for (int ch = 0; ch < 3; ch++) dL[s + ch] = lSeam![s + ch] - (pix[off + ch] * invUShort);
                }
            if (hasR)
                for (int y = 0; y < ExpectedHeightGridSize; y++)
                {
                    int off = ((y * ExpectedHeightGridSize) + last) * 3, s = y * 3;
                    for (int ch = 0; ch < 3; ch++) dR[s + ch] = rSeam![s + ch] - (pix[off + ch] * invUShort);
                }
            if (hasT)
                for (int x = 0; x < ExpectedHeightGridSize; x++)
                {
                    int off = x * 3;
                    for (int ch = 0; ch < 3; ch++) dT[off + ch] = tSeam![off + ch] - (pix[off + ch] * invUShort);
                }
            if (hasB)
                for (int x = 0; x < ExpectedHeightGridSize; x++)
                {
                    int off = ((last * ExpectedHeightGridSize) + x) * 3, s = x * 3;
                    for (int ch = 0; ch < 3; ch++) dB[s + ch] = bSeam![s + ch] - (pix[off + ch] * invUShort);
                }

            Span<float> dc00 = stackalloc float[3], dc10 = stackalloc float[3], dc01 = stackalloc float[3], dc11 = stackalloc float[3];
            if (hasC00) { dc00[0] = c00.R - (pix[0] * invUShort); dc00[1] = c00.G - (pix[1] * invUShort); dc00[2] = c00.B - (pix[2] * invUShort); }
            if (hasC10) { int o = last * 3; dc10[0] = c10.R - (pix[o] * invUShort); dc10[1] = c10.G - (pix[o + 1] * invUShort); dc10[2] = c10.B - (pix[o + 2] * invUShort); }
            if (hasC01) { int o = (last * ExpectedHeightGridSize) * 3; dc01[0] = c01.R - (pix[o] * invUShort); dc01[1] = c01.G - (pix[o + 1] * invUShort); dc01[2] = c01.B - (pix[o + 2] * invUShort); }
            if (hasC11) { int o = ((last * ExpectedHeightGridSize) + last) * 3; dc11[0] = c11.R - (pix[o] * invUShort); dc11[1] = c11.G - (pix[o + 1] * invUShort); dc11[2] = c11.B - (pix[o + 2] * invUShort); }

            for (int y = 0; y < ExpectedHeightGridSize; y++)
            {
                float wT = ramp[y], wB = ramp[last - y];
                bool yNearBorder = wT > 0f || wB > 0f;
                int rowBase = y * ExpectedHeightGridSize * 3;
                int sy = y * 3;
                for (int x = 0; x < ExpectedHeightGridSize; x++)
                {
                    float wL = ramp[x], wR = ramp[last - x];
                    if (!yNearBorder && wL == 0f && wR == 0f)
                        continue;

                    int off = rowBase + (x * 3);
                    int sx = x * 3;
                    for (int ch = 0; ch < 3; ch++)
                    {
                        float corr = (hasL && wL > 0f ? wL * dL[sy + ch] : 0f)
                            + (hasR && wR > 0f ? wR * dR[sy + ch] : 0f)
                            + (hasT && wT > 0f ? wT * dT[sx + ch] : 0f)
                            + (hasB && wB > 0f ? wB * dB[sx + ch] : 0f);
                        if (hasL && hasT) corr -= wL * wT * dc00[ch]; else if (!hasL && !hasT && hasC00) corr += wL * wT * dc00[ch];
                        if (hasR && hasT) corr -= wR * wT * dc10[ch]; else if (!hasR && !hasT && hasC10) corr += wR * wT * dc10[ch];
                        if (hasL && hasB) corr -= wL * wB * dc01[ch]; else if (!hasL && !hasB && hasC01) corr += wL * wB * dc01[ch];
                        if (hasR && hasB) corr -= wR * wB * dc11[ch]; else if (!hasR && !hasB && hasC11) corr += wR * wB * dc11[ch];

                        float updated = Math.Clamp((pix[off + ch] * invUShort) + corr, 0f, 1f);
                        pix[off + ch] = (ushort)Math.Clamp((int)MathF.Round(updated * 65535f), 0, 65535);
                    }
                }
            }

            // Pin exact shared border and corner values identically across touching tiles.
            if (hasL) for (int y = 0; y < ExpectedHeightGridSize; y++) WriteSeamRgb(pix, (y * ExpectedHeightGridSize) * 3, lSeam!, y * 3);
            if (hasR) for (int y = 0; y < ExpectedHeightGridSize; y++) WriteSeamRgb(pix, ((y * ExpectedHeightGridSize) + last) * 3, rSeam!, y * 3);
            if (hasT) for (int x = 0; x < ExpectedHeightGridSize; x++) WriteSeamRgb(pix, x * 3, tSeam!, x * 3);
            if (hasB) for (int x = 0; x < ExpectedHeightGridSize; x++) WriteSeamRgb(pix, ((last * ExpectedHeightGridSize) + x) * 3, bSeam!, x * 3);
            if (hasC00) WriteCornerRgb(pix, 0, c00);
            if (hasC10) WriteCornerRgb(pix, last * 3, c10);
            if (hasC01) WriteCornerRgb(pix, (last * ExpectedHeightGridSize) * 3, c01);
            if (hasC11) WriteCornerRgb(pix, ((last * ExpectedHeightGridSize) + last) * 3, c11);
        });

        // 4. Measure max encoded MCCV byte difference across all shared borders.
        float maxDiff = 0f;
        foreach (((int tx, int ty), ushort[] tile) in mccvByTile)
        {
            if (mccvByTile.TryGetValue((tx + 1, ty), out ushort[]? right))
            {
                for (int y = 0; y < ExpectedHeightGridSize; y++)
                {
                    int offA = ((y * ExpectedHeightGridSize) + last) * 3;
                    int offB = (y * ExpectedHeightGridSize) * 3;
                    for (int ch = 0; ch < 3; ch++)
                    {
                        byte ea = EncodeMccvChannel(tile[offA + ch] * invUShort, mccvGain);
                        byte eb = EncodeMccvChannel(right[offB + ch] * invUShort, mccvGain);
                        maxDiff = MathF.Max(maxDiff, MathF.Abs(ea - eb));
                    }
                }
            }
            if (mccvByTile.TryGetValue((tx, ty + 1), out ushort[]? bottom))
            {
                for (int x = 0; x < ExpectedHeightGridSize; x++)
                {
                    int offA = ((last * ExpectedHeightGridSize) + x) * 3;
                    int offB = x * 3;
                    for (int ch = 0; ch < 3; ch++)
                    {
                        byte ea = EncodeMccvChannel(tile[offA + ch] * invUShort, mccvGain);
                        byte eb = EncodeMccvChannel(bottom[offB + ch] * invUShort, mccvGain);
                        maxDiff = MathF.Max(maxDiff, MathF.Abs(ea - eb));
                    }
                }
            }
        }

        return maxDiff;
    }

    private static void AccumMccvPixel(
        Dictionary<(int TileX, int TileY), ushort[]> mccvByTile,
        int tx, int ty, int y, int x,
        ref float sr, ref float sg, ref float sb, ref int cnt)
    {
        if (!mccvByTile.TryGetValue((tx, ty), out ushort[]? pix))
            return;
        const float invUShort = 1f / 65535f;
        int off = ((y * ExpectedHeightGridSize) + x) * 3;
        sr += pix[off + 0] * invUShort;
        sg += pix[off + 1] * invUShort;
        sb += pix[off + 2] * invUShort;
        cnt++;
    }

    private static void WriteSeamRgb(ushort[] pix, int pixOff, float[] seam, int seamOff)
    {
        pix[pixOff + 0] = (ushort)Math.Clamp((int)MathF.Round(seam[seamOff + 0] * 65535f), 0, 65535);
        pix[pixOff + 1] = (ushort)Math.Clamp((int)MathF.Round(seam[seamOff + 1] * 65535f), 0, 65535);
        pix[pixOff + 2] = (ushort)Math.Clamp((int)MathF.Round(seam[seamOff + 2] * 65535f), 0, 65535);
    }

    private static void WriteCornerRgb(ushort[] pix, int pixOff, (float R, float G, float B) c)
    {
        pix[pixOff + 0] = (ushort)Math.Clamp((int)MathF.Round(c.R * 65535f), 0, 65535);
        pix[pixOff + 1] = (ushort)Math.Clamp((int)MathF.Round(c.G * 65535f), 0, 65535);
        pix[pixOff + 2] = (ushort)Math.Clamp((int)MathF.Round(c.B * 65535f), 0, 65535);
    }

    private static List<TilePredictionCandidate> DiscoverTileFolders(
        string fullPredDir,
        string mapName,
        MapBuilderOptions options)
    {
        List<TilePredictionCandidate> results = [];

        List<string> directories = [fullPredDir];
        directories.AddRange(Directory.EnumerateDirectories(fullPredDir, "*", SearchOption.AllDirectories));
        directories.Sort(StringComparer.OrdinalIgnoreCase);

        foreach (string dir in directories)
        {
            TileFolderIdentity? identity = TryResolveFolderIdentity(dir);
            if (identity is null)
                continue;

            if (!MatchesMapName(fullPredDir, dir, identity.MapName, mapName))
                continue;

            string? heightPath = SelectHeightFile(dir, options.HeightFileName);
            if (heightPath is null)
                continue;

            string? normalPath = SelectFirstExisting(dir, "n_mcnr_pred.npy", "n_mcnr.npy");
            string? objectMaskPath = SelectFirstExisting(dir, "m_obj_pred.png");
            string? mccvImagePath = options.MccvSource switch
            {
                MccvSourceMode.Albedo => SelectFirstExisting(dir, "a_albedo_pred.png", "a_albedo.png"),
                MccvSourceMode.Minimap => SelectFirstExisting(dir, "i_input.png", "i_real.png", "i_clean.png"),
                MccvSourceMode.None => null,
                _ => null,
            };

            results.Add(new TilePredictionCandidate(
                identity.TileX,
                identity.TileY,
                dir,
                heightPath,
                normalPath,
                mccvImagePath,
                objectMaskPath));
        }

        return results;
    }

    private static TileFolderIdentity? TryResolveFolderIdentity(string dir)
    {
        int? metaX = null;
        int? metaY = null;
        string? metaMap = null;

        string metaPath = Path.Combine(dir, "meta.json");
        if (File.Exists(metaPath))
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metaPath));
                JsonElement root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    if (root.TryGetProperty("tile_x", out JsonElement xElem) && xElem.TryGetInt32(out int xVal))
                        metaX = xVal;
                    if (root.TryGetProperty("tile_y", out JsonElement yElem) && yElem.TryGetInt32(out int yVal))
                        metaY = yVal;
                    if (root.TryGetProperty("map", out JsonElement mapElem) && mapElem.ValueKind == JsonValueKind.String)
                        metaMap = mapElem.GetString();
                }
            }
            catch (Exception ex) when (ex is JsonException or IOException)
            {
                // Ignore malformed meta.json and fall back to folder-name parsing.
            }
        }

        if (metaX.HasValue && metaY.HasValue &&
            IsValidTileCoord(metaX.Value) && IsValidTileCoord(metaY.Value))
        {
            return new TileFolderIdentity(metaX.Value, metaY.Value, metaMap);
        }

        string folderName = Path.GetFileName(dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (WdlBuilderCommand.TryParseTileCoordsFromName(folderName, out int folderX, out int folderY, out string? folderMap))
        {
            return new TileFolderIdentity(folderX, folderY, metaMap ?? folderMap);
        }

        return null;
    }

    private static bool MatchesMapName(string fullPredDir, string tileDir, string? explicitMapName, string targetMapName)
    {
        if (!string.IsNullOrWhiteSpace(explicitMapName))
            return string.Equals(explicitMapName.Trim(), targetMapName, StringComparison.OrdinalIgnoreCase);

        string relative = Path.GetRelativePath(fullPredDir, tileDir);
        if (relative == ".")
            return true;

        string[] segments = relative.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
        // Flat tile folder directly under PredDir/<xx>_<yy>: accept unconditionally.
        if (segments.Length <= 1)
            return true;

        // Nested tile folder (e.g. PredDir/<map>/<xx>_<yy>): match any ancestor directory segment to mapName.
        for (int i = 0; i < segments.Length - 1; i++)
        {
            if (string.Equals(segments[i], targetMapName, StringComparison.OrdinalIgnoreCase))
                return true;
        }

        return false;
    }

    private static string? SelectHeightFile(string dir, string? explicitFileName)
    {
        if (!string.IsNullOrWhiteSpace(explicitFileName))
        {
            string explicitPath = Path.Combine(dir, explicitFileName.Trim());
            return File.Exists(explicitPath) ? explicitPath : null;
        }

        return SelectFirstExisting(dir, "h_mcvt_pred.npy", "h_mcvt.npy");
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

    private static bool IsValidTileCoord(int value) => value >= 0 && value <= MaxTileCoord;

    private sealed record TileFolderIdentity(int TileX, int TileY, string? MapName);

    private sealed record TilePredictionCandidate(
        int TileX,
        int TileY,
        string TileDir,
        string HeightPath,
        string? NormalPath,
        string? MccvImagePath,
        string? ObjectMaskPath);
}
