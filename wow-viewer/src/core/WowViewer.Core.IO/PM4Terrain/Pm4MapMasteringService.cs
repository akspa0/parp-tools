using System.Buffers.Binary;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.M2;
using WowViewer.Core.IO.M2Chunked;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.Wmo;
using WowViewer.Core.M2;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using WowViewer.Core.Wmo;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Summary of mastering a single PM4 tile.
/// </summary>
public sealed record Pm4TileMasteringResult(
    int TileFileX,
    int TileFileY,
    string OutputPm4Path,
    int MprrNodeCount,
    int MsurCount,
    int MslkCount,
    int MprlCount,
    int WmoCount,
    int M2Count,
    IReadOnlyList<Pm4SurfaceProvenance> Provenance,
    IReadOnlyList<string> WrittenPd4Paths);

/// <summary>
/// Summary of mastering all matching root ADTs in a map directory.
/// </summary>
public sealed record Pm4MapMasteringReport(
    string MapName,
    string OutputDirectory,
    bool MprrOnly,
    int TilesMastered,
    int TilesSkipped,
    int Pd4Written,
    IReadOnlyList<Pm4TileMasteringResult> Tiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Spec 329 T008 mastering orchestrator bridging <see cref="IArchiveCatalog"/>, ADT/WMO/M2/MDX
/// readers, <see cref="Pm4AssetGeometryReaders"/>, <see cref="Pm4NavmeshMasterBuilder"/>, and
/// <see cref="Pm4BinaryWriter"/>.
/// <para>
/// Resolves split ADT companions strictly through <see cref="AdtTileFamilyResolver"/> (never
/// appending suffixes to zero-padded PM4 stems) and caches loaded WMO/M2/MDX collision models
/// across tiles in a map.
/// </para>
/// </summary>
public static partial class Pm4MapMasteringService
{
    private const int ChunksPerSide = Pm4TerrainTileInput.ChunksPerSide;
    private const int CellsPerChunkSide = Pm4TerrainTileInput.CellsPerChunkSide;
    private const int CellsPerTileSide = Pm4TerrainTileInput.CellsPerTileSide;
    private const int OuterVertsPerTileSide = Pm4TerrainTileInput.OuterVertsPerTileSide;
    private const int TotalChunks = ChunksPerSide * ChunksPerSide;
    private const int McvtHeightCount = 145;
    private const uint Md20Magic = 0x3032444Du; // "MD20"
    private const uint MdlxMagic = 0x584C444Du; // "MDLX"

    private static readonly JsonSerializerOptions ProvenanceJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        IncludeFields = true,
    };

    /// <summary>
    /// Masters a single tile directly from in-memory terrain and placement inputs and writes
    /// the resulting <c>.pm4</c> (plus optional per-WMO <c>.pd4</c> files).
    /// </summary>
    public static Pm4TileMasteringResult MasterTile(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        Pm4MasteringOptions options,
        string outputPm4Path,
        string? pd4OutputDir = null)
    {
        ArgumentNullException.ThrowIfNull(terrain);
        ArgumentNullException.ThrowIfNull(wmos);
        ArgumentNullException.ThrowIfNull(m2s);
        ArgumentNullException.ThrowIfNull(destructibles);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPm4Path);

        return MasterTileCore(
            terrain,
            wmos,
            m2s,
            destructibles,
            options,
            outputPm4Path,
            pd4OutputDir,
            writtenPd4Stems: null,
            writeProvenanceJson: false);
    }

    /// <summary>
    /// Masters a single tile from a loose root <c>.adt</c> (resolving split <c>_tex0</c>/<c>_obj0</c>
    /// companions through <see cref="AdtTileFamilyResolver"/>) and optional <see cref="IArchiveCatalog"/>
    /// for placed <c>MODF</c> WMOs and <c>MDDF</c> M2/MDX doodads.
    /// </summary>
    public static Pm4TileMasteringResult MasterTileFromAdt(
        string rootAdtPath,
        int tileFileX,
        int tileFileY,
        Pm4MasteringOptions options,
        string outputPm4Path,
        IArchiveCatalog? archiveCatalog = null,
        string? pd4OutputDir = null,
        IReadOnlyList<Pm4DestructibleBuilding>? destructibles = null,
        bool writeProvenanceJson = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootAdtPath);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPm4Path);

        AssetCache cache = new();
        List<string> warnings = [];
        return MasterTileFromAdtInternal(
            rootAdtPath,
            tileFileX,
            tileFileY,
            options,
            outputPm4Path,
            archiveCatalog,
            pd4OutputDir,
            destructibles ?? [],
            writeProvenanceJson,
            cache,
            writtenPd4Stems: null,
            warnings);
    }

    /// <summary>
    /// Scans loose root <c>.adt</c> files in <paramref name="mapDirectory"/> (ignoring
    /// <c>_tex0</c>, <c>_tex1</c>, <c>_obj0</c>, <c>_obj1</c>, and <c>_lod</c> companions),
    /// shares a parsed WMO/M2/MDX model cache across the entire map, and emits zero-padded
    /// <c>{mapName}_{x:D2}_{y:D2}.pm4</c> tiles into <paramref name="outputDirectory"/>.
    /// </summary>
    public static Pm4MapMasteringReport MasterMapDirectory(
        string mapDirectory,
        string mapName,
        string outputDirectory,
        Pm4MasteringOptions options,
        IArchiveCatalog? archiveCatalog = null,
        IReadOnlyCollection<(int X, int Y)>? tileFilter = null,
        bool writeProvenanceJson = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentNullException.ThrowIfNull(options);

        if (!Directory.Exists(mapDirectory))
            throw new DirectoryNotFoundException($"Map directory not found: '{mapDirectory}'.");

        Directory.CreateDirectory(outputDirectory);
        string? pd4OutputDir = options.GeneratePd4 ? Path.Combine(outputDirectory, "pd4") : null;

        List<Pm4TileMasteringResult> results = [];
        List<string> warnings = [];
        AssetCache cache = new();
        HashSet<string> writtenPd4Stems = new(StringComparer.OrdinalIgnoreCase);
        int skipped = 0;
        int pd4Written = 0;

        string[] adtFiles = Directory.GetFiles(mapDirectory, "*.adt", SearchOption.TopDirectoryOnly);
        Array.Sort(adtFiles, StringComparer.OrdinalIgnoreCase);

        foreach (string adtPath in adtFiles)
        {
            if (IsSplitCompanionAdt(adtPath))
                continue;

            if (!TryParseAdtTileCoordinates(adtPath, out int tileX, out int tileY))
            {
                warnings.Add($"Skipped ADT with unrecognized tile coordinates: '{Path.GetFileName(adtPath)}'.");
                skipped++;
                continue;
            }

            if (tileFilter is not null && !tileFilter.Contains((tileX, tileY)))
            {
                skipped++;
                continue;
            }

            string outputPm4Path = Path.Combine(outputDirectory, $"{mapName}_{tileX:D2}_{tileY:D2}.pm4");
            try
            {
                Pm4TileMasteringResult tileResult = MasterTileFromAdtInternal(
                    adtPath,
                    tileX,
                    tileY,
                    options,
                    outputPm4Path,
                    archiveCatalog,
                    pd4OutputDir,
                    destructibles: [],
                    writeProvenanceJson,
                    cache,
                    writtenPd4Stems,
                    warnings);

                results.Add(tileResult);
                pd4Written += tileResult.WrittenPd4Paths.Count;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
            {
                warnings.Add($"Failed to master tile ({tileX}, {tileY}) from '{Path.GetFileName(adtPath)}': {ex.Message}");
                skipped++;
            }
        }

        return new Pm4MapMasteringReport(
            MapName: mapName,
            OutputDirectory: outputDirectory,
            MprrOnly: options.MprrOnly,
            TilesMastered: results.Count,
            TilesSkipped: skipped,
            Pd4Written: pd4Written,
            Tiles: results,
            Warnings: warnings);
    }

    /// <summary>
    /// Fast helper building a reconstructed 512×512 <see cref="MprrTerrainGrid"/> directly from
    /// an ADT tile (plus optional archive-backed WMO/M2 cover) using the <c>MprrOnly</c> path.
    /// </summary>
    public static MprrTerrainGrid BuildMprrGridFromAdt(
        string rootAdtPath,
        int tileFileX,
        int tileFileY,
        IArchiveCatalog? archiveCatalog = null,
        float walkableNormalZ = Pm4TitiPlacementMath.WalkableNormalZ)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootAdtPath);

        List<string> warnings = [];
        (Pm4TerrainTileInput terrain, List<Pm4WmoPlacementInput> wmos, List<Pm4M2PlacementInput> m2s) =
            LoadAdtTileAndAssets(rootAdtPath, tileFileX, tileFileY, archiveCatalog, includeM2Hulls: true, new AssetCache(), warnings);

        Pm4MasteringOptions options = Pm4MasteringOptions.MprrOnlyDefault with
        {
            WalkableNormalZ = walkableNormalZ,
        };

        Pm4MasteredTile mastered = Pm4NavmeshMasterBuilder.BuildTile(terrain, wmos, m2s, [], options);
        return ConvertMprrNodesToGrid(mastered.Mprr);
    }

    /// <summary>
    /// Reads a root <c>.adt</c> (and split companions via <see cref="AdtTileFamilyResolver"/>)
    /// into a <see cref="Pm4TerrainTileInput"/> with <c>[y, x]</c> indexing, chunk flags/holes,
    /// <c>MH2O</c> liquid heights, and legacy <c>MCLQ</c> fallback when no <c>MH2O</c> is present.
    /// </summary>
    public static Pm4TerrainTileInput BuildTerrainTileInputFromAdt(
        string rootAdtPath,
        int tileFileX,
        int tileFileY,
        List<string>? warnings = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootAdtPath);

        AdtTileFamily family = AdtTileFamilyResolver.Resolve(rootAdtPath);
        if (!family.HasRoot)
            throw new FileNotFoundException($"Root ADT file not found: '{family.RootPath}'.", family.RootPath);

        byte[] rootBytes = File.ReadAllBytes(family.RootPath);
        byte[]? tex0Bytes = family.HasTex0 ? File.ReadAllBytes(family.Tex0Path) : null;
        byte[]? obj0Bytes = family.HasObj0 ? File.ReadAllBytes(family.Obj0Path) : null;

        LkAdtData adt = LkAdtReader.Read(rootBytes, tex0Bytes, obj0Bytes, tileFileX, tileFileY);
        return BuildTerrainTileInput(adt, rootBytes, tileFileX, tileFileY, warnings);
    }

    private static Pm4TileMasteringResult MasterTileFromAdtInternal(
        string rootAdtPath,
        int tileFileX,
        int tileFileY,
        Pm4MasteringOptions options,
        string outputPm4Path,
        IArchiveCatalog? archiveCatalog,
        string? pd4OutputDir,
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        bool writeProvenanceJson,
        AssetCache cache,
        HashSet<string>? writtenPd4Stems,
        List<string> warnings)
    {
        (Pm4TerrainTileInput terrain, List<Pm4WmoPlacementInput> wmos, List<Pm4M2PlacementInput> m2s) =
            LoadAdtTileAndAssets(rootAdtPath, tileFileX, tileFileY, archiveCatalog, options.IncludeM2Hulls, cache, warnings);

        return MasterTileCore(
            terrain,
            wmos,
            m2s,
            destructibles,
            options,
            outputPm4Path,
            pd4OutputDir,
            writtenPd4Stems,
            writeProvenanceJson);
    }

    private static Pm4TileMasteringResult MasterTileCore(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        Pm4MasteringOptions options,
        string outputPm4Path,
        string? pd4OutputDir,
        HashSet<string>? writtenPd4Stems,
        bool writeProvenanceJson)
    {
        Pm4MasteredTile mastered = Pm4NavmeshMasterBuilder.BuildTile(terrain, wmos, m2s, destructibles, options);

        string fullOutputPath = Path.GetFullPath(outputPm4Path);
        string? outputDir = Path.GetDirectoryName(fullOutputPath);
        if (!string.IsNullOrEmpty(outputDir))
            Directory.CreateDirectory(outputDir);

        byte[] pm4Bytes = Pm4BinaryWriter.WriteMastered(mastered);
        File.WriteAllBytes(fullOutputPath, pm4Bytes);

        List<string> writtenPd4Paths = [];
        if (options.GeneratePd4 && !string.IsNullOrWhiteSpace(pd4OutputDir) && wmos.Count > 0)
        {
            string fullPd4Dir = Path.GetFullPath(pd4OutputDir);
            Directory.CreateDirectory(fullPd4Dir);

            HashSet<string> localSeen = writtenPd4Stems ?? new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < wmos.Count; i++)
            {
                Pm4WmoPlacementInput wmo = wmos[i];
                string stem = SanitizeFileStem(Path.GetFileNameWithoutExtension(wmo.ModelPath));
                if (string.IsNullOrEmpty(stem) || !localSeen.Add(stem))
                    continue;

                Pd4MasteredModel pd4 = Pm4NavmeshMasterBuilder.BuildPd4(wmo, options);
                byte[] pd4Bytes = Pm4BinaryWriter.WritePd4(pd4);
                string pd4Path = Path.Combine(fullPd4Dir, $"{stem}.pd4");
                File.WriteAllBytes(pd4Path, pd4Bytes);
                writtenPd4Paths.Add(pd4Path);
            }
        }

        if (writeProvenanceJson)
        {
            string provenancePath = fullOutputPath + ".provenance.json";
            string json = JsonSerializer.Serialize(mastered.Provenance, ProvenanceJsonOptions);
            File.WriteAllText(provenancePath, json);
        }

        return new Pm4TileMasteringResult(
            TileFileX: terrain.TileFileX,
            TileFileY: terrain.TileFileY,
            OutputPm4Path: fullOutputPath,
            MprrNodeCount: mastered.Mprr.Count,
            MsurCount: mastered.Msur.Count,
            MslkCount: mastered.Mslk.Count,
            MprlCount: mastered.Mprl.Count,
            WmoCount: wmos.Count,
            M2Count: m2s.Count,
            Provenance: mastered.Provenance,
            WrittenPd4Paths: writtenPd4Paths);
    }

    private static (Pm4TerrainTileInput Terrain, List<Pm4WmoPlacementInput> Wmos, List<Pm4M2PlacementInput> M2s)
        LoadAdtTileAndAssets(
            string rootAdtPath,
            int tileFileX,
            int tileFileY,
            IArchiveCatalog? archiveCatalog,
            bool includeM2Hulls,
            AssetCache cache,
            List<string> warnings)
    {
        AdtTileFamily family = AdtTileFamilyResolver.Resolve(rootAdtPath);
        if (!family.HasRoot)
            throw new FileNotFoundException($"Root ADT file not found: '{family.RootPath}'.", family.RootPath);

        byte[] rootBytes = File.ReadAllBytes(family.RootPath);
        byte[]? tex0Bytes = family.HasTex0 ? File.ReadAllBytes(family.Tex0Path) : null;
        byte[]? obj0Bytes = family.HasObj0 ? File.ReadAllBytes(family.Obj0Path) : null;

        LkAdtData adt = LkAdtReader.Read(rootBytes, tex0Bytes, obj0Bytes, tileFileX, tileFileY);
        Pm4TerrainTileInput terrain = BuildTerrainTileInput(adt, rootBytes, tileFileX, tileFileY, warnings);

        List<Pm4WmoPlacementInput> wmos = [];
        List<Pm4M2PlacementInput> m2s = [];

        if (archiveCatalog is null)
            return (terrain, wmos, m2s);

        // Load MODF WMOs using shared cache.
        for (int i = 0; i < adt.WorldModelPlacements.Count; i++)
        {
            LkModfEntry modf = adt.WorldModelPlacements[i];
            if ((uint)modf.NameId >= (uint)adt.WorldModelNames.Count)
                continue;

            string rawPath = adt.WorldModelNames[modf.NameId];
            if (string.IsNullOrWhiteSpace(rawPath))
                continue;

            CachedWmoModel? cached = LoadOrGetWmo(archiveCatalog, rawPath, cache, warnings);
            if (cached is null || cached.Groups.Count == 0)
                continue;

            float scale = modf.Scale > 0f && float.IsFinite(modf.Scale) ? modf.Scale : 1f;
            wmos.Add(new Pm4WmoPlacementInput(
                ModelPath: rawPath,
                UniqueId: unchecked((uint)modf.UniqueId),
                Position: modf.Position,
                RotationDegrees: modf.Rotation,
                Scale: scale,
                BoundsMin: cached.BoundsMin,
                BoundsMax: cached.BoundsMax,
                Groups: cached.Groups));
        }

        // Load MDDF M2/MDX doodads using shared cache.
        if (includeM2Hulls)
        {
            for (int i = 0; i < adt.ModelPlacements.Count; i++)
            {
                LkMddfEntry mddf = adt.ModelPlacements[i];
                if ((uint)mddf.NameId >= (uint)adt.ModelNames.Count)
                    continue;

                string rawPath = adt.ModelNames[mddf.NameId];
                if (string.IsNullOrWhiteSpace(rawPath))
                    continue;

                CachedM2Model? cached = LoadOrGetM2(archiveCatalog, rawPath, cache, warnings);
                if (cached is null)
                    continue;

                int rawScale = mddf.Scale > 0f && float.IsFinite(mddf.Scale)
                    ? Pm4AssetGeometryReaders.ToRawScale1024(mddf.Scale)
                    : 1024;

                m2s.Add(new Pm4M2PlacementInput(
                    ModelPath: rawPath,
                    UniqueId: unchecked((uint)mddf.UniqueId),
                    Position: mddf.Position,
                    RotationDegrees: mddf.Rotation,
                    RawScale1024: rawScale,
                    HeaderBoundsMin: cached.HeaderBoundsMin,
                    HeaderBoundsMax: cached.HeaderBoundsMax,
                    CollisionVertices: cached.CollisionVertices,
                    CollisionIndices: cached.CollisionIndices));
            }
        }

        return (terrain, wmos, m2s);
    }

    private static Pm4TerrainTileInput BuildTerrainTileInput(
        LkAdtData adt,
        byte[] rootAdtBytes,
        int tileFileX,
        int tileFileY,
        List<string>? warnings)
    {
        float[,] cornerHeights = new float[OuterVertsPerTileSide, OuterVertsPerTileSide];
        float[,] innerHeights = new float[CellsPerTileSide, CellsPerTileSide];
        byte[] chunkFlags = new byte[TotalChunks];
        ushort[] chunkHoles = new ushort[TotalChunks];
        float[,] liquidHeights = new float[OuterVertsPerTileSide, OuterVertsPerTileSide];
        bool[,] liquidWet = new bool[CellsPerTileSide, CellsPerTileSide];
        bool[] hasGround = new bool[TotalChunks];

        for (int y = 0; y < OuterVertsPerTileSide; y++)
        {
            for (int x = 0; x < OuterVertsPerTileSide; x++)
                liquidHeights[y, x] = float.NaN;
        }

        bool anyMh2o = false;

        // MCNK (IndexX, IndexY) aligns with Pm4TerrainTileInput [y, x]:
        //   IndexX -> ax (along s1 / MPRL.X / world -Y)
        //   IndexY -> ay (along s0 / MPRL.Z / world -X)
        for (int i = 0; i < adt.Chunks.Count; i++)
        {
            LkMcnkData chunk = adt.Chunks[i];
            int cx = chunk.IndexX;
            int cy = chunk.IndexY;
            if ((uint)cx >= ChunksPerSide || (uint)cy >= ChunksPerSide)
            {
                warnings?.Add($"Tile ({tileFileX}, {tileFileY}): MCNK index ({cx}, {cy}) out of range.");
                continue;
            }

            int chunkIdx = (cy * ChunksPerSide) + cx;
            chunkFlags[chunkIdx] = (byte)(chunk.Flags & 0xFF);
            chunkHoles[chunkIdx] = (ushort)(chunk.HoleMask & 0xFFFF);

            if (chunk.Heights.Length >= McvtHeightCount)
            {
                hasGround[chunkIdx] = true;
                float baseH = float.IsFinite(chunk.BaseHeight) ? chunk.BaseHeight : 0f;

                int baseCellY = cy * CellsPerChunkSide;
                int baseCellX = cx * CellsPerChunkSide;

                for (int r = 0; r <= CellsPerChunkSide; r++)
                {
                    int gy = baseCellY + r;
                    int rowStart = r * 17;
                    for (int c = 0; c <= CellsPerChunkSide; c++)
                    {
                        float h = baseH + chunk.Heights[rowStart + c];
                        cornerHeights[gy, baseCellX + c] = float.IsFinite(h) ? h : 0f;
                    }
                }

                for (int r = 0; r < CellsPerChunkSide; r++)
                {
                    int gy = baseCellY + r;
                    int rowStart = (r * 17) + 9;
                    for (int c = 0; c < CellsPerChunkSide; c++)
                    {
                        float h = baseH + chunk.Heights[rowStart + c];
                        innerHeights[gy, baseCellX + c] = float.IsFinite(h) ? h : 0f;
                    }
                }
            }

            if (chunk.LiquidData is { Layers.Count: > 0 } mh2o)
            {
                if (ApplyMh2oChunk(mh2o, cx, cy, liquidHeights, liquidWet))
                    anyMh2o = true;
            }
        }

        // Pre-WotLK fallback: read legacy MCLQ when no MH2O liquid was present.
        if (!anyMh2o)
        {
            IReadOnlyList<Pm4RawMclqCellLiquid> legacyLiquid = Pm4AssetGeometryReaders.ReadLegacyAdtMclq(rootAdtBytes);
            ApplyLegacyMclq(legacyLiquid, liquidHeights, liquidWet);
        }

        return new Pm4TerrainTileInput(
            TileFileX: tileFileX,
            TileFileY: tileFileY,
            CornerHeights: cornerHeights,
            InnerHeights: innerHeights,
            ChunkFlags: chunkFlags,
            ChunkHoles: chunkHoles,
            LiquidHeights: liquidHeights,
            LiquidWet: liquidWet,
            OuterBorderSamples: null,
            HasGround: hasGround);
    }

    private static bool ApplyMh2oChunk(
        AdtLiquidChunk chunkLiquid,
        int chunkX,
        int chunkY,
        float[,] liquidHeights,
        bool[,] liquidWet)
    {
        bool wroteAny = false;
        int baseCellX = chunkX * CellsPerChunkSide;
        int baseCellY = chunkY * CellsPerChunkSide;

        // Per Titi PM4.md#liquid-height: all layers write in order; the last layer stays.
        for (int li = 0; li < chunkLiquid.Layers.Count; li++)
        {
            AdtLiquidLayer layer = chunkLiquid.Layers[li];
            if (layer.Width <= 0 || layer.Height <= 0)
                continue;

            int vertStride = layer.Width + 1;
            for (int ly = 0; ly < layer.Height; ly++)
            {
                for (int lx = 0; lx < layer.Width; lx++)
                {
                    if (!layer.TileExists(lx, ly))
                        continue;

                    int cellX = baseCellX + layer.XOffset + lx;
                    int cellY = baseCellY + layer.YOffset + ly;
                    if ((uint)cellX >= CellsPerTileSide || (uint)cellY >= CellsPerTileSide)
                        continue;

                    liquidWet[cellY, cellX] = true;
                    wroteAny = true;

                    WriteMh2oCorner(layer, vertStride, lx, ly, cellX, cellY, liquidHeights);
                    WriteMh2oCorner(layer, vertStride, lx + 1, ly, cellX + 1, cellY, liquidHeights);
                    WriteMh2oCorner(layer, vertStride, lx, ly + 1, cellX, cellY + 1, liquidHeights);
                    WriteMh2oCorner(layer, vertStride, lx + 1, ly + 1, cellX + 1, cellY + 1, liquidHeights);
                }
            }
        }

        return wroteAny;
    }

    private static void WriteMh2oCorner(
        AdtLiquidLayer layer,
        int vertStride,
        int localVx,
        int localVy,
        int globalVx,
        int globalVy,
        float[,] liquidHeights)
    {
        float height = layer.MinHeight;
        int idx = (localVy * vertStride) + localVx;
        if (layer.Heights is not null && (uint)idx < (uint)layer.Heights.Length && float.IsFinite(layer.Heights[idx]))
            height = layer.Heights[idx];

        if (float.IsFinite(height))
            liquidHeights[globalVy, globalVx] = height;
    }

    private static void ApplyLegacyMclq(
        IReadOnlyList<Pm4RawMclqCellLiquid> legacyLiquid,
        float[,] liquidHeights,
        bool[,] liquidWet)
    {
        for (int i = 0; i < legacyLiquid.Count; i++)
        {
            Pm4RawMclqCellLiquid cell = legacyLiquid[i];
            int cx = cell.ChunkIndex % ChunksPerSide;
            int cy = cell.ChunkIndex / ChunksPerSide;
            if ((uint)cx >= ChunksPerSide || (uint)cy >= ChunksPerSide)
                continue;

            int baseCellX = cx * CellsPerChunkSide;
            int baseCellY = cy * CellsPerChunkSide;
            bool hasHeights = cell.CornerHeights.Length >= 81;
            bool hasFlags = cell.TileFlags.Length >= 64;

            for (int ly = 0; ly < CellsPerChunkSide; ly++)
            {
                for (int lx = 0; lx < CellsPerChunkSide; lx++)
                {
                    if (hasFlags && (cell.TileFlags[(ly * CellsPerChunkSide) + lx] & 0x0F) == 0x0F)
                        continue;

                    int gx = baseCellX + lx;
                    int gy = baseCellY + ly;
                    liquidWet[gy, gx] = true;

                    WriteMclqCorner(cell, hasHeights, lx, ly, gx, gy, liquidHeights);
                    WriteMclqCorner(cell, hasHeights, lx + 1, ly, gx + 1, gy, liquidHeights);
                    WriteMclqCorner(cell, hasHeights, lx, ly + 1, gx, gy + 1, liquidHeights);
                    WriteMclqCorner(cell, hasHeights, lx + 1, ly + 1, gx + 1, gy + 1, liquidHeights);
                }
            }
        }
    }

    private static void WriteMclqCorner(
        Pm4RawMclqCellLiquid cell,
        bool hasHeights,
        int localVx,
        int localVy,
        int globalVx,
        int globalVy,
        float[,] liquidHeights)
    {
        float h = hasHeights
            ? cell.CornerHeights[(localVy * 9) + localVx]
            : cell.BaseHeight;

        if (!float.IsFinite(h))
            h = cell.BaseHeight;

        if (float.IsFinite(h))
            liquidHeights[globalVy, globalVx] = h;
    }

    private static CachedWmoModel? LoadOrGetWmo(
        IArchiveCatalog catalog,
        string rawPath,
        AssetCache cache,
        List<string> warnings)
    {
        string key = NormalizeVirtualPath(rawPath);
        if (cache.Wmos.TryGetValue(key, out CachedWmoModel? cached))
            return cached;

        CachedWmoModel? loaded = null;
        try
        {
            byte[]? rootBytes = TryReadArchiveFile(catalog, key);
            if (rootBytes is { Length: > 0 })
            {
                using MemoryStream rootStream = new(rootBytes, writable: false);
                WmoSummary summary = WmoSummaryReader.Read(rootStream, key);
                int groupCount = summary.GroupInfoCount > 0
                    ? summary.GroupInfoCount
                    : summary.ReportedGroupCount;

                string ext = Path.GetExtension(key);
                string rootStem = ext.Length > 0 ? key[..^ext.Length] : key;
                List<Pm4WmoGroupInput> groups = [];
                Vector3 unionMin = new(float.PositiveInfinity);
                Vector3 unionMax = new(float.NegativeInfinity);

                for (int g = 0; g < groupCount; g++)
                {
                    string groupPath = $"{rootStem}_{g:D3}.wmo";
                    byte[]? groupBytes = TryReadArchiveFile(catalog, groupPath);
                    if (groupBytes is not { Length: > 0 })
                        continue;

                    Pm4RawWmoGroupGeometry? rawGroup = Pm4AssetGeometryReaders.ReadWmoGroupGeometry(groupBytes, g);
                    if (rawGroup is null || rawGroup.Vertices.Length == 0 || rawGroup.Indices.Length < 3)
                        continue;

                    Pm4WmoGroupLiquidInput? liquid = rawGroup.Liquid is { XVerts: >= 2, YVerts: >= 2 } liq
                        ? new Pm4WmoGroupLiquidInput(liq.Origin, liq.XVerts, liq.YVerts, liq.Heights, liq.TileFlags)
                        : null;

                    groups.Add(new Pm4WmoGroupInput(
                        GroupIndex: rawGroup.GroupIndex,
                        Flags: rawGroup.MogpFlags,
                        BoundsMin: rawGroup.BoundsMin,
                        BoundsMax: rawGroup.BoundsMax,
                        Vertices: rawGroup.Vertices,
                        Indices: rawGroup.Indices,
                        FaceFlags: rawGroup.FaceFlags,
                        FaceMaterials: rawGroup.FaceMaterials,
                        Liquid: liquid));

                    unionMin = Vector3.Min(unionMin, rawGroup.BoundsMin);
                    unionMax = Vector3.Max(unionMax, rawGroup.BoundsMax);
                }

                Vector3 boundsMin = IsNonEmptyBounds(summary.BoundsMin, summary.BoundsMax)
                    ? summary.BoundsMin
                    : float.IsFinite(unionMin.X) ? unionMin : Vector3.Zero;
                Vector3 boundsMax = IsNonEmptyBounds(summary.BoundsMin, summary.BoundsMax)
                    ? summary.BoundsMax
                    : float.IsFinite(unionMax.X) ? unionMax : Vector3.Zero;

                loaded = new CachedWmoModel(boundsMin, boundsMax, groups);
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
        {
            warnings.Add($"Failed to load WMO '{key}': {ex.Message}");
        }

        cache.Wmos[key] = loaded;
        return loaded;
    }

    private static CachedM2Model? LoadOrGetM2(
        IArchiveCatalog catalog,
        string rawPath,
        AssetCache cache,
        List<string> warnings)
    {
        string key = NormalizeVirtualPath(rawPath);
        if (cache.M2s.TryGetValue(key, out CachedM2Model? cached))
            return cached;

        CachedM2Model? loaded = null;
        try
        {
            (byte[]? modelBytes, string resolvedPath) = TryReadModelBytes(catalog, key);
            if (modelBytes is { Length: >= 4 })
            {
                uint magic = BinaryPrimitives.ReadUInt32LittleEndian(modelBytes.AsSpan(0, 4));
                if (magic == Md20Magic || magic == 0x3132444Du)
                {
                    Pm4RawM2Collision? m2 = Pm4AssetGeometryReaders.ReadM2Collision(modelBytes, resolvedPath);
                    if (m2 is not null)
                    {
                        loaded = new CachedM2Model(
                            m2.BoundsMin,
                            m2.BoundsMax,
                            m2.Vertices,
                            m2.Indices);
                    }
                    else
                    {
                        uint ver = modelBytes.Length >= 8
                            ? BinaryPrimitives.ReadUInt32LittleEndian(modelBytes.AsSpan(4, 4))
                            : 0u;
                        warnings.Add($"Failed to parse M2 collision/bounds '{key}' (version=0x{ver:X}, len=0x{modelBytes.Length:X}).");
                    }
                }
                else if (magic == MdlxMagic)
                {
                    Pm4RawMdxCollision? mdx = Pm4AssetGeometryReaders.ReadMdxCollision(modelBytes, resolvedPath);
                    if (mdx is not null && mdx.Vertices.Length > 0 && mdx.Indices.Length >= 3)
                    {
                        loaded = new CachedM2Model(
                            mdx.BoundsMin,
                            mdx.BoundsMax,
                            mdx.Vertices,
                            mdx.Indices);
                    }
                }
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
        {
            warnings.Add($"Failed to load M2/MDX '{key}': {ex.Message}");
        }

        cache.M2s[key] = loaded;
        return loaded;
    }

    private static (byte[]? Bytes, string ResolvedPath) TryReadModelBytes(IArchiveCatalog catalog, string normalizedPath)
    {
        // ADT MMDX blocks frequently reference .mdx/.mdl even when the archive stores .m2.
        if (normalizedPath.EndsWith(".mdx", StringComparison.OrdinalIgnoreCase)
            || normalizedPath.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase))
        {
            string m2Candidate = normalizedPath[..^4] + ".m2";
            byte[]? m2Bytes = TryReadArchiveFile(catalog, m2Candidate);
            if (m2Bytes is { Length: > 0 })
                return (m2Bytes, m2Candidate);
        }

        byte[]? bytes = TryReadArchiveFile(catalog, normalizedPath);
        return (bytes, normalizedPath);
    }

    private static byte[]? TryReadArchiveFile(IArchiveCatalog catalog, string normalizedPath)
    {
        string backslashPath = normalizedPath.Replace('/', '\\');
        if (catalog.FileExists(backslashPath))
            return catalog.ReadFile(backslashPath);

        string forwardPath = normalizedPath.Replace('\\', '/');
        if (!string.Equals(forwardPath, backslashPath, StringComparison.Ordinal) && catalog.FileExists(forwardPath))
            return catalog.ReadFile(forwardPath);

        return null;
    }

    private static MprrTerrainGrid ConvertMprrNodesToGrid(IReadOnlyList<Pm4MprrNode16> nodes)
    {
        if (nodes.Count == 0)
            return MprrTerrainGrid.Build([]);

        byte[] buffer = new byte[nodes.Count * Pm4MprrNode16.ByteSize];
        for (int i = 0; i < nodes.Count; i++)
            nodes[i].WriteTo(buffer.AsSpan(i * Pm4MprrNode16.ByteSize, Pm4MprrNode16.ByteSize));

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(buffer);
        return MprrTerrainGrid.Build(blocks);
    }

    private static bool IsNonEmptyBounds(Vector3 min, Vector3 max)
        => float.IsFinite(min.X) && float.IsFinite(min.Y) && float.IsFinite(min.Z)
        && float.IsFinite(max.X) && float.IsFinite(max.Y) && float.IsFinite(max.Z)
        && (max.X > min.X || max.Y > min.Y || max.Z > min.Z);

    private static bool IsSplitCompanionAdt(string path)
    {
        string stem = Path.GetFileNameWithoutExtension(path);
        return stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase)
            || stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase)
            || stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase)
            || stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase)
            || stem.EndsWith("_lod", StringComparison.OrdinalIgnoreCase);
    }

    private static bool TryParseAdtTileCoordinates(string path, out int tileX, out int tileY)
    {
        Match match = AdtTileCoordsRegex().Match(Path.GetFileName(path));
        if (match.Success
            && int.TryParse(match.Groups[1].Value, out tileX)
            && int.TryParse(match.Groups[2].Value, out tileY)
            && (uint)tileX < 64u
            && (uint)tileY < 64u)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static string NormalizeVirtualPath(string path)
        => path.Replace('/', '\\').Trim();

    private static string SanitizeFileStem(string stem)
    {
        if (string.IsNullOrWhiteSpace(stem))
            return string.Empty;

        char[] invalid = Path.GetInvalidFileNameChars();
        char[] chars = stem.Trim().ToCharArray();
        for (int i = 0; i < chars.Length; i++)
        {
            if (Array.IndexOf(invalid, chars[i]) >= 0 || chars[i] == ' ')
                chars[i] = '_';
        }

        return new string(chars);
    }

    [GeneratedRegex(@"_(\d+)_(\d+)\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    private sealed record CachedWmoModel(
        Vector3 BoundsMin,
        Vector3 BoundsMax,
        List<Pm4WmoGroupInput> Groups);

    private sealed record CachedM2Model(
        Vector3 HeaderBoundsMin,
        Vector3 HeaderBoundsMax,
        IReadOnlyList<Vector3> CollisionVertices,
        IReadOnlyList<ushort> CollisionIndices);

    private sealed class AssetCache
    {
        public Dictionary<string, CachedWmoModel?> Wmos { get; } = new(StringComparer.OrdinalIgnoreCase);
        public Dictionary<string, CachedM2Model?> M2s { get; } = new(StringComparer.OrdinalIgnoreCase);
    }
}
