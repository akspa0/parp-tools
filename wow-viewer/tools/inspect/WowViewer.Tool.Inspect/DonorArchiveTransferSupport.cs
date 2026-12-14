using System.Buffers.Binary;
using System.Diagnostics;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 T035/T036: build a complete LK ADT from archive signals. Terrain,
/// base height, MCCV, MCLY/MCAL, placements, texture names and liquid are
/// carried. When the archive has no <c>mcvt</c> for the tile, the PM4/MPRR
/// terrain-recovery lane (315 A3) supplies the terrain and the tile records PM4
/// provenance. The output is validated structurally.
///
/// Two mutually exclusive invocation forms:
/// <list type="bullet">
/// <item><description>single: <c>--tile x_y --out <file.adt></c> (original, unchanged summary shape)</description></item>
/// <item><description>batch: <c>--tiles x_y,x_y,... --out-dir <dir></c> (one batch summary with throughput)</description></item>
/// </list>
/// </summary>
internal static class DonorArchiveTransferSupport
{
    private const float TileWorldSize = 533.33333f;

    private const string SingleUsage =
        "donor-archive-transfer --archive <root> --rev-id <rev> --map <map> --tile x_y --out <file.adt> " +
        "[--pm4 <dir>] [--pm4-map <name>] [--wdl <file.wdl>]";
    private const string BatchUsage =
        "donor-archive-transfer --archive <root> --rev-id <rev> --map <map> --tiles x_y,x_y,... --out-dir <dir> " +
        "[--pm4 <dir>] [--pm4-map <name>] [--wdl <file.wdl>]";
    private const string Usage = SingleUsage + "\n" + BatchUsage + "\n" +
        "The two forms are mutually exclusive: use --tile with --out, or --tiles with --out-dir.";

    internal sealed record TileCoord(int X, int Y);

    internal sealed record TransferOptions(
        string Archive,
        string RevId,
        string Map,
        bool Batch,
        string? Tile,
        string? Output,
        IReadOnlyList<TileCoord> Tiles,
        string? OutDir,
        string? Pm4Directory,
        string? Pm4Map,
        string? WdlPath);

    internal sealed record TileTransferResult(
        string Tile,
        string Output,
        bool Ok,
        int ExitCode,
        string? Error,
        int Bytes,
        int Chunks,
        string TerrainSource,
        bool Mccv,
        bool MclyLayers,
        bool Mcal,
        bool Liquid,
        bool Placements,
        bool TextureNames,
        int ModelNames,
        int WorldModelNames,
        int Mddf,
        int Modf,
        object? Pm4,
        bool Valid,
        IReadOnlyList<string> Issues,
        long ElapsedMs);

    public static int Run(string[] args)
    {
        (TransferOptions? options, string? error) = ParseArguments(args);
        if (options is null)
        {
            Console.Error.WriteLine(error ?? Usage);
            return 2;
        }
        return options.Batch ? RunBatch(options) : RunSingle(options);
    }

    /// <summary>
    /// Pure argument parse shared by both invocation forms. Kept internal so the
    /// batch/CLI contract can be unit-tested without touching an archive.
    /// </summary>
    internal static (TransferOptions? Options, string? Error) ParseArguments(string[] args)
    {
        string? archive = null, revId = null, map = null, tile = null, output = null;
        string? tilesValue = null, outDir = null;
        string? pm4Directory = null, pm4Map = null, wdlPath = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--archive": archive = Next(args, ref i); break;
                case "--rev-id": revId = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile": tile = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--tiles": tilesValue = Next(args, ref i); break;
                case "--out-dir": outDir = Next(args, ref i); break;
                case "--pm4": pm4Directory = Next(args, ref i); break;
                case "--pm4-map": pm4Map = Next(args, ref i); break;
                case "--wdl": wdlPath = Next(args, ref i); break;
                default:
                    return (null, $"donor-archive-transfer: unknown option {args[i]}");
            }
        }

        bool hasSingle = tile is not null || output is not null;
        bool hasBatch = tilesValue is not null || outDir is not null;
        if (hasSingle && hasBatch)
            return (null, "donor-archive-transfer: --tile/--out and --tiles/--out-dir are mutually exclusive; " + Usage);
        if (string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(revId) ||
            string.IsNullOrWhiteSpace(map))
            return (null, Usage);

        if (hasBatch)
        {
            if (string.IsNullOrWhiteSpace(tilesValue) || string.IsNullOrWhiteSpace(outDir))
                return (null, Usage);
            var coords = new List<TileCoord>();
            foreach (string token in tilesValue.Split(','))
            {
                if (!TryParseTile(token.Trim(), out int x, out int y))
                    return (null, "donor-archive-transfer: --tiles entries must be x_y");
                coords.Add(new TileCoord(x, y));
            }
            if (coords.Count == 0)
                return (null, "donor-archive-transfer: --tiles must list at least one tile");
            return (new TransferOptions(archive!, revId!, map!, true, null, null, coords, outDir,
                pm4Directory, pm4Map, wdlPath), null);
        }

        if (string.IsNullOrWhiteSpace(tile) || string.IsNullOrWhiteSpace(output))
            return (null, Usage);
        if (!TryParseTile(tile, out int tileX, out int tileY))
            return (null, "donor-archive-transfer: --tile must be x_y");
        return (new TransferOptions(archive!, revId!, map!, false, tile, output,
            [new TileCoord(tileX, tileY)], null, pm4Directory, pm4Map, wdlPath), null);
    }

    private static bool TryParseTile(string? text, out int x, out int y)
    {
        x = 0;
        y = 0;
        if (string.IsNullOrWhiteSpace(text))
            return false;
        string[] parts = text.Split('_');
        return parts.Length == 2 && int.TryParse(parts[0], out x) && int.TryParse(parts[1], out y);
    }

    private static int RunSingle(TransferOptions options)
    {
        TileCoord coord = options.Tiles[0];
        TileTransferResult result = TransferTile(
            options, options.Tile!, coord.X, coord.Y, options.Output!);
        if (!result.Ok)
        {
            if (result.Error is not null)
                Console.Error.WriteLine(result.Error);
            return result.ExitCode;
        }

        // Keep the original single-tile summary shape and property order exactly.
        var summary = new
        {
            rev_id = options.RevId,
            map = options.Map,
            tile = options.Tile,
            output = options.Output,
            terrain_source = result.TerrainSource,
            bytes = result.Bytes,
            chunks = result.Chunks,
            mccv = result.Mccv,
            mcly_layers = result.MclyLayers,
            mcal = result.Mcal,
            liquid = result.Liquid,
            placements = result.Placements,
            texture_names = result.TextureNames,
            model_names = result.ModelNames,
            world_model_names = result.WorldModelNames,
            mddf = result.Mddf,
            modf = result.Modf,
            pm4 = result.Pm4,
            validation = new
            {
                valid = result.Valid,
                issues = result.Issues,
            },
        };
        Console.WriteLine(JsonSerializer.Serialize(summary));
        return result.Valid ? 0 : 1;
    }

    private static int RunBatch(TransferOptions options)
    {
        var watch = Stopwatch.StartNew();
        var results = new List<TileTransferResult>(options.Tiles.Count);
        foreach (TileCoord coord in options.Tiles)
        {
            string tile = $"{coord.X}_{coord.Y}";
            string output = Path.Combine(options.OutDir!, $"{options.Map}_{coord.X}_{coord.Y}.adt");
            results.Add(TransferTile(options, tile, coord.X, coord.Y, output));
        }
        watch.Stop();
        Console.WriteLine(JsonSerializer.Serialize(
            BuildBatchSummary(options.RevId, options.Map, results, watch.ElapsedMilliseconds)));
        return results.Count > 0 && results.All(r => r.Ok && r.Valid) ? 0 : 1;
    }

    /// <summary>
    /// Pure batch-summary projection. Kept internal so counts, byte totals and
    /// throughput arithmetic can be unit-tested with fixed elapsed time.
    /// </summary>
    internal static object BuildBatchSummary(
        string revId, string map, IReadOnlyList<TileTransferResult> results, long elapsedMs)
    {
        int attempted = results.Count;
        int succeeded = results.Count(r => r.Ok);
        int failed = attempted - succeeded;
        long totalBytes = results.Where(r => r.Ok).Sum(r => (long)r.Bytes);
        double seconds = elapsedMs > 0 ? elapsedMs / 1000.0 : 0.0;
        double tilesPerSecond = seconds > 0 ? attempted / seconds : 0.0;
        double mbPerSecond = seconds > 0 ? (totalBytes / (1024.0 * 1024.0)) / seconds : 0.0;
        var tiles = results.Select(r => new
        {
            tile = r.Tile,
            output = r.Output,
            ok = r.Ok,
            error = r.Error,
            bytes = r.Bytes,
            chunks = r.Chunks,
            terrain_source = r.TerrainSource,
            mccv = r.Mccv,
            mcly_layers = r.MclyLayers,
            mcal = r.Mcal,
            liquid = r.Liquid,
            placements = r.Placements,
            texture_names = r.TextureNames,
            model_names = r.ModelNames,
            world_model_names = r.WorldModelNames,
            mddf = r.Mddf,
            modf = r.Modf,
            pm4 = r.Pm4,
            validation = new { valid = r.Valid, issues = r.Issues },
            elapsed_ms = r.ElapsedMs,
        }).ToArray();
        return new
        {
            rev_id = revId,
            map,
            mode = "batch",
            tiles_attempted = attempted,
            tiles_succeeded = succeeded,
            tiles_failed = failed,
            total_bytes = totalBytes,
            elapsed_ms = elapsedMs,
            tiles_per_second = tilesPerSecond,
            mb_per_second = mbPerSecond,
            tiles,
        };
    }

    private static TileTransferResult Failure(
        string tile, string output, int exitCode, string error, long elapsedMs) =>
        new(tile, output, false, exitCode, error, 0, 0, "archive",
            false, false, false, false, false, false, 0, 0, 0, 0, null, false, [], elapsedMs);

    /// <summary>
    /// The reusable per-tile body: read signals, build the LK ADT, write it,
    /// validate it and collect the summary. Never prints; the caller decides
    /// whether to emit a single-tile or batch summary. Internal so the
    /// whole-tile reconstruction verb can reuse the complete-ADT writer.
    /// </summary>
    internal static TileTransferResult TransferTile(
        TransferOptions options, string tile, int tileX, int tileY, string output,
        float zOffset = 0f)
    {
        var watch = Stopwatch.StartNew();
        string archive = options.Archive, revId = options.RevId, map = options.Map;
        try
        {
            float[]? mcvt = DonorArchiveReader.ReadSignal(archive, revId, map, "mcvt", tileX, tileY, 0) as float[];
            string terrainSource = "archive";
            Pm4TerrainSource? pm4Source = null;
            Pm4AdtExportResult? pm4Export = null;
            LkAdtData? pm4Terrain = null;
            if (mcvt is null)
            {
                if (string.IsNullOrWhiteSpace(options.Pm4Directory))
                {
                    watch.Stop();
                    return Failure(tile, output, 1,
                        "donor-archive-transfer: mcvt is absent for this tile and no --pm4 directory was given",
                        watch.ElapsedMilliseconds);
                }
                pm4Source = ResolvePm4(options.Pm4Directory, options.Pm4Map ?? map, tileX, tileY);
                if (pm4Source is null)
                {
                    watch.Stop();
                    return Failure(tile, output, 1,
                        $"donor-archive-transfer: no PM4 file for {map}_{tileX}_{tileY} under {options.Pm4Directory}",
                        watch.ElapsedMilliseconds);
                }
                string terrainDirectory = Path.Combine(
                    Path.GetDirectoryName(Path.GetFullPath(output))!, "_pm4-terrain");
                pm4Export = new Pm4AdtTerrainExporter().Export(
                    pm4Source.Path, terrainDirectory, map, tileX, tileY, null, options.WdlPath);
                pm4Terrain = LkAdtReader.Read(
                    File.ReadAllBytes(pm4Export.AdtPath), null, null, tileX, tileY);
                terrainSource = "pm4";
            }
            byte[]? mcnr = DonorArchiveReader.ReadSignal(archive, revId, map, "mcnr", tileX, tileY, 0) as byte[];
            byte[]? mcsh = DonorArchiveReader.ReadSignal(archive, revId, map, "mcsh", tileX, tileY, 0) as byte[];
            int[]? flags = DonorArchiveReader.ReadSignal(archive, revId, map, "mcnk_flags_16", tileX, tileY) as int[];
            ushort[]? holes = DonorArchiveReader.ReadSignal(archive, revId, map, "hole_mask_16", tileX, tileY) as ushort[];
            int[]? layers = DonorArchiveReader.ReadSignal(archive, revId, map, "mcly_texture_ids", tileX, tileY) as int[];
            byte[]? mccv = DonorArchiveReader.ReadSignal(archive, revId, map, "mccv_rgb", tileX, tileY) as byte[];
            float[]? alpha = DonorArchiveReader.ReadSignal(archive, revId, map, "alpha_256", tileX, tileY) as float[];
            DonorRaggedPayload? mtex = DonorArchiveReader.ReadRagged(archive, revId, map, "mtex_texture_paths", tileX, tileY);
            DonorRaggedPayload? mmdx = DonorArchiveReader.ReadRagged(archive, revId, map, "mmdx", tileX, tileY);
            DonorRaggedPayload? mwmo = DonorArchiveReader.ReadRagged(archive, revId, map, "mwmo", tileX, tileY);
            DonorRaggedPayload? mddf = DonorArchiveReader.ReadRagged(archive, revId, map, "mddf", tileX, tileY);
            DonorRaggedPayload? modf = DonorArchiveReader.ReadRagged(archive, revId, map, "modf", tileX, tileY);

            List<string> textureNames = ParseStringRows(mtex);
            List<string> modelNames = ParseStringRows(mmdx);
            List<string> worldModelNames = ParseStringRows(mwmo);
            List<LkMddfEntry> modelPlacements = ParseMddf(mddf);
            List<LkModfEntry> worldModelPlacements = ParseModf(modf);

            var pm4Chunks = pm4Terrain?.Chunks.ToDictionary(c => (c.IndexY * 16) + c.IndexX);
            var chunks = new List<LkMcnkData>(256);
            bool anyAlpha = false;
            for (int index = 0; index < 256; index++)
            {
                int row = index / 16, col = index % 16;
                float[] heights;
                byte[] normals;
                float baseHeight;
                if (pm4Chunks is not null && pm4Chunks.TryGetValue(index, out LkMcnkData? pm4Chunk))
                {
                    heights = pm4Chunk.Heights;
                    normals = pm4Chunk.Normals;
                    baseHeight = pm4Chunk.BaseHeight + zOffset;
                }
                else
                {
                    heights = ReadChunk<float>(archive, revId, map, "mcvt", tileX, tileY, index) ?? new float[145];
                    normals = ReadChunk<byte>(archive, revId, map, "mcnr", tileX, tileY, index) ?? [];
                    float[]? baseSignal = ReadChunk<float>(archive, revId, map, "base_height", tileX, tileY, index);
                    baseHeight = (baseSignal is { Length: > 0 } ? baseSignal[0] : 0f) + zOffset;
                }
                // A zero MCNR is not a unit normal and fails the A2 gate. When the
                // archive has no normals, write the neutral up-normal instead.
                if (normals.Length != 448)
                    normals = NeutralNormals();
                byte[] shadow = ReadChunk<byte>(archive, revId, map, "mcsh", tileX, tileY, index) ?? [];
                byte[]? liquidPresent = ReadChunk<byte>(archive, revId, map, "liquid_present", tileX, tileY, index);
                float[]? liquidHeight = ReadChunk<float>(archive, revId, map, "liquid_height", tileX, tileY, index);
                byte[]? liquidType = ReadChunk<byte>(archive, revId, map, "liquid_type_256", tileX, tileY, index);
                AdtLiquidChunk? liquid = BuildLiquid(index, liquidPresent, liquidHeight, liquidType);
                var textureIds = new List<uint>();
                var layerSlots = new List<int>();
                if (layers is { Length: >= 1024 })
                {
                    for (int layer = 0; layer < 4; layer++)
                    {
                        int textureId = layers[(index * 4) + layer];
                        if (textureId != 0)
                        {
                            textureIds.Add(unchecked((uint)textureId));
                            layerSlots.Add(layer);
                        }
                    }
                }
                (IReadOnlyList<LkMclyEntry> chunkLayers, byte[]? chunkAlpha) =
                    LkAdtAlphaEncoder.BuildLayers(textureIds, layerSlots, alpha, row, col);
                anyAlpha |= chunkAlpha is { Length: > 0 };
                chunks.Add(new LkMcnkData
                {
                    IndexX = col,
                    IndexY = row,
                    Flags = flags is { Length: >= 256 } ? flags[index] : 0,
                    AreaId = -1,
                    NLayers = chunkLayers.Count,
                    HoleMask = holes is { Length: >= 256 } ? holes[index] : 0,
                    BaseHeight = baseHeight,
                    Heights = heights,
                    Normals = normals,
                    ShadowMap = shadow.Length == 512 ? shadow : null,
                    AlphaMapData = chunkAlpha,
                    AlphaMapSize = chunkAlpha?.Length ?? 0,
                    Layers = chunkLayers,
                    LiquidData = liquid,
                    MccvColors = mccv is not null ? SliceMccv(mccv, row, col) : null,
                    // MCNK posX/posY are the chunk's own world position: the tile
                    // origin minus the chunk's row/column offset (measured on a real
                    // 3.3.5 Kalimdor ADT).
                    PosX = ((32 - tileY) * TileWorldSize) - (row * (TileWorldSize / 16f)),
                    PosY = ((32 - tileX) * TileWorldSize) - (col * (TileWorldSize / 16f)),
                    PosZ = baseHeight,
                });
            }

            var adt = new LkAdtData
            {
                MapName = map,
                TileX = tileX,
                TileY = tileY,
                TextureNames = textureNames,
                ModelNames = modelNames,
                WorldModelNames = worldModelNames,
                ModelPlacements = modelPlacements,
                WorldModelPlacements = worldModelPlacements,
                Chunks = chunks,
            };
            byte[] outputBytes = LkAdtWriter.Build(adt);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
            File.WriteAllBytes(output, outputBytes);

            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                outputBytes, outputBytes, $"{map}_{tileX}_{tileY}");
            object? pm4Block = pm4Source is null
                ? null
                : new
                {
                    source_path = pm4Source.RelativePath,
                    source_sha256 = pm4Source.Sha256,
                    decode_status = "decoded",
                    mprr_rows = pm4Source.MprrRows,
                    mprl_rows = pm4Source.MprlRows,
                    terrain_adt = pm4Export is null ? null : Path.GetFileName(pm4Export.AdtPath),
                };
            if (pm4Source is not null)
            {
                var provenance = new
                {
                    rev_id = revId,
                    map,
                    tile_x = tileX,
                    tile_y = tileY,
                    source_path = pm4Source.RelativePath,
                    source_sha256 = pm4Source.Sha256,
                    decode_status = "decoded",
                    mprr_rows = pm4Source.MprrRows,
                    mprl_rows = pm4Source.MprlRows,
                    notes = pm4Export is null
                        ? "terrain_source=pm4"
                        : $"terrain_source=pm4; adt={Path.GetFileName(pm4Export.AdtPath)}",
                };
                File.WriteAllText(
                    output + ".pm4-provenance.json",
                    JsonSerializer.Serialize(provenance, new JsonSerializerOptions { WriteIndented = true }));
            }
            watch.Stop();
            return new TileTransferResult(
                tile, output, true, 0, null, outputBytes.Length, chunks.Count, terrainSource,
                mccv is not null, layers is not null, anyAlpha,
                chunks.Any(c => c.LiquidData is not null),
                modelPlacements.Count > 0 || worldModelPlacements.Count > 0,
                textureNames.Count > 0, modelNames.Count, worldModelNames.Count,
                modelPlacements.Count, worldModelPlacements.Count, pm4Block,
                validation.Valid, validation.Violations, watch.ElapsedMilliseconds);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            watch.Stop();
            return Failure(tile, output, 2, $"donor-archive-transfer: {e.Message}", watch.ElapsedMilliseconds);
        }
    }

    private static T[]? ReadChunk<T>(
        string archive, string revId, string map, string kind,
        int tileX, int tileY, int chunk) where T : struct
    {
        return DonorArchiveReader.ReadChunkSignal(archive, revId, map, kind, tileX, tileY, chunk) as T[];
    }

    /// <summary>145 up-normals (0,0,127) plus the 13-byte MCNR padding.</summary>
    private static byte[] NeutralNormals()
    {
        var normals = new byte[448];
        for (int i = 0; i < 145; i++)
            normals[(i * 3) + 2] = 127;
        return normals;
    }

    /// <summary>
    /// T036: locate the PM4 file for one tile and capture its provenance. The
    /// directory is scanned by parsed tile coordinates so any map-name prefix works.
    /// </summary>
    private static Pm4TerrainSource? ResolvePm4(string directory, string mapName, int tileX, int tileY)
    {
        if (!Directory.Exists(directory))
            return null;

        string? match = null;
        foreach (string candidate in Directory
            .EnumerateFiles(directory, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName, StringComparer.Ordinal))
        {
            if (Pm4CoordinateService.TryParseTileCoordinates(candidate, out int x, out int y) &&
                x == tileX && y == tileY)
            {
                match = candidate;
                break;
            }
        }
        if (match is null)
        {
            string direct = Path.Combine(directory, $"{mapName}_{tileX}_{tileY}.pm4");
            if (File.Exists(direct))
                match = direct;
        }
        if (match is null)
            return null;

        byte[] bytes = File.ReadAllBytes(match);
        string sha = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
        int mprrRows = 0, mprlRows = 0;
        try
        {
            var known = Pm4ResearchReader.ReadFile(match).KnownChunks;
            mprrRows = known.Mprr.Count;
            mprlRows = known.Mprl.Count;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            // A PM4 that cannot be decoded still records provenance with zero rows;
            // the terrain exporter will fail closed on the same file.
        }
        return new Pm4TerrainSource(match, Path.GetFileName(match), sha, mprrRows, mprlRows);
    }

    private sealed record Pm4TerrainSource(
        string Path, string RelativePath, string Sha256, int MprrRows, int MprlRows);

    private static byte[] SliceMccv(byte[] grid, int chunkRow, int chunkCol)
    {
        const int size = 257;
        var values = new byte[145 * 4];
        int vertex = 0;
        for (int row = 0; row < 9; row++)
        {
            for (int col = 0; col < 9; col++)
            {
                int source = (((chunkRow * 16) + (row * 2)) * size + ((chunkCol * 16) + (col * 2))) * 3;
                WriteBgra(values, vertex++, grid, source);
            }
            if (row < 8)
            {
                for (int col = 0; col < 8; col++)
                {
                    int source = (((chunkRow * 16) + (row * 2) + 1) * size + ((chunkCol * 16) + (col * 2) + 1)) * 3;
                    WriteBgra(values, vertex++, grid, source);
                }
            }
        }
        return values;
    }

    private static void WriteBgra(byte[] target, int vertex, byte[] grid, int source)
    {
        int offset = vertex * 4;
        target[offset] = grid[source + 2];
        target[offset + 1] = grid[source + 1];
        target[offset + 2] = grid[source];
        target[offset + 3] = 255;
    }

    private static AdtLiquidChunk? BuildLiquid(
        int chunkIndex, byte[]? present, float[]? heights, byte[]? types)
    {
        if (present is not { Length: >= 81 })
            return null;
        bool any = false;
        float min = float.MaxValue, max = float.MinValue;
        for (int i = 0; i < 81; i++)
        {
            if (present[i] == 0)
                continue;
            any = true;
            float value = heights is { Length: >= 81 } && !float.IsNaN(heights[i])
                ? heights[i]
                : 0f;
            min = MathF.Min(min, value);
            max = MathF.Max(max, value);
        }
        if (!any)
            return null;

        var layerHeights = new float[81];
        for (int i = 0; i < 81; i++)
            layerHeights[i] = heights is { Length: >= 81 } && !float.IsNaN(heights[i])
                ? heights[i]
                : min;
        ushort type = types is { Length: >= 81 } ? types[0] : (ushort)0;
        var layer = new AdtLiquidLayer(
            type, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth,
            min, max, 0, 0, 8, 8, null, layerHeights, null, null);
        return new AdtLiquidChunk(chunkIndex, null, null, [layer]);
    }

    internal static List<string> ParseStringRows(DonorRaggedPayload? payload)
    {
        var result = new List<string>();
        if (payload is null || payload.RowBytes != 0)
            return result;
        byte[] rows = payload.Rows;
        int offset = 0;
        for (int i = 0; i < payload.RowCount; i++)
        {
            if (offset + 4 > rows.Length)
                break;
            int length = BinaryPrimitives.ReadInt32LittleEndian(rows.AsSpan(offset, 4));
            offset += 4;
            if (length < 0 || offset + length > rows.Length)
                break;
            result.Add(Encoding.UTF8.GetString(rows, offset, length));
            offset += length;
        }
        return result;
    }

    internal static List<LkMddfEntry> ParseMddf(DonorRaggedPayload? payload)
    {
        var result = new List<LkMddfEntry>();
        if (payload is null || payload.RowBytes != 36)
            return result;
        byte[] rows = payload.Rows;
        for (int i = 0; i < payload.RowCount; i++)
        {
            int off = i * 36;
            if (off + 36 > rows.Length)
                break;
            int nameId = BinaryPrimitives.ReadInt32LittleEndian(rows.AsSpan(off, 4));
            int uniqueId = BinaryPrimitives.ReadInt32LittleEndian(rows.AsSpan(off + 4, 4));
            float rawX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 8, 4));
            float rawZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 12, 4));
            float rawY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 16, 4));
            float rotX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 20, 4));
            float rotZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 24, 4));
            float rotY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 28, 4));
            ushort scale = BinaryPrimitives.ReadUInt16LittleEndian(rows.AsSpan(off + 32, 2));
            result.Add(new LkMddfEntry(nameId, uniqueId,
                new Vector3(17066.666f - rawY, 17066.666f - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                scale / 1024f));
        }
        return result;
    }

    internal static List<LkModfEntry> ParseModf(DonorRaggedPayload? payload)
    {
        var result = new List<LkModfEntry>();
        if (payload is null || payload.RowBytes != 64)
            return result;
        byte[] rows = payload.Rows;
        for (int i = 0; i < payload.RowCount; i++)
        {
            int off = i * 64;
            if (off + 64 > rows.Length)
                break;
            int nameId = BinaryPrimitives.ReadInt32LittleEndian(rows.AsSpan(off, 4));
            int uniqueId = BinaryPrimitives.ReadInt32LittleEndian(rows.AsSpan(off + 4, 4));
            float rawX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 8, 4));
            float rawZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 12, 4));
            float rawY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 16, 4));
            float rotX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 20, 4));
            float rotZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 24, 4));
            float rotY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 28, 4));
            float bbMinX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 32, 4));
            float bbMinZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 36, 4));
            float bbMinY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 40, 4));
            float bbMaxX = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 44, 4));
            float bbMaxZ = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 48, 4));
            float bbMaxY = BinaryPrimitives.ReadSingleLittleEndian(rows.AsSpan(off + 52, 4));
            ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(rows.AsSpan(off + 56, 2));
            ushort doodadSet = BinaryPrimitives.ReadUInt16LittleEndian(rows.AsSpan(off + 58, 2));
            ushort nameSet = BinaryPrimitives.ReadUInt16LittleEndian(rows.AsSpan(off + 60, 2));
            ushort scale = BinaryPrimitives.ReadUInt16LittleEndian(rows.AsSpan(off + 62, 2));
            result.Add(new LkModfEntry(nameId, uniqueId,
                new Vector3(17066.666f - rawY, 17066.666f - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                new Vector3(17066.666f - bbMaxY, 17066.666f - bbMaxX, bbMinZ),
                new Vector3(17066.666f - bbMinY, 17066.666f - bbMinX, bbMaxZ),
                flags, doodadSet, nameSet, scale / 1024f));
        }
        return result;
    }

    private static string? Next(string[] args, ref int index) =>
        index + 1 < args.Length ? args[++index] : null;
}
