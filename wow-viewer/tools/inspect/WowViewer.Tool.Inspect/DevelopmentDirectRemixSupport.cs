using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 321 T012 (US3): the direct client → output path for the remix.
/// <para>
/// A bounded plan (<c>contracts/direct-remix-plan.md</c>) names one or many donor tiles in a
/// client MPQ and native PAINT1 dumps. Every fine datum written to the output ADT comes from one
/// of those two inputs: terrain (MCVT/MCNR/MSH/MCCV/MH2O/flags/hole mask) is read from the donor
/// ADT bytes through <see cref="MpqArchiveCatalog"/>, and paint (MCLY layer stack + native 64×64
/// MCAL alpha) is read from the PAINT1 dump. No coarse index, no downsampled alpha field and no
/// archive root is consulted — the command accepts only <c>--plan</c> and <c>--out</c>.
/// </para>
/// <para>
/// Output shape mirrors <see cref="DevelopmentChunkStitchSupport"/>: a byte-preserving LK ADT
/// per target tile, one WDT/WDL pair declaring every written tile and a per-chunk
/// <c>manifest.parquet</c> with one tile row plus 256 chunk rows per tile. The proven stitch path
/// is deliberately left untouched.
/// </para>
/// </summary>
internal static class DevelopmentDirectRemixSupport
{
    private const string PlanSpec = "321-epic-native-client-signal-path";
    private const int ChunksPerTile = 256;
    private const int AlphaMapBytes = 4096;
    private const int McvtValues = 145;
    private const int McnrBytes = 448;
    private const uint UseAlphaMapFlag = 0x100;
    private const float TileWorldSize = 533.33333f;

    private static readonly byte[] PaintMagic = "PAINT1"u8.ToArray();

    private static readonly HashSet<string> HoleReasons = new(StringComparer.Ordinal)
    { "no_candidate", "below_gate", "contested_unresolved" };

    private const string Usage =
        "development-direct-remix --plan <direct-remix-plan.json> --out <out dir>";

    // -- plan model -------------------------------------------------------------

    internal sealed record NativeSource(
        string Build, string Map, int TileX, int TileY, int ChunkX, int ChunkY);

    internal sealed record DirectChunk(string Verdict, NativeSource? Source, string? HoleReason);

    internal sealed record DirectDonor(string Map, int TileX, int TileY);

    /// <summary>One target tile: its grid coordinate, donor tile and 256 chunk decisions.</summary>
    internal sealed record DirectTile(
        int TileX, int TileY, DirectDonor Donor, IReadOnlyList<DirectChunk> Chunks, int Sourced, int Holes);

    /// <summary>
    /// A plan may carry many tiles. Shared fields (map name, client roots, build, paint dir) live
    /// at the top level; per-tile fields live in <see cref="Tiles"/>. The convenience members below
    /// expose the first tile so legacy single-tile callers keep working.
    /// </summary>
    internal sealed record DirectRemixPlan(
        string MapName, string[] ClientRoots, string Build, string PaintDir,
        IReadOnlyList<DirectTile> Tiles, bool MultiTile)
    {
        public int TileX => Tiles[0].TileX;
        public int TileY => Tiles[0].TileY;
        public DirectDonor Donor => Tiles[0].Donor;
        public IReadOnlyList<DirectChunk> Chunks => Tiles[0].Chunks;
        public int Sourced => Tiles[0].Sourced;
        public int Holes => Tiles[0].Holes;
    }

    internal sealed record DirectResult(
        int TileX, int TileY, string Status, string? Error, int Bytes, string Sha256,
        bool Valid, IReadOnlyList<string> Issues);

    // -- entry point ------------------------------------------------------------

    public static int Run(string[] args)
    {
        (string? planPath, string? outDir, string? error) = ParseArguments(args);
        if (planPath is null || outDir is null)
        {
            Console.Error.WriteLine(error ?? Usage);
            return 2;
        }

        try
        {
            DirectRemixPlan plan = LoadPlan(File.ReadAllText(planPath));
            return Assemble(plan, outDir);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-direct-remix: {e.Message}");
            return 2;
        }
    }

    internal static (string? Plan, string? Out, string? Error) ParseArguments(string[] args)
    {
        string? plan = null, outDir = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--plan": plan = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                default: return (null, null, $"development-direct-remix: unknown option {args[i]}");
            }
        }

        if (string.IsNullOrWhiteSpace(plan) || string.IsNullOrWhiteSpace(outDir))
            return (null, null, Usage);
        return (plan, outDir, null);
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;

    // -- strict plan contract ---------------------------------------------------

    private static readonly HashSet<string> MultiRootKeys = new(StringComparer.Ordinal)
    { "spec", "map_name", "client_root", "build", "paint_dir", "tiles" };
    private static readonly HashSet<string> SingleRootKeys = new(StringComparer.Ordinal)
    { "spec", "map_name", "tile_x", "tile_y", "client_root", "build", "donor", "paint_dir", "chunks", "coverage" };
    private static readonly HashSet<string> TileKeys = new(StringComparer.Ordinal)
    { "tile_x", "tile_y", "donor", "chunks", "coverage" };
    private static readonly HashSet<string> DonorKeys = new(StringComparer.Ordinal)
    { "map", "tile_x", "tile_y" };
    private static readonly HashSet<string> ChunkKeys = new(StringComparer.Ordinal)
    { "verdict", "source", "hole_reason" };
    private static readonly HashSet<string> SourceKeys = new(StringComparer.Ordinal)
    { "build", "map", "tile_x", "tile_y", "chunk_x", "chunk_y" };
    private static readonly HashSet<string> CoverageKeys = new(StringComparer.Ordinal)
    { "sourced", "holes" };

    internal static DirectRemixPlan LoadPlan(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        bool multi = root.ValueKind == JsonValueKind.Object && root.TryGetProperty("tiles", out _);
        RequireObjectShape(root, "plan", multi ? MultiRootKeys : SingleRootKeys);
        RequireString(root, "spec", PlanSpec, "plan");
        string mapName = RequireNonEmpty(root, "map_name", "plan");
        string clientRoot = RequireNonEmpty(root, "client_root", "plan");
        string build = RequireNonEmpty(root, "build", "plan");
        string paintDir = RequireNonEmpty(root, "paint_dir", "plan");

        var tiles = new List<DirectTile>();
        if (multi)
        {
            JsonElement tilesElement = RequireArray(root, "tiles", "plan");
            if (tilesElement.GetArrayLength() == 0)
                throw new InvalidDataException("plan.tiles must name at least one tile");
            foreach (JsonElement tileElement in tilesElement.EnumerateArray())
            {
                RequireObjectShape(tileElement, "tile", TileKeys);
                int tileX = RequireInt(tileElement, "tile_x", "tile");
                int tileY = RequireInt(tileElement, "tile_y", "tile");
                DirectDonor donor = ParseDonor(tileElement, "tile");
                (IReadOnlyList<DirectChunk> chunks, int sourced, int holes) =
                    ParseChunks(tileElement, "tile", build, donor);
                tiles.Add(new DirectTile(tileX, tileY, donor, chunks, sourced, holes));
            }
        }
        else
        {
            int tileX = RequireInt(root, "tile_x", "plan");
            int tileY = RequireInt(root, "tile_y", "plan");
            DirectDonor donor = ParseDonor(root, "plan");
            (IReadOnlyList<DirectChunk> chunks, int sourced, int holes) =
                ParseChunks(root, "plan", build, donor);
            tiles.Add(new DirectTile(tileX, tileY, donor, chunks, sourced, holes));
        }

        string[] roots = clientRoot.Split(
            ',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (roots.Length == 0)
            throw new InvalidDataException("plan.client_root must name at least one client root");
        return new DirectRemixPlan(mapName, roots, build, paintDir, tiles, multi);
    }

    private static DirectDonor ParseDonor(JsonElement owner, string context)
    {
        JsonElement donorElement = RequireObject(owner, "donor", DonorKeys, context);
        return new DirectDonor(
            RequireNonEmpty(donorElement, "map", "donor"),
            RequireInt(donorElement, "tile_x", "donor"),
            RequireInt(donorElement, "tile_y", "donor"));
    }

    private static (IReadOnlyList<DirectChunk> Chunks, int Sourced, int Holes) ParseChunks(
        JsonElement owner, string context, string build, DirectDonor donor)
    {
        JsonElement coverage = RequireObject(owner, "coverage", CoverageKeys, $"{context}.coverage");
        int sourced = RequireInt(coverage, "sourced", "coverage");
        int holes = RequireInt(coverage, "holes", "coverage");
        if (sourced + holes != ChunksPerTile)
            throw new InvalidDataException("plan.coverage must partition 256 chunks");

        var chunks = new List<DirectChunk>(ChunksPerTile);
        JsonElement chunksElement = RequireArray(owner, "chunks", context);
        foreach (JsonElement chunkElement in chunksElement.EnumerateArray())
        {
            RequireObjectShape(chunkElement, "chunk", ChunkKeys);
            string verdict = RequireNonEmpty(chunkElement, "verdict", "chunk");
            NativeSource? source = null;
            string? holeReason = null;
            if (verdict == "sourced")
            {
                JsonElement sourceElement = RequireObject(chunkElement, "source", SourceKeys, "chunk.source");
                source = new NativeSource(
                    RequireNonEmpty(sourceElement, "build", "source"),
                    RequireNonEmpty(sourceElement, "map", "source"),
                    RequireInt(sourceElement, "tile_x", "source"),
                    RequireInt(sourceElement, "tile_y", "source"),
                    RequireInt(sourceElement, "chunk_x", "source"),
                    RequireInt(sourceElement, "chunk_y", "source"));
                if (source.Build != build || source.Map != donor.Map ||
                    source.TileX != donor.TileX || source.TileY != donor.TileY)
                    throw new InvalidDataException(
                        "chunk.source must name the plan-level build/map/tile (one bounded donor tile)");
                if ((uint)source.ChunkX >= 16u || (uint)source.ChunkY >= 16u)
                    throw new InvalidDataException("chunk.source chunk coordinates must be in 0..15");
            }
            else if (verdict == "hole")
            {
                holeReason = RequireNonEmpty(chunkElement, "hole_reason", "chunk");
                if (!HoleReasons.Contains(holeReason))
                    throw new InvalidDataException($"unknown hole_reason {holeReason}");
            }
            else
            {
                throw new InvalidDataException($"unknown chunk verdict {verdict}");
            }

            chunks.Add(new DirectChunk(verdict, source, holeReason));
        }

        if (chunks.Count != ChunksPerTile)
            throw new InvalidDataException($"plan needs 256 chunk entries, got {chunks.Count}");
        if (chunks.Count(c => c.Verdict == "sourced") != sourced ||
            chunks.Count(c => c.Verdict == "hole") != holes)
            throw new InvalidDataException("plan.coverage disagrees with the chunk entries");

        return (chunks, sourced, holes);
    }

    private static void RequireObjectShape(JsonElement element, string context, HashSet<string> allowed)
    {
        if (element.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException($"{context} must be an object");
        foreach (JsonProperty property in element.EnumerateObject())
            if (!allowed.Contains(property.Name))
                throw new InvalidDataException($"{context}: unknown field {property.Name}");
    }

    private static JsonElement RequireObject(JsonElement element, string name, HashSet<string> allowed, string context)
    {
        if (!element.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException($"{context}.{name} must be an object");
        foreach (JsonProperty property in value.EnumerateObject())
            if (!allowed.Contains(property.Name))
                throw new InvalidDataException($"{context}.{name}: unknown field {property.Name}");
        return value;
    }

    private static JsonElement RequireArray(JsonElement element, string name, string context)
    {
        if (!element.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"{context}.{name} must be an array");
        return value;
    }

    private static string RequireString(JsonElement element, string name, string expected, string context)
    {
        string value = RequireNonEmpty(element, name, context);
        if (value != expected)
            throw new InvalidDataException($"{context}.{name} must be '{expected}', got '{value}'");
        return value;
    }

    private static string RequireNonEmpty(JsonElement element, string name, string context)
    {
        if (!element.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.String)
            throw new InvalidDataException($"{context}.{name} must be a string");
        string text = value.GetString()!;
        if (text.Length == 0)
            throw new InvalidDataException($"{context}.{name} must not be empty");
        return text;
    }

    private static int RequireInt(JsonElement element, string name, string context)
    {
        if (!element.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number)
            throw new InvalidDataException($"{context}.{name} must be a number");
        return value.GetInt32();
    }

    // -- assembly ---------------------------------------------------------------

    private static int Assemble(DirectRemixPlan plan, string outDir)
    {
        string adtDir = Path.Combine(outDir, "World", "Maps", plan.MapName);
        Directory.CreateDirectory(adtDir);

        var catalogs = new List<IArchiveCatalog>();
        try
        {
            foreach (string root in plan.ClientRoots)
            {
                var catalog = new MpqArchiveCatalog();
                catalog.LoadArchives([root]);
                catalogs.Add(catalog);
            }

            var written = new List<(DirectTile Tile, DirectResult Result)>();
            var skips = new List<string>();
            var manifestRows = new List<RemixStitchManifest.ManifestRow>(
                plan.Tiles.Count * (ChunksPerTile + 1));
            var placedTiles = new HashSet<(int, int)>();
            var wdlTiles = new List<WdlHeightTile>(plan.Tiles.Count);
            bool hasMccv = false, hasBigAlpha = false;

            foreach (DirectTile tile in plan.Tiles)
            {
                byte[]? donorBytes = ReadDonorAdt(catalogs, tile.Donor);
                if (donorBytes is null)
                {
                    string skip = $"donor-adt-missing {tile.Donor.Map}_{tile.Donor.TileX}_{tile.Donor.TileY}";
                    if (!plan.MultiTile)
                    {
                        Console.Error.WriteLine($"development-direct-remix: {skip} in the configured clients");
                        return 2;
                    }
                    skips.Add(skip);
                    continue;
                }

                string paintPath = Path.Combine(
                    plan.PaintDir, $"{tile.Donor.Map}_{tile.Donor.TileX}_{tile.Donor.TileY}_paint.bin");
                if (!File.Exists(paintPath))
                {
                    string skip = $"native-paint-missing {paintPath}";
                    if (!plan.MultiTile)
                    {
                        Console.Error.WriteLine($"development-direct-remix: {skip}");
                        return 2;
                    }
                    skips.Add(skip);
                    continue;
                }

                NativePaintDump paint = NativePaintDump.Read(paintPath);
                LkAdtData donorAdt = LkAdtReader.Read(
                    donorBytes, null, null, tile.Donor.TileX, tile.Donor.TileY);
                var donorBySlot = donorAdt.Chunks
                    .Where(c => (uint)c.IndexX < 16u && (uint)c.IndexY < 16u)
                    .ToDictionary(c => (c.IndexY * 16) + c.IndexX);

                DirectResult result = WriteTile(plan, tile, donorAdt, donorBySlot, paint, adtDir);
                if (result.Status != "written")
                {
                    string skip = $"{result.Status} {tile.TileX}_{tile.TileY}: {result.Error}";
                    if (!plan.MultiTile)
                    {
                        Console.Error.WriteLine($"development-direct-remix: {skip}");
                        return 2;
                    }
                    skips.Add(skip);
                    continue;
                }

                written.Add((tile, result));

                // WDT/WDL synthesis mirrors DevelopmentChunkStitchSupport: only written tiles are placed.
                string adtPath = Path.Combine(adtDir, $"{plan.MapName}_{tile.TileX}_{tile.TileY}.adt");
                byte[] bytes = File.ReadAllBytes(adtPath);
                LkAdtData outputAdt = LkAdtReader.Read(bytes, null, null, tile.TileX, tile.TileY);
                hasMccv |= outputAdt.Chunks.Any(c => c.MccvColors is not null);
                hasBigAlpha |= outputAdt.Chunks.Any(c => c.AlphaMapSize >= AlphaMapBytes);
                placedTiles.Add((tile.TileX, tile.TileY));
                wdlTiles.Add(WdlWriter.ExtractTileHeightsFromLk(outputAdt));
                manifestRows.AddRange(BuildManifestRows(plan, tile, result.Sha256));
            }

            File.WriteAllBytes(
                Path.Combine(outDir, $"{plan.MapName}.wdt"),
                LkWdtWriter.Build(placedTiles, new LkWdtWriteOptions
                {
                    HasMccv = hasMccv, HasBigAlpha = hasBigAlpha,
                }));
            File.WriteAllBytes(
                Path.Combine(outDir, $"{plan.MapName}.wdl"),
                WdlWriter.Build(wdlTiles));
            string manifestPath = Path.Combine(outDir, "manifest.parquet");
            RemixStitchManifest.Write(manifestPath, manifestRows);

            int validationFailures = written.Count(w => !w.Result.Valid);
            var summary = new
            {
                verb = "development-direct-remix",
                map_name = plan.MapName,
                plan_tiles = plan.Tiles.Count,
                tiles_written = written.Count,
                skips,
                donor_build = plan.Build,
                fine_source = "client-mpq+native-paint",
                coarse_index_reads = 0,
                chunks_sourced = plan.Tiles.Sum(t => t.Sourced),
                chunks_hole = plan.Tiles.Sum(t => t.Holes),
                wdt_tiles = placedTiles.Count,
                adt_valid = validationFailures == 0,
                validation_failures = validationFailures,
                wdt = $"{plan.MapName}.wdt",
                wdl = $"{plan.MapName}.wdl",
                manifest = manifestPath,
            };
            Console.WriteLine(JsonSerializer.Serialize(summary));
            return validationFailures == 0 && skips.Count == 0 ? 0 : 1;
        }
        finally
        {
            foreach (IArchiveCatalog catalog in catalogs)
                catalog.Dispose();
        }
    }

    private static byte[]? ReadDonorAdt(IReadOnlyList<IArchiveCatalog> catalogs, DirectDonor donor)
    {
        string[] candidates =
        [
            $"World\\Maps\\{donor.Map}\\{donor.Map}_{donor.TileX}_{donor.TileY}.adt",
            $"World\\Maps\\{donor.Map}\\{donor.Map}_{donor.TileY}_{donor.TileX}.adt",
        ];
        foreach (IArchiveCatalog catalog in catalogs)
        {
            foreach (string candidate in candidates)
            {
                byte[]? bytes = catalog.ReadFile(candidate);
                if (bytes is { Length: > 0 })
                    return bytes;
            }
        }

        return null;
    }

    private static DirectResult WriteTile(
        DirectRemixPlan plan, DirectTile tile, LkAdtData donorAdt,
        IReadOnlyDictionary<int, LkMcnkData> donorBySlot, NativePaintDump paint, string adtDir)
    {
        string output = Path.Combine(adtDir, $"{plan.MapName}_{tile.TileX}_{tile.TileY}.adt");
        try
        {
            var chunks = new List<LkMcnkData>(ChunksPerTile);
            for (int index = 0; index < ChunksPerTile; index++)
            {
                int cx = index % 16, cy = index / 16;
                DirectChunk entry = tile.Chunks[index];
                if (entry.Verdict == "sourced")
                {
                    NativeSource source = entry.Source!;
                    int donorSlot = (source.ChunkY * 16) + source.ChunkX;
                    if (!donorBySlot.TryGetValue(donorSlot, out LkMcnkData? donorChunk))
                        throw new InvalidDataException($"donor chunk {source.ChunkX}_{source.ChunkY} absent from ADT");
                    (IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) = BuildPaint(paint.Chunks[donorSlot]);
                    chunks.Add(new LkMcnkData
                    {
                        IndexX = cx,
                        IndexY = cy,
                        Flags = donorChunk.Flags,
                        AreaId = donorChunk.AreaId,
                        NLayers = layers.Count,
                        HoleMask = donorChunk.HoleMask,
                        BaseHeight = donorChunk.BaseHeight,
                        Heights = donorChunk.Heights,
                        Normals = donorChunk.Normals,
                        ShadowMap = donorChunk.ShadowMap,
                        AlphaMapData = alpha,
                        AlphaMapSize = alpha?.Length ?? 0,
                        Layers = layers,
                        DoodadRefs = donorChunk.DoodadRefs,
                        WorldModelRefs = donorChunk.WorldModelRefs,
                        LiquidData = donorChunk.LiquidData,
                        MccvColors = donorChunk.MccvColors,
                        MclvLighting = donorChunk.MclvLighting,
                        McseData = donorChunk.McseData,
                        PosX = ((32 - tile.TileY) * TileWorldSize) - (cy * (TileWorldSize / 16f)),
                        PosY = ((32 - tile.TileX) * TileWorldSize) - (cx * (TileWorldSize / 16f)),
                        PosZ = donorChunk.PosZ,
                    });
                }
                else
                {
                    chunks.Add(new LkMcnkData
                    {
                        IndexX = cx,
                        IndexY = cy,
                        Flags = 0,
                        AreaId = -1,
                        NLayers = 0,
                        HoleMask = 0,
                        BaseHeight = 0f,
                        Heights = new float[McvtValues],
                        Normals = NeutralNormals(),
                        ShadowMap = null,
                        AlphaMapData = null,
                        AlphaMapSize = 0,
                        Layers = [],
                        DoodadRefs = [],
                        WorldModelRefs = [],
                        LiquidData = null,
                        MccvColors = null,
                        MclvLighting = null,
                        McseData = null,
                        PosX = ((32 - tile.TileY) * TileWorldSize) - (cy * (TileWorldSize / 16f)),
                        PosY = ((32 - tile.TileX) * TileWorldSize) - (cx * (TileWorldSize / 16f)),
                        PosZ = 0f,
                    });
                }
            }

            var adt = new LkAdtData
            {
                MapName = plan.MapName,
                TileX = tile.TileX,
                TileY = tile.TileY,
                TextureNames = donorAdt.TextureNames,
                ModelNames = donorAdt.ModelNames,
                WorldModelNames = donorAdt.WorldModelNames,
                ModelPlacements = donorAdt.ModelPlacements,
                WorldModelPlacements = donorAdt.WorldModelPlacements,
                MhdrFlags = donorAdt.MhdrFlags,
                MfboFlightBounds = donorAdt.MfboFlightBounds,
                Chunks = chunks,
            };
            byte[] outputBytes = LkAdtWriter.BuildBytePreserving(
                LkAdtWriter.Build(adt), tile.TileX, tile.TileY);
            LkAdtWriter.WriteBytePreserving(output, outputBytes);

            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                outputBytes, outputBytes, $"{plan.MapName}_{tile.TileX}_{tile.TileY}");
            return new DirectResult(
                tile.TileX, tile.TileY, "written", null, outputBytes.Length,
                Sha256(outputBytes), validation.Valid, validation.Violations);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new DirectResult(tile.TileX, tile.TileY, "error", e.Message, 0, "", false, []);
        }
    }

    /// <summary>
    /// Rebuild MCLY/MCAL from the native PAINT1 layer stack. Flags and alpha offsets are kept
    /// verbatim from the donor; each layer carrying <see cref="UseAlphaMapFlag"/> contributes its
    /// native 64×64 alpha block at its declared offset. Layer 0 is the opaque base and carries
    /// no alpha map.
    /// </summary>
    internal static (IReadOnlyList<LkMclyEntry> Layers, byte[]? Alpha) BuildPaint(PaintLayer[] layers)
    {
        if (layers.Length == 0)
            return ([], null);

        var mcly = new List<LkMclyEntry>(layers.Length);
        int maxEnd = 0;
        foreach (PaintLayer layer in layers)
        {
            mcly.Add(new LkMclyEntry(
                unchecked((uint)layer.TextureId), layer.Flags, layer.AlphaOffset,
                unchecked((uint)layer.EffectId)));
            if ((layer.Flags & UseAlphaMapFlag) != 0)
                maxEnd = Math.Max(maxEnd, checked((int)layer.AlphaOffset + AlphaMapBytes));
        }

        if (maxEnd == 0)
            return (mcly, null);

        var alpha = new byte[maxEnd];
        foreach (PaintLayer layer in layers)
        {
            if ((layer.Flags & UseAlphaMapFlag) == 0)
                continue;
            Buffer.BlockCopy(layer.Alpha, 0, alpha, checked((int)layer.AlphaOffset), AlphaMapBytes);
        }

        return (mcly, alpha);
    }

    private static IReadOnlyList<RemixStitchManifest.ManifestRow> BuildManifestRows(
        DirectRemixPlan plan, DirectTile tile, string sha)
    {
        var rows = new List<RemixStitchManifest.ManifestRow>(ChunksPerTile + 1)
        {
            new("tile", tile.TileX, tile.TileY, -1, -1, "direct",
                plan.Build, tile.Donor.Map, tile.Donor.TileX, tile.Donor.TileY,
                null, null, null, null, sha),
        };
        for (int index = 0; index < ChunksPerTile; index++)
        {
            DirectChunk entry = tile.Chunks[index];
            int cx = index % 16, cy = index / 16;
            if (entry.Verdict == "sourced")
            {
                NativeSource s = entry.Source!;
                rows.Add(new RemixStitchManifest.ManifestRow(
                    "chunk", tile.TileX, tile.TileY, cx, cy, "sourced",
                    s.Build, s.Map, s.TileX, s.TileY, s.ChunkX, s.ChunkY, null, null, sha));
            }
            else
            {
                rows.Add(new RemixStitchManifest.ManifestRow(
                    "chunk", tile.TileX, tile.TileY, cx, cy, "hole",
                    null, null, null, null, null, null, null, entry.HoleReason, sha));
            }
        }

        return rows;
    }

    private static byte[] NeutralNormals()
    {
        var normals = new byte[McnrBytes];
        for (int i = 0; i < McvtValues; i++)
            normals[(i * 3) + 2] = 127;
        return normals;
    }

    private static string Sha256(byte[] bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    // -- native PAINT1 reader ----------------------------------------------------

    internal sealed record PaintLayer(
        int TextureId, uint Flags, uint AlphaOffset, int EffectId, byte[] Alpha);

    /// <summary>
    /// Strict PAINT1 parser, byte-for-byte the C# mirror of the Python
    /// <c>load_native_paint</c> contract: 6-byte magic, three int32 header fields, then 256
    /// chunks of 0..4 layers, each layer 16 header bytes + 4096 raw alpha bytes. Truncation,
    /// bad magic, wrong chunk count and trailing bytes are rejected.
    /// </summary>
    internal sealed class NativePaintDump
    {
        public int TileX { get; }
        public int TileY { get; }
        public PaintLayer[][] Chunks { get; }

        private NativePaintDump(int tileX, int tileY, PaintLayer[][] chunks)
        {
            TileX = tileX;
            TileY = tileY;
            Chunks = chunks;
        }

        public static NativePaintDump Read(string path)
        {
            byte[] data = File.ReadAllBytes(path);
            if (data.Length < 18)
                throw new InvalidDataException($"{path}: truncated PAINT1 header");
            if (!data.AsSpan(0, PaintMagic.Length).SequenceEqual(PaintMagic))
                throw new InvalidDataException($"{path}: bad PAINT1 magic");

            int tileX = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(6, 4));
            int tileY = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(10, 4));
            int chunkCount = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(14, 4));
            if (chunkCount != ChunksPerTile)
                throw new InvalidDataException($"{path}: chunkCount must be 256, got {chunkCount}");

            int offset = 18;
            var chunks = new PaintLayer[ChunksPerTile][];
            for (int chunk = 0; chunk < ChunksPerTile; chunk++)
            {
                int layerCount = ReadInt32(data, ref offset, path, "layerCount");
                if (layerCount is < 0 or > 4)
                    throw new InvalidDataException($"{path}: chunk {chunk} layerCount {layerCount} outside 0..4");
                var layers = new PaintLayer[layerCount];
                for (int layer = 0; layer < layerCount; layer++)
                {
                    int textureId = ReadInt32(data, ref offset, path, "textureId");
                    uint flags = unchecked((uint)ReadInt32(data, ref offset, path, "flags"));
                    uint alphaOffset = unchecked((uint)ReadInt32(data, ref offset, path, "alphaOffset"));
                    int effectId = ReadInt32(data, ref offset, path, "effectId");
                    if (offset + AlphaMapBytes > data.Length)
                        throw new InvalidDataException($"{path}: truncated alpha for chunk {chunk} layer {layer}");
                    byte[] alpha = data.AsSpan(offset, AlphaMapBytes).ToArray();
                    offset += AlphaMapBytes;
                    layers[layer] = new PaintLayer(textureId, flags, alphaOffset, effectId, alpha);
                }

                chunks[chunk] = layers;
            }

            if (offset != data.Length)
                throw new InvalidDataException($"{path}: trailing bytes: consumed {offset}, file has {data.Length}");
            return new NativePaintDump(tileX, tileY, chunks);
        }

        private static int ReadInt32(byte[] data, ref int offset, string path, string what)
        {
            if (offset + 4 > data.Length)
                throw new InvalidDataException($"{path}: truncated {what} at byte {offset}");
            int value = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset, 4));
            offset += 4;
            return value;
        }
    }
}
