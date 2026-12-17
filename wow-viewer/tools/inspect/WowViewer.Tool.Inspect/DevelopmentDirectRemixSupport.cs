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
/// A bounded plan (<c>contracts/direct-remix-plan.md</c>) names one donor tile in a client MPQ
/// and a native PAINT1 dump. Every fine datum written to the output ADT comes from one of those
/// two inputs: terrain (MCVT/MCNR/MSH/MCCV/MH2O/flags/hole mask) is read from the donor ADT
/// bytes through <see cref="MpqArchiveCatalog"/>, and paint (MCLY layer stack + native 64×64
/// MCAL alpha) is read from the PAINT1 dump. No coarse index, no downsampled alpha field and no
/// archive root is consulted — the command accepts only <c>--plan</c> and <c>--out</c>.
/// </para>
/// <para>
/// Output shape mirrors <see cref="DevelopmentChunkStitchSupport"/>: a byte-preserving LK ADT
/// per target tile, a minimal WDT/WDL pair and a per-chunk <c>manifest.parquet</c>. The proven
/// stitch path is deliberately left untouched.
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

    internal sealed record DirectRemixPlan(
        string MapName, int TileX, int TileY, string[] ClientRoots, string Build,
        DirectDonor Donor, string PaintDir, IReadOnlyList<DirectChunk> Chunks, int Sourced, int Holes);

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

    private static readonly HashSet<string> RootKeys = new(StringComparer.Ordinal)
    { "spec", "map_name", "tile_x", "tile_y", "client_root", "build", "donor", "paint_dir", "chunks", "coverage" };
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
        RequireObjectShape(root, "plan", RootKeys);
        RequireString(root, "spec", PlanSpec, "plan");
        string mapName = RequireNonEmpty(root, "map_name", "plan");
        int tileX = RequireInt(root, "tile_x", "plan");
        int tileY = RequireInt(root, "tile_y", "plan");
        string clientRoot = RequireNonEmpty(root, "client_root", "plan");
        string build = RequireNonEmpty(root, "build", "plan");
        string paintDir = RequireNonEmpty(root, "paint_dir", "plan");

        JsonElement donorElement = RequireObject(root, "donor", DonorKeys, "plan.donor");
        var donor = new DirectDonor(
            RequireNonEmpty(donorElement, "map", "donor"),
            RequireInt(donorElement, "tile_x", "donor"),
            RequireInt(donorElement, "tile_y", "donor"));

        JsonElement coverage = RequireObject(root, "coverage", CoverageKeys, "plan.coverage");
        int sourced = RequireInt(coverage, "sourced", "coverage");
        int holes = RequireInt(coverage, "holes", "coverage");
        if (sourced + holes != ChunksPerTile)
            throw new InvalidDataException("plan.coverage must partition 256 chunks");

        var chunks = new List<DirectChunk>(ChunksPerTile);
        JsonElement chunksElement = RequireArray(root, "chunks", "plan");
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

        string[] roots = clientRoot.Split(
            ',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (roots.Length == 0)
            throw new InvalidDataException("plan.client_root must name at least one client root");
        return new DirectRemixPlan(mapName, tileX, tileY, roots, build, donor, paintDir, chunks, sourced, holes);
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

            byte[]? donorBytes = ReadDonorAdt(catalogs, plan.Donor);
            if (donorBytes is null)
            {
                Console.Error.WriteLine(
                    $"development-direct-remix: donor-adt-missing " +
                    $"{plan.Donor.Map}_{plan.Donor.TileX}_{plan.Donor.TileY} in the configured clients");
                return 2;
            }

            string paintPath = Path.Combine(
                plan.PaintDir, $"{plan.Donor.Map}_{plan.Donor.TileX}_{plan.Donor.TileY}_paint.bin");
            if (!File.Exists(paintPath))
            {
                Console.Error.WriteLine($"development-direct-remix: native-paint-missing {paintPath}");
                return 2;
            }

            NativePaintDump paint = NativePaintDump.Read(paintPath);
            LkAdtData donorAdt = LkAdtReader.Read(
                donorBytes, null, null, plan.Donor.TileX, plan.Donor.TileY);
            var donorBySlot = donorAdt.Chunks
                .Where(c => (uint)c.IndexX < 16u && (uint)c.IndexY < 16u)
                .ToDictionary(c => (c.IndexY * 16) + c.IndexX);

            DirectResult result = WriteTile(plan, donorAdt, donorBySlot, paint, adtDir);
            if (result.Status != "written")
            {
                Console.Error.WriteLine($"development-direct-remix: {result.Status} {result.Error}");
                return 2;
            }

            // WDT/WDL synthesis mirrors DevelopmentChunkStitchSupport: only a written tile is placed.
            string adtPath = Path.Combine(adtDir, $"{plan.MapName}_{plan.TileX}_{plan.TileY}.adt");
            byte[] bytes = File.ReadAllBytes(adtPath);
            LkAdtData written = LkAdtReader.Read(bytes, null, null, plan.TileX, plan.TileY);
            bool hasMccv = written.Chunks.Any(c => c.MccvColors is not null);
            bool hasBigAlpha = written.Chunks.Any(c => c.AlphaMapSize >= AlphaMapBytes);
            File.WriteAllBytes(
                Path.Combine(outDir, $"{plan.MapName}.wdt"),
                LkWdtWriter.Build(
                    new HashSet<(int, int)> { (plan.TileX, plan.TileY) },
                    new LkWdtWriteOptions { HasMccv = hasMccv, HasBigAlpha = hasBigAlpha }));
            File.WriteAllBytes(
                Path.Combine(outDir, $"{plan.MapName}.wdl"),
                WdlWriter.Build([WdlWriter.ExtractTileHeightsFromLk(written)]));

            string manifestPath = Path.Combine(outDir, "manifest.parquet");
            RemixStitchManifest.Write(manifestPath, BuildManifestRows(plan, result.Sha256));

            var summary = new
            {
                verb = "development-direct-remix",
                map_name = plan.MapName,
                tile = $"{plan.TileX}_{plan.TileY}",
                donor_build = plan.Build,
                donor_tile = $"{plan.Donor.Map}_{plan.Donor.TileX}_{plan.Donor.TileY}",
                fine_source = "client-mpq+native-paint",
                coarse_index_reads = 0,
                chunks_sourced = plan.Sourced,
                chunks_hole = plan.Holes,
                adt_bytes = result.Bytes,
                adt_sha256 = result.Sha256,
                adt_valid = result.Valid,
                wdt = $"{plan.MapName}.wdt",
                wdl = $"{plan.MapName}.wdl",
                manifest = manifestPath,
            };
            Console.WriteLine(JsonSerializer.Serialize(summary));
            return result.Valid ? 0 : 1;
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
        DirectRemixPlan plan, LkAdtData donorAdt,
        IReadOnlyDictionary<int, LkMcnkData> donorBySlot, NativePaintDump paint, string adtDir)
    {
        string output = Path.Combine(adtDir, $"{plan.MapName}_{plan.TileX}_{plan.TileY}.adt");
        try
        {
            var chunks = new List<LkMcnkData>(ChunksPerTile);
            for (int index = 0; index < ChunksPerTile; index++)
            {
                int cx = index % 16, cy = index / 16;
                DirectChunk entry = plan.Chunks[index];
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
                        PosX = ((32 - plan.TileY) * TileWorldSize) - (cy * (TileWorldSize / 16f)),
                        PosY = ((32 - plan.TileX) * TileWorldSize) - (cx * (TileWorldSize / 16f)),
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
                        PosX = ((32 - plan.TileY) * TileWorldSize) - (cy * (TileWorldSize / 16f)),
                        PosY = ((32 - plan.TileX) * TileWorldSize) - (cx * (TileWorldSize / 16f)),
                        PosZ = 0f,
                    });
                }
            }

            var adt = new LkAdtData
            {
                MapName = plan.MapName,
                TileX = plan.TileX,
                TileY = plan.TileY,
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
                LkAdtWriter.Build(adt), plan.TileX, plan.TileY);
            LkAdtWriter.WriteBytePreserving(output, outputBytes);

            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                outputBytes, outputBytes, $"{plan.MapName}_{plan.TileX}_{plan.TileY}");
            return new DirectResult(
                plan.TileX, plan.TileY, "written", null, outputBytes.Length,
                Sha256(outputBytes), validation.Valid, validation.Violations);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new DirectResult(plan.TileX, plan.TileY, "error", e.Message, 0, "", false, []);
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
        DirectRemixPlan plan, string sha)
    {
        var rows = new List<RemixStitchManifest.ManifestRow>(ChunksPerTile + 1)
        {
            new("tile", plan.TileX, plan.TileY, -1, -1, "direct",
                plan.Build, plan.Donor.Map, plan.Donor.TileX, plan.Donor.TileY,
                null, null, null, null, sha),
        };
        for (int index = 0; index < ChunksPerTile; index++)
        {
            DirectChunk entry = plan.Chunks[index];
            int cx = index % 16, cy = index / 16;
            if (entry.Verdict == "sourced")
            {
                NativeSource s = entry.Source!;
                rows.Add(new RemixStitchManifest.ManifestRow(
                    "chunk", plan.TileX, plan.TileY, cx, cy, "sourced",
                    s.Build, s.Map, s.TileX, s.TileY, s.ChunkX, s.ChunkY, null, null, sha));
            }
            else
            {
                rows.Add(new RemixStitchManifest.ManifestRow(
                    "chunk", plan.TileX, plan.TileY, cx, cy, "hole",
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
