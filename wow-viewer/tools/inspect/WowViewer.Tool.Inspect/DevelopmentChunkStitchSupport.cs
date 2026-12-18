using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 319 US2b/c (tasks T016/T018/T019): assemble the <c>northrend_prealpha</c> remix map
/// from a stitch plan (contracts/stitch-plan.md, produced by <c>scripts/v319_stitch_plan.py</c>).
///
/// <list type="bullet">
/// <item><description><b>byte-copy</b> tiles: byte-exact donor ADT from the configured 3.0.1
/// client MPQs (the <see cref="DevelopmentDonorTileTransferSupport"/> read path).</description></item>
/// <item><description><b>chunk-stitch</b> tiles: per-chunk donor terrain from the Spec 316 zarr
/// via <see cref="DonorArchiveReader"/> (mcvt/mcnr/mcsh/alpha/layers/mccv/liquid), composed on the
/// tile's 257×257 lattice. Every sourced chunk is Z-anchored to the development chunk's base
/// height from the T003a chunk-dump; hole chunks stay flat at that base (never invented detail)
/// and the one-chunk ring around written chunks is feathered with
/// <see cref="DonorBrushTransfer.FeatherNeighbourRing"/> semantics.</description></item>
/// </list>
///
/// Also synthesizes the minimal LK <c>.wdt</c>/<c>.wdl</c> pair and writes
/// <c>manifest.parquet</c> (per-tile + per-chunk provenance, FR-7). The plan contract is
/// validated strictly: 256 chunk entries per stitch tile, source-or-hole, unknown fields
/// rejected. Identical plans produce byte-identical outputs.
/// </summary>
internal static class DevelopmentChunkStitchSupport
{
    private const float TileWorldSize = 533.33333f;
    private const int ChunksPerTile = 256;
    private const int McvtValues = 145;
    private const int FloatsPerChunk = McvtValues + 1;
    private const string PlanSpec = "319-northrend-prealpha-remix";
    private const string ConflictPolicyV1 = "score-then-coherence";

    private static readonly HashSet<string> HoleReasons = new(StringComparer.Ordinal)
    { "no_candidate", "below_gate", "contested_unresolved" };

    private const string Usage =
        "development-chunk-stitch --plan <stitch-plan.json> --out <out dir> " +
        "[--client-root <dir1,dir2,...>] [--archive <zarr root>] [--chunkdump-dir <dir>]";

    // -- plan model -------------------------------------------------------------

    internal sealed record PlanSource(string Rev, string Map, int TileX, int TileY, int ChunkX, int ChunkY, double Score);

    internal sealed record PlanChunk(string Verdict, PlanSource? Source, string? HoleReason);

    internal sealed record PlanDonor(string Rev, string Map, int TileX, int TileY);

    internal sealed record PlanTile(
        int TileX, int TileY, string Mode, PlanDonor? Donor,
        IReadOnlyList<PlanChunk>? Chunks, int Sourced, int Holes);

    internal sealed record StitchPlanModel(
        string MapName, IReadOnlyList<string> DonorBuilds, double ConsensusGate,
        string ConflictPolicy, IReadOnlyList<PlanTile> Tiles);

    internal sealed record TileResult(
        int TileX, int TileY, string Mode, string Status, string? Error,
        int Bytes, string Sha256, bool Valid, IReadOnlyList<string> Issues);

    // -- entry point ------------------------------------------------------------

    public static int Run(string[] args)
    {
        (StitchOptions? options, string? error) = ParseArguments(args);
        if (options is null)
        {
            Console.Error.WriteLine(error ?? Usage);
            return 2;
        }

        try
        {
            StitchPlanModel plan = LoadPlan(File.ReadAllText(options.Plan));
            return Assemble(plan, options);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-chunk-stitch: {e.Message}");
            return 2;
        }
    }

    internal sealed record StitchOptions(
        string Plan, string Out, string[] ClientRoots, string? Archive, string? ChunkdumpDir);

    internal static (StitchOptions? Options, string? Error) ParseArguments(string[] args)
    {
        string? plan = null, outDir = null, clientRoot = null, archive = null, chunkdumpDir = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--plan": plan = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--archive": archive = Next(args, ref i); break;
                case "--chunkdump-dir": chunkdumpDir = Next(args, ref i); break;
                default: return (null, $"development-chunk-stitch: unknown option {args[i]}");
            }
        }

        if (string.IsNullOrWhiteSpace(plan) || string.IsNullOrWhiteSpace(outDir))
            return (null, Usage);
        string[] roots = (clientRoot ?? string.Empty).Split(
            ',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return (new StitchOptions(plan!, outDir!, roots, archive, chunkdumpDir), null);
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;

    // -- strict plan contract (contracts/stitch-plan.md) -------------------------

    private static readonly HashSet<string> RootKeys = new(StringComparer.Ordinal)
    { "spec", "map_name", "donor_builds", "consensus_gate", "conflict_policy", "tiles" };
    private static readonly HashSet<string> TileKeys = new(StringComparer.Ordinal)
    { "tile_x", "tile_y", "mode", "donor", "chunks", "coverage" };
    private static readonly HashSet<string> DonorKeys = new(StringComparer.Ordinal)
    { "rev", "map", "tile_x", "tile_y" };
    private static readonly HashSet<string> ChunkKeys = new(StringComparer.Ordinal)
    { "verdict", "source", "hole_reason" };
    private static readonly HashSet<string> SourceKeys = new(StringComparer.Ordinal)
    { "rev", "map", "tile_x", "tile_y", "chunk_x", "chunk_y", "score" };
    private static readonly HashSet<string> CoverageKeys = new(StringComparer.Ordinal)
    { "sourced", "holes" };

    internal static StitchPlanModel LoadPlan(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        RequireObjectShape(root, "plan", RootKeys);
        RequireString(root, "spec", PlanSpec, "plan");
        string mapName = RequireNonEmpty(root, "map_name", "plan");
        double gate = RequireNumber(root, "consensus_gate", "plan");
        if (gate is < 0.0 or > 1.0)
            throw new InvalidDataException("plan.consensus_gate must be in [0, 1]");
        RequireString(root, "conflict_policy", ConflictPolicyV1, "plan");

        var donorBuilds = new List<string>();
        foreach (JsonElement build in RequireArray(root, "donor_builds", "plan").EnumerateArray())
            donorBuilds.Add(build.GetString() ?? throw new InvalidDataException("plan.donor_builds entries must be strings"));

        var tiles = new List<PlanTile>();
        JsonElement tilesElement = RequireArray(root, "tiles", "plan");
        (int lastY, int lastX) = (-1, -1);
        foreach (JsonElement element in tilesElement.EnumerateArray())
        {
            RequireObjectShape(element, "tile", TileKeys);
            int tileX = RequireInt(element, "tile_x", "tile");
            int tileY = RequireInt(element, "tile_y", "tile");
            if (tiles.Count > 0 && (tileY < lastY || (tileY == lastY && tileX <= lastX)))
                throw new InvalidDataException($"plan.tiles must be sorted by (tile_y, tile_x): {tileX}_{tileY}");
            (lastY, lastX) = (tileY, tileX);
            string mode = RequireNonEmpty(element, "mode", "tile");
            JsonElement coverage = RequireObject(element, "coverage", CoverageKeys, "tile.coverage");
            int sourced = RequireInt(coverage, "sourced", "coverage");
            int holes = RequireInt(coverage, "holes", "coverage");
            if (sourced + holes != ChunksPerTile)
                throw new InvalidDataException($"tile {tileX}_{tileY}: coverage must partition 256 chunks");

            PlanDonor? donor = null;
            IReadOnlyList<PlanChunk>? chunks = null;
            if (mode == "byte-copy")
            {
                if (element.TryGetProperty("chunks", out _))
                    throw new InvalidDataException($"tile {tileX}_{tileY}: byte-copy tiles carry no chunk entries");
                JsonElement donorElement = RequireObject(element, "donor", DonorKeys, "tile.donor");
                donor = new PlanDonor(
                    RequireNonEmpty(donorElement, "rev", "donor"),
                    RequireNonEmpty(donorElement, "map", "donor"),
                    RequireInt(donorElement, "tile_x", "donor"),
                    RequireInt(donorElement, "tile_y", "donor"));
            }
            else if (mode == "chunk-stitch")
            {
                if (element.TryGetProperty("donor", out _))
                    throw new InvalidDataException($"tile {tileX}_{tileY}: chunk-stitch tiles carry no donor");
                JsonElement chunksElement = RequireArray(element, "chunks", "tile");
                var list = new List<PlanChunk>(ChunksPerTile);
                foreach (JsonElement chunkElement in chunksElement.EnumerateArray())
                {
                    RequireObjectShape(chunkElement, "chunk", ChunkKeys);
                    string verdict = RequireNonEmpty(chunkElement, "verdict", "chunk");
                    PlanSource? source = null;
                    string? holeReason = null;
                    if (verdict == "sourced")
                    {
                        JsonElement sourceElement = RequireObject(chunkElement, "source", SourceKeys, "chunk.source");
                        source = new PlanSource(
                            RequireNonEmpty(sourceElement, "rev", "source"),
                            RequireNonEmpty(sourceElement, "map", "source"),
                            RequireInt(sourceElement, "tile_x", "source"),
                            RequireInt(sourceElement, "tile_y", "source"),
                            RequireInt(sourceElement, "chunk_x", "source"),
                            RequireInt(sourceElement, "chunk_y", "source"),
                            RequireNumber(sourceElement, "score", "source"));
                    }
                    else if (verdict == "hole")
                    {
                        holeReason = RequireNonEmpty(chunkElement, "hole_reason", "chunk");
                        if (!HoleReasons.Contains(holeReason))
                            throw new InvalidDataException($"tile {tileX}_{tileY}: unknown hole_reason {holeReason}");
                    }
                    else
                    {
                        throw new InvalidDataException($"tile {tileX}_{tileY}: unknown chunk verdict {verdict}");
                    }

                    list.Add(new PlanChunk(verdict, source, holeReason));
                }

                if (list.Count != ChunksPerTile)
                    throw new InvalidDataException(
                        $"tile {tileX}_{tileY}: chunk-stitch needs 256 chunk entries, got {list.Count}");
                chunks = list;
            }
            else
            {
                throw new InvalidDataException($"tile {tileX}_{tileY}: unknown mode {mode}");
            }

            tiles.Add(new PlanTile(tileX, tileY, mode, donor, chunks, sourced, holes));
        }

        if (tiles.Count == 0)
            throw new InvalidDataException("plan.tiles is empty: nothing to assemble");
        return new StitchPlanModel(mapName, donorBuilds, gate, RequireNonEmpty(root, "conflict_policy", "plan"), tiles);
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

    private static double RequireNumber(JsonElement element, string name, string context)
    {
        if (!element.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Number)
            throw new InvalidDataException($"{context}.{name} must be a number");
        return value.GetDouble();
    }

    // -- assembly ---------------------------------------------------------------

    private static int Assemble(StitchPlanModel plan, StitchOptions options)
    {
        string mapName = plan.MapName;
        string adtDir = Path.Combine(options.Out, "World", "Maps", mapName);
        Directory.CreateDirectory(adtDir);

        bool needsMpq = plan.Tiles.Any(t => t.Mode == "byte-copy");
        bool needsArchive = plan.Tiles.Any(t => t.Mode == "chunk-stitch");
        if (needsMpq && options.ClientRoots.Length == 0)
            throw new InvalidDataException("--client-root is required for byte-copy tiles");
        if (needsArchive && (options.Archive is null || options.ChunkdumpDir is null))
            throw new InvalidDataException("--archive and --chunkdump-dir are required for chunk-stitch tiles");

        var catalogs = new List<IArchiveCatalog>();
        try
        {
            if (needsMpq)
            {
                foreach (string root in options.ClientRoots)
                {
                    var catalog = new MpqArchiveCatalog();
                    catalog.LoadArchives([root]);
                    catalogs.Add(catalog);
                }
            }

            var results = new List<TileResult>(plan.Tiles.Count);
            var chunkRows = new List<RemixStitchManifest.ManifestRow>();
            foreach (PlanTile tile in plan.Tiles)
            {
                TileResult result = tile.Mode == "byte-copy"
                    ? WriteByteCopyTile(catalogs, tile, mapName, adtDir)
                    : WriteStitchedTile(options, tile, mapName, adtDir, chunkRows);
                results.Add(result);
                chunkRows.AddRange(ByteCopyChunkRows(tile, result));
            }

            // WDT/WDL synthesis (T018) from the written ADTs; failed tiles are not placed.
            var placedTiles = new HashSet<(int, int)>();
            var wdlTiles = new List<WdlHeightTile>();
            bool hasMccv = false, hasBigAlpha = false;
            var tileRows = new List<RemixStitchManifest.ManifestRow>();
            foreach (TileResult result in results)
            {
                if (result.Status != "written")
                    continue;
                string adtPath = Path.Combine(adtDir, $"{mapName}_{result.TileX}_{result.TileY}.adt");
                byte[] bytes = File.ReadAllBytes(adtPath);
                LkAdtData adt = LkAdtReader.Read(bytes, null, null, result.TileX, result.TileY);
                hasMccv |= adt.Chunks.Any(c => c.MccvColors is not null);
                hasBigAlpha |= adt.Chunks.Any(c => c.AlphaMapSize >= 4096);
                placedTiles.Add((result.TileX, result.TileY));
                wdlTiles.Add(WdlWriter.ExtractTileHeightsFromLk(adt));
                tileRows.Add(new RemixStitchManifest.ManifestRow(
                    "tile", result.TileX, result.TileY, -1, -1,
                    result.Mode, null, null, null, null, null, null, null, null, result.Sha256));
            }

            File.WriteAllBytes(Path.Combine(options.Out, $"{mapName}.wdt"),
                LkWdtWriter.Build(placedTiles, new LkWdtWriteOptions { HasMccv = hasMccv, HasBigAlpha = hasBigAlpha }));
            File.WriteAllBytes(Path.Combine(options.Out, $"{mapName}.wdl"), WdlWriter.Build(wdlTiles));

            string manifestPath = Path.Combine(options.Out, "manifest.parquet");
            RemixStitchManifest.Write(manifestPath, tileRows.Concat(chunkRows).ToList());

            var summary = new
            {
                verb = "development-chunk-stitch",
                map_name = mapName,
                plan_tiles = plan.Tiles.Count,
                tiles_written = results.Count(r => r.Status == "written"),
                by_status = results.GroupBy(r => r.Status).ToDictionary(g => g.Key, g => g.Count()),
                by_mode = results.Where(r => r.Status == "written")
                    .GroupBy(r => r.Mode).ToDictionary(g => g.Key, g => g.Count()),
                chunks_sourced = plan.Tiles.Sum(t => t.Sourced),
                chunks_hole = plan.Tiles.Sum(t => t.Holes),
                wdt = $"{mapName}.wdt",
                wdl = $"{mapName}.wdl",
                manifest = manifestPath,
                validation_failures = results.Count(r => r.Status == "written" && !r.Valid),
                failures = results.Where(r => r.Error is not null)
                    .Select(r => new { tile = $"{r.TileX}_{r.TileY}", status = r.Status, error = r.Error }),
            };
            Console.WriteLine(JsonSerializer.Serialize(summary));

            if (results.Any(r => r.Status is "error" or "contract"))
                return 2;
            return results.All(r => r.Status == "written" && r.Valid) ? 0 : 1;
        }
        finally
        {
            foreach (IArchiveCatalog catalog in catalogs)
                catalog.Dispose();
        }
    }

    // -- byte-copy fast path ----------------------------------------------------

    private static TileResult WriteByteCopyTile(
        IReadOnlyList<IArchiveCatalog> catalogs, PlanTile tile, string mapName, string adtDir)
    {
        PlanDonor donor = tile.Donor!;
        string output = Path.Combine(adtDir, $"{mapName}_{tile.TileX}_{tile.TileY}.adt");
        string[] candidates =
        [
            $"World\\Maps\\{donor.Map}\\{donor.Map}_{donor.TileX}_{donor.TileY}.adt",
            $"World\\Maps\\{donor.Map}\\{donor.Map}_{donor.TileY}_{donor.TileX}.adt",
        ];

        byte[]? bytes = null;
        foreach (IArchiveCatalog catalog in catalogs)
        {
            foreach (string candidate in candidates)
            {
                bytes = catalog.ReadFile(candidate);
                if (bytes is not null)
                    break;
            }

            if (bytes is not null)
                break;
        }

        if (bytes is null)
            return new TileResult(tile.TileX, tile.TileY, tile.Mode, "donor-adt-missing",
                $"no donor ADT for {donor.Map}_{donor.TileX}_{donor.TileY} in the configured clients",
                0, "", false, []);
        return WriteByteCopyBytes(tile, bytes, mapName, adtDir);
    }

    /// <summary>
    /// Byte-copy seam: writes the donor ADT with MCNK header positions relocated to the target
    /// tile (ADR 319), and records the SHA-256 of the written bytes. Internal so the contract is
    /// unit-testable without MPQs.
    /// </summary>
    internal static TileResult WriteByteCopyBytes(PlanTile tile, byte[] bytes, string mapName, string adtDir)
    {
        string output = Path.Combine(adtDir, $"{mapName}_{tile.TileX}_{tile.TileY}.adt");
        try
        {
            Directory.CreateDirectory(adtDir);
            byte[] relocated = LkAdtWriter.BuildBytePreserving(bytes, tile.TileX, tile.TileY);
            LkAdtWriter.WriteBytePreserving(output, relocated);
            return new TileResult(tile.TileX, tile.TileY, tile.Mode, "written", null,
                relocated.Length, Sha256(relocated), true, []);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new TileResult(tile.TileX, tile.TileY, tile.Mode, "error", e.Message, 0, "", false, []);
        }
    }

    /// <summary>
    /// ADR 319: rewrite every MCNK header's PosX/PosY (0x68/0x6C) to the target tile's world
    /// position. Delegates to <see cref="LkAdtWriter.RelocateMcnkPositions"/> (Epic 322 T002);
    /// the algorithm and output bytes are unchanged.
    /// </summary>
    internal static byte[] RelocateMcnkPositions(byte[] adt, int targetTileX, int targetTileY)
        => LkAdtWriter.RelocateMcnkPositions(adt, targetTileX, targetTileY);

    private static IEnumerable<RemixStitchManifest.ManifestRow> ByteCopyChunkRows(
        PlanTile tile, TileResult result)
    {
        if (tile.Mode != "byte-copy" || result.Status != "written")
            yield break;
        PlanDonor donor = tile.Donor!;
        for (int chunk = 0; chunk < ChunksPerTile; chunk++)
        {
            yield return new RemixStitchManifest.ManifestRow(
                "chunk", tile.TileX, tile.TileY, chunk % 16, chunk / 16,
                "byte-copy", donor.Rev, donor.Map, donor.TileX, donor.TileY,
                chunk % 16, chunk / 16, null, null, result.Sha256);
        }
    }

    // -- chunk-stitch composition -------------------------------------------------

    private static TileResult WriteStitchedTile(
        StitchOptions options, PlanTile tile, string mapName, string adtDir,
        List<RemixStitchManifest.ManifestRow> chunkRows)
    {
        string output = Path.Combine(adtDir, $"{mapName}_{tile.TileX}_{tile.TileY}.adt");
        try
        {
            float[] devBases = ReadChunkdumpBases(options.ChunkdumpDir!, tile.TileX, tile.TileY);
            var sourcedChunks = new Dictionary<int, PlanSource>();
            for (int i = 0; i < tile.Chunks!.Count; i++)
            {
                PlanChunk entry = tile.Chunks[i];
                if (entry.Verdict == "sourced" && entry.Source is not null)
                    sourcedChunks[i] = entry.Source;
            }

            // Distinct donor tiles; tile-level signals are read once per donor.
            var donorKeys = sourcedChunks.Values
                .Select(s => (s.Rev, s.Map, s.TileX, s.TileY))
                .Distinct()
                .OrderBy(k => k.Rev, StringComparer.Ordinal)
                .ThenBy(k => k.Map, StringComparer.Ordinal)
                .ThenBy(k => k.TileX).ThenBy(k => k.TileY)
                .ToList();
            var donorSignals = new Dictionary<(string, string, int, int), DonorTileSignals>();
            foreach ((string rev, string map, int dtx, int dty) in donorKeys)
                donorSignals[(rev, map, dtx, dty)] = DonorTileSignals.Read(options.Archive!, rev, map, dtx, dty);

            // Merged texture table: sorted union of every donor's MTEX names.
            var textureNames = donorSignals.Values
                .SelectMany(s => s.TextureNames)
                .Distinct(StringComparer.Ordinal)
                .OrderBy(n => n, StringComparer.Ordinal)
                .ToList();
            var textureIndex = new Dictionary<(string, string, int, int, int), int>();
            var globalIndexByName = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int i = 0; i < textureNames.Count; i++)
                globalIndexByName[textureNames[i]] = i;
            foreach ((string rev, string map, int dtx, int dty) in donorKeys)
            {
                DonorTileSignals signals = donorSignals[(rev, map, dtx, dty)];
                for (int local = 0; local < signals.TextureNames.Count; local++)
                    textureIndex[(rev, map, dtx, dty, local)] = globalIndexByName[signals.TextureNames[local]];
            }

            // The tile's 257×257 lattice. baseField is the all-hole datum: flat at each
            // chunk's development base height. Sourced chunks overwrite their region;
            // holes stay flat; the ring around written chunks is feathered afterwards.
            var lattice = new float[257 * 257];
            var baseField = new float[257 * 257];
            for (int chunk = 0; chunk < ChunksPerTile; chunk++)
            {
                int cx = chunk % 16, cy = chunk / 16;
                for (int ly = 0; ly <= 16; ly++)
                for (int lx = 0; lx <= 16; lx++)
                    baseField[((cy * 16) + ly) * 257 + (cx * 16) + lx] = devBases[chunk];
            }

            Array.Copy(baseField, lattice, lattice.Length);
            foreach (KeyValuePair<int, PlanSource> pair in sourcedChunks.OrderBy(kv => kv.Key))
            {
                int chunk = pair.Key;
                PlanSource source = pair.Value;
                DonorTileSignals signals = donorSignals[(source.Rev, source.Map, source.TileX, source.TileY)];
                float[]? mcvt = signals.ReadChunkMcvt(chunk);
                if (mcvt is null || mcvt.Length < McvtValues)
                    throw new InvalidDataException(
                        $"donor {source.Map}_{source.TileX}_{source.TileY} chunk {chunk}: mcvt absent " +
                        $"(rev={signals.Rev}, height257={(signals.Height257 is null ? "null" : signals.Height257.Length.ToString())})");
                int cx = chunk % 16, cy = chunk / 16;
                float devBase = devBases[chunk];
                int vertex = 0;
                for (int row = 0; row <= 16; row++)
                {
                    int count = row % 2 == 0 ? 9 : 8;
                    for (int j = 0; j < count; j++)
                    {
                        int lx = row % 2 == 0 ? 2 * j : (2 * j) + 1;
                        lattice[((cy * 16) + row) * 257 + (cx * 16) + lx] = devBase + mcvt[vertex++];
                    }
                }
            }

            var writtenChunks = new HashSet<int>(sourcedChunks.Keys);
            FeatherNeighbourRing(lattice, baseField, writtenChunks);

            var chunks = new List<LkMcnkData>(ChunksPerTile);
            for (int chunk = 0; chunk < ChunksPerTile; chunk++)
            {
                int cx = chunk % 16, cy = chunk / 16;
                float devBase = devBases[chunk];
                var heights = new float[McvtValues];
                int vertex = 0;
                for (int row = 0; row <= 16; row++)
                {
                    int count = row % 2 == 0 ? 9 : 8;
                    for (int j = 0; j < count; j++)
                    {
                        int lx = row % 2 == 0 ? 2 * j : (2 * j) + 1;
                        heights[vertex++] = lattice[((cy * 16) + row) * 257 + (cx * 16) + lx] - devBase;
                    }
                }

                bool sourced = sourcedChunks.TryGetValue(chunk, out PlanSource? source);
                DonorTileSignals signals = sourced
                    ? donorSignals[(source!.Rev, source.Map, source.TileX, source.TileY)]
                    : null!;

                byte[] normals = sourced ? signals.ReadChunkMcnr(chunk) ?? NeutralNormals() : NeutralNormals();
                byte[]? shadow = sourced ? signals.ReadChunkMcsh(chunk) : null;
                int flags = sourced ? signals.Flags[chunk] : 0;
                int holeMask = sourced ? signals.HoleMask[chunk] : 0;

                var textureIds = new List<uint>();
                var layerSlots = new List<int>();
                if (sourced)
                {
                    int[] chunkLayers = signals.ChunkLayerIds(chunk);
                    for (int layer = 0; layer < 4; layer++)
                    {
                        int local = chunkLayers[layer];
                        if (local != 0 && textureIndex.TryGetValue(
                                (source!.Rev, source.Map, source.TileX, source.TileY, local), out int global))
                        {
                            textureIds.Add(unchecked((uint)global));
                            layerSlots.Add(layer);
                        }
                    }
                }

                (IReadOnlyList<LkMclyEntry> layers, byte[]? alphaData) =
                    LkAdtAlphaEncoder.BuildLayers(textureIds, layerSlots, signals?.Alpha, cy, cx);

                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = flags,
                    AreaId = -1,
                    NLayers = layers.Count,
                    HoleMask = holeMask,
                    BaseHeight = devBase,
                    Heights = heights,
                    Normals = normals,
                    ShadowMap = shadow is { Length: 512 } ? shadow : null,
                    AlphaMapData = alphaData,
                    AlphaMapSize = alphaData?.Length ?? 0,
                    Layers = layers,
                    LiquidData = sourced ? signals.BuildLiquid(chunk) : null,
                    MccvColors = sourced ? signals.SliceMccv(chunk) : null,
                    PosX = ((32 - tile.TileY) * TileWorldSize) - (cy * (TileWorldSize / 16f)),
                    PosY = ((32 - tile.TileX) * TileWorldSize) - (cx * (TileWorldSize / 16f)),
                    PosZ = devBase,
                });
            }

            var adt = new LkAdtData
            {
                MapName = mapName,
                TileX = tile.TileX,
                TileY = tile.TileY,
                TextureNames = textureNames,
                Chunks = chunks,
            };
            byte[] outputBytes = LkAdtWriter.BuildBytePreserving(
                LkAdtWriter.Build(adt), tile.TileX, tile.TileY);
            LkAdtWriter.WriteBytePreserving(output, outputBytes);

            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                outputBytes, outputBytes, $"{mapName}_{tile.TileX}_{tile.TileY}");

            string adtSha = Sha256(outputBytes);
            for (int index = 0; index < tile.Chunks!.Count; index++)
            {
                PlanChunk entry = tile.Chunks[index];
                if (entry.Verdict == "sourced" && entry.Source is not null)
                {
                    PlanSource s = entry.Source;
                    chunkRows.Add(new RemixStitchManifest.ManifestRow(
                        "chunk", tile.TileX, tile.TileY, index % 16, index / 16,
                        "sourced", s.Rev, s.Map, s.TileX, s.TileY, s.ChunkX, s.ChunkY,
                        (float)s.Score, null, adtSha));
                }
                else
                {
                    chunkRows.Add(new RemixStitchManifest.ManifestRow(
                        "chunk", tile.TileX, tile.TileY, index % 16, index / 16,
                        "hole", null, null, null, null, null, null, null,
                        entry.HoleReason, adtSha));
                }
            }

            return new TileResult(tile.TileX, tile.TileY, tile.Mode, "written", null,
                outputBytes.Length, adtSha, validation.Valid, validation.Violations);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new TileResult(tile.TileX, tile.TileY, tile.Mode, "error", e.Message, 0, "", false, []);
        }
    }

    /// <summary>
    /// Mirrors <c>DonorBrushTransfer.FeatherNeighbourRing</c> (internal to Core.IO): feathers the
    /// one-chunk ring of hole chunks around the sourced chunks so the donor perimeter meets the
    /// flat hole datum without a cliff. Sourced chunks keep their own vertices; each ring chunk's
    /// interior is a Coons patch of its four edge deltas, so the shared edge keeps the donor
    /// height, the far edge stays at the flat base, and nothing two chunks away moves.
    /// </summary>
    internal static void FeatherNeighbourRing(
        float[] field, float[] baseField, IReadOnlySet<int> writtenChunks)
    {
        if (writtenChunks.Count == 0)
            return;
        var delta = new float[field.Length];
        for (int i = 0; i < delta.Length; i++)
            delta[i] = field[i] - baseField[i];

        var affected = new HashSet<int>();
        foreach (int chunk in writtenChunks)
        {
            int cx = chunk % 16, cy = chunk / 16;
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int nx = cx + dx, ny = cy + dy;
                if ((uint)nx < 16u && (uint)ny < 16u)
                    affected.Add((ny * 16) + nx);
            }
        }

        foreach (int chunk in affected)
        {
            if (writtenChunks.Contains(chunk))
                continue;
            int cx = chunk % 16, cy = chunk / 16;
            int x0 = cx * 16, y0 = cy * 16;
            for (int ly = 1; ly <= 15; ly++)
            for (int lx = 1; lx <= 15; lx++)
            {
                float u = lx / 16f, v = ly / 16f;
                float dW = delta[((y0 + ly) * 257) + x0];
                float dE = delta[((y0 + ly) * 257) + x0 + 16];
                float dN = delta[(y0 * 257) + x0 + lx];
                float dS = delta[((y0 + 16) * 257) + x0 + lx];
                float p00 = delta[(y0 * 257) + x0];
                float p10 = delta[(y0 * 257) + x0 + 16];
                float p01 = delta[((y0 + 16) * 257) + x0];
                float p11 = delta[((y0 + 16) * 257) + x0 + 16];
                float coons = ((1f - v) * dN) + (v * dS) + ((1f - u) * dW) + (u * dE)
                    - (((1f - u) * (1f - v) * p00) + (u * (1f - v) * p10)
                       + ((1f - u) * v * p01) + (u * v * p11));
                int index = ((y0 + ly) * 257) + x0 + lx;
                field[index] = baseField[index] + coons;
            }
        }
    }

    private static byte[] NeutralNormals()
    {
        var normals = new byte[448];
        for (int i = 0; i < 145; i++)
            normals[(i * 3) + 2] = 127;
        return normals;
    }

    private static string Sha256(byte[] bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    /// <summary>Per-chunk development base heights from the T003a chunk-dump (Z anchor).</summary>
    internal static float[] ReadChunkdumpBases(string chunkdumpDir, int tileX, int tileY)
    {
        string token = $"{tileX}_{tileY}";
        string path = Path.Combine(chunkdumpDir, $"development_{token}_chunkdump.bin");
        if (!File.Exists(path))
            path = Path.Combine(chunkdumpDir, $"{token}_chunkdump.bin");
        if (!File.Exists(path))
            throw new FileNotFoundException(
                $"no chunk-dump for development tile {token} under {chunkdumpDir}");
        byte[] bytes = File.ReadAllBytes(path);
        int floats = bytes.Length / sizeof(float);
        if (floats < ChunksPerTile * FloatsPerChunk)
            throw new InvalidDataException($"chunk-dump {token} is truncated: {floats} floats");
        var grid = new float[floats];
        Buffer.BlockCopy(bytes, 0, grid, 0, floats * sizeof(float));
        var bases = new float[ChunksPerTile];
        for (int chunk = 0; chunk < ChunksPerTile; chunk++)
            bases[chunk] = grid[chunk * FloatsPerChunk];
        return bases;
    }

    /// <summary>Tile-level donor signals read once per distinct donor tile.</summary>
    private sealed class DonorTileSignals
    {
        public required string Archive { get; init; }
        public required string Rev { get; init; }
        public required string Map { get; init; }
        public required int TileX { get; init; }
        public required int TileY { get; init; }

        public int[] Flags { get; private set; } = [];
        public ushort[] HoleMask { get; private set; } = [];
        public int[] LayerIds { get; private set; } = [];
        public byte[]? Mccv { get; private set; }
        public float[]? Alpha { get; private set; }
        public float[]? Height257 { get; private set; }
        public List<string> TextureNames { get; private set; } = [];

        public static DonorTileSignals Read(string archive, string rev, string map, int tileX, int tileY)
        {
            var signals = new DonorTileSignals
            {
                Archive = archive, Rev = ResolveRevisionId(archive, rev), Map = map, TileX = tileX, TileY = tileY,
            };
            string resolved = signals.Rev;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "mcnk_flags_16", tileX, tileY) is int[] flags
                && flags.Length >= ChunksPerTile)
                signals.Flags = flags;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "hole_mask_16", tileX, tileY) is ushort[] holes
                && holes.Length >= ChunksPerTile)
                signals.HoleMask = holes;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "mcly_texture_ids", tileX, tileY) is int[] layers
                && layers.Length >= ChunksPerTile * 4)
                signals.LayerIds = layers;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "mccv_rgb", tileX, tileY) is byte[] mccv)
                signals.Mccv = mccv;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "alpha_256", tileX, tileY) is float[] alpha
                && alpha.Length >= 256 * 256 * 4)
                signals.Alpha = alpha;
            if (DonorArchiveReader.ReadSignal(archive, resolved, map, "height_257", tileX, tileY) is float[] height
                && height.Length >= 257 * 257)
                signals.Height257 = height;
            DonorRaggedPayload? mtex = DonorArchiveReader.ReadRagged(
                archive, resolved, map, "mtex_texture_paths", tileX, tileY);
            signals.TextureNames = ParseStringRows(mtex);
            return signals;
        }

        /// <summary>
        /// The stitch plan records the donor <c>build_id</c> (e.g. <c>0_5_3_3368</c>), while the
        /// archive is addressed by revision id (<c>01M9Q6PN…</c>). Resolve the build id through
        /// <c>revisions/<rev>/zarr.json</c> attributes; a value that is already a revision id
        /// passes through unchanged.
        /// </summary>
        private static string ResolveRevisionId(string archive, string rev)
        {
            if (File.Exists(Path.Combine(archive, "revisions", rev, "zarr.json")))
                return rev;
            string revisionsRoot = Path.Combine(archive, "revisions");
            if (!Directory.Exists(revisionsRoot))
                return rev;
            // Several revision dirs can share a build_id (e.g. a 1-tile smoke harvest and the
            // full harvest). Pick the one with the most tiles.
            string best = rev;
            long bestTiles = -1;
            foreach (string dir in Directory.EnumerateDirectories(revisionsRoot))
            {
                string meta = Path.Combine(dir, "zarr.json");
                if (!File.Exists(meta))
                    continue;
                try
                {
                    using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(meta));
                    if (!doc.RootElement.TryGetProperty("attributes", out JsonElement attrs) ||
                        !attrs.TryGetProperty("build_id", out JsonElement build) ||
                        build.GetString() != rev)
                        continue;
                    long tiles = attrs.TryGetProperty("tile_count", out JsonElement count)
                        ? count.GetInt64()
                        : 0;
                    if (tiles > bestTiles)
                    {
                        bestTiles = tiles;
                        best = Path.GetFileName(dir);
                    }
                }
                catch (JsonException)
                {
                    // malformed revision metadata: keep scanning
                }
            }
            return best;
        }

        public float[]? ReadChunkMcvt(int chunk)
        {
            if (DonorArchiveReader.ReadChunkSignal(Archive, Rev, Map, "mcvt", TileX, TileY, chunk) is float[] mcvt)
                return mcvt;
            // 0.5.3 stores the dense 257x257 height field, not per-chunk mcvt. Sample the 145
            // packed chunk vertices and return them relative to the chunk's base height, the
            // same contract the mcvt signal carries.
            if (Height257 is null)
                return null;
            int cx = chunk % 16, cy = chunk / 16;
            var values = new float[145];
            int vertex = 0;
            for (int row = 0; row <= 16; row++)
            {
                int count = row % 2 == 0 ? 9 : 8;
                for (int j = 0; j < count; j++)
                {
                    int lx = row % 2 == 0 ? 2 * j : (2 * j) + 1;
                    values[vertex++] = Height257[((cy * 16) + row) * 257 + (cx * 16) + lx];
                }
            }
            float min = float.MaxValue;
            for (int i = 0; i < values.Length; i++)
            {
                if (values[i] != 0f && values[i] < min)
                    min = values[i];
            }
            float baseHeight = min == float.MaxValue ? 0f : min;
            for (int i = 0; i < values.Length; i++)
                values[i] -= baseHeight;
            return values;
        }

        public byte[]? ReadChunkMcnr(int chunk) =>
            DonorArchiveReader.ReadChunkSignal(Archive, Rev, Map, "mcnr", TileX, TileY, chunk) as byte[];

        public byte[]? ReadChunkMcsh(int chunk) =>
            DonorArchiveReader.ReadChunkSignal(Archive, Rev, Map, "mcsh", TileX, TileY, chunk) as byte[];

        public int[] ChunkLayerIds(int chunk)
        {
            var ids = new int[4];
            for (int layer = 0; layer < 4; layer++)
                ids[layer] = LayerIds.Length >= (chunk * 4) + 4 ? LayerIds[(chunk * 4) + layer] : 0;
            return ids;
        }

        public byte[]? SliceMccv(int chunk)
        {
            if (Mccv is null)
                return null;
            int row = chunk / 16, col = chunk % 16;
            const int size = 257;
            var values = new byte[145 * 4];
            int vertex = 0;
            for (int r = 0; r < 9; r++)
            {
                for (int c = 0; c < 9; c++)
                {
                    int source = (((row * 16) + (r * 2)) * size + ((col * 16) + (c * 2))) * 3;
                    WriteBgra(values, vertex++, Mccv, source);
                }

                if (r < 8)
                {
                    for (int c = 0; c < 8; c++)
                    {
                        int source = (((row * 16) + (r * 2) + 1) * size + ((col * 16) + (c * 2) + 1)) * 3;
                        WriteBgra(values, vertex++, Mccv, source);
                    }
                }
            }

            return values;
        }

        public AdtLiquidChunk? BuildLiquid(int chunk)
        {
            byte[]? present = DonorArchiveReader.ReadChunkSignal(
                Archive, Rev, Map, "liquid_present", TileX, TileY, chunk) as byte[];
            if (present is not { Length: >= 81 })
                return null;
            float[]? heights = DonorArchiveReader.ReadChunkSignal(
                Archive, Rev, Map, "liquid_height", TileX, TileY, chunk) as float[];
            byte[]? types = DonorArchiveReader.ReadChunkSignal(
                Archive, Rev, Map, "liquid_type_256", TileX, TileY, chunk) as byte[];
            bool any = false;
            float min = float.MaxValue, max = float.MinValue;
            for (int i = 0; i < 81; i++)
            {
                if (present[i] == 0)
                    continue;
                any = true;
                float value = heights is { Length: >= 81 } && !float.IsNaN(heights[i]) ? heights[i] : 0f;
                min = MathF.Min(min, value);
                max = MathF.Max(max, value);
            }

            if (!any)
                return null;
            var layerHeights = new float[81];
            for (int i = 0; i < 81; i++)
                layerHeights[i] = heights is { Length: >= 81 } && !float.IsNaN(heights[i]) ? heights[i] : min;
            ushort type = types is { Length: >= 81 } ? types[0] : (ushort)0;
            var layer = new AdtLiquidLayer(
                type, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth,
                min, max, 0, 0, 8, 8, null, layerHeights, null, null);
            return new AdtLiquidChunk(chunk, null, null, [layer]);
        }

        private static void WriteBgra(byte[] target, int vertex, byte[] grid, int source)
        {
            int offset = vertex * 4;
            target[offset] = grid[source + 2];
            target[offset + 1] = grid[source + 1];
            target[offset + 2] = grid[source];
            target[offset + 3] = 255;
        }

        private static List<string> ParseStringRows(DonorRaggedPayload? payload)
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
    }
}
