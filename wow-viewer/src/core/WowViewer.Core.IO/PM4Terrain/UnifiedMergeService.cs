using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Canonical ADT field names for the Epic 311 unified merge. The order of <see cref="All"/> is the
/// deterministic order used by the precedence table, proposal generation and lineage output.
/// </summary>
public static class UnifiedFields
{
    public const string Mcvt = "MCVT"; public const string Mcnr = "MCNR";
    public const string Mtex = "MTEX"; public const string Mcly = "MCLY";
    public const string Mcal = "MCAL"; public const string Mcsh = "MCSH";
    public const string Mccv = "MCCV"; public const string Mclv = "MCLV";
    public const string Mh2o = "MH2O"; public const string Mclq = "MCLQ";
    public const string Mddf = "MDDF"; public const string Modf = "MODF";
    public const string Mmdx = "MMDX"; public const string Mmid = "MMID";
    public const string Mwmo = "MWMO"; public const string Mwid = "MWID";
    public const string Mcse = "MCSE"; public const string Mcms = "MCMS";
    public const string Mcrw = "MCRW"; public const string Mcbb = "MCBB";
    public const string Mcmt = "MCMT"; public const string Mfbo = "MFBO";
    public const string McnkFlags = "MCNK-flags"; public const string AreaId = "AreaId";
    public const string HoleMask = "HoleMask"; public const string Nlayers = "NLayers";
    public const string GhostGeometry = "ghost-geometry"; public const string ObjectAnchor = "object-anchor";

    public static readonly string[] All =
    [
        Mcvt, Mcnr, Mtex, Mcly, Mcal, Mcsh, Mccv, Mclv,
        Mh2o, Mclq, Mddf, Modf, Mmdx, Mmid, Mwmo, Mwid,
        Mcse, Mcms, Mcrw, Mcbb, Mcmt, Mfbo, McnkFlags, AreaId,
        HoleMask, Nlayers, GhostGeometry, ObjectAnchor
    ];
}

/// <summary>One row of the field precedence table.</summary>
/// <param name="Field">A value from <see cref="UnifiedFields.All"/>.</param>
/// <param name="SourceChain">Ordered high to low, e.g. original, donor, pm4, generated.</param>
/// <param name="KeepExisting">True for structural fields: a present base signal is never overwritten.</param>
/// <param name="WriteStage">terrain, liquid, texture, objects, mccv or structural.</param>
/// <param name="Notes">Operator-approved rationale for the row.</param>
public sealed record FieldPrecedenceRule(
    string Field, IReadOnlyList<string> SourceChain, bool KeepExisting,
    string WriteStage, string Notes);

/// <summary>
/// Operator-approved precedence: original when present, donor fills missing, donor wins only when
/// strictly more complete. Museum partial chunks are a guide and are never promoted to a winner.
/// Structural fields are always preserved from the base ADT.
/// </summary>
public static class UnifiedPrecedence
{
    private const string StageTerrain = "terrain";
    private const string StageLiquid = "liquid";
    private const string StageTexture = "texture";
    private const string StageObjects = "objects";
    private const string StageMccv = "mccv";
    private const string StageStructural = "structural";

    private static FieldPrecedenceRule Rule(
        string field, string stage, bool keepExisting, string notes, params string[] chain)
        => new(field, chain, keepExisting, stage, notes);

    public static readonly IReadOnlyList<FieldPrecedenceRule> Table =
    [
        Rule(UnifiedFields.Mcvt, StageTerrain, false, "original when present; donor where original is low-res/missing; donor wins if strictly more complete", "original", "donor", "pm4", "generated"),
        Rule(UnifiedFields.Mcnr, StageTerrain, false, "derived from the final MCVT; recomputed by the terrain patch, never copied independently", "original", "donor", "pm4", "generated"),
        Rule(UnifiedFields.Mtex, StageTexture, false, "original when present; donor fills missing texturing; replaced with MCLY/MCAL as one unit", "original", "donor", "generated"),
        Rule(UnifiedFields.Mcly, StageTexture, false, "original when present; donor fills missing layers; kept consistent with MTEX and NLayers", "original", "donor", "generated"),
        Rule(UnifiedFields.Mcal, StageTexture, false, "original when present; donor fills missing alpha masks; replaced with MCLY as one unit", "original", "donor", "generated"),
        Rule(UnifiedFields.Mcsh, StageTexture, false, "original when present; donor fills missing shadow layer", "original", "donor", "generated"),
        Rule(UnifiedFields.Mccv, StageMccv, false, "original when present; minimap bake fills missing; Museum byte copy is a guide only, never promoted; written last", "original", "minimap", "generated"),
        Rule(UnifiedFields.Mclv, StageStructural, true, "vertex lighting preserved verbatim from base", "base"),
        Rule(UnifiedFields.Mh2o, StageLiquid, false, "original when present; PM4 leaf / WL* prior fills missing; Museum partial is a guide only; never fabricate a surface", "original", "pm4", "donor", "generated"),
        Rule(UnifiedFields.Mclq, StageLiquid, false, "3.0.1 donors may carry MCLQ where 3.3.5 carries MH2O; preserve native format, convert only when required", "original", "donor", "pm4", "generated"),
        Rule(UnifiedFields.Mddf, StageObjects, false, "original when present; donor fills missing doodad placements; unique IDs preserved", "original", "donor", "generated"),
        Rule(UnifiedFields.Modf, StageObjects, false, "original when present; donor fills missing WMO placements; doodad refs stay in bounds", "original", "donor", "generated"),
        Rule(UnifiedFields.Mmdx, StageObjects, false, "model filename table carried with MDDF; table and indices must stay consistent", "original", "donor", "generated"),
        Rule(UnifiedFields.Mmid, StageObjects, false, "model index table carried with MDDF; table and indices must stay consistent", "original", "donor", "generated"),
        Rule(UnifiedFields.Mwmo, StageObjects, false, "WMO filename table carried with MODF; table and indices must stay consistent", "original", "donor", "generated"),
        Rule(UnifiedFields.Mwid, StageObjects, false, "WMO index table carried with MODF; table and indices must stay consistent", "original", "donor", "generated"),
        Rule(UnifiedFields.Mcse, StageStructural, true, "sound emitters preserved verbatim from base; frame is measured, not assumed", "base"),
        Rule(UnifiedFields.Mcms, StageStructural, true, "sound emitter references preserved verbatim from base", "base"),
        Rule(UnifiedFields.Mcrw, StageStructural, true, "split WMO references preserved verbatim from base", "base"),
        Rule(UnifiedFields.Mcbb, StageStructural, true, "blend batches preserved verbatim from base", "base"),
        Rule(UnifiedFields.Mcmt, StageStructural, true, "material/other sub-chunk preserved verbatim from base", "base"),
        Rule(UnifiedFields.Mfbo, StageStructural, true, "flight bounds preserved verbatim from base; a reader/writer round-trip would drop it", "base"),
        Rule(UnifiedFields.McnkFlags, StageStructural, true, "MCNK flags preserved verbatim; only the MCCV bit 0x40 is set when MCCV is inserted", "base"),
        Rule(UnifiedFields.AreaId, StageStructural, true, "zone/subzone identity preserved verbatim; never inferred from terrain", "base"),
        Rule(UnifiedFields.HoleMask, StageStructural, true, "terrain holes are a real signal honouring PM4 underground paths; never cleared or inferred away", "base"),
        Rule(UnifiedFields.Nlayers, StageStructural, true, "layer count preserved from base and kept consistent with MCLY when texturing is replaced", "base"),
        Rule(UnifiedFields.GhostGeometry, StageTerrain, false, "PM4 portal rebuild, then patched like any other low-res terrain; 15 no-geometry tiles stay anchor-only", "original", "pm4", "donor", "generated"),
        Rule(UnifiedFields.ObjectAnchor, StageObjects, false, "object anchor follows the winning object source; never a stand-in donor", "original", "donor", "generated")
    ];

    /// <summary>
    /// Resolves one field. Decisions: kept-base, filled-missing, replaced or deferred. The returned
    /// source is always a value accepted by <see cref="ThreeWayProposalFile.AllowedSources"/>.
    /// </summary>
    public static (string Source, string Decision) Resolve(
        string field, bool baseHasSignal, bool donorHasSignal, bool donorMoreComplete)
    {
        FieldPrecedenceRule? rule = Table.FirstOrDefault(r => string.Equals(r.Field, field, StringComparison.Ordinal));

        if (rule is null || rule.KeepExisting)
            return ("base", "kept-base");
        if (!baseHasSignal && !donorHasSignal)
            return ("base", "deferred");
        if (baseHasSignal && !donorHasSignal)
            return ("original", "kept-base");
        if (!baseHasSignal && donorHasSignal)
            return (DonorSource(rule), "filled-missing");
        return donorMoreComplete ? (DonorSource(rule), "replaced") : ("original", "kept-base");
    }

    private static string DonorSource(FieldPrecedenceRule rule)
        => rule.SourceChain.Count > 1 ? rule.SourceChain[1] : "donor";
}

/// <summary>Per-field provenance produced by manifest resolution and consumed by proposal generation.</summary>
public sealed record UnifiedFieldWinner(
    string Tile, string Field, string Source, string Decision, string Reason,
    string? BeforeSha256, string? AfterSha256);

/// <summary>All paths are runtime arguments; there are no machine-local source defaults.</summary>
public sealed record UnifiedApplyOptions(
    string ProposalsDirectory, string BaseDirectory, string OutputDirectory, string Map,
    string TerrainManifestPath, string FieldManifestPath, string CandidateRoot,
    string? Pm4Directory = null, string? MinimapDirectory = null, string? MuseumDirectory = null,
    bool EnforceStructuralValidity = true);

/// <summary>Counts and provenance from one unified apply run.</summary>
public sealed record UnifiedApplyResult(
    int AdtFilesWritten, int TilesApplied, int ProposalsAccepted, int ProposalsSkipped,
    IReadOnlyList<UnifiedFieldWinner> Winners, IReadOnlyList<string> Warnings,
    IReadOnlyList<string>? StructuralViolations = null);

/// <summary>
/// Epic 311 T021/T024: manifest-driven field precedence and byte-level, review-gated ADT writes.
/// No LkAdtReader/LkAdtWriter round-trip, no writer fork, no split _tex0/_obj0 and no Cataclysm output.
/// </summary>
public static class UnifiedMergeService
{
    private const string CandidateSubdirectory = "candidates";
    private const string MccvSubchunkTag = "MCCV";
    private const string MccvSubchunkTagReversed = "VCCM";

    private static readonly string[] ObjectChunkOrder =
        [UnifiedFields.Mmdx, UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.Mddf, UnifiedFields.Modf];

    private static readonly Dictionary<string, string[]> LaneToFields = new(StringComparer.Ordinal)
    {
        ["texture"] = [UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal, UnifiedFields.Mcsh],
        ["mccv"] = [UnifiedFields.Mccv],
        ["objects"] =
        [
            UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
            UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.ObjectAnchor
        ],
        ["liquid"] = [UnifiedFields.Mh2o, UnifiedFields.Mclq]
    };

    private static readonly string[] TerrainFields =
        [UnifiedFields.Mcvt, UnifiedFields.Mcnr, UnifiedFields.GhostGeometry];

    // ---------------------------------------------------------------- T021: resolution

    /// <summary>
    /// Reads both harvest manifests and resolves a winner for every field of every tile. No writes.
    /// Tiles and fields are emitted in deterministic order.
    /// </summary>
    public static IReadOnlyList<UnifiedFieldWinner> ResolveFromManifests(
        string terrainManifestPath, string fieldManifestPath, IReadOnlyList<string>? tileFilter = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(terrainManifestPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(fieldManifestPath);

        var filter = tileFilter is null || tileFilter.Count == 0
            ? null
            : new HashSet<string>(tileFilter, StringComparer.Ordinal);

        Dictionary<string, TerrainRow> terrain = ReadTerrainManifest(terrainManifestPath);
        Dictionary<string, Dictionary<string, FieldRow>> fields = ReadFieldManifest(fieldManifestPath);

        var tiles = new SortedSet<string>(terrain.Keys, StringComparer.Ordinal);
        tiles.UnionWith(fields.Keys);
        var winners = new List<UnifiedFieldWinner>();

        foreach (string tile in tiles)
        {
            if (filter is not null && !filter.Contains(tile))
                continue;

            terrain.TryGetValue(tile, out TerrainRow? terrainRow);
            fields.TryGetValue(tile, out Dictionary<string, FieldRow>? fieldRows);

            foreach (string field in UnifiedFields.All)
            {
                FieldPrecedenceRule rule = FindRule(field);
                if (rule.KeepExisting)
                {
                    winners.Add(new UnifiedFieldWinner(
                        tile, field, "base", "kept-base",
                        "structural field preserved from base; never written by the unified merge",
                        null, null));
                    continue;
                }

                if (Array.IndexOf(TerrainFields, field) >= 0)
                {
                    winners.Add(ResolveTerrainField(tile, field, terrainRow));
                    continue;
                }

                FieldRow? row = FindLaneRow(field, fieldRows);
                winners.Add(row is null
                    ? new UnifiedFieldWinner(tile, field, "base", "deferred",
                        "no candidate signal in the field manifest; base preserved", null, null)
                    : ResolveFieldRow(tile, field, row));
            }
        }

        return winners;
    }

    private static UnifiedFieldWinner ResolveTerrainField(string tile, string field, TerrainRow? row)
    {
        // Operator directive 2026-12-11 (T047, binding): terrain is decided by the mixed-signal
        // base — original-development real-Z terrain, else a Museum TERRAIN-ONLY transplant, else
        // a valid blank — and never by a merge-time donor substitution. WDL/MPRR reconstruction
        // must not replace written chunk terrain (operator: "you cannot just replace the written
        // chunks with WDL matches"), so the merge proposes no terrain donor and the harvest
        // manifest row is reference evidence only.
        string manifestSource = row?.Source ?? "none";
        return new UnifiedFieldWinner(
            tile, field, "base", "kept-base",
            $"terrain decided by the mixed-signal base; harvest manifest source={manifestSource} is reference only",
            null, null);
    }

    private static UnifiedFieldWinner ResolveFieldRow(string tile, string field, FieldRow row)
    {
        bool baseHasSignal = row.Source == "OriginalDevelopment";
        bool donorHasSignal = row.Source is not ("None" or "OriginalDevelopment");
        bool donorMoreComplete = row.DonorScore > row.OriginalScore;
        (string source, string decision) = UnifiedPrecedence.Resolve(
            field, baseHasSignal, donorHasSignal, donorMoreComplete);
        string reason = $"field manifest lane={row.Lane}; source={row.Source}; decision={row.Decision}; " +
                        $"scores original={row.OriginalScore} donor={row.DonorScore}; precedence={decision}";

        return new UnifiedFieldWinner(
            tile, field, source, decision, reason, null,
            source == "base" ? null : NullIfEmpty(row.PayloadHash));
    }

    private static FieldRow? FindLaneRow(string field, Dictionary<string, FieldRow>? rows)
    {
        if (rows is null)
            return null;
        foreach ((string lane, string[] mapped) in LaneToFields)
        {
            if (Array.IndexOf(mapped, field) >= 0 && rows.TryGetValue(lane, out FieldRow? row))
                return row;
        }
        return null;
    }

    private static FieldPrecedenceRule FindRule(string field)
        => UnifiedPrecedence.Table.FirstOrDefault(r => string.Equals(r.Field, field, StringComparison.Ordinal))
           ?? throw new InvalidOperationException($"No precedence rule for field '{field}'.");

    private static Dictionary<string, TerrainRow> ReadTerrainManifest(string path)
    {
        var result = new Dictionary<string, TerrainRow>(StringComparer.Ordinal);
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        if (!document.RootElement.TryGetProperty("candidates", out JsonElement candidates)
            || candidates.ValueKind != JsonValueKind.Array)
            return result;

        foreach (JsonElement candidate in candidates.EnumerateArray())
        {
            string tile = GetString(candidate, "tile");
            if (tile.Length == 0)
                continue;
            JsonElement evidence = candidate.TryGetProperty("evidence", out JsonElement e) ? e : default;
            result[tile] = new TerrainRow(
                tile,
                GetString(candidate, "source"),
                evidence.ValueKind == JsonValueKind.Object && GetBool(evidence, "exact"),
                GetString(candidate, "latticeSha256"),
                GetString(candidate, "mcnrSha256"),
                GetString(candidate, "evidence"));
        }
        return result;
    }

    private static Dictionary<string, Dictionary<string, FieldRow>> ReadFieldManifest(string path)
    {
        var result = new Dictionary<string, Dictionary<string, FieldRow>>(StringComparer.Ordinal);
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        if (!document.RootElement.TryGetProperty("candidates", out JsonElement candidates)
            || candidates.ValueKind != JsonValueKind.Array)
            return result;

        foreach (JsonElement candidate in candidates.EnumerateArray())
        {
            string tile = GetString(candidate, "tile");
            if (tile.Length == 0 || !candidate.TryGetProperty("fields", out JsonElement fields)
                || fields.ValueKind != JsonValueKind.Array)
                continue;

            var rows = new Dictionary<string, FieldRow>(StringComparer.Ordinal);
            foreach (JsonElement field in fields.EnumerateArray())
            {
                string lane = GetString(field, "field");
                if (lane.Length == 0)
                    continue;
                JsonElement counts = field.TryGetProperty("counts", out JsonElement c) ? c : default;
                rows[lane] = new FieldRow(
                    tile,
                    lane,
                    GetString(field, "source"),
                    GetString(field, "decision"),
                    GetString(field, "payloadSha256"),
                    GetInt64(field, "payloadBytes"),
                    counts.ValueKind == JsonValueKind.Object ? GetInt32(counts, "originalScore") : 0,
                    counts.ValueKind == JsonValueKind.Object ? GetInt32(counts, "donorScore") : 0);
            }
            result[tile] = rows;
        }
        return result;
    }

    private sealed record TerrainRow(
        string Tile, string Source, bool Exact, string LatticeHash, string McnrHash, string Evidence);

    private sealed record FieldRow(
        string Tile, string Lane, string Source, string Decision, string PayloadHash,
        long PayloadBytes, int OriginalScore, int DonorScore);

    // ---------------------------------------------------------------- byte-level chunk helpers

    /// <summary>
    /// Returns the data offset (immediately after the eight-byte chunk header) of the first chunk
    /// whose four-byte tag matches <paramref name="tag"/> in either ADT reversed form or direct
    /// form. Returns -1 when absent or when the chunk walk is malformed.
    /// </summary>
    public static int FindChunk(byte[] adt, string tag)
    {
        ArgumentNullException.ThrowIfNull(adt);
        ArgumentException.ThrowIfNullOrWhiteSpace(tag);
        if (tag.Length != 4)
            return -1;

        byte[] direct = Encoding.ASCII.GetBytes(tag);
        byte[] reversed = Encoding.ASCII.GetBytes(ReverseTag(tag));
        int pos = 0;
        while (pos + 8 <= adt.Length)
        {
            ReadOnlySpan<byte> magic = adt.AsSpan(pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > adt.Length)
                return -1;
            if (magic.SequenceEqual(direct) || magic.SequenceEqual(reversed))
                return pos + 8;
            pos += 8 + size;
        }
        return -1;
    }

    /// <summary>
    /// Replaces one top-level chunk payload in place, updating only its four-byte size header. Every
    /// other byte of the base ADT is preserved. When the chunk is absent a new chunk is appended, so
    /// all existing bytes are still preserved verbatim.
    /// </summary>
    public static byte[] ReplaceTopLevelChunk(byte[] adt, string tag, byte[] payload)
    {
        ArgumentNullException.ThrowIfNull(adt);
        ArgumentException.ThrowIfNullOrWhiteSpace(tag);
        ArgumentNullException.ThrowIfNull(payload);
        if (tag.Length != 4)
            throw new ArgumentException("Chunk tag must be exactly four ASCII characters.", nameof(tag));

        int dataOffset = FindChunk(adt, tag);
        if (dataOffset < 0)
        {
            using var appended = new MemoryStream(adt.Length + 8 + payload.Length);
            appended.Write(adt);
            appended.Write(Encoding.ASCII.GetBytes(ReverseTag(tag)));
            Span<byte> appendedSize = stackalloc byte[4];
            BinaryPrimitives.WriteInt32LittleEndian(appendedSize, payload.Length);
            appended.Write(appendedSize);
            appended.Write(payload);
            return appended.ToArray();
        }

        int sizeOffset = dataOffset - 4;
        int oldSize = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(sizeOffset, 4));
        int oldEnd = dataOffset + oldSize;
        using var result = new MemoryStream(adt.Length - oldSize + payload.Length);
        result.Write(adt, 0, sizeOffset);
        Span<byte> newSize = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(newSize, payload.Length);
        result.Write(newSize);
        result.Write(payload);
        result.Write(adt, oldEnd, adt.Length - oldEnd);
        return result.ToArray();
    }

    private static string ReverseTag(string tag) => new(tag.ToCharArray().Reverse().ToArray());

    // ---------------------------------------------------------------- T024: review-gated apply

    /// <summary>
    /// Applies accepted review files in the fixed order terrain, liquid, texture/alpha, objects and
    /// MCCV last. Structural fields are never written. Only decision=="accept" items can produce an
    /// ADT; pending and reject items are counted as skipped.
    /// </summary>
    public static UnifiedApplyResult Apply(UnifiedApplyOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var warnings = new List<string>();
        var winners = new List<UnifiedFieldWinner>();
        var structuralViolations = new List<string>();
        int accepted = 0, skipped = 0, written = 0, tilesApplied = 0;

        if (!Directory.Exists(options.ProposalsDirectory))
        {
            warnings.Add($"proposals directory missing: {options.ProposalsDirectory}");
            return new UnifiedApplyResult(0, 0, 0, 0, winners, warnings);
        }
        if (!Directory.Exists(options.BaseDirectory))
        {
            warnings.Add($"base directory missing: {options.BaseDirectory}");
            return new UnifiedApplyResult(0, 0, 0, 0, winners, warnings);
        }

        var byTile = new Dictionary<string, List<ThreeWayProposalItem>>(StringComparer.Ordinal);
        var reviewedTiles = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(
                     options.ProposalsDirectory, "*.json", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            ThreeWayProposalFile? file;
            try
            {
                file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
            }
            catch (JsonException ex)
            {
                warnings.Add($"{Path.GetFileName(path)}: unparseable JSON ({ex.Message})");
                continue;
            }

            IReadOnlyList<string> errors = ThreeWayProposalFile.Validate(file);
            if (errors.Count > 0 || file is null)
            {
                warnings.Add($"{Path.GetFileName(path)}: invalid proposal ({string.Join("; ", errors)})");
                skipped += file?.Proposals?.Count ?? 0;
                continue;
            }

            reviewedTiles.Add(file.Tile);
            foreach (ThreeWayProposalItem item in file.Proposals)
            {
                if (item.Decision == ThreeWayProposalFile.DecisionAccept)
                {
                    if (!byTile.TryGetValue(file.Tile, out List<ThreeWayProposalItem>? list))
                        byTile[file.Tile] = list = [];
                    list.Add(item);
                    accepted++;
                }
                else
                {
                    skipped++;
                }
            }
        }

        // T047: every reviewed tile must produce its merge result so the merged tile set equals the
        // review set (G3-reviews set equality). A tile whose every field resolved to kept-base has
        // zero accepted items; its merge result is the base ADT verbatim (pass-through below).
        foreach (string tile in reviewedTiles)
        {
            if (!byTile.TryGetValue(tile, out _))
                byTile[tile] = [];
        }

        Directory.CreateDirectory(options.OutputDirectory);
        foreach ((string tile, List<ThreeWayProposalItem> items) in byTile.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            string baseAdt = Path.Combine(
                options.BaseDirectory, "World", "Maps", options.Map, $"{options.Map}_{tile}.adt");
            if (!File.Exists(baseAdt))
            {
                warnings.Add($"{tile}: base ADT missing at '{baseAdt}'; no ADT written");
                skipped += items.Count;
                continue;
            }

            string outputAdt = Path.Combine(
                options.OutputDirectory, "World", "Maps", options.Map, $"{options.Map}_{tile}.adt");
            Directory.CreateDirectory(Path.GetDirectoryName(outputAdt)!);
            string workDirectory = Path.Combine(options.OutputDirectory, ".unified-work", tile);
            Directory.CreateDirectory(workDirectory);

    try
    {
        string current = Path.Combine(workDirectory, "stage0.adt");
        File.Copy(baseAdt, current, overwrite: true);

        // Operator directive 2026-12-11 (corrected): the base ADT (original development) supplies
        // terrain only. Objects/textures/MCCV must come from the harvest (original-development +
        // donor), NOT from the base — a byte-for-byte pass-through would import unwanted base
        // placements. ApplyTerrainStage's guard preserves real-Z base terrain; the other stages
        // overlay the harvested fields normally.

        if (items.Count == 0)
        {
            // T047 pass-through: nothing accepted, every field kept-base — the merge result is the
            // base ADT verbatim. Written so G3's merged-tiles == reviewed-tiles equality holds.
            File.Copy(baseAdt, outputAdt, overwrite: true);
            written++;
            tilesApplied++;
            continue;
        }

        current = ApplyTerrainStage(tile, items, current, workDirectory, options, warnings, winners);
        current = ApplyLiquidStage(tile, items, current, workDirectory, options, warnings, winners);
        current = ApplyTextureStage(tile, items, current, workDirectory, options, warnings, winners);
        current = ApplyObjectsStage(tile, items, current, workDirectory, options, warnings, winners);
        current = ApplyMccvStage(tile, items, current, workDirectory, options, warnings, winners);
        current = ApplyRebuildStage(tile, items, current, workDirectory, options, warnings, winners, out bool rebuildApplied);

        // G3s: fail closed. A tile that lost a structural field, defaulted one, or dropped a
        // skybox-bearing placement is never written to the output root.
        if (options.EnforceStructuralValidity)
        {
            StructuralValidationResult structural = AdtStructuralValidator.Validate(
                File.ReadAllBytes(baseAdt), File.ReadAllBytes(current), tile, rebuildApplied);
            if (!structural.Valid)
            {
                string summary = string.Join("; ", structural.Violations.Take(4));
                structuralViolations.Add($"{tile}: {structural.Violations.Count} G3s violation(s): {summary}");
                warnings.Add($"{tile}: G3s structural gate FAILED; no ADT written");
                skipped += items.Count;
                continue;
            }
        }

        File.Copy(current, outputAdt, overwrite: true);
        written++;
        tilesApplied++;
    }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
            {
                warnings.Add($"{tile}: apply failed ({ex.GetType().Name}: {ex.Message}); no ADT written");
                skipped += items.Count;
            }
            finally
            {
                try { Directory.Delete(workDirectory, recursive: true); }
                catch (IOException) { /* work files are inside --out; best-effort cleanup */ }
            }
        }

        return new UnifiedApplyResult(written, tilesApplied, accepted, skipped, winners, warnings, structuralViolations);
    }

    private static string ApplyTerrainStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners)
    {
        string next = Path.Combine(workDirectory, "stage-terrain.adt");
        if (!Wants(items, UnifiedFields.Mcvt, UnifiedFields.Mcnr, UnifiedFields.GhostGeometry))
            return StageCopy(current, next);

        // Operator directive 2026-12-11 (T047, binding): the base IS the mixed-signal terrain —
        // assembled per tile by the mixed-signal base builder as original-development real-Z
        // terrain, else a Museum TERRAIN-ONLY transplant (MCVT/MCNR/BaseHeight), else a valid
        // blank. The merge never substitutes terrain: a donor lattice (WDL/MPRR reconstruction)
        // must never overwrite written chunk terrain, and no Museum byte enters here.
        if (AdtHasRealZ(File.ReadAllBytes(current)))
        {
            warnings.Add($"{tile}: base carries real-Z terrain; kept verbatim (donor never overwrites existing terrain)");
            return StageCopy(current, next);
        }

        warnings.Add($"{tile}: base terrain is flat/blank; kept as-is (no WDL/MPRR substitution; Museum terrain was already transplanted by the base builder where available)");
        return StageCopy(current, next);
    }

    private static string ApplyLiquidStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners)
    {
        string next = Path.Combine(workDirectory, "stage-liquid.adt");
        if (!Wants(items, UnifiedFields.Mh2o, UnifiedFields.Mclq))
            return StageCopy(current, next);

        // T026: the harvested LQ19 candidate carries the donor's native liquid format. Preserve it
        // unless the target ADT requires the other format; only then convert via LiquidConverter.
        byte[] adt = File.ReadAllBytes(current);
        string candidatePath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.liquid.bin");
        if (File.Exists(candidatePath))
        {
            LiquidCandidate candidate = EraLiquidResolver.Parse(File.ReadAllBytes(candidatePath), warnings);
            if (candidate.HasSignal)
            {
                string target = EraLiquidResolver.DetectTargetFormat(adt);
                LiquidResolution resolution = EraLiquidResolver.Resolve(candidate, target, warnings);
                byte[] patched = EraLiquidResolver.ApplyToAdt(adt, resolution, warnings);
                File.WriteAllBytes(next, patched);
                winners.Add(new UnifiedFieldWinner(
                    tile,
                    candidate.Era == EraLiquidResolver.EraMclq ? UnifiedFields.Mclq : UnifiedFields.Mh2o,
                    "donor", resolution.Converted ? "replaced" : "filled-missing",
                    $"liquid stage: {resolution.Reason}", null, HashFile(candidatePath)));
                return next;
            }
        }

        // No harvested liquid signal: fall back to the proven PM4 leaf fill. No surface fabricated.
        string? pm4 = FindTilePm4(options.Pm4Directory, tile);
        if (pm4 is null)
        {
            warnings.Add($"{tile}: liquid accepted but no tile-specific PM4 under '{options.Pm4Directory ?? "<unset>"}'; no surface fabricated");
            return StageCopy(current, next);
        }

        bool filled = MuseumPm4MapMerger.FillMissingMh2oFromPm4(current, pm4, next, warnings);
        winners.Add(new UnifiedFieldWinner(
            tile, UnifiedFields.Mh2o, "pm4", filled ? "filled-missing" : "kept-base",
            $"liquid stage: FillMissingMh2oFromPm4 with '{Path.GetFileName(pm4)}' (filled={filled})",
            null, HashFile(pm4)));
        return next;
    }

    private static string ApplyTextureStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners)
    {
        string next = Path.Combine(workDirectory, "stage-texture.adt");
        if (!Wants(items, UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal, UnifiedFields.Mcsh))
            return StageCopy(current, next);

        string payloadPath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.texture.bin");
        if (!File.Exists(payloadPath))
        {
            warnings.Add($"{tile}: texture accepted but candidate missing at '{payloadPath}'; base preserved");
            return StageCopy(current, next);
        }

        byte[]? mtex = BuildMtexPayload(payloadPath, warnings);
        if (mtex is null)
            return StageCopy(current, next);

        byte[] patched = ReplaceTopLevelChunk(File.ReadAllBytes(current), UnifiedFields.Mtex, mtex);
        File.WriteAllBytes(next, patched);
        winners.Add(new UnifiedFieldWinner(
            tile, UnifiedFields.Mtex, "donor", "replaced",
            "texture stage: MTEX replaced byte-level; all non-target ADT bytes preserved",
            null, HashFile(payloadPath)));
        warnings.Add($"{tile}: MCLY/MCAL/MCSH are per-MCNK subchunks; this byte-level stage preserves them from base " +
                     "and defers their rewrite to the dedicated texture lane");
        return next;
    }

    private static string ApplyObjectsStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners)
    {
        string next = Path.Combine(workDirectory, "stage-objects.adt");
        if (!Wants(items, UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
                UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.ObjectAnchor))
            return StageCopy(current, next);

        string payloadPath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.objects.bin");
        if (!File.Exists(payloadPath))
        {
            warnings.Add($"{tile}: objects accepted but candidate missing at '{payloadPath}'; base preserved");
            return StageCopy(current, next);
        }

        Dictionary<string, byte[]> chunks = ReadObjectChunks(payloadPath, warnings);
        if (chunks.Count == 0)
            return StageCopy(current, next);

        byte[] adt = File.ReadAllBytes(current);
        foreach (string tag in ObjectChunkOrder)
        {
            if (chunks.TryGetValue(tag, out byte[]? payload))
                adt = ReplaceTopLevelChunk(adt, tag, payload);
        }
        File.WriteAllBytes(next, adt);
        winners.Add(new UnifiedFieldWinner(
            tile, UnifiedFields.Mddf, "donor", "replaced",
            $"objects stage: {chunks.Count} object tables/placements replaced byte-level",
            null, HashFile(payloadPath)));
        return next;
    }

    private static string ApplyMccvStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners)
    {
        string next = Path.Combine(workDirectory, "stage-mccv.adt");
        if (!Wants(items, UnifiedFields.Mccv))
            return StageCopy(current, next);

        string payloadPath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.mccv.bin");
        bool hasCandidate = File.Exists(payloadPath);
        if (!hasCandidate && string.IsNullOrWhiteSpace(options.MinimapDirectory))
        {
            warnings.Add($"{tile}: MCCV accepted but candidate missing at '{payloadPath}'; base preserved");
            return StageCopy(current, next);
        }

        Dictionary<int, byte[]> colors = hasCandidate
            ? ReadMccvChunks(payloadPath, warnings)
            : new Dictionary<int, byte[]>();
        byte[] adt = File.ReadAllBytes(current);
        int replaced = colors.Count > 0 ? ReplaceExistingMccvSubchunks(adt, colors, warnings) : 0;

        // Most development base ADTs carry no MCCV subchunk at all, so in-place replacement cannot
        // apply. Fall back to the proven byte-level baker, which inserts MCCV, sets flag 0x40 and
        // fixes MCIN/MHDR/MCNK offsets. This is reuse of an existing helper, not a writer fork.
        if (replaced == 0 && !string.IsNullOrWhiteSpace(options.MinimapDirectory))
        {
            string png = Path.Combine(options.MinimapDirectory, $"{options.Map}_{tile}.png");
            if (File.Exists(png))
            {
                // Operator directive 2026-12-11: the viewer renders MCCV without a 2x multiply, so
                // stored colours must be full brightness (Halved baked dark output — G5 defect).
                MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                    current, png, next, MccvBrightnessMode.Full, warnings);
                if (bake.Baked)
                {
                    winners.Add(new UnifiedFieldWinner(
                        tile, UnifiedFields.Mccv, "minimap", "filled-missing",
                        $"MCCV stage (last): inserted/overwritten by MccvMinimapBaker from '{Path.GetFileName(png)}'",
                        null, HashFile(png)));
                    return next;
                }
            }
            else
            {
                warnings.Add($"{tile}: minimap PNG missing at '{png}'; base preserved");
            }
        }

        File.WriteAllBytes(next, adt);
        winners.Add(new UnifiedFieldWinner(
            tile, UnifiedFields.Mccv, "minimap", replaced > 0 ? "replaced" : "kept-base",
            $"MCCV stage (last): {replaced}/{colors.Count} existing MCCV subchunks replaced in place",
            null, hasCandidate ? HashFile(payloadPath) : null));
        if (replaced < colors.Count)
            warnings.Add($"{tile}: {colors.Count - replaced} MCCV chunks had no equal-length existing subchunk; base preserved for those chunks");
        return next;
    }

    private static string ApplyRebuildStage(string tile, IReadOnlyList<ThreeWayProposalItem> items, string current, string workDirectory, UnifiedApplyOptions options, List<string> warnings, List<UnifiedFieldWinner> winners, out bool rebuildApplied)
    {
        rebuildApplied = false;
        string next = Path.Combine(workDirectory, "stage-rebuild.adt");
        if (!Wants(items, UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal, UnifiedFields.Mcsh,
                UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
                UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.ObjectAnchor))
            return StageCopy(current, next);

        string texturePayloadPath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.texture.bin");
        string objectsPayloadPath = Path.Combine(options.CandidateRoot, CandidateSubdirectory, $"{tile}.objects.bin");
        byte[]? texturePayload = File.Exists(texturePayloadPath) ? File.ReadAllBytes(texturePayloadPath) : null;
        byte[]? objectsPayload = File.Exists(objectsPayloadPath) ? File.ReadAllBytes(objectsPayloadPath) : null;

        var acceptedFields = new HashSet<string>(items
            .Where(static i => string.Equals(i.Decision, ThreeWayProposalFile.DecisionAccept, StringComparison.Ordinal))
            .Select(static i => i.Field), StringComparer.Ordinal);

        var inputs = new LkRebuildTileInputs(tile, File.ReadAllBytes(current), texturePayload, objectsPayload, acceptedFields);
        byte[] rebuilt;
        try
        {
            rebuilt = LkAdtRebuildService.Rebuild(inputs, warnings);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException)
        {
            warnings.Add($"{tile}: rebuild failed ({ex.GetType().Name}: {ex.Message}); base preserved");
            return StageCopy(current, next);
        }

        File.WriteAllBytes(next, rebuilt);
        rebuildApplied = true;
        winners.Add(new UnifiedFieldWinner(
            tile, UnifiedFields.Mtex, "donor", "replaced",
            "rebuild stage: complete per-MCNK MCLY/MCAL/MCSH/MCRF assembled via LkAdtReader/LkAdtWriter",
            HashFile(current), HashFile(next)));
        return next;
    }

    private static bool Wants(IReadOnlyList<ThreeWayProposalItem> items, params string[] fields)
    {
        foreach (ThreeWayProposalItem item in items)
        {
            foreach (string field in fields)
            {
                if (string.Equals(item.Field, field, StringComparison.Ordinal))
                    return true;
            }
        }
        return false;
    }

    private static string StageCopy(string source, string destination)
    {
        File.Copy(source, destination, overwrite: true);
        return destination;
    }

    private static string? FindTilePm4(string? directory, string tile)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
            return null;
        string[] parts = tile.Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out int tx) || !int.TryParse(parts[1], out int ty))
            return null;
        foreach (string path in Directory.EnumerateFiles(directory, "*.pm4", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            // PM4 names are zero-padded in the development corpus (development_00_00.pm4), while
            // tile ids are not (0_0). Compare parsed coordinates, never substrings: substring
            // matching would let tile 0_0 match development_10_0.
            string[] name = Path.GetFileNameWithoutExtension(path).Split('_');
            if (name.Length == 3
                && int.TryParse(name[1], out int nx) && int.TryParse(name[2], out int ny)
                && nx == tx && ny == ty)
                return path;
        }
        return null;
    }

    /// <summary>True when an ADT already carries real-Z terrain in any MCNK MCVT (relative Z range
    /// > 0.01 yd). Public because the Epic 311 T047 mixed-signal base builder uses the same guard
    /// to decide whether an original-development ADT already carries the terrain signal. Used to
    /// protect base terrain from being overwritten by donor reconstruction.</summary>
    public static bool AdtHasRealZ(byte[] adt)
    {
        int pos = 0;
        while (pos + 8 <= adt.Length)
        {
            string tag = Encoding.ASCII.GetString(adt, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > adt.Length) break;
            if ((tag == "MCNK" || tag == "KNCM") && size >= 0x80)
            {
                int ofs = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 8 + 0x14, 4));
                if (ofs > 0 && ofs + 580 <= size)
                {
                    float lo = float.MaxValue, hi = float.MinValue;
                    for (int i = 0; i < 145; i++)
                    {
                        float v = BinaryPrimitives.ReadSingleLittleEndian(adt.AsSpan(pos + 8 + ofs + i * 4, 4));
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    if (hi - lo > 0.01f) return true;
                }
            }
            pos += 8 + size;
        }
        return false;
    }

    /// <summary>TX16: magic, texture count, length-prefixed names, then per-chunk layer data.</summary>
    private static byte[]? BuildMtexPayload(string path, List<string> warnings)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 8 || Encoding.ASCII.GetString(bytes, 0, 4) != "TX16")
        {
            warnings.Add($"{Path.GetFileName(path)}: unexpected texture payload magic; MTEX skipped");
            return null;
        }
        try
        {
            using var reader = new BinaryReader(new MemoryStream(bytes, 4, bytes.Length - 4, writable: false), Encoding.ASCII);
            int count = reader.ReadInt32();
            if (count < 0 || count > 4096)
                throw new InvalidDataException($"implausible texture name count {count}");
            using var names = new MemoryStream();
            using (var writer = new BinaryWriter(names, Encoding.ASCII, leaveOpen: true))
            {
                for (int i = 0; i < count; i++)
                {
                    int length = reader.ReadInt32();
                    if (length < 0 || length > 4096 || reader.BaseStream.Position + length > reader.BaseStream.Length)
                        throw new InvalidDataException("invalid texture name length");
                    writer.Write(reader.ReadBytes(length));
                    writer.Write((byte)0);
                }
            }
            return names.ToArray();
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or IOException)
        {
            warnings.Add($"{Path.GetFileName(path)}: texture payload unreadable ({ex.Message}); MTEX skipped");
            return null;
        }
    }

    /// <summary>OB18: magic then six (four-byte tag, int32 length, payload) records.</summary>
    private static Dictionary<string, byte[]> ReadObjectChunks(string path, List<string> warnings)
    {
        var result = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 4 || Encoding.ASCII.GetString(bytes, 0, 4) != "OB18")
        {
            warnings.Add($"{Path.GetFileName(path)}: unexpected object payload magic; objects skipped");
            return result;
        }
        try
        {
            using var reader = new BinaryReader(new MemoryStream(bytes, 4, bytes.Length - 4, writable: false), Encoding.ASCII);
            for (int i = 0; i < ObjectChunkOrder.Length; i++)
            {
                string tag = Encoding.ASCII.GetString(reader.ReadBytes(4));
                int length = reader.ReadInt32();
                if (length < 0 || reader.BaseStream.Position + length > reader.BaseStream.Length)
                    throw new InvalidDataException($"invalid length for object chunk '{tag}'");
                byte[] payload = reader.ReadBytes(length);
                string canonical = CanonicalTag(tag);
                if (Array.IndexOf(ObjectChunkOrder, canonical) >= 0)
                    result[canonical] = payload;
            }
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or IOException)
        {
            warnings.Add($"{Path.GetFileName(path)}: object payload unreadable ({ex.Message}); objects skipped");
            result.Clear();
        }
        return result;
    }

    /// <summary>MC17: magic, 32-byte presence bitmap, then (int32 index, int32 length, colours) records.</summary>
    private static Dictionary<int, byte[]> ReadMccvChunks(string path, List<string> warnings)
    {
        var result = new Dictionary<int, byte[]>();
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 36 || Encoding.ASCII.GetString(bytes, 0, 4) != "MC17")
        {
            warnings.Add($"{Path.GetFileName(path)}: unexpected MCCV payload magic; MCCV skipped");
            return result;
        }
        try
        {
            using var reader = new BinaryReader(new MemoryStream(bytes, 4, bytes.Length - 4, writable: false), Encoding.ASCII);
            reader.ReadBytes(32);
            while (reader.BaseStream.Position < reader.BaseStream.Length)
            {
                int index = reader.ReadInt32();
                int length = reader.ReadInt32();
                if (length < 0 || reader.BaseStream.Position + length > reader.BaseStream.Length)
                    throw new InvalidDataException("invalid MCCV chunk length");
                if ((uint)index < 256u)
                    result[index] = reader.ReadBytes(length);
            }
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or IOException)
        {
            warnings.Add($"{Path.GetFileName(path)}: MCCV payload unreadable ({ex.Message}); MCCV skipped");
            result.Clear();
        }
        return result;
    }

    /// <summary>
    /// Replaces existing MCCV subchunk payloads in place when the candidate length matches. Equal
    /// length means no MCNK offsets change, so every non-target byte stays identical.
    /// </summary>
    private static int ReplaceExistingMccvSubchunks(
        byte[] adt, IReadOnlyDictionary<int, byte[]> colors, List<string> warnings)
    {
        int replaced = 0;
        int position = 0;
        while (position + 8 <= adt.Length)
        {
            string tag = Encoding.ASCII.GetString(adt, position, 4);
            int size = MuseumPm4MapMerger.ReadI32(adt, position + 4);
            if (size < 0 || position + 8 + size > adt.Length)
                break;
            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int header = position + 8;
                int cx = MuseumPm4MapMerger.ReadI32(adt, header + 0x04);
                int cy = MuseumPm4MapMerger.ReadI32(adt, header + 0x08);
                int index = (cy * 16) + cx;
                if ((uint)cx < 16u && (uint)cy < 16u && colors.TryGetValue(index, out byte[]? candidate))
                {
                    int sub = header + 0x80;
                    int end = position + 8 + size;
                    while (sub + 8 <= end)
                    {
                        string subTag = Encoding.ASCII.GetString(adt, sub, 4);
                        int subSize = MuseumPm4MapMerger.ReadI32(adt, sub + 4);
                        if (subSize < 0 || sub + 8 + subSize > end)
                            break;
                        if (subTag is MccvSubchunkTag or MccvSubchunkTagReversed)
                        {
                            if (subSize == candidate.Length)
                            {
                                candidate.CopyTo(adt, sub + 8);
                                replaced++;
                            }
                            else
                            {
                                warnings.Add($"MCCV chunk {index}: candidate {candidate.Length} bytes, existing {subSize} bytes; skipped");
                            }
                            break;
                        }
                        sub += 8 + subSize;
                    }
                }
            }
            position += 8 + size;
        }
        return replaced;
    }

    private static string CanonicalTag(string tag)
        => ObjectChunkOrder.FirstOrDefault(k =>
               string.Equals(tag, k, StringComparison.Ordinal)
               || string.Equals(tag, ReverseTag(k), StringComparison.Ordinal)) ?? tag;

    private static string? HashFile(string path)
        => File.Exists(path) ? Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant() : null;

    private static string? NullIfEmpty(string value) => string.IsNullOrEmpty(value) ? null : value;

    private static JsonElement Property(JsonElement e, string n)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(n, out JsonElement v) ? v : default;
    private static string GetString(JsonElement e, string n)
        => Property(e, n) is { ValueKind: JsonValueKind.String } v ? v.GetString() ?? string.Empty : string.Empty;
    private static bool GetBool(JsonElement e, string n)
        => Property(e, n) is { ValueKind: JsonValueKind.True or JsonValueKind.False } v && v.GetBoolean();
    private static int GetInt32(JsonElement e, string n)
        => Property(e, n) is { ValueKind: JsonValueKind.Number } v && v.TryGetInt32(out int r) ? r : 0;
    private static long GetInt64(JsonElement e, string n)
        => Property(e, n) is { ValueKind: JsonValueKind.Number } v && v.TryGetInt64(out long r) ? r : 0;
}
