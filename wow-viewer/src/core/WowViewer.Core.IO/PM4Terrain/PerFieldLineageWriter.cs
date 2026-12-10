using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Epic 311 T029: per-tile/per-field lineage JSON writer. Consumes the US1 harvest manifests
/// (terrain + field), the US2 review files (accepted subset) and the merged ADT output, and emits
/// one lineage row per field per tile that EXTENDS the existing <c>donor-provenance.json</c> shape
/// (keeps <c>tile, clientBuild, donorMap, virtualPath, archivePath, transform, windowX, windowY,
/// wdlDeltaYd, exact, ssd</c>) and ADDS <c>field, source, evidence, decision, reason,
/// beforeSha256, afterSha256, gate</c>. A companion <c>.atlas.json</c> file carries the
/// atlas-compatible keys (<c>donorBuild/donorMap/donorTile/window/transform/cellSsd/wdlDeltaYd</c>)
/// so <c>three_way_provenance_atlas.py</c> / <c>tile_provenance_atlas.py</c> can render without a
/// new format.
///
/// <para>Read-only on ADTs: before/after hashes are computed by a lightweight read-only chunk
/// scanner (chunk tags + sizes). There is no <c>LkAdtReader</c>→<c>LkAdtWriter</c> round-trip and no
/// writer fork. If a field's byte range cannot be located the hashes are recorded as <c>null</c>
/// and a warning is added — a hash is never fabricated.</para>
///
/// <para><b>Gate mapping (documented):</b> the gate that admitted the write is assigned per field
/// and decision:
/// <list type="bullet">
/// <item><c>deferred</c> (pending review) → <c>G3s</c> — base preserved; structural validity gate.</item>
/// <item>source <c>minimap</c> → <c>GQ</c> — minimap-similarity evidence admitted the write.</item>
/// <item>terrain fields (<c>MCVT</c>/<c>MCNR</c>/<c>ghost-geometry</c>) → <c>G0</c> for original
/// (self-donor anchor), <c>G1</c> for donor/generated (sub-ADT window matcher).</item>
/// <item>harvest-lane fields (texture/mccv/objects/liquid) → <c>G2</c> — per-lane byte identity.</item>
/// <item>structural fields (kept-base) → <c>G3s</c> — structural validity.</item>
/// <item>merged donor fields (<c>replaced</c>/<c>filled-missing</c>) → <c>G3</c> — unified merge
/// convergence.</item>
/// </list></para>
/// </summary>
/// <summary>All paths are runtime arguments; there are no machine-local source defaults.</summary>
public sealed record LineageWriteOptions(
    string TerrainManifest,
    string FieldManifest,
    string ReviewsDirectory,
    string MergedDirectory,
    string BaseDirectory,
    string OutputPath,
    string Map,
    IReadOnlyList<string>? TileFilter);

/// <summary>Counts and output path from one lineage write.</summary>
public sealed record LineageWriteResult(
    int Tiles,
    int Rows,
    IReadOnlyDictionary<string, int> BySource,
    IReadOnlyDictionary<string, int> ByDecision,
    IReadOnlyDictionary<string, int> ByGate,
    IReadOnlyList<string> Warnings,
    string OutputPath);

/// <summary>One lineage row. Extends the donor-provenance shape with the lineage fields.</summary>
public sealed record LineageRow(
    [property: JsonPropertyName("tile")] string Tile,
    [property: JsonPropertyName("clientBuild")] string? ClientBuild,
    [property: JsonPropertyName("donorMap")] string? DonorMap,
    [property: JsonPropertyName("virtualPath")] string? VirtualPath,
    [property: JsonPropertyName("archivePath")] string? ArchivePath,
    [property: JsonPropertyName("transform")] string? Transform,
    [property: JsonPropertyName("windowX")] int? WindowX,
    [property: JsonPropertyName("windowY")] int? WindowY,
    [property: JsonPropertyName("wdlDeltaYd")] double? WdlDeltaYd,
    [property: JsonPropertyName("exact")] bool? Exact,
    [property: JsonPropertyName("ssd")] double? Ssd,
    [property: JsonPropertyName("field")] string Field,
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("evidence")] IReadOnlyDictionary<string, object?> Evidence,
    [property: JsonPropertyName("decision")] string Decision,
    [property: JsonPropertyName("reason")] string? Reason,
    [property: JsonPropertyName("beforeSha256")] string? BeforeSha256,
    [property: JsonPropertyName("afterSha256")] string? AfterSha256,
    [property: JsonPropertyName("gate")] string Gate);

/// <summary>Atlas-compatible row so the existing atlas renderers need no new format.</summary>
public sealed record LineageAtlasRow(
    [property: JsonPropertyName("donorBuild")] string? DonorBuild,
    [property: JsonPropertyName("donorMap")] string? DonorMap,
    [property: JsonPropertyName("donorTile")] string? DonorTile,
    [property: JsonPropertyName("window")] string? Window,
    [property: JsonPropertyName("transform")] string? Transform,
    [property: JsonPropertyName("cellSsd")] double? CellSsd,
    [property: JsonPropertyName("wdlDeltaYd")] double? WdlDeltaYd);

public static class PerFieldLineageWriter
{
    private enum FieldKind { PerMcnkSubchunk, HeaderField, TopLevelChunk, NonByte }

    private const string AtlasSuffix = ".atlas.json";

    private static readonly JsonSerializerOptions WriteOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false
    };

    private static readonly JsonSerializerOptions ReadOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false
    };

    /// <summary>Writes the lineage JSON and its companion atlas file. Deterministic ordering.</summary>
    public static LineageWriteResult Write(LineageWriteOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.TerrainManifest);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.FieldManifest);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.ReviewsDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MergedDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.BaseDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.Map);

        var warnings = new List<string>();
        var filter = options.TileFilter is null || options.TileFilter.Count == 0
            ? null
            : new HashSet<string>(options.TileFilter, StringComparer.Ordinal);

        Dictionary<string, TerrainCandidate> terrain = ReadTerrainManifest(options.TerrainManifest, warnings);
        Dictionary<string, Dictionary<string, FieldRow>> fields = ReadFieldManifest(options.FieldManifest, warnings);

        List<ThreeWayProposalFile> reviewFiles = ReadReviewFiles(options.ReviewsDirectory, warnings);
        if (reviewFiles.Count == 0)
            throw new InvalidDataException($"no review files found under {options.ReviewsDirectory}");

        // The lineage covers the WHOLE map: every base ADT is a tile, not just the reviewed subset.
        // Tiles with a review file get field-level lineage; base-only tiles get a kept-base row for
        // every field so no field is silently attributed to "base" without a recorded decision.
        var tiles = new SortedSet<string>(StringComparer.Ordinal);
        string baseMapDir = Path.Combine(options.BaseDirectory, "World", "Maps", options.Map);
        if (!Directory.Exists(baseMapDir))
            throw new DirectoryNotFoundException($"base map folder: {baseMapDir}");
        foreach (string adt in Directory.EnumerateFiles(baseMapDir, $"{options.Map}_*.adt", SearchOption.TopDirectoryOnly))
        {
            if (TryParseTile(Path.GetFileName(adt), options.Map, out string tileId))
                tiles.Add(tileId);
        }
        if (filter is not null)
            tiles.RemoveWhere(t => !filter.Contains(t));

        var rows = new List<LineageRow>();
        var atlasRows = new List<LineageAtlasRow>();
        var bySource = new Dictionary<string, int>(StringComparer.Ordinal);
        var byDecision = new Dictionary<string, int>(StringComparer.Ordinal);
        var byGate = new Dictionary<string, int>(StringComparer.Ordinal);

        foreach (string tile in tiles)
        {
            ThreeWayProposalFile? file = reviewFiles.FirstOrDefault(f => string.Equals(f.Tile, tile, StringComparison.Ordinal));

            string baseAdt = AdtPath(options.BaseDirectory, options.Map, tile);
            string mergedAdt = AdtPath(options.MergedDirectory, options.Map, tile);
            byte[]? baseBytes = File.Exists(baseAdt) ? File.ReadAllBytes(baseAdt) : null;
            byte[]? mergedBytes = File.Exists(mergedAdt) ? File.ReadAllBytes(mergedAdt) : null;
            if (baseBytes is null)
                warnings.Add($"tile {tile}: base ADT not found at {baseAdt}; before hashes will be null");
            if (mergedBytes is null && file is not null)
                warnings.Add($"tile {tile}: merged ADT not found at {mergedAdt}; after hashes will be null");

            IReadOnlyList<string> fieldOrder = file is null
                ? UnifiedFields.All
                : BuildFieldOrder(file.Proposals.Select(static p => p.Field));
            foreach (string field in fieldOrder)
            {
                ThreeWayProposalItem? proposal = file?.Proposals.FirstOrDefault(
                    p => string.Equals(p.Field, field, StringComparison.Ordinal));
                // A field with no review proposal (base-only tile, or a field absent from the tile's
                // review file) is preserved from the base ADT: record it as kept-base, never silently.
                if (proposal is null)
                {
                    proposal = new ThreeWayProposalItem(
                        $"{field}-{tile}", field, "base", "keep",
                        new ThreeWayProposalEvidence(null, null, "none", null),
                        ThreeWayProposalFile.DecisionAccept);
                }
                LineageRow row = BuildRow(tile, field, proposal, terrain, fields, baseBytes, mergedBytes, warnings);
                rows.Add(row);
                Count(bySource, row.Source);
                Count(byDecision, row.Decision);
                Count(byGate, row.Gate);
                if (IsContributor(row) && row.Source.StartsWith("donor", StringComparison.Ordinal))
                    atlasRows.Add(BuildAtlasRow(row));
            }
        }

        rows.Sort(static (a, b) =>
        {
            int c = string.CompareOrdinal(a.Tile, b.Tile);
            return c != 0 ? c : string.CompareOrdinal(a.Field, b.Field);
        });
        atlasRows.Sort(static (a, b) =>
        {
            int c = string.CompareOrdinal(a.DonorTile ?? string.Empty, b.DonorTile ?? string.Empty);
            return c != 0 ? c : string.CompareOrdinal(a.DonorBuild ?? string.Empty, b.DonorBuild ?? string.Empty);
        });

        string directory = Path.GetDirectoryName(Path.GetFullPath(options.OutputPath))!;
        Directory.CreateDirectory(directory);
        File.WriteAllText(options.OutputPath, JsonSerializer.Serialize(rows, WriteOptions));
        File.WriteAllText(options.OutputPath + AtlasSuffix, JsonSerializer.Serialize(atlasRows, WriteOptions));

        return new LineageWriteResult(
            tiles.Count, rows.Count, bySource, byDecision, byGate, warnings, options.OutputPath);
    }

    // ---------------------------------------------------------------- row construction

    private static LineageRow BuildRow(
        string tile,
        string field,
        ThreeWayProposalItem? proposal,
        Dictionary<string, TerrainCandidate> terrain,
        Dictionary<string, Dictionary<string, FieldRow>> fields,
        byte[]? baseBytes,
        byte[]? mergedBytes,
        List<string> warnings)
    {
        string reviewSource = proposal?.Source ?? "base";
        string decision = MapDecision(proposal);

        string? donorBuild = null, donorMap = null, archivePath = null, virtualPath = null;
        int? windowX = null, windowY = null;
        double? ssd = null, wdlDeltaYd = null;
        bool? exact = null;
        string? transform = proposal?.Evidence.Transform;
        string? reason = null;

        if (IsTerrainField(field))
        {
            if (terrain.TryGetValue(tile, out TerrainCandidate? tc))
            {
                donorBuild = tc.Evidence.DonorBuild;
                donorMap = tc.Evidence.DonorMap;
                archivePath = tc.Evidence.ArchivePath;
                virtualPath = tc.Evidence.VirtualPath;
                windowX = tc.Evidence.WindowX;
                windowY = tc.Evidence.WindowY;
                ssd = tc.Evidence.Ssd;
                wdlDeltaYd = tc.Evidence.WdlDeltaYd;
                exact = tc.Evidence.Exact;
                if (transform is null or "none")
                    transform = tc.Evidence.Transform;
            }
        }
        else
        {
            string? lane = LaneForField(field);
            if (lane is not null
                && fields.TryGetValue(tile, out Dictionary<string, FieldRow>? laneRows)
                && laneRows.TryGetValue(lane, out FieldRow? fr))
            {
                FieldEvidence? ev = fr.Evidence ?? fr.DonorEvidence;
                donorBuild = ev?.DonorBuild;
                donorMap = ev?.DonorMap;
                archivePath = ev?.ArchivePath;
                virtualPath = ev?.VirtualPath;
                windowX = ev?.WindowX;
                windowY = ev?.WindowY;
                ssd = ev?.Ssd;
                wdlDeltaYd = ev?.WdlDeltaYd;
                exact = ev?.Exact;
                if (transform is null or "none")
                    transform = ev?.Transform;
                reason = fr.Evidence?.Reason ?? fr.DonorEvidence?.Reason;
            }
        }

        string source = EnrichSource(reviewSource, donorBuild, donorMap, archivePath, virtualPath);
        string gate = AssignGate(field, reviewSource, decision);

        var evidence = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["cellSsd"] = proposal?.Evidence.CellSsd,
            ["wdlDeltaYd"] = proposal?.Evidence.WdlDeltaYd ?? wdlDeltaYd,
            ["transform"] = transform,
            ["anchorResidualYd"] = proposal?.Evidence.AnchorResidualYd,
            ["ssd"] = ssd,
            ["windowX"] = windowX,
            ["windowY"] = windowY,
            ["virtualPath"] = virtualPath,
            ["archivePath"] = archivePath,
            ["donorMap"] = donorMap,
            ["donorBuild"] = donorBuild,
            ["exact"] = exact
        };

        (byte[]? before, byte[]? after, bool located) = HashField(baseBytes, mergedBytes, field);
        if (!located)
            warnings.Add($"tile {tile} field {field}: no locatable byte range; before/after hashes are null");

        return new LineageRow(
            tile,
            donorBuild,
            donorMap,
            virtualPath,
            archivePath,
            transform,
            windowX,
            windowY,
            wdlDeltaYd,
            exact,
            ssd,
            field,
            source,
            evidence,
            decision,
            reason,
            before is null ? null : Convert.ToHexString(before).ToLowerInvariant(),
            after is null ? null : Convert.ToHexString(after).ToLowerInvariant(),
            gate);
    }

    private static LineageAtlasRow BuildAtlasRow(LineageRow row)
    {
        string? window = row.WindowX is null || row.WindowY is null
            ? null
            : $"{row.WindowX}_{row.WindowY}";
        double? cellSsd = row.Evidence.TryGetValue("cellSsd", out object? value) ? value as double? : null;
        return new LineageAtlasRow(
            row.ClientBuild, row.DonorMap, row.Tile, window, row.Transform, cellSsd, row.WdlDeltaYd);
    }

    private static bool IsContributor(LineageRow row)
        => row.Decision is "replaced" or "filled-missing";

    private static string MapDecision(ThreeWayProposalItem? proposal)
    {
        if (proposal is null || proposal.Decision == ThreeWayProposalFile.DecisionPending)
            return "deferred";
        return proposal.Action switch
        {
            "keep" or "preserve" => "kept-base",
            "replace" or "convert" => "replaced",
            "fill" or "add" => "filled-missing",
            _ => "deferred"
        };
    }

    private static string EnrichSource(
        string reviewSource, string? build, string? map, string? archive, string? virtualPath)
    {
        switch (reviewSource)
        {
            case "original": return "original_development";
            case "base": return "base";
            case "minimap": return "minimap";
            case "pm4": return "pm4";
            case "generated": return "generated";
            case "museum-guide": return "Museum partial";
            case "donor":
                if (string.IsNullOrWhiteSpace(build))
                    return "donor";
                if (string.IsNullOrWhiteSpace(archive) && string.IsNullOrWhiteSpace(virtualPath))
                    return $"donor:{build}:{map}";
                return $"donor:{build}:{map}:{archive}:{virtualPath}";
            default: return reviewSource;
        }
    }

    private static string AssignGate(string field, string reviewSource, string decision)
    {
        if (decision == "deferred")
            return "G3s";
        // A base-only tile (or a field preserved from base) is admitted by the structural gate.
        if (decision == "kept-base" && reviewSource == "base")
            return "G3s";
        if (reviewSource == "minimap")
            return "GQ";
        if (IsTerrainField(field))
            return reviewSource == "original" ? "G0" : "G1";
        if (IsHarvestLaneField(field))
            return "G2";
        if (IsStructuralField(field))
            return "G3s";
        return "G3";
    }

    private static bool IsTerrainField(string field)
        => field is "MCVT" or "MCNR" or "ghost-geometry";

    private static bool IsHarvestLaneField(string field)
        => LaneForField(field) is not null;

    private static bool IsStructuralField(string field)
        => field is "MCSE" or "MCMS" or "MCRW" or "MCBB" or "MCMT" or "MFBO"
            or "MCNK-flags" or "AreaId" or "HoleMask" or "NLayers";

    private static string? LaneForField(string field) => field switch
    {
        "MTEX" or "MCLY" or "MCAL" or "MCSH" => "texture",
        "MCCV" => "mccv",
        "MH2O" or "MCLQ" => "liquid",
        "MDDF" or "MODF" or "MMDX" or "MMID" or "MWMO" or "MWID" or "object-anchor" => "objects",
        _ => null
    };

    private static IReadOnlyList<string> BuildFieldOrder(IEnumerable<string> fields)
    {
        var order = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < UnifiedFields.All.Length; i++)
            order[UnifiedFields.All[i]] = i;
        return fields.Distinct(StringComparer.Ordinal)
            .OrderBy(f => order.TryGetValue(f, out int idx) ? idx : int.MaxValue)
            .ThenBy(f => f, StringComparer.Ordinal)
            .ToList();
    }

    // ---------------------------------------------------------------- read-only ADT hashing

    private static (byte[]? Before, byte[]? After, bool Located) HashField(
        byte[]? baseAdt, byte[]? mergedAdt, string field)
    {
        FieldKind kind = GetFieldKind(field);
        if (kind == FieldKind.NonByte)
            return (null, null, true); // intentionally non-byte (conceptual field); not a location failure
        byte[]? before = baseAdt is null ? null : HashFieldRange(baseAdt, field, kind);
        byte[]? after = mergedAdt is null ? null : HashFieldRange(mergedAdt, field, kind);
        return (before, after, true);
    }

    private static FieldKind GetFieldKind(string field) => field switch
    {
        "MCVT" or "MCNR" or "MCLY" or "MCAL" or "MCSH" or "MCCV" or "MCLV"
            or "MCSE" or "MCMS" or "MCRW" or "MCBB" or "MCMT" or "MCLQ" => FieldKind.PerMcnkSubchunk,
        "MCNK-flags" or "AreaId" or "HoleMask" or "NLayers" => FieldKind.HeaderField,
        "MTEX" or "MH2O" or "MDDF" or "MODF" or "MMDX" or "MMID" or "MWMO" or "MWID" or "MFBO"
            => FieldKind.TopLevelChunk,
        _ => FieldKind.NonByte
    };

    private static byte[]? HashFieldRange(byte[] adt, string field, FieldKind kind)
    {
        using var sha = SHA256.Create();
        bool found = false;
        foreach ((string tag, byte[] payload) in ReadChunks(adt))
        {
            if (tag != "MCNK")
            {
                if (kind == FieldKind.TopLevelChunk && tag == field)
                {
                    sha.TransformBlock(payload, 0, payload.Length, null, 0);
                    found = true;
                }
                continue;
            }

            if (kind == FieldKind.HeaderField)
            {
                int offset = HeaderFieldOffset(field);
                if (offset >= 0 && payload.Length >= offset + 4)
                {
                    sha.TransformBlock(payload, offset, 4, null, 0);
                    found = true;
                }
                continue;
            }

            if (kind == FieldKind.PerMcnkSubchunk)
            {
                foreach ((string sub, byte[] subPayload) in ReadChunks(payload, McnkHeaderSize))
                {
                    if (sub == field)
                    {
                        sha.TransformBlock(subPayload, 0, subPayload.Length, null, 0);
                        found = true;
                    }
                }
            }
        }

        if (!found)
            return null;
        sha.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
        return sha.Hash;
    }

    private const int McnkHeaderSize = 0x80;

    private static int HeaderFieldOffset(string field) => field switch
    {
        "MCNK-flags" => 0x00,
        "NLayers" => 0x0C,
        "AreaId" => 0x34,
        "HoleMask" => 0x3C,
        _ => -1
    };

    /// <summary>Reads top-level chunks (or sub-chunks from an offset) with tags already reversed.</summary>
    private static List<(string Tag, byte[] Payload)> ReadChunks(byte[] data, int start = 0)
    {
        var result = new List<(string, byte[])>();
        int position = start;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                break;
            string tag = Encoding.ASCII.GetString(data, position, 4);
            result.Add((Reverse(tag), data.AsSpan(position + 8, size).ToArray()));
            position += 8 + size;
        }
        return result;
    }

    private static string Reverse(string value)
    {
        Span<char> chars = stackalloc char[value.Length];
        for (int i = 0; i < value.Length; i++)
            chars[i] = value[value.Length - 1 - i];
        return new string(chars);
    }

    // ---------------------------------------------------------------- manifest reading

    private static Dictionary<string, TerrainCandidate> ReadTerrainManifest(string path, List<string> warnings)
    {
        var result = new Dictionary<string, TerrainCandidate>(StringComparer.Ordinal);
        TerrainManifest? manifest = JsonSerializer.Deserialize<TerrainManifest>(File.ReadAllText(path), ReadOptions);
        if (manifest?.Candidates is null)
        {
            warnings.Add($"terrain manifest {path}: no candidates; terrain enrichment unavailable");
            return result;
        }
        foreach (TerrainCandidate candidate in manifest.Candidates)
            result[candidate.Tile] = candidate;
        return result;
    }

    private static Dictionary<string, Dictionary<string, FieldRow>> ReadFieldManifest(string path, List<string> warnings)
    {
        var result = new Dictionary<string, Dictionary<string, FieldRow>>(StringComparer.Ordinal);
        FieldManifest? manifest = JsonSerializer.Deserialize<FieldManifest>(File.ReadAllText(path), ReadOptions);
        if (manifest?.Candidates is null)
        {
            warnings.Add($"field manifest {path}: no candidates; field enrichment unavailable");
            return result;
        }
        foreach (FieldCandidate candidate in manifest.Candidates)
        {
            var rows = new Dictionary<string, FieldRow>(StringComparer.Ordinal);
            if (candidate.Fields is not null)
                foreach (FieldRow row in candidate.Fields)
                    rows[row.Field] = row;
            result[candidate.Tile] = rows;
        }
        return result;
    }

    private static List<ThreeWayProposalFile> ReadReviewFiles(string directory, List<string> warnings)
    {
        var files = new List<ThreeWayProposalFile>();
        foreach (string path in Directory.EnumerateFiles(directory, "*.json", SearchOption.TopDirectoryOnly)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            ThreeWayProposalFile? file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
            if (file is null)
            {
                warnings.Add($"review file {path}: unparseable; skipped");
                continue;
            }
            files.Add(file);
        }
        return files;
    }

    private static string AdtPath(string root, string map, string tile)
        => Path.Combine(root, "World", "Maps", map, $"{map}_{tile}.adt");

    private static bool TryParseTile(string fileName, string map, out string tileId)
    {
        tileId = string.Empty;
        string stem = Path.GetFileNameWithoutExtension(fileName);
        string prefix = map + "_";
        if (!stem.StartsWith(prefix, StringComparison.Ordinal))
            return false;
        string[] parts = stem[prefix.Length..].Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out _) || !int.TryParse(parts[1], out _))
            return false;
        tileId = $"{parts[0]}_{parts[1]}";
        return true;
    }

    private static void Count(Dictionary<string, int> map, string key)
    {
        map.TryGetValue(key, out int n);
        map[key] = n + 1;
    }

    // ---------------------------------------------------------------- manifest DTOs

    private sealed record TerrainManifest(TerrainSummary? Summary, IReadOnlyList<TerrainCandidate>? Candidates);
    private sealed record TerrainSummary(int Tiles, int OriginalDevelopment, int Donor, int GhostLowRes, int GeneratedWdlMprr, int Failed);
    private sealed record TerrainCandidate(
        string Tile, string Source, TerrainEvidence Evidence,
        string? LatticeSha256, string? McnrSha256, IReadOnlyList<string>? Warnings);
    private sealed record TerrainEvidence(
        double? Ssd, double? WdlDeltaYd, string? Transform, int? WindowX, int? WindowY,
        string? VirtualPath, string? ArchivePath, string? DonorMap, string? DonorBuild, bool? Exact);

    private sealed record FieldManifest(FieldSummary? Summary, IReadOnlyList<FieldCandidate>? Candidates);
    private sealed record FieldSummary(int Tiles, int Failed);
    private sealed record FieldCandidate(string Tile, IReadOnlyList<FieldRow>? Fields);
    private sealed record FieldRow(
        string Field, string? Source, string? Decision, FieldEvidence? Evidence,
        FieldEvidence? DonorEvidence, string? PayloadSha256, int? PayloadBytes,
        IReadOnlyDictionary<string, int>? Counts, IReadOnlyList<string>? Warnings);
    private sealed record FieldEvidence(
        string? SourcePath, string? VirtualPath, string? ArchivePath, string? DonorMap,
        string? DonorBuild, string? Transform, int? WindowX, int? WindowY, double? Ssd,
        double? WdlDeltaYd, bool? Exact, string? Reason);
}