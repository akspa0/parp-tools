using System.Text.Json;
using System.Text.Json.Serialization;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Review-file model for Epic 311 E-05 (review-gated three-way merge). Field names are pinned by
/// Slice A evidence §3 (<c>donor-extraction-and-proposal-schema-2026-12-09.md</c>): the JSON emitted
/// here must match that schema exactly, including explicit <c>null</c> evidence members.
/// </summary>
public sealed record ThreeWayDonorSource(
    [property: JsonPropertyName("clientBuild")] string ClientBuild,
    [property: JsonPropertyName("map")] string Map,
    [property: JsonPropertyName("archive")] string Archive,
    [property: JsonPropertyName("wdlVirtualPath")] string WdlVirtualPath);

public sealed record ThreeWayProposalSources(
    [property: JsonPropertyName("base")] string Base,
    [property: JsonPropertyName("pm4")] string? Pm4,
    [property: JsonPropertyName("donor")] ThreeWayDonorSource? Donor,
    [property: JsonPropertyName("minimap")] [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    string? Minimap = null);

public sealed record ThreeWayProposalEvidence(
    [property: JsonPropertyName("cellSsd")] double? CellSsd,
    [property: JsonPropertyName("wdlDeltaYd")] double? WdlDeltaYd,
    [property: JsonPropertyName("transform")] string Transform,
    [property: JsonPropertyName("anchorResidualYd")] double? AnchorResidualYd);

public sealed record ThreeWayProposalItem(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("field")] string Field,
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("action")] string Action,
    [property: JsonPropertyName("evidence")] ThreeWayProposalEvidence Evidence,
    [property: JsonPropertyName("decision")] string Decision);

public sealed record ThreeWayProposalFile(
    [property: JsonPropertyName("schemaVersion")] int SchemaVersion,
    [property: JsonPropertyName("map")] string Map,
    [property: JsonPropertyName("sources")] ThreeWayProposalSources Sources,
    [property: JsonPropertyName("tile")] string Tile,
    [property: JsonPropertyName("proposals")] IReadOnlyList<ThreeWayProposalItem> Proposals)
{
    public const int CurrentSchemaVersion = 1;

    public const string DecisionPending = "pending";
    public const string DecisionAccept = "accept";
    public const string DecisionReject = "reject";

    public static readonly string[] AllowedFields = [.. UnifiedFields.All];
    public static readonly string[] AllowedSources =
        ["donor", "pm4", "minimap", "original", "generated", "museum-guide", "base"];
    public static readonly string[] AllowedActions = ["replace", "fill", "add", "keep", "preserve", "convert"];
    public static readonly string[] AllowedDecisions = [DecisionPending, DecisionAccept, DecisionReject];
    public static readonly string[] AllowedTransforms =
    [
        "identity", "rot90", "rot180", "rot270", "mirrorH", "mirrorV", "transpose", "antiTranspose", "none"
    ];

    /// <summary>
    /// Deterministic serialisation: fixed record order, no timestamps, no dictionary iteration,
    /// UTF-8 without BOM, explicit nulls. Two identical proposals always produce identical bytes.
    /// </summary>
    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false
    };

    public static string ToJson(ThreeWayProposalFile file)
        => JsonSerializer.Serialize(file, JsonOptions);

    public static ThreeWayProposalFile? FromJson(string json)
        => JsonSerializer.Deserialize<ThreeWayProposalFile>(json, JsonOptions);

    /// <summary>
    /// Validates the Slice A contract. Returns human-readable violations; an empty list means the
    /// file is safe for <c>--apply</c> to consume.
    /// </summary>
    public static IReadOnlyList<string> Validate(ThreeWayProposalFile? file)
    {
        var errors = new List<string>();
        if (file is null)
        {
            errors.Add("file: missing or unparseable JSON");
            return errors;
        }

        if (file.SchemaVersion != CurrentSchemaVersion)
            errors.Add($"schemaVersion: expected {CurrentSchemaVersion}, got {file.SchemaVersion}");
        if (string.IsNullOrWhiteSpace(file.Map))
            errors.Add("map: required");

        if (file.Proposals is null || file.Proposals.Count == 0)
        {
            errors.Add("proposals: at least one item required");
        }

        // Slice E: sources are validated against what the proposals actually use, so MCCV-only
        // review files (no donor, no pm4) stay parseable and valid while donor/pm4 files keep the
        // original contract.
        bool usesDonor = file.Proposals is not null && file.Proposals.Any(static p => p is not null && p.Source == "donor");
        bool usesPm4 = file.Proposals is not null && file.Proposals.Any(static p => p is not null && p.Source == "pm4");
        bool usesMinimap = file.Proposals is not null && file.Proposals.Any(static p => p is not null && p.Source == "minimap");

        if (file.Sources is null)
        {
            errors.Add("sources: required");
        }
        else
        {
            if (string.IsNullOrWhiteSpace(file.Sources.Base)) errors.Add("sources.base: required");
            if (usesPm4 && string.IsNullOrWhiteSpace(file.Sources.Pm4)) errors.Add("sources.pm4: required");
            if (usesMinimap && string.IsNullOrWhiteSpace(file.Sources.Minimap)) errors.Add("sources.minimap: required");
            if (usesDonor && file.Sources.Donor is null)
            {
                errors.Add("sources.donor: required");
            }
            else if (file.Sources.Donor is not null)
            {
                if (string.IsNullOrWhiteSpace(file.Sources.Donor.ClientBuild)) errors.Add("sources.donor.clientBuild: required");
                if (string.IsNullOrWhiteSpace(file.Sources.Donor.Map)) errors.Add("sources.donor.map: required");
                if (string.IsNullOrWhiteSpace(file.Sources.Donor.Archive)) errors.Add("sources.donor.archive: required");
                if (string.IsNullOrWhiteSpace(file.Sources.Donor.WdlVirtualPath)) errors.Add("sources.donor.wdlVirtualPath: required");
            }
        }

        if (file.Tile is null || !System.Text.RegularExpressions.Regex.IsMatch(file.Tile, "^[0-9]+_[0-9]+$"))
            errors.Add($"tile: expected '<x>_<y>', got '{file.Tile}'");
        if (file.Proposals is null || file.Proposals.Count == 0)
            return errors;

        for (int i = 0; i < file.Proposals.Count; i++)
        {
            ThreeWayProposalItem item = file.Proposals[i];
            string prefix = $"proposals[{i}]";
            if (item is null)
            {
                errors.Add($"{prefix}: null item");
                continue;
            }
            if (item.Id is null || !System.Text.RegularExpressions.Regex.IsMatch(item.Id, "^[A-Za-z0-9_.-]+$"))
                errors.Add($"{prefix}.id: invalid");
            if (item.Field is null || !AllowedFields.Contains(item.Field, StringComparer.Ordinal))
                errors.Add($"{prefix}.field: invalid '{item.Field}'");
            if (item.Source is null || !AllowedSources.Contains(item.Source, StringComparer.Ordinal))
                errors.Add($"{prefix}.source: invalid '{item.Source}'");
            if (item.Action is null || !AllowedActions.Contains(item.Action, StringComparer.Ordinal))
                errors.Add($"{prefix}.action: invalid '{item.Action}'");
            if (item.Decision is null || !AllowedDecisions.Contains(item.Decision, StringComparer.Ordinal))
                errors.Add($"{prefix}.decision: invalid '{item.Decision}'");
            if (item.Evidence is null)
            {
                errors.Add($"{prefix}.evidence: required");
                continue;
            }
            if (item.Evidence.Transform is null || !AllowedTransforms.Contains(item.Evidence.Transform, StringComparer.Ordinal))
                errors.Add($"{prefix}.evidence.transform: invalid '{item.Evidence.Transform}'");
        }

        return errors;
    }
}
