using System.Text.Json;
using System.Text.Json.Serialization;

namespace WowViewer.Core.Maps;

/// <summary>
/// Spec 328 (FR-001/FR-002): portable, versioned v1 donor-area lock manifest shared by the
/// viewer's "Export Locked Donors" action and the map assembly step. Field names are the
/// snake_case names in <c>specs/328-donor-area-locks/contracts/donor-lock-manifest.md</c>.
/// <para>
/// Serialization is deterministic: fixed property order, no timestamps, no machine-local paths,
/// and UTF-8 without a BOM. Identical project inputs therefore yield byte-identical JSON.
/// </para>
/// </summary>
public sealed class DonorLockManifest
{
    public const int CurrentSchemaVersion = 1;

    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    };

    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; set; } = CurrentSchemaVersion;

    /// <summary>Target map name (e.g. <c>development</c>). A mismatch on load is a warning, not a rejection.</summary>
    [JsonPropertyName("map_name")]
    public string MapName { get; set; } = string.Empty;

    /// <summary>Ordered lock entries; later entries win on overlapping target/channel/chunk.</summary>
    [JsonPropertyName("locks")]
    public List<DonorLockEntry> Locks { get; set; } = new();

    public string ToJson() => JsonSerializer.Serialize(this, SerializerOptions);

    public static DonorLockManifest FromJson(string json)
    {
        ArgumentNullException.ThrowIfNull(json);

        DonorLockManifest manifest;
        try
        {
            manifest = JsonSerializer.Deserialize<DonorLockManifest>(json, SerializerOptions)
                ?? throw new DonorLockManifestException(
                    DonorLockValidationCodes.InvalidJson, "The donor lock manifest JSON is empty.");
        }
        catch (JsonException ex)
        {
            throw new DonorLockManifestException(
                DonorLockValidationCodes.InvalidJson, $"The donor lock manifest JSON is malformed: {ex.Message}", ex);
        }

        manifest.Locks ??= new List<DonorLockEntry>();
        manifest.ValidateSchemaVersion();
        return manifest;
    }

    public static DonorLockManifest Load(string path)
        => FromJson(File.ReadAllText(path));

    public void Save(string path)
    {
        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        File.WriteAllText(path, ToJson());
    }

    /// <summary>
    /// Rejects any schema version other than <see cref="CurrentSchemaVersion"/> with a named reason.
    /// </summary>
    public void ValidateSchemaVersion()
    {
        if (SchemaVersion != CurrentSchemaVersion)
        {
            throw new DonorLockManifestException(
                DonorLockValidationCodes.UnsupportedSchemaVersion,
                $"Unsupported donor lock manifest schema_version {SchemaVersion}; expected {CurrentSchemaVersion}.");
        }
    }

    /// <summary>
    /// The single entry-validation rule table shared by viewer pre-export checks and
    /// <c>DonorLockResolver</c> (Spec 328 Amendment A1). Schema version is checked separately by
    /// <see cref="ValidateSchemaVersion"/> (and on load by <see cref="FromJson"/>).
    /// </summary>
    public IReadOnlyList<DonorLockValidationIssue> Validate()
    {
        var issues = new List<DonorLockValidationIssue>();
        const int allowedChannelBits = (int)PhaseDataChannel.All;
        for (int index = 0; index < Locks.Count; index++)
        {
            DonorLockEntry entry = Locks[index];
            if (!entry.HasValidCoordinates)
            {
                issues.Add(new DonorLockValidationIssue(
                    DonorLockValidationCodes.InvalidCoordinate, index,
                    $"Entry {index} has a donor or target coordinate outside [0, 63]."));
            }

            if (entry.ChunkMaskHex is not null)
            {
                if (!DonorLockEntry.IsValidChunkMaskHex(entry.ChunkMaskHex))
                {
                    issues.Add(new DonorLockValidationIssue(
                        DonorLockValidationCodes.InvalidChunkMaskHex, index,
                        $"Entry {index} has a chunk_mask_hex that is not 64 hexadecimal characters."));
                }
                else if (entry.ParsedChunkMask == PhaseChunkMask.None)
                {
                    issues.Add(new DonorLockValidationIssue(
                        DonorLockValidationCodes.EmptyChunkMask, index,
                        $"Entry {index} has an empty chunk mask (PhaseChunkMask.None)."));
                }
            }

            if (entry.ChannelFlags == PhaseDataChannel.None)
            {
                issues.Add(new DonorLockValidationIssue(
                    DonorLockValidationCodes.NoOpLock, index,
                    $"Entry {index} selects no channels (channels == 0) and is a no-op."));
            }
            else if ((entry.Channels & ~allowedChannelBits) != 0)
            {
                issues.Add(new DonorLockValidationIssue(
                    DonorLockValidationCodes.InvalidChannels, index,
                    $"Entry {index} has channels outside the 10-bit PhaseDataChannel mask [0, {allowedChannelBits}]."));
            }
        }

        return issues;
    }
}

/// <summary>One authoritative donor-to-target binding exported from a Cartography layer placement.</summary>
public sealed class DonorLockEntry
{
    /// <summary>0-based index of the source Cartography layer in the saved project.</summary>
    [JsonPropertyName("layer_index")]
    public int LayerIndex { get; set; }

    /// <summary>Donor map identifier (<c>PhaseLayerSettings.MapName</c>), never an absolute client root.</summary>
    [JsonPropertyName("layer_name")]
    public string LayerName { get; set; } = string.Empty;

    [JsonPropertyName("donor_tile_x")]
    public int DonorTileX { get; set; }

    [JsonPropertyName("donor_tile_y")]
    public int DonorTileY { get; set; }

    [JsonPropertyName("target_tile_x")]
    public int TargetTileX { get; set; }

    [JsonPropertyName("target_tile_y")]
    public int TargetTileY { get; set; }

    /// <summary><see cref="PhaseDataChannel"/> bitmask; 0 is a reported no-op.</summary>
    [JsonPropertyName("channels")]
    public int Channels { get; set; } = (int)PhaseDataChannel.All;

    /// <summary>64 hex chars in <see cref="PhaseChunkMask"/> bit order, or null for all 256 chunks.</summary>
    [JsonPropertyName("chunk_mask_hex")]
    public string? ChunkMaskHex { get; set; }

    [JsonPropertyName("locked")]
    public bool Locked { get; set; } = true;

    [JsonPropertyName("included")]
    public bool Included { get; set; } = true;

    /// <summary>Combined layer + per-placement world-Z translation.</summary>
    [JsonPropertyName("z_offset")]
    public float ZOffset { get; set; }

    /// <summary>Combined layer + per-placement world-Z scale.</summary>
    [JsonPropertyName("z_scale")]
    public float ZScale { get; set; } = 1f;

    [JsonPropertyName("rotation_degrees")]
    public float RotationDegrees { get; set; }

    [JsonPropertyName("mirror_horizontal")]
    public bool MirrorHorizontal { get; set; }

    [JsonPropertyName("mirror_vertical")]
    public bool MirrorVertical { get; set; }

    [JsonPropertyName("tile_offset_x")]
    public int TileOffsetX { get; set; }

    [JsonPropertyName("tile_offset_y")]
    public int TileOffsetY { get; set; }

    [JsonPropertyName("use_placed_tiles_only")]
    public bool UsePlacedTilesOnly { get; set; }

    /// <summary>Optional authored donor-group transform metadata (review-only for exact-grid v1).</summary>
    [JsonPropertyName("group_transform")]
    public DonorGroupTransform? GroupTransform { get; set; }

    [JsonIgnore]
    public PhaseDataChannel ChannelFlags => (PhaseDataChannel)Channels;

    [JsonIgnore]
    public bool HasValidCoordinates =>
        DonorTileX is >= 0 and <= 63 && DonorTileY is >= 0 and <= 63 &&
        TargetTileX is >= 0 and <= 63 && TargetTileY is >= 0 and <= 63;

    /// <summary>Null means all 256 chunks; otherwise the parsed 256-bit mask.</summary>
    [JsonIgnore]
    public PhaseChunkMask? ParsedChunkMask
        => ChunkMaskHex is null ? null : PhaseChunkMask.FromHex(ChunkMaskHex);

    public static bool IsValidChunkMaskHex(string? hex)
    {
        if (hex is null || hex.Length != 64)
            return false;

        foreach (char c in hex)
        {
            if (!Uri.IsHexDigit(c))
                return false;
        }

        return true;
    }
}

/// <summary>Named validation reason codes for the v1 donor lock manifest contract.</summary>
public static class DonorLockValidationCodes
{
    public const string UnsupportedSchemaVersion = "unsupported_schema_version";
    public const string InvalidJson = "invalid_json";
    public const string InvalidCoordinate = "invalid_coordinate";
    public const string InvalidChunkMaskHex = "invalid_chunk_mask_hex";
    public const string EmptyChunkMask = "empty_chunk_mask";
    public const string NoOpLock = "no_op_lock";
    public const string InvalidChannels = "invalid_channels";
    public const string SupersededByIndex = "superseded_by_index";
    public const string UnresolvedDonor = "unresolved_donor";
}

public sealed record DonorLockValidationIssue(string Code, int EntryIndex, string Message);

/// <summary>Raised when a manifest cannot be loaded because of a named contract violation.</summary>
public sealed class DonorLockManifestException : Exception
{
    public DonorLockManifestException(string code, string message, Exception? innerException = null)
        : base(message, innerException)
    {
        Code = code;
    }

    /// <summary>One of <see cref="DonorLockValidationCodes"/>.</summary>
    public string Code { get; }
}
