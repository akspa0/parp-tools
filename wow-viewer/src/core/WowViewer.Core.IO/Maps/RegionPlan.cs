using System.Text.Json;
using System.Text.Json.Serialization;

namespace WowViewer.Core.IO.Maps;

/// <summary>Where one chunk's terrain comes from (Spec 317 Amendment A3).</summary>
public enum ChunkSource
{
    Donor,
    Estimate,
    Prior,
    Preserved,
}

/// <summary>
/// One chunk's assignment. The unit of output is the chunk: every tile carries 256 of these
/// (ADR 317 D12/D13).
/// </summary>
public sealed record ChunkAssignment(
    int TileX,
    int TileY,
    int Chunk,
    ChunkSource Source,
    string? DonorRef,
    string? Transform,
    float? ZScale,
    float? ZOffset,
    int DetailClass,
    float Confidence,
    string? PatchId);

/// <summary>
/// A donor patch: the identification unit. A donor is accepted only as a patch of at least
/// 4x4 chunks whose detail class matches the target; its chunks are still pasted individually.
/// </summary>
public sealed record DonorPatch(
    string PatchId,
    int TileX,
    int TileY,
    byte[] ChunkMask,
    int MinExtentChunks,
    int DetailClass,
    float MaeYd);

/// <summary>
/// The chunk-assignment plan produced by <c>harvester.v317.regions</c> and consumed by
/// <see cref="ContiguousRegionWriter"/>. Loaded from the JSON mirror of the Parquet ledgers so the
/// C# side needs no Parquet schema coupling.
/// </summary>
public sealed class RegionPlan
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public IReadOnlyList<ChunkAssignment> Assignments { get; init; } = Array.Empty<ChunkAssignment>();

    public IReadOnlyList<DonorPatch> Patches { get; init; } = Array.Empty<DonorPatch>();

    public static RegionPlan Load(string path)
    {
        string text = File.ReadAllText(path);
        PlanDto? dto = JsonSerializer.Deserialize<PlanDto>(text, Json);
        if (dto is null)
            throw new InvalidDataException($"region plan is empty or unreadable: {path}");
        return new RegionPlan
        {
            Assignments = dto.Assignments.Select(ToAssignment).ToArray(),
            Patches = dto.Patches.Select(ToPatch).ToArray(),
        };
    }

    private static ChunkAssignment ToAssignment(AssignmentDto dto) => new(
        dto.TileX,
        dto.TileY,
        dto.Chunk,
        Enum.TryParse(dto.Source, ignoreCase: true, out ChunkSource source) ? source : ChunkSource.Prior,
        dto.DonorRef,
        dto.Transform,
        dto.ZScale,
        dto.ZOffset,
        dto.DetailClass,
        dto.Confidence,
        dto.PatchId);

    private static DonorPatch ToPatch(PatchDto dto) => new(
        dto.PatchId,
        dto.TileX,
        dto.TileY,
        Convert.FromBase64String(dto.ChunkMaskBase64 ?? string.Empty),
        dto.MinExtentChunks,
        dto.DetailClass,
        dto.MaeYd);

    private sealed record PlanDto
    {
        [JsonPropertyName("assignments")]
        public List<AssignmentDto> Assignments { get; init; } = new();

        [JsonPropertyName("patches")]
        public List<PatchDto> Patches { get; init; } = new();
    }

    private sealed record AssignmentDto
    {
        [JsonPropertyName("tile_x")] public int TileX { get; init; }
        [JsonPropertyName("tile_y")] public int TileY { get; init; }
        [JsonPropertyName("chunk")] public int Chunk { get; init; }
        [JsonPropertyName("source")] public string Source { get; init; } = "prior";
        [JsonPropertyName("donor_ref")] public string? DonorRef { get; init; }
        [JsonPropertyName("transform")] public string? Transform { get; init; }
        [JsonPropertyName("z_scale")] public float? ZScale { get; init; }
        [JsonPropertyName("z_offset")] public float? ZOffset { get; init; }
        [JsonPropertyName("detail_class")] public int DetailClass { get; init; }
        [JsonPropertyName("confidence")] public float Confidence { get; init; }
        [JsonPropertyName("patch_id")] public string? PatchId { get; init; }
    }

    private sealed record PatchDto
    {
        [JsonPropertyName("patch_id")] public string PatchId { get; init; } = string.Empty;
        [JsonPropertyName("tile_x")] public int TileX { get; init; }
        [JsonPropertyName("tile_y")] public int TileY { get; init; }
        [JsonPropertyName("chunk_mask_base64")] public string? ChunkMaskBase64 { get; init; }
        [JsonPropertyName("min_extent_chunks")] public int MinExtentChunks { get; init; }
        [JsonPropertyName("detail_class")] public int DetailClass { get; init; }
        [JsonPropertyName("mae_yd")] public float MaeYd { get; init; }
    }
}
