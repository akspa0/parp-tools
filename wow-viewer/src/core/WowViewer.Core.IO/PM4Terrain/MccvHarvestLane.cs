using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Epic 311 T017 (US1): resolves one MCCV candidate with the operator precedence
/// original → minimap bake, with a Museum byte copy recorded as a guide only. Reuses
/// <see cref="MccvMinimapBaker"/> and <see cref="AdtMccvImageSampler"/>; no writer call and no
/// output ADT is touched. Chunks with no real colour data are never fabricated.
/// </summary>
public sealed record MccvHarvestCandidate(
    string Tile,
    FieldHarvestSource Source,
    string Decision,
    FieldHarvestEvidence Evidence,
    byte[] Payload,
    string PayloadSha256,
    int ChunkCount,
    string? GuideHash,
    string GuideSource,
    IReadOnlyList<string> Warnings);

public static class MccvHarvestLane
{
    public const int BytesPerChunk = MccvMinimapBaker.BytesPerChunk; // 580
    public const int TileChunks = MccvMinimapBaker.TileChunks;       // 16

    /// <summary>
    /// Resolves MCCV for one tile. <paramref name="minimapPngPath"/> is the optional minimap used
    /// for the bake; <paramref name="museumAdtPath"/> is an optional Museum ADT whose MCCV payloads
    /// are recorded as a guide but never promoted to the winning source.
    /// </summary>
    public static MccvHarvestCandidate Harvest(
        FieldHarvestResolution resolution,
        string? minimapPngPath,
        string? museumAdtPath)
    {
        var warnings = new List<string>();

        Dictionary<int, byte[]> originalChunks = MergeChunks(
            Extract(resolution.OriginalAdtPath, warnings),
            Extract(resolution.OriginalTex0Path, warnings),
            Extract(resolution.OriginalObj0Path, warnings));
        Dictionary<int, byte[]>? museumChunks = Extract(museumAdtPath, warnings);
        string? guideHash = museumChunks is { Count: > 0 }
            ? FieldHarvestPayload.Sha256(SerializeChunks(museumChunks))
            : null;
        string guideSource = museumChunks is { Count: > 0 }
            ? $"Museum byte copy guide ({museumChunks.Count} chunks, {museumAdtPath})"
            : "Museum byte copy guide unavailable";

        FieldHarvestSource source;
        string decision;
        FieldHarvestEvidence evidence;
        Dictionary<int, byte[]>? winner = null;

        if (originalChunks.Count > 0)
        {
            source = FieldHarvestSource.OriginalDevelopment;
            decision = "kept-original-mccv-present";
            evidence = resolution.OriginalEvidence with
            {
                Reason = $"original MCCV present in {originalChunks.Count} chunks; {guideSource}"
            };
            winner = originalChunks;
        }
        else
        {
            Dictionary<int, byte[]>? baked = Bake(minimapPngPath, warnings);
            if (baked is { Count: > 0 })
            {
                source = FieldHarvestSource.MinimapBake;
                decision = "filled-missing-from-minimap-bake";
                evidence = resolution.OriginalEvidence with
                {
                    SourcePath = minimapPngPath ?? string.Empty,
                    VirtualPath = "<minimap-bake>",
                    ArchivePath = "<minimap-bake>",
                    Reason = $"no original MCCV; minimap bake produced {baked.Count} chunks; {guideSource}"
                };
                winner = baked;
            }
            else
            {
                source = FieldHarvestSource.None;
                decision = "no-mccv-signal";
                evidence = resolution.OriginalEvidence with
                {
                    Reason = $"no original MCCV and no usable minimap bake; {guideSource} (guide never wins)"
                };
            }
        }

        byte[] payload = winner is null
            ? FieldHarvestPayload.Build("MC17", static _ => { })
            : SerializeChunks(winner);

        return new MccvHarvestCandidate(
            resolution.Tile,
            source,
            decision,
            evidence,
            payload,
            FieldHarvestPayload.Sha256(payload),
            winner?.Count ?? 0,
            guideHash,
            guideSource,
            warnings);
    }

    /// <summary>
    /// Samples a minimap PNG into stored MCCV bytes using the existing baker's Full mapping
    /// (no halving: the viewer renders MCCV without a 2x multiply).
    /// Returns null when the PNG is missing or unreadable; never invents colours.
    /// </summary>
    public static Dictionary<int, byte[]>? Bake(string? minimapPngPath, List<string> warnings)
    {
        if (string.IsNullOrWhiteSpace(minimapPngPath) || !File.Exists(minimapPngPath))
            return null;

        Dictionary<int, byte[]>? sampled = AdtMccvImageSampler.SampleMccvFromPng(minimapPngPath);
        if (sampled is null || sampled.Count == 0)
        {
            warnings.Add($"mccv: minimap '{minimapPngPath}' could not be sampled");
            return null;
        }

        var result = new Dictionary<int, byte[]>(sampled.Count);
        foreach ((int index, byte[] colors) in sampled.OrderBy(static kv => kv.Key))
        {
            var stored = new byte[BytesPerChunk];
            MccvMinimapBaker.MapColors(colors, MccvBrightnessMode.Halved, stored);
            result[index] = stored;
        }
        return result;
    }

    /// <summary>
    /// Framed payload: 256-bit presence bitmap followed by only the chunks that carry real data.
    /// Absent chunks are not filled with synthetic colours.
    /// </summary>
    public static byte[] SerializeChunks(IReadOnlyDictionary<int, byte[]> chunks)
        => FieldHarvestPayload.Build("MC17", writer =>
        {
            var presence = new byte[TileChunks * TileChunks / 8]; // 32 bytes
            foreach (int index in chunks.Keys)
            {
                if ((uint)index < TileChunks * TileChunks)
                    presence[index / 8] |= (byte)(1 << (index % 8));
            }
            writer.Write(presence);
            foreach ((int index, byte[] colors) in chunks.OrderBy(static kv => kv.Key))
            {
                writer.Write(index);
                writer.Write(colors.Length);
                writer.Write(colors);
            }
        });

    private static Dictionary<int, byte[]> MergeChunks(params Dictionary<int, byte[]>[] sources)
    {
        var merged = new Dictionary<int, byte[]>();
        foreach (Dictionary<int, byte[]> source in sources)
        {
            foreach ((int index, byte[] colors) in source)
                merged.TryAdd(index, colors);
        }
        return merged;
    }

    private static Dictionary<int, byte[]> Extract(string? path, List<string> warnings)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return [];
        try
        {
            return MccvMinimapBaker.ExtractMccvChunks(File.ReadAllBytes(path), warnings);
        }
        catch (Exception ex)
        {
            warnings.Add($"mccv: could not read '{path}' ({ex.GetType().Name}: {ex.Message})");
            return [];
        }
    }
}
