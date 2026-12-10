using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Winning source for the T018 object field group.</summary>
public enum ObjectHarvestSource
{
    OriginalDevelopment,
    Donor,
    None,
}

/// <summary>
/// One read-only MMDX/MMID/MWMO/MWID/MDDF/MODF candidate. The payload is a deterministic framed
/// blob of the six canonical placement chunk payloads produced by <see cref="AdtPlacementEditor"/>.
/// No merged ADT is written; US2 owns the merge.
/// </summary>
public sealed record ObjectHarvestCandidate(
    string Tile,
    ObjectHarvestSource Source,
    string Decision,
    FieldHarvestEvidence Evidence,
    byte[] Payload,
    string PayloadSha256,
    int ModelNameCount,
    int WorldModelNameCount,
    int ModelPlacementCount,
    int WorldModelPlacementCount,
    int OriginalScore,
    int DonorScore,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 T018 (US1): harvests object tables and placements from original development first,
/// donor second. Reuses <see cref="AdtPlacementReader"/> and <see cref="AdtPlacementEditor"/>;
/// no output ADT is touched.
/// </summary>
public static class ObjectHarvestLane
{
    private static readonly FourCC[] PlacementChunks =
    [
        MapChunkIds.Mmdx, MapChunkIds.Mmid, MapChunkIds.Mwmo,
        MapChunkIds.Mwid, MapChunkIds.Mddf, MapChunkIds.Modf,
    ];

    public static ObjectHarvestCandidate Harvest(FieldHarvestResolution resolution)
    {
        var warnings = new List<string>();
        AdtPlacementCatalog? originalRoot = TryRead(resolution.OriginalAdtPath, warnings);
        AdtPlacementCatalog? originalObj0 = TryRead(resolution.OriginalObj0Path, warnings);
        bool obj0Wins = Score(originalObj0) > Score(originalRoot);
        AdtPlacementCatalog? original = obj0Wins ? originalObj0 : originalRoot;
        string? originalPath = obj0Wins ? resolution.OriginalObj0Path : resolution.OriginalAdtPath;
        AdtPlacementCatalog? donor = TryRead(resolution.DonorAdtPath, warnings);

        int originalScore = Score(original);
        int donorScore = Score(donor);

        ObjectHarvestSource source;
        AdtPlacementCatalog? winner;
        string? winnerPath;
        string decision;
        FieldHarvestEvidence evidence;

        if (originalScore > 0 && donorScore > originalScore)
        {
            source = ObjectHarvestSource.Donor;
            winner = donor;
            winnerPath = resolution.DonorAdtPath;
            decision = "donor-wins-strictly-more-complete";
            evidence = resolution.DonorEvidence;
        }
        else if (originalScore > 0)
        {
            source = ObjectHarvestSource.OriginalDevelopment;
            winner = original;
            winnerPath = originalPath;
            decision = "kept-original-present";
            evidence = resolution.OriginalEvidence;
        }
        else if (donorScore > 0)
        {
            source = ObjectHarvestSource.Donor;
            winner = donor;
            winnerPath = resolution.DonorAdtPath;
            decision = "filled-missing-from-donor";
            evidence = resolution.DonorEvidence;
        }
        else
        {
            source = ObjectHarvestSource.None;
            winner = null;
            winnerPath = null;
            decision = "no-object-signal";
            evidence = resolution.OriginalEvidence with
            {
                Reason = "neither original nor donor carries MMDX/MMID/MWMO/MWID/MDDF/MODF"
            };
        }

        byte[] payload = winner is null || winnerPath is null
            ? FieldHarvestPayload.Build("OB18", static _ => { })
            : Serialize(winnerPath, warnings);

        return new ObjectHarvestCandidate(
            resolution.Tile,
            source,
            decision,
            evidence,
            payload,
            FieldHarvestPayload.Sha256(payload),
            winner?.ModelNames.Count ?? 0,
            winner?.WorldModelNames.Count ?? 0,
            winner?.ModelPlacements.Count ?? 0,
            winner?.WorldModelPlacements.Count ?? 0,
            originalScore,
            donorScore,
            warnings);
    }

    /// <summary>Completeness score: name-table entries plus placement rows.</summary>
    public static int Score(AdtPlacementCatalog? catalog)
        => catalog is null
            ? 0
            : catalog.ModelNames.Count + catalog.WorldModelNames.Count
              + catalog.ModelPlacements.Count + catalog.WorldModelPlacements.Count;

    private static AdtPlacementCatalog? TryRead(string? path, List<string> warnings)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return null;
        try
        {
            return AdtPlacementReader.Read(path);
        }
        catch (Exception ex)
        {
            warnings.Add($"objects: could not read '{path}' ({ex.GetType().Name}: {ex.Message})");
            return null;
        }
    }

    /// <summary>
    /// Rebuilds the six placement chunks in memory through the existing editor (empty edit set),
    /// then extracts their canonical payloads. This reuses the editor's exact serialization without
    /// writing an ADT or forking a writer.
    /// </summary>
    private static byte[] Serialize(string path, List<string> warnings)
    {
        byte[] source = File.ReadAllBytes(path);
        byte[] canonical = AdtPlacementEditor.Apply(source, path, []).Bytes;

        using var stream = new MemoryStream(canonical, writable: false);
        MapFileSummary summary = MapFileSummaryReader.Read(stream, path);

        return FieldHarvestPayload.Build("OB18", writer =>
        {
            foreach (FourCC id in PlacementChunks)
            {
                byte[] payload = MapSummaryReaderCommon.ReadChunkPayload(stream, summary, id) ?? [];
                writer.Write(id.ToFileBytes(), 0, 4);
                writer.Write(payload.Length);
                writer.Write(payload);
            }
        });
    }
}
