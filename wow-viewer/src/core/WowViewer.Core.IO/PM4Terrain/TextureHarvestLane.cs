using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Winning source for the T016 texture/alpha field group.</summary>
public enum TextureHarvestSource
{
    OriginalDevelopment,
    Donor,
    None,
}

/// <summary>
/// One read-only MTEX/MCLY/MCAL/MCSH candidate. The payload is a deterministic framed blob of the
/// winning source's texture names, per-chunk layer records, decoded alpha maps and shadow maps.
/// No merged ADT is produced here; US2 owns the merge.
/// </summary>
public sealed record TextureHarvestCandidate(
    string Tile,
    TextureHarvestSource Source,
    string Decision,
    FieldHarvestEvidence Evidence,
    byte[] Payload,
    string PayloadSha256,
    int TextureCount,
    int LayerCount,
    int AlphaBytes,
    int ShadowBytes,
    int OriginalScore,
    int DonorScore,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 T016 (US1): harvests texture/alpha from original development first, donor second.
/// Reuses <see cref="AdtTextureReader"/>; no writer call and no output ADT is touched.
/// </summary>
public static class TextureHarvestLane
{
    public static TextureHarvestCandidate Harvest(FieldHarvestResolution resolution)
    {
        var warnings = new List<string>();
        AdtTextureFile? original = BestOf(
            TryRead(resolution.OriginalAdtPath, warnings),
            TryRead(resolution.OriginalTex0Path, warnings));
        AdtTextureFile? donor = TryRead(resolution.DonorAdtPath, warnings);

        int originalScore = Score(original);
        int donorScore = Score(donor);

        TextureHarvestSource source;
        AdtTextureFile? winner;
        string decision;
        FieldHarvestEvidence evidence;

        if (originalScore > 0 && donorScore > originalScore)
        {
            source = TextureHarvestSource.Donor;
            winner = donor;
            decision = "donor-wins-strictly-more-complete";
            evidence = resolution.DonorEvidence;
        }
        else if (originalScore > 0)
        {
            source = TextureHarvestSource.OriginalDevelopment;
            winner = original;
            decision = "kept-original-present";
            evidence = resolution.OriginalEvidence;
        }
        else if (donorScore > 0)
        {
            source = TextureHarvestSource.Donor;
            winner = donor;
            decision = "filled-missing-from-donor";
            evidence = resolution.DonorEvidence;
        }
        else
        {
            source = TextureHarvestSource.None;
            winner = null;
            decision = "no-texture-signal";
            evidence = resolution.OriginalEvidence with { Reason = "neither original nor donor carries MTEX/MCLY/MCAL/MCSH" };
        }

        byte[] payload = winner is null
            ? FieldHarvestPayload.Build("TX16", static _ => { })
            : Serialize(winner);

        return new TextureHarvestCandidate(
            resolution.Tile,
            source,
            decision,
            evidence,
            payload,
            FieldHarvestPayload.Sha256(payload),
            winner?.TextureNames.Count ?? 0,
            winner?.Chunks.Sum(static c => c.Layers.Count) ?? 0,
            winner?.Chunks.Sum(static c => c.Layers.Sum(static l => l.DecodedAlpha?.AlphaMap.Length ?? 0)) ?? 0,
            winner?.Chunks.Sum(static c => c.ShadowMap?.Length ?? 0) ?? 0,
            originalScore,
            donorScore,
            warnings);
    }

    /// <summary>
    /// Completeness score: texture names + layer records + decoded alpha bytes + shadow bytes.
    /// A donor wins only when this is strictly greater than the original's score.
    /// </summary>
    public static int Score(AdtTextureFile? file)
    {
        if (file is null) return 0;
        return file.TextureNames.Count
               + file.Chunks.Sum(static c => c.Layers.Count)
               + file.Chunks.Sum(static c => c.Layers.Sum(static l => l.DecodedAlpha?.AlphaMap.Length ?? 0))
               + file.Chunks.Sum(static c => c.ShadowMap?.Length ?? 0);
    }

    private static AdtTextureFile? BestOf(AdtTextureFile? root, AdtTextureFile? companion)
        => Score(companion) > Score(root) ? companion : root;

    private static AdtTextureFile? TryRead(string? path, List<string> warnings)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return null;
        try
        {
            return AdtTextureReader.Read(path);
        }
        catch (Exception ex)
        {
            warnings.Add($"texture: could not read '{path}' ({ex.GetType().Name}: {ex.Message})");
            return null;
        }
    }

    private static byte[] Serialize(AdtTextureFile file)
        => FieldHarvestPayload.Build("TX16", writer =>
        {
            writer.Write(file.TextureNames.Count);
            foreach (string name in file.TextureNames)
                FieldHarvestPayload.WriteBlob(writer, Encoding.ASCII.GetBytes(name));

            writer.Write(file.Chunks.Count);
            foreach (AdtTextureChunk chunk in file.Chunks.OrderBy(static c => c.ChunkIndex))
            {
                writer.Write(chunk.ChunkIndex);
                writer.Write(chunk.Layers.Count);
                foreach (AdtTextureChunkLayer layer in chunk.Layers)
                {
                    writer.Write(layer.TextureId);
                    writer.Write(layer.Flags);
                    writer.Write(layer.AlphaOffset);
                    writer.Write(layer.EffectId);
                    FieldHarvestPayload.WriteBlob(writer, layer.DecodedAlpha?.AlphaMap);
                }
                writer.Write(chunk.AlphaPayloadBytes);
                FieldHarvestPayload.WriteBlob(writer, chunk.ShadowMap);
            }
        });
}
