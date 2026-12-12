namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Texture-layer evidence for donor ranking: Jaccard over distinct MCLY texture ids blended 50/50
/// with MCAL alpha-flag agreement. Deterministic — no ordering-dependent LINQ is used.
/// </summary>
public static class DonorTextureSignal
{
    /// <summary>
    /// Returns null when neither side carries texture ids (no evidence). Otherwise returns a score
    /// in [0,1]: half Jaccard(intersection/union of distinct ids), half alpha-flag agreement
    /// (equal positions / max count; 1.0 when both flag lists are empty).
    /// </summary>
    public static float? Score(
        IReadOnlyList<int> targetTextureIds, IReadOnlyList<int> donorTextureIds,
        IReadOnlyList<int> targetAlphaFlags, IReadOnlyList<int> donorAlphaFlags)
    {
        ArgumentNullException.ThrowIfNull(targetTextureIds);
        ArgumentNullException.ThrowIfNull(donorTextureIds);
        ArgumentNullException.ThrowIfNull(targetAlphaFlags);
        ArgumentNullException.ThrowIfNull(donorAlphaFlags);

        var targetIds = new HashSet<int>(targetTextureIds);
        var donorIds = new HashSet<int>(donorTextureIds);
        if (targetIds.Count == 0 && donorIds.Count == 0) return null;

        int intersection = 0;
        foreach (int id in targetIds)
            if (donorIds.Contains(id)) intersection++;
        int union = targetIds.Count + donorIds.Count - intersection;
        float jaccard = union == 0 ? 0f : (float)intersection / union;

        int maxFlags = Math.Max(targetAlphaFlags.Count, donorAlphaFlags.Count);
        float agreement = 1f;
        if (maxFlags > 0)
        {
            int common = Math.Min(targetAlphaFlags.Count, donorAlphaFlags.Count);
            int equal = 0;
            for (int i = 0; i < common; i++)
                if (targetAlphaFlags[i] == donorAlphaFlags[i]) equal++;
            agreement = (float)equal / maxFlags;
        }

        return (jaccard + agreement) / 2f;
    }

    /// <summary>
    /// Rank score in [0,1] where lower is better. The normalized height term is
    /// 1 - clamp(heightMaeYd/maxMaeYd, 0, 1); it is blended with the texture score by
    /// <paramref name="textureWeight"/>, or renormalized to weight 1 when no texture evidence exists.
    /// </summary>
    public static float Combine(float heightMaeYd, float maxMaeYd, float? textureScore, float textureWeight)
    {
        float ratio = maxMaeYd > 0f
            ? heightMaeYd / maxMaeYd
            : heightMaeYd > 0f ? 1f : 0f;
        float heightTerm = 1f - Math.Clamp(ratio, 0f, 1f);
        float weight = Math.Clamp(textureWeight, 0f, 1f);
        return textureScore is null
            ? heightTerm
            : ((1f - weight) * heightTerm) + (weight * Math.Clamp(textureScore.Value, 0f, 1f));
    }
}
