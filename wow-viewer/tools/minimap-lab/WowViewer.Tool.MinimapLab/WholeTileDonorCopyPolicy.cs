namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Threshold policy for verbatim whole-tile Alpha 0.5.3 donor height copies.
/// </summary>
public static class WholeTileDonorCopyPolicy
{
    public const float Alpha053WholeTileMinScore = 0.70f;

    public static bool IsAlpha053(string? donorFormat) =>
        string.Equals(donorFormat, "Alpha053", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(donorFormat, "alpha", StringComparison.OrdinalIgnoreCase);

    public static bool IsAcceptedWholeTileCopy(
        TargetDonorMatchRow row,
        float alpha053MinScore = Alpha053WholeTileMinScore) =>
        ResolveWholeTileCandidate(row, alpha053MinScore) is not null;

    /// <summary>
    /// Resolves the best qualifying Alpha 0.5.3 whole-tile candidate for a target row.
    /// Falls back to <see cref="TargetDonorMatchRow.TopCandidates"/> when <see cref="TargetDonorMatchRow.Best"/>
    /// is null or below the Alpha 0.5.3 threshold (e.g. 38_25 <- Azeroth 0_0 at 0.7056593 in ek-donors-053.json).
    /// </summary>
    public static DonorCandidateMatch? ResolveWholeTileCandidate(
        TargetDonorMatchRow row,
        float alpha053MinScore = Alpha053WholeTileMinScore)
    {
        ArgumentNullException.ThrowIfNull(row);
        if (row.Best is not null && IsAlpha053(row.Best.DonorFormat) && row.Best.CombinedScore >= alpha053MinScore)
            return row.Best;

        if (row.TopCandidates is not { Count: > 0 }) return null;
        return row.TopCandidates
            .Where(c => IsAlpha053(c.DonorFormat) && c.CombinedScore >= alpha053MinScore)
            .OrderByDescending(static c => c.CombinedScore)
            .ThenBy(static c => c.DonorMap, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static c => c.DonorTileY)
            .ThenBy(static c => c.DonorTileX)
            .ThenBy(static c => c.Transform, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
    }

    /// <summary>
    /// Selects the whole-tile donor for a row: an Alpha 0.5.3 verbatim copy at the lowered threshold,
    /// otherwise <see cref="TargetDonorMatchRow.Best"/> at the general threshold.
    /// </summary>
    public static DonorCandidateMatch? SelectWholeTileBest(
        TargetDonorMatchRow row,
        float generalMinScore,
        float alpha053MinScore = Alpha053WholeTileMinScore) =>
        ResolveWholeTileCandidate(row, alpha053MinScore)
        ?? (row.Best is not null && row.Best.CombinedScore >= generalMinScore ? row.Best : null);

    public static bool IsVerbatimCopy(DonorCandidateMatch? best) =>
        best is not null && IsAlpha053(best.DonorFormat);

    public static float EffectiveWholeTileMinScore(
        TargetDonorMatchRow row,
        float generalMinScore,
        float alpha053MinScore = Alpha053WholeTileMinScore) =>
        ResolveWholeTileCandidate(row, alpha053MinScore) is not null ? alpha053MinScore : generalMinScore;
}
