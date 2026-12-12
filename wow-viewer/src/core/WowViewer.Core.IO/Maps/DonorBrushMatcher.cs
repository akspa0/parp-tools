namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Shared Z-scale anchor fit for the 315 donor brush matcher. Both whole-cell and sub-cell section
/// matching use this one implementation so the fit conventions never diverge.
/// </summary>
public static class DonorBrushMatcher
{
    /// <summary>Maximum accepted mean absolute error, in WDL yards, over the five anchors.</summary>
    public const float DefaultMaxMaeYd = 0.5f;

    /// <summary>
    /// Least-squares affine Z fit (target = zScale * donor + zOffset) over the five anchors
    /// (4 corners + center). Rejects flat/undegenerate donors, scales outside [0.25, 4] and fits
    /// whose MAE exceeds <paramref name="maxMaeYd"/>. Moved verbatim from WdlCellMatcher.FitAffineZ.
    /// </summary>
    public static (float ZScale, float ZOffset, float Mae)? FitZScale(
        ReadOnlySpan<short> donor, ReadOnlySpan<short> target, float maxMaeYd = DefaultMaxMaeYd)
    {
        if (donor.Length != 5 || target.Length != 5) return null;
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = 0; i < 5; i++)
        {
            double x = donor[i], y = target[i];
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        double denom = (5.0 * sxx) - (sx * sx);
        if (Math.Abs(denom) < 1e-9) return null; // flat donor: scale is not identifiable
        double scale = ((5.0 * sxy) - (sx * sy)) / denom;
        if (scale < 0.25 || scale > 4.0) return null;
        double offset = (sy - (scale * sx)) / 5.0;
        double mae = 0;
        for (int i = 0; i < 5; i++)
            mae += Math.Abs(target[i] - ((scale * donor[i]) + offset));
        mae /= 5.0;
        if (mae > maxMaeYd) return null;
        return ((float)scale, (float)offset, (float)mae);
    }
}
