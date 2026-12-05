namespace WowViewer.Core.PM4.Footprint;

/// <summary>Instance-level association with separate denominators and abstention coverage.</summary>
public sealed record InstanceMetrics(
    int Eligible,
    int Matched,
    int Abstained,
    double Precision,
    double Recall,
    double AbstentionCoverage)
{
    public static InstanceMetrics Empty => new(0, 0, 0, 0, 0, 0);
}

public static class InstanceAssociationMetrics
{
    public static InstanceMetrics Compute(
        IReadOnlyList<AuthenticatedPlacement> placements,
        bool[,] predictedMask)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(predictedMask);

        int matched = 0, abstained = 0;
        foreach (AuthenticatedPlacement placement in placements)
        {
            var cells = PlacementAlignmentService.ProjectFootprintCells(placement);
            bool covered = cells.Any(c => PlacementAlignmentService.IsCovered(predictedMask, c.X, c.Y));
            if (covered)
                matched++;
            else
                abstained++;
        }

        int eligible = placements.Count;
        double precision = eligible == 0 ? 0 : (double)matched / eligible;
        double recall = eligible == 0 ? 0 : (double)matched / eligible;
        double abstention = eligible == 0 ? 0 : (double)abstained / eligible;
        return new InstanceMetrics(eligible, matched, abstained, precision, recall, abstention);
    }

    public static IReadOnlyDictionary<PlacementCase, InstanceMetrics> ByCase(
        IReadOnlyList<AuthenticatedPlacement> placements,
        bool[,] predictedMask)
        => placements.GroupBy(p => p.Case)
            .ToDictionary(g => g.Key, g => Compute(g.ToArray(), predictedMask));
}
