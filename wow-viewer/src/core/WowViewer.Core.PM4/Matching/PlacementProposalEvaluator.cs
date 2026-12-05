using WowViewer.Core.PM4.Footprint;

namespace WowViewer.Core.PM4.Matching;

/// <summary>A staged placement proposal with independently reported evidence and abstention.</summary>
public sealed record PlacementProposal(
    string PlacementId,
    double FootprintScore,
    double? AnchorError,
    string? AssetId,
    double? TransformError,
    bool Abstained,
    string Reason);

/// <summary>
/// Offline evaluation of staged placement proposals. Kept separate from terrain learning and from
/// the existing placement pipeline owners (Spec 305 FR-005).
/// </summary>
public static class PlacementProposalEvaluator
{
    public static IReadOnlyList<PlacementProposal> Evaluate(
        IReadOnlyList<AuthenticatedPlacement> placements,
        bool[,] predictedMask,
        double minimumFootprintScore = 0.25)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(predictedMask);

        var results = new List<PlacementProposal>(placements.Count);
        foreach (AuthenticatedPlacement placement in placements)
        {
            var cells = PlacementAlignmentService.ProjectFootprintCells(placement);
            int covered = cells.Count(c => PlacementAlignmentService.IsCovered(predictedMask, c.X, c.Y));
            double score = cells.Count == 0 ? 0 : (double)covered / cells.Count;

            if (score < minimumFootprintScore)
            {
                results.Add(new PlacementProposal(
                    placement.RecordId, score, null, null, null, true,
                    "insufficient PM4 footprint support"));
                continue;
            }

            results.Add(new PlacementProposal(
                placement.RecordId, score, 0d, placement.RecordId, null, false,
                "footprint support present; anchor/asset/transform evidence reported separately"));
        }

        return results;
    }
}
