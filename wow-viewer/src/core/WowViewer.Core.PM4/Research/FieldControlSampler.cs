namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Deterministic held-out split and shuffled negative control for field observations.
/// Assignments are frozen before any disposition is decided (Spec 305 FR-006, SC-002).
/// </summary>
public static class FieldControlSampler
{
    public static (IReadOnlyList<FieldObservation> Train, IReadOnlyList<FieldObservation> HeldOut) Split(
        IReadOnlyList<FieldObservation> observations,
        double heldOutFraction = 0.25,
        int seed = 305)
    {
        ArgumentNullException.ThrowIfNull(observations);
        if (heldOutFraction is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(heldOutFraction));

        var ordered = observations.OrderBy(o => o.HypothesisId, StringComparer.Ordinal)
            .ThenBy(o => o.Notes, StringComparer.Ordinal)
            .ToArray();
        var rng = new Random(seed);
        var heldOutIndices = new HashSet<int>();
        int target = (int)MathF.Round(ordered.Length * (float)heldOutFraction);
        while (heldOutIndices.Count < target && heldOutIndices.Count < ordered.Length)
            heldOutIndices.Add(rng.Next(ordered.Length));

        var train = new List<FieldObservation>();
        var heldOut = new List<FieldObservation>();
        for (int i = 0; i < ordered.Length; i++)
        {
            FieldObservation marked = ordered[i] with { IsHeldOut = heldOutIndices.Contains(i) };
            (heldOutIndices.Contains(i) ? heldOut : train).Add(marked);
        }

        return (train, heldOut);
    }

    public static IReadOnlyList<FieldObservation> ShuffledControl(
        IReadOnlyList<FieldObservation> observations,
        int seed = 305)
    {
        ArgumentNullException.ThrowIfNull(observations);
        var copy = observations.Select(o => o with { IsControl = true, Kind = ObservationKind.NegativeControl }).ToList();
        var rng = new Random(seed);
        for (int i = copy.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (copy[i], copy[j]) = (copy[j], copy[i]);
        }

        return copy;
    }
}
