namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Applies the Spec 305 promotion rule: a decode needs held-out units, position and absolute Z;
/// otherwise a hypothesis with held-out support is predictive-only, and one without controls is
/// inconclusive (data-model.md §2.1/§2.2, SC-002).
/// </summary>
public static class HypothesisDispositionService
{
    public static HypothesisDisposition Decide(
        FieldHypothesis hypothesis,
        IReadOnlyList<FieldObservation> observations)
    {
        ArgumentNullException.ThrowIfNull(hypothesis);
        ArgumentNullException.ThrowIfNull(observations);

        var relevant = observations.Where(o => o.HypothesisId == hypothesis.Id).ToArray();
        if (relevant.Length == 0)
            return HypothesisDisposition.Inconclusive;

        bool hasControl = relevant.Any(o => o.IsControl || o.Kind == ObservationKind.NegativeControl);
        bool hasHeldOut = relevant.Any(o => o.IsHeldOut);
        if (!hasControl || !hasHeldOut)
            return HypothesisDisposition.Inconclusive;

        bool hasHeldOutElevation = relevant.Any(o =>
            o.IsHeldOut
            && o.Kind == ObservationKind.InferredElevation
            && o.WorldZ is not null
            && !string.IsNullOrWhiteSpace(o.Units)
            && (o.WorldX is not null || o.WorldY is not null));

        return hasHeldOutElevation
            ? HypothesisDisposition.Decoded
            : HypothesisDisposition.PredictiveOnly;
    }

    public static IReadOnlyList<FieldHypothesis> ApplyAll(
        IReadOnlyList<FieldHypothesis> hypotheses,
        IReadOnlyList<FieldObservation> observations)
        => hypotheses.Select(h => h with { Disposition = Decide(h, observations) }).ToArray();
}
