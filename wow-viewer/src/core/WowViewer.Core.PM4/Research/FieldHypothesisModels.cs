namespace WowViewer.Core.PM4.Research;

/// <summary>Disposition of a registered field hypothesis (Spec 305 data-model.md §2.1).</summary>
public enum HypothesisDisposition
{
    Registered,
    Decoded,
    PredictiveOnly,
    Retired,
    Inconclusive
}

/// <summary>Independent attribution of an observation (Spec 305 data-model.md §2.2).</summary>
public enum ObservationKind
{
    RawByte,
    InferredElevation,
    LiquidSurface,
    Classification,
    NegativeControl
}

/// <summary>A bounded, falsifiable claim about a PM4 field.</summary>
public sealed record FieldHypothesis(
    string Id,
    string CandidateName,
    string ByteBitRange,
    string OwningRecord,
    string CandidateInterpretation,
    string PositiveSignal,
    string FalsifyingControl,
    string FrozenValidationSetId,
    HypothesisDisposition Disposition);

/// <summary>One traced observation with explicit support and control flags.</summary>
public sealed record FieldObservation(
    string HypothesisId,
    ObservationKind Kind,
    string TileLabel,
    string SourceDigest,
    double? WorldX,
    double? WorldY,
    double? WorldZ,
    string? Units,
    bool IsHeldOut,
    bool IsControl,
    string Notes);
