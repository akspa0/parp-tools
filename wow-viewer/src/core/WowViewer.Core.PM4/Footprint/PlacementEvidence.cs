using System.Numerics;

namespace WowViewer.Core.PM4.Footprint;

/// <summary>Control strata for placement association (Spec 305 data-model.md §3.2).</summary>
public enum PlacementCase
{
    Isolated,
    Overlapping,
    ChangedBake,
    AbsentM2,
    WmoInterior,
    Ambiguous
}

/// <summary>An authenticated MDDF/MODF record supplied by the caller from the existing ADT reader.</summary>
public sealed record AuthenticatedPlacement(
    string RecordId,
    Vector2 Position,
    float Scale,
    bool IsWmo,
    PlacementCase Case);

/// <summary>
/// Cell and instance metrics with separate denominators. Transform and identity errors are only
/// populated when a verified match exists (Spec 305 SC-003).
/// </summary>
public sealed record PlacementEvidence(
    string SampleId,
    PlacementCase Case,
    string AuthenticatedRecordId,
    double CellPrecision,
    double CellRecall,
    double CellOverlap,
    bool InstanceMatched,
    double? TransformError,
    double? IdentityError,
    bool Abstained,
    string FootprintDigest,
    string AnchorDigest,
    string AssetDigest,
    string TransformDigest);
