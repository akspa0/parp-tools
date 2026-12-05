namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>Channels available on a tile, independent of the target label (Spec 305 data-model.md §3.1).</summary>
[Flags]
public enum AvailabilityMask : uint
{
    None = 0,
    NativeAdtHeight = 1u << 0,
    WdlHeight = 1u << 1,
    MprrClassification = 1u << 2,
    MprrLiquidHeight = 1u << 3,
    Pm4Contacts = 1u << 4,
    PlacementGroundTruth = 1u << 5,
    MinimapReference = 1u << 6
}

public static class AvailabilityMaskExtensions
{
    public static AvailabilityMask FromSources(this IEnumerable<SourceAsset> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);

        AvailabilityMask mask = AvailabilityMask.None;
        foreach (SourceAsset source in sources)
        {
            if (source.Availability != SourceAvailability.Present)
                continue;

            mask |= source.Role switch
            {
                SourceRole.NativeAdtHeight => AvailabilityMask.NativeAdtHeight,
                SourceRole.WdlHeight => AvailabilityMask.WdlHeight,
                SourceRole.Pm4Classification => AvailabilityMask.MprrClassification,
                SourceRole.Pm4LiquidHeight => AvailabilityMask.MprrLiquidHeight,
                SourceRole.Pm4Contact => AvailabilityMask.Pm4Contacts,
                SourceRole.PlacementGroundTruth => AvailabilityMask.PlacementGroundTruth,
                SourceRole.MinimapReference => AvailabilityMask.MinimapReference,
                _ => AvailabilityMask.None
            };
        }

        return mask;
    }
}
