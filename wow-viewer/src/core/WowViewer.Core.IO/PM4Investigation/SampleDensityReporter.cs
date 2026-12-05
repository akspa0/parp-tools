namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>
/// Reports independent height-sample density and the missing-height mask alongside output counts.
/// Native samples are 145 MCVT heights per MCNK; fallback samples are the 17×17 outer plus 16×16
/// inner WDL lattice.
/// </summary>
public static class SampleDensityReporter
{
    public const int McvtHeightsPerChunk = 145;
    public const int WdlOuterSamples = 17 * 17;
    public const int WdlInnerSamples = 16 * 16;
    public const int FallbackSamples = WdlOuterSamples + WdlInnerSamples;

    public static (int Native, int Fallback) Counts(MeshTopology topology, int mcnkCount)
        => topology switch
        {
            MeshTopology.NativeAdtMcnk => (mcnkCount * McvtHeightsPerChunk, 0),
            MeshTopology.FallbackLattice => (0, FallbackSamples),
            _ => (0, 0)
        };

    public static IReadOnlyList<string> MissingHeights(IReadOnlyList<SourceAsset> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);

        var missing = new List<string>();
        foreach (SourceAsset source in sources)
        {
            if (source.Availability == SourceAvailability.Present)
                continue;
            if (source.Role is SourceRole.NativeAdtHeight or SourceRole.WdlHeight or SourceRole.Pm4Classification)
                missing.Add($"{source.Role}:{source.LogicalName}");
        }

        return missing;
    }
}
