namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>
/// Selects the topology from source availability and reports the counts recorded by the Spec 304
/// Phase 4E receipt: native ADT 37,120 vertices / 65,536 triangles, fallback 1,024 triangles,
/// and 262,144 MPRR classification samples in both cases.
/// </summary>
public static class TopologyIdentifier
{
    public const int NativeVertexCount = 37_120;
    public const int NativeTriangleCount = 65_536;
    public const int FallbackTriangleCount = 1_024;
    public const int ClassificationSampleCount = 262_144;

    public static MeshTopology Identify(bool hasPm4, bool hasNativeAdt)
    {
        if (!hasPm4)
            return MeshTopology.NoMesh;
        return hasNativeAdt ? MeshTopology.NativeAdtMcnk : MeshTopology.FallbackLattice;
    }

    public static int TriangleCount(MeshTopology topology) => topology switch
    {
        MeshTopology.NativeAdtMcnk => NativeTriangleCount,
        MeshTopology.FallbackLattice => FallbackTriangleCount,
        _ => 0
    };
}
