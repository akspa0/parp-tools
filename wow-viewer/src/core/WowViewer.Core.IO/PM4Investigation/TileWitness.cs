namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>Topology actually drawn by an isolated pass.</summary>
public enum MeshTopology
{
    NativeAdtMcnk,
    FallbackLattice,
    NoMesh
}

/// <summary>
/// One isolated pass over one tile at a fixed camera and layer state (Spec 305 data-model.md §1.2).
/// </summary>
public sealed record TileWitness(
    string TileLabel,
    int ViewerTileX,
    int ViewerTileY,
    string CameraState,
    string LayerState,
    IReadOnlyList<SourceAsset> Sources,
    MeshTopology Topology,
    int TriangleCount,
    int ClassificationCoverage,
    int NativeSampleCount,
    int FallbackSampleCount,
    IReadOnlyList<string> MissingHeightMask,
    string HoleMaskDigest);
