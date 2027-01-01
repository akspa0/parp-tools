namespace WowViewer.Core.PM4.Recovery;

/// <summary>
/// Deterministic, read-only manifest of every loose PM4 tile's recoverable ghost constraints.
/// Emitted by <see cref="Pm4GhostInferenceService.Infer(string, string?)"/>.
/// </summary>
/// <remarks>
/// No timestamps and no dictionary-ordered members: two runs over the same corpus serialize to
/// byte-identical JSON, which is what makes the manifest usable as a receipt.
/// </remarks>
public sealed record Pm4GhostInferenceManifest(
    string SchemaVersion,
    string Pm4Directory,
    string? ProvenanceDirectory,
    Pm4GhostInferenceParameters Parameters,
    Pm4GhostInferenceSummary Summary,
    IReadOnlyList<Pm4GhostInferenceTile> Tiles,
    IReadOnlyList<string> Notes);

/// <summary>The tolerances and thresholds that produced this manifest, recorded for re-reading.</summary>
public sealed record Pm4GhostInferenceParameters(
    float BorderToleranceYards,
    float CollinearToleranceYards,
    float MinPlaneNormalZ,
    float SteepNormalZ,
    float AgreeingDeltaYards,
    float AgreeingLiquidDeltaYards);

/// <summary>Corpus-level counts. Every count is over all tiles unless the name says ghost.</summary>
public sealed record Pm4GhostInferenceSummary(
    int TileCount,
    int GhostTileCount,
    int RealTileCount,
    int CrossTileLinkCount,
    int CrossTileLinksResolved,
    int CrossTileLinksDangling,
    int BorderSurfaceZConstraints,
    int CrossTilePortalConstraints,
    int MprlAnchorConstraints,
    int SharedModelGeometryConstraints,
    int LiquidWaterTableConstraints,
    int MscnBorderPoints,
    int MspvBorderVertices);

/// <summary>One PM4 tile: inventory for every tile, recovered constraints for ghosts only.</summary>
public sealed record Pm4GhostInferenceTile(
    string FileName,
    int TileX,
    int TileY,
    uint TileId,
    bool IsGhost,
    string? RootAdtPath,
    Pm4GhostMprrSection Mprr,
    Pm4GhostMprlSection Mprl,
    IReadOnlyList<Pm4GhostMsurRow> Msur,
    IReadOnlyList<Pm4GhostMslkCrossTileRow> MslkCrossTile,
    IReadOnlyList<Pm4GhostMscnBorderRow> MscnBorder,
    IReadOnlyList<Pm4GhostMspvBorderRow> MspvBorder,
    IReadOnlyList<Pm4GhostProvenanceModel> ProvenanceModels,
    IReadOnlyList<Pm4RecoveredConstraint> RecoveredConstraints,
    IReadOnlyList<string> Diagnostics);

/// <summary><c>MPRR</c> leaf inventory and the coverage rectangle of its leaves.</summary>
public sealed record Pm4GhostMprrSection(
    int BlockCount,
    int LeafCount,
    int InternalNodeCount,
    int UnclassifiedCount,
    int WalkableLeaves,
    int SteepLeaves,
    int LiquidLeaves,
    int CoveredLeaves,
    IReadOnlyList<Pm4GhostMprrLeafTypeCount> LeafTypes,
    IReadOnlyList<Pm4GhostMprrLiquidLeaf> LiquidHeights,
    Pm4GhostMprrCoverage? Coverage);

/// <summary>Count of leaves carrying one raw <c>MPRR</c> type byte (<c>+0x03</c>).</summary>
public sealed record Pm4GhostMprrLeafTypeCount(byte Type, int Count);

/// <summary>One liquid leaf: its quarter-yard height and its 512-grid cell rectangle.</summary>
public sealed record Pm4GhostMprrLiquidLeaf(
    int BlockIndex,
    short QuarterYards,
    float HeightYards,
    int MinX,
    int MinY,
    int MaxX,
    int MaxY);

/// <summary>Union of every leaf rectangle, in the 512 x 512 <c>MPRR</c> tile grid.</summary>
public sealed record Pm4GhostMprrCoverage(int MinX, int MinY, int MaxX, int MaxY);

/// <summary><c>MPRL</c> ground contacts (<c>(s1, Z, s0)</c> in the raw stored order).</summary>
public sealed record Pm4GhostMprlSection(int ContactCount, IReadOnlyList<Pm4GhostMprlRow> Contacts);

/// <summary>
/// One <c>MPRL</c> record. <see cref="S0"/> is raw <c>Position.Z</c>, <see cref="S1"/> is raw
/// <c>Position.X</c> and <see cref="Z"/> is raw <c>Position.Y</c>, the height
/// <see cref="WowViewer.Core.PM4.Services.Pm4CoordinateService.MprlToAdtPlacement(System.Numerics.Vector3)"/>
/// keeps unscaled.
/// </summary>
public sealed record Pm4GhostMprlRow(
    int Index,
    ushort TileId,
    float S0,
    float S1,
    float Z,
    short PolygonEdgeIndex,
    ushort TouchedMsurIndex,
    ushort InteriorMarker);

/// <summary>One <c>MSUR</c> floor surface, flattened to scalars for stable JSON.</summary>
public sealed record Pm4GhostMsurRow(
    int Index,
    byte GroupKey,
    byte IndexCount,
    float NormalX,
    float NormalY,
    float NormalZ,
    float PlaneD,
    float PlacementZ,
    uint MsviFirstIndex,
    uint MslkFirstIndex,
    byte MslkIndexCount);

/// <summary>
/// A cross-tile <c>MSLK</c> link: the record whose <c>LinkId</c> names another tile. These are
/// the links <c>Pm4ModelMatcherCommand</c> skips, and they are the only PM4 statement that two
/// tiles share geometry.
/// </summary>
public sealed record Pm4GhostMslkCrossTileRow(
    int LinkIndex,
    int SourceSurfaceIndex,
    uint SourceTileId,
    uint TargetTileId,
    int TargetTileX,
    int TargetTileY,
    ushort TargetRefIndex,
    bool TargetTileIsReal,
    uint GroupObjectId,
    byte TypeFlags,
    byte Subtype,
    int MspiFirstIndex,
    byte MspiIndexCount,
    int PortalVertexCount,
    float? PortalZMin,
    float? PortalZMax,
    float? PortalZMean,
    IReadOnlyList<Pm4GhostPortalVertex> PortalVertices,
    float? TargetPlaneD,
    float? TargetNormalZ,
    float? TargetPlacementZ,
    string Status,
    string? UnresolvedReason);

/// <summary>One <c>MSPV</c> portal vertex reached through <c>MSPI</c>.</summary>
public sealed record Pm4GhostPortalVertex(int MspvIndex, float X, float Y, float Z);

/// <summary>A <c>MSCN</c> point within tolerance of a tile border, with its paired object ids.</summary>
public sealed record Pm4GhostMscnBorderRow(
    int Index,
    float X,
    float Y,
    float Z,
    string BorderSide,
    float BorderDistanceYards,
    string PairedKind,
    int? PairedSurfaceIndex,
    uint? PairedConnectionId,
    IReadOnlyList<uint> GroupObjectIds);

/// <summary>An <c>MSPV</c> portal vertex within tolerance of a tile border.</summary>
public sealed record Pm4GhostMspvBorderRow(
    int Index,
    float X,
    float Y,
    float Z,
    string BorderSide,
    float BorderDistanceYards,
    IReadOnlyList<int> ReferencedByLinkIndices);

/// <summary>One placed model recovered from a tile's <c>.provenance.json</c> sidecar.</summary>
public sealed record Pm4GhostProvenanceModel(
    string AssetKind,
    string ModelPath,
    uint UniqueId,
    float PositionX,
    float PositionY,
    float PositionZ,
    float PlacementZ,
    float Scale,
    float BoundsMinX,
    float BoundsMinY,
    float BoundsMinZ,
    float BoundsMaxX,
    float BoundsMaxY,
    float BoundsMaxZ,
    IReadOnlyList<int> SurfaceIndices,
    bool AppearsInRealTile,
    bool PathAppearsInRealTile,
    IReadOnlyList<Pm4GhostModelTileRef> RealTileRefs);

/// <summary>The real tile a model path + unique id was found in, with that placement's bounds.</summary>
public sealed record Pm4GhostModelTileRef(
    int TileX,
    int TileY,
    string FileName,
    float PlacementZ,
    float BoundsMinX,
    float BoundsMinY,
    float BoundsMinZ,
    float BoundsMaxX,
    float BoundsMaxY,
    float BoundsMaxZ);

/// <summary>
/// One recovered constraint. <see cref="Z"/> is the value the ghost itself pins down;
/// <see cref="ReferenceZ"/> is the matching value from a real neighbour, and is null when no real
/// neighbour evidence exists — never a guess.
/// </summary>
public sealed record Pm4RecoveredConstraint(
    string Kind,
    string Confidence,
    string Tile,
    string? TargetTile,
    int? SurfaceIndex,
    int? LinkIndex,
    float? Z,
    float? ReferenceZ,
    string? ModelPath,
    uint? UniqueId,
    string Detail);

/// <summary>Names of the recovered-constraint kinds, as emitted in <see cref="Pm4RecoveredConstraint.Kind"/>.</summary>
public static class ConstraintKinds
{
    /// <summary><c>MSUR</c> plane intersected with a shared border line.</summary>
    public const string BorderSurfaceZ = "border_surface_z";

    /// <summary>Cross-tile <c>MSLK</c> link: target <c>MSUR</c> plane and ghost-side portal Z.</summary>
    public const string CrossTilePortal = "cross_tile_portal";

    /// <summary><c>MPRL</c> contact Z at its XY plus the nearest real-neighbour border Z.</summary>
    public const string MprlAnchor = "mprl_anchor";

    /// <summary>A ghost model path + unique id that also appears in a real tile.</summary>
    public const string SharedModelGeometry = "shared_model_geometry";

    /// <summary>Ghost <c>MPRR</c> liquid leaf heights and the nearest real-neighbour liquid height.</summary>
    public const string LiquidWaterTable = "liquid_water_table";
}
