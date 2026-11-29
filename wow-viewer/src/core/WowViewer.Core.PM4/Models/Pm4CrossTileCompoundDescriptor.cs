using System.Collections.Generic;
using System.Numerics;

namespace WowViewer.Core.PM4.Models;

/// <summary>
/// Represents an explicit topological link target to a surface on a neighboring tile (Spec 303).
/// </summary>
public sealed record Pm4CrossTileLinkTarget(int TargetTileX, int TargetTileY, int TargetMsurIndex);

/// <summary>
/// Descriptor representing a compound object candidate for cross-tile spatial, topological, and connective node clustering (Spec 301, Spec 303).
/// </summary>
public sealed record Pm4CrossTileCompoundDescriptor(
    int CompoundId,
    int TileX,
    int TileY,
    Vector3 BoundsMin,
    Vector3 BoundsMax,
    IReadOnlyList<Vector3> MscnWorldPoints,
    IReadOnlyCollection<Pm4ConnectorKey>? ConnectorKeys = null,
    IReadOnlyList<Vector3>? MspvWorldPoints = null,
    IReadOnlyCollection<Pm4CrossTileLinkTarget>? MslkCrossTileTargets = null,
    IReadOnlySet<int>? OwnedSurfaceIndices = null);

