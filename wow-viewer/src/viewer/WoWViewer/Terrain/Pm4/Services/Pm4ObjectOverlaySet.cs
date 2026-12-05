using System.Numerics;
using TileKey = (int tileX, int tileY);
using HullKey = (int tileX, int tileY, uint ck24, int objectPart);
using GroupKey = (int tileX, int tileY, uint ck24);

namespace WoWViewer.Terrain.Pm4;

/// <summary>
/// PM4 object geometry and selection indexes for the retained tiles. A load
/// prepares a new set without changing the one the frame is using.
/// </summary>
internal sealed class Pm4ObjectOverlaySet
{
    private const uint Pm4SyntheticZeroCk24GroupMask = 0x80000000u;
    private readonly Dictionary<TileKey, List<Pm4CompoundObject>> _localCompounds = new();

    public static Pm4ObjectOverlaySet Empty { get; } = new();

    private Pm4ObjectOverlaySet() { }

    private Pm4ObjectOverlaySet(Pm4ObjectOverlaySet previous)
    {
        TileObjects = new(previous.TileObjects);
        PositionRefs = new(previous.PositionRefs);
        _localCompounds = new(previous._localCompounds);
        TotalFiles = previous.TotalFiles;
    }

    public Dictionary<TileKey, List<Pm4OverlayObject>> TileObjects { get; } = new();
    public Dictionary<TileKey, List<Vector3>> PositionRefs { get; } = new();
    public Dictionary<TileKey, Pm4OverlayTileStats> TileStats { get; } = new();
    public Dictionary<HullKey, Pm4OverlayObject> ObjectLookup { get; } = new();
    public Dictionary<GroupKey, List<HullKey>> GroupToObjectKeys { get; } = new();
    public Dictionary<TileKey, List<Pm4CompoundObject>> TileCompounds { get; private set; } = new();
    public Dictionary<HullKey, Pm4CompoundObject> HullToCompound { get; private set; } = new();

    public int TotalFiles { get; private set; }
    public int ObjectCount { get; private set; }
    public int LineCount { get; private set; }
    public int TriangleCount { get; private set; }
    public int PositionRefCount { get; private set; }
    public float MinZ { get; private set; }
    public float MaxZ { get; private set; } = 1f;

    public Pm4ObjectOverlaySet WithCachedWindow(
        Pm4OverlayCacheData cache,
        IReadOnlyDictionary<TileKey, List<Vector3>> mscnPoints,
        IReadOnlyDictionary<TileKey, List<Vector3>> mspvPoints,
        CancellationToken cancellationToken)
    {
        var next = new Pm4ObjectOverlaySet(this) { TotalFiles = Math.Max(TotalFiles, cache.TotalFiles) };
        foreach (Pm4OverlayCacheTile tile in cache.Tiles)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var tileKey = (tile.TileX, tile.TileY);
            var objects = new List<Pm4OverlayObject>(tile.Objects.Count);
            foreach (Pm4OverlayCacheObject cached in tile.Objects)
            {
                cancellationToken.ThrowIfCancellationRequested();
                objects.Add(Pm4OverlayObject.FromCachedLocalized(
                    cached.SourcePath,
                    cached.MshdField00,
                    cached.MshdRegionId,
                    cached.MshdField08,
                    cached.Ck24,
                    cached.Ck24Type,
                    cached.ObjectPartId,
                    cached.LinkGroupObjectId,
                    cached.LinkedPositionRefCount,
                    cached.LinkedPositionRefSummary,
                    new List<Pm4LineSegment>(cached.Lines),
                    new List<Pm4Triangle>(cached.Triangles),
                    cached.SurfaceCount,
                    cached.TotalIndexCount,
                    cached.DominantGroupKey,
                    cached.DominantAttributeMask,
                    cached.DominantMscnRefIndex,
                    cached.AverageSurfaceHeight,
                    cached.PlacementAnchor,
                    cached.BaseRotationRadians,
                    cached.PlanarTransform,
                    cached.BoundsMin,
                    cached.BoundsMax,
                    cached.ConnectorKeys.ToList()));
            }

            next.SetTile(tileKey, objects);
            if (tile.PositionRefs.Count > 0)
                next.PositionRefs[tileKey] = new List<Vector3>(tile.PositionRefs);
            else
                next.PositionRefs.Remove(tileKey);
        }

        next.BuildIndexes(mscnPoints, mspvPoints, cancellationToken);
        return next;
    }

    public Pm4ObjectOverlaySet WithLooseTile(
        TileKey tile, List<Pm4OverlayObject> objects,
        IReadOnlyDictionary<TileKey, List<Vector3>> mscnPoints,
        IReadOnlyDictionary<TileKey, List<Vector3>> mspvPoints)
    {
        var next = new Pm4ObjectOverlaySet(this);
        next.SetTile(tile, objects);
        next.BuildIndexes(mscnPoints, mspvPoints, CancellationToken.None);
        return next;
    }

    private void SetTile(TileKey tile, List<Pm4OverlayObject> objects)
    {
        TileObjects[tile] = objects;
        _localCompounds[tile] = Pm4CompoundObjectService.AssembleTileCompoundObjects(
            tile.tileX, tile.tileY, objects).CompoundObjects;
    }

    private void BuildIndexes(
        IReadOnlyDictionary<TileKey, List<Vector3>> mscnPoints,
        IReadOnlyDictionary<TileKey, List<Vector3>> mspvPoints,
        CancellationToken cancellationToken)
    {
        float minZ = float.MaxValue;
        float maxZ = float.MinValue;
        foreach (var (tile, objects) in TileObjects)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int lines = 0;
            int triangles = 0;
            foreach (Pm4OverlayObject obj in objects)
            {
                var key = (tile.tileX, tile.tileY, obj.Ck24, obj.ObjectPartId);
                ObjectLookup[key] = obj;
                var group = BuildPm4BaseObjectGroupKey(key);
                if (!GroupToObjectKeys.TryGetValue(group, out var keys))
                {
                    keys = new List<HullKey>();
                    GroupToObjectKeys.Add(group, keys);
                }
                keys.Add(key);

                lines += obj.Lines.Count;
                triangles += obj.Triangles.Count;
                float worldZ = obj.PlacementAnchor.Z + obj.Center.Z;
                minZ = MathF.Min(minZ, worldZ);
                maxZ = MathF.Max(maxZ, worldZ);
            }

            TileStats.Add(tile, new Pm4OverlayTileStats(tile.tileX, tile.tileY, objects.Count, lines, triangles));
            ObjectCount += objects.Count;
            LineCount += lines;
            TriangleCount += triangles;
        }

        if (minZ <= maxZ)
        {
            MinZ = minZ;
            MaxZ = maxZ;
        }
        PositionRefCount = PositionRefs.Values.Sum(static refs => refs.Count);

        // Each source hull belongs to exactly one tile-local input. The stitched
        // output can appear under several tiles and is kept for selection only.
        (TileCompounds, HullToCompound) = Pm4CompoundObjectService.StitchCrossTileCompoundObjects(
            _localCompounds, mscnPoints, mspvPoints, cancellationToken: cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
    }

    internal static GroupKey BuildPm4BaseObjectGroupKey(HullKey objectKey)
    {
        uint groupKey = objectKey.ck24 != 0
            ? objectKey.ck24
            : Pm4SyntheticZeroCk24GroupMask | (uint)objectKey.objectPart;
        return (0, 0, groupKey);
    }
}
