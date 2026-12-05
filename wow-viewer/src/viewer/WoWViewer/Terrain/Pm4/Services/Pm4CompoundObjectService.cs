using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;
using CorePm4ConnectorKey = WowViewer.Core.PM4.Models.Pm4ConnectorKey;

namespace WoWViewer.Terrain.Pm4;

/// <summary>
/// Service responsible for clustering and assembling fragmented PM4 collision hulls into
/// cohesive compound whole objects on each map tile (Spec 300) and across adjacent tile seams (Spec 301).
/// </summary>
internal static class Pm4CompoundObjectService
{
    public const float DefaultAdjacencyToleranceYards = Pm4SpatialClustering.DefaultAdjacencyToleranceYards;
    public const float DefaultMscnCoincidenceToleranceYards = Pm4SpatialClustering.DefaultMscnCoincidenceToleranceYards;

    /// <summary>
    /// Assembles raw per-CK24 PM4 hulls on a tile into compound whole objects.
    /// Returns the list of compound objects and a reverse lookup from hull key to owning compound object.
    /// </summary>
    public static (List<Pm4CompoundObject> CompoundObjects, Dictionary<(int tileX, int tileY, uint ck24, int objectPart), Pm4CompoundObject> HullLookup)
        AssembleTileCompoundObjects(
            int tileX,
            int tileY,
            IReadOnlyList<Pm4OverlayObject> rawHulls,
            float adjacencyTolerance = DefaultAdjacencyToleranceYards)
    {
        var compoundObjects = new List<Pm4CompoundObject>();
        var lookup = new Dictionary<(int tileX, int tileY, uint ck24, int objectPart), Pm4CompoundObject>();

        if (rawHulls == null || rawHulls.Count == 0)
            return (compoundObjects, lookup);

        // Precompute world-space bounds for all hulls
        var worldBounds = new (Vector3 Min, Vector3 Max)[rawHulls.Count];
        for (int i = 0; i < rawHulls.Count; i++)
        {
            var h = rawHulls[i];
            WorldScene.TransformBounds(h.BoundsMin, h.BoundsMax, h.BaseTransform, out Vector3 hMin, out Vector3 hMax);
            worldBounds[i] = (hMin, hMax);
        }

        // Cluster using core spatial, link group & semantic surface role algorithm
        var clusters = Pm4SpatialClustering.ClusterItems(
            rawHulls,
            boundsSelector: (h, idx) => worldBounds[idx],
            linkGroupSelector: (h, idx) => h.LinkGroupObjectId,
            surfaceClassSelector: (h, idx) => h.DominantGroupKey,
            tolerance: adjacencyTolerance);

        // Create compound objects
        int nextCompoundId = 0;
        foreach (var clusterIndices in clusters.OrderByDescending(c => c.Count))
        {
            var clusterHulls = new List<Pm4OverlayObject>(clusterIndices.Count);
            for (int i = 0; i < clusterIndices.Count; i++)
            {
                clusterHulls.Add(rawHulls[clusterIndices[i]]);
            }

            var compound = new Pm4CompoundObject(nextCompoundId++, tileX, tileY, clusterHulls);
            compoundObjects.Add(compound);

            for (int i = 0; i < clusterHulls.Count; i++)
            {
                var h = clusterHulls[i];
                lookup[(tileX, tileY, h.Ck24, h.ObjectPartId)] = compound;
            }
        }

        return (compoundObjects, lookup);
    }

    /// <summary>
    /// Stitches per-tile compound objects across adjacent loaded tile seams using MSCN connector anchor points
    /// and boundary spatial proximity (Spec 301).
    /// Returns unified compound objects per tile and an updated reverse lookup mapping each hull to its owning unified compound object.
    /// </summary>
    public static (Dictionary<(int tileX, int tileY), List<Pm4CompoundObject>> TileCompounds, Dictionary<(int tileX, int tileY, uint ck24, int objectPart), Pm4CompoundObject> HullLookup)
        StitchCrossTileCompoundObjects(
            Dictionary<(int tileX, int tileY), List<Pm4CompoundObject>> perTileCompounds,
            IReadOnlyDictionary<(int tileX, int tileY), List<Vector3>> tileMscnPoints,
            IReadOnlyDictionary<(int tileX, int tileY), List<Vector3>>? tileMspvPoints = null,
            float mscnCoincidenceTolerance = DefaultMscnCoincidenceToleranceYards,
            float boundaryAabbTolerance = DefaultAdjacencyToleranceYards)
    {
        var updatedTileCompounds = new Dictionary<(int tileX, int tileY), List<Pm4CompoundObject>>();
        var updatedLookup = new Dictionary<(int tileX, int tileY, uint ck24, int objectPart), Pm4CompoundObject>();

        if (perTileCompounds == null || perTileCompounds.Count == 0)
            return (updatedTileCompounds, updatedLookup);

        // Flatten all initial compounds and remember original tile for each hull
        var allInitial = new List<Pm4CompoundObject>();
        var hullToTile = new Dictionary<Pm4OverlayObject, (int TileX, int TileY)>();

        foreach (var kv in perTileCompounds)
        {
            (int tileX, int tileY) = kv.Key;
            foreach (var comp in kv.Value)
            {
                allInitial.Add(comp);
                for (int i = 0; i < comp.ConstituentHulls.Count; i++)
                {
                    hullToTile[comp.ConstituentHulls[i]] = (tileX, tileY);
                }
            }
        }

        if (allInitial.Count == 0)
            return (updatedTileCompounds, updatedLookup);

        // If only 1 tile exists, no cross-tile stitching is possible
        if (perTileCompounds.Count <= 1)
        {
            foreach (var kv in perTileCompounds)
                updatedTileCompounds[kv.Key] = new List<Pm4CompoundObject>(kv.Value);

            foreach (var comp in allInitial)
            {
                for (int i = 0; i < comp.ConstituentHulls.Count; i++)
                {
                    var h = comp.ConstituentHulls[i];
                    if (hullToTile.TryGetValue(h, out var tile))
                        updatedLookup[(tile.TileX, tile.TileY, h.Ck24, h.ObjectPartId)] = comp;
                }
            }
            return (updatedTileCompounds, updatedLookup);
        }

        // Fast-path: identify which compounds actually have an adjacent-tile candidate within boundary tolerance.
        // Compounds strictly within the interior of their tile with no adjacent-tile neighbor within tolerance
        // are immediately assigned as single-compound objects without building expensive point descriptors.
        var candidateIndices = new HashSet<int>();
        for (int i = 0; i < allInitial.Count; i++)
        {
            var a = allInitial[i];
            for (int j = i + 1; j < allInitial.Count; j++)
            {
                var b = allInitial[j];
                if (a.TileX == b.TileX && a.TileY == b.TileY) continue;
                if (Math.Abs(a.TileX - b.TileX) > 1 || Math.Abs(a.TileY - b.TileY) > 1) continue;
                if (Pm4SpatialClustering.OverlapsWithTolerance(a.WorldBoundsMin, a.WorldBoundsMax, b.WorldBoundsMin, b.WorldBoundsMax, boundaryAabbTolerance))
                {
                    candidateIndices.Add(i);
                    candidateIndices.Add(j);
                }
            }
        }

        int nextUnifiedId = 0;

        // If no compounds are near boundaries across adjacent tiles, pass through all as single compounds
        if (candidateIndices.Count == 0)
        {
            foreach (var original in allInitial)
            {
                var unified = new Pm4CompoundObject(nextUnifiedId++, original.SpanningTiles, original.ConstituentHulls);
                foreach (var tile in unified.SpanningTiles)
                {
                    if (!updatedTileCompounds.TryGetValue(tile, out var list))
                    {
                        list = new List<Pm4CompoundObject>();
                        updatedTileCompounds[tile] = list;
                    }
                    if (!list.Contains(unified))
                        list.Add(unified);
                }

                for (int i = 0; i < unified.ConstituentHulls.Count; i++)
                {
                    var h = unified.ConstituentHulls[i];
                    if (hullToTile.TryGetValue(h, out var tile))
                        updatedLookup[(tile.TileX, tile.TileY, h.Ck24, h.ObjectPartId)] = unified;
                }
            }
            return (updatedTileCompounds, updatedLookup);
        }

        // Pass through non-candidate interior compounds immediately
        for (int i = 0; i < allInitial.Count; i++)
        {
            if (!candidateIndices.Contains(i))
            {
                var original = allInitial[i];
                var unified = new Pm4CompoundObject(nextUnifiedId++, original.SpanningTiles, original.ConstituentHulls);
                foreach (var tile in unified.SpanningTiles)
                {
                    if (!updatedTileCompounds.TryGetValue(tile, out var list))
                    {
                        list = new List<Pm4CompoundObject>();
                        updatedTileCompounds[tile] = list;
                    }
                    if (!list.Contains(unified))
                        list.Add(unified);
                }

                for (int hIdx = 0; hIdx < unified.ConstituentHulls.Count; hIdx++)
                {
                    var h = unified.ConstituentHulls[hIdx];
                    if (hullToTile.TryGetValue(h, out var tile))
                        updatedLookup[(tile.TileX, tile.TileY, h.Ck24, h.ObjectPartId)] = unified;
                }
            }
        }

        // Build cross-tile descriptors for candidate compounds only
        var candidateList = candidateIndices.Select(idx => allInitial[idx]).ToList();
        var descriptors = new List<Pm4CrossTileCompoundDescriptor>(candidateList.Count);
        for (int i = 0; i < candidateList.Count; i++)
        {
            var comp = candidateList[i];
            var mscnPoints = new List<Vector3>();
            var connectorKeys = new HashSet<CorePm4ConnectorKey>();
            var ownedSurfaceIndices = new HashSet<int>();
            var crossTileTargets = new List<WowViewer.Core.PM4.Models.Pm4CrossTileLinkTarget>();

            for (int hIdx = 0; hIdx < comp.ConstituentHulls.Count; hIdx++)
            {
                var h = comp.ConstituentHulls[hIdx];
                // MSUR._0x18 is the MSLK window start, not an MSCN index. Use the hull's
                // placement anchor and connector keys instead of indexing MSCN by it.
                mscnPoints.Add(h.PlacementAnchor);
                if (h.ConnectorKeys != null)
                {
                    for (int k = 0; k < h.ConnectorKeys.Count; k++)
                    {
                        var ck = h.ConnectorKeys[k];
                        connectorKeys.Add(new CorePm4ConnectorKey(ck.X, ck.Y, ck.Z));
                    }
                }

                foreach (int surfaceIndex in h.OwnedSurfaceIndices)
                    ownedSurfaceIndices.Add(surfaceIndex);
                foreach (var target in h.MslkCrossTileTargets)
                    crossTileTargets.Add(target);
            }

            var mspvPoints = new List<Vector3>();
            if (tileMspvPoints != null && tileMspvPoints.TryGetValue((comp.TileX, comp.TileY), out var tileMspv) && tileMspv.Count > 0)
            {
                var expandedMin = comp.WorldBoundsMin - new Vector3(boundaryAabbTolerance);
                var expandedMax = comp.WorldBoundsMax + new Vector3(boundaryAabbTolerance);
                for (int pIdx = 0; pIdx < tileMspv.Count; pIdx++)
                {
                    var p = tileMspv[pIdx];
                    if (p.X >= expandedMin.X && p.X <= expandedMax.X &&
                        p.Y >= expandedMin.Y && p.Y <= expandedMax.Y &&
                        p.Z >= expandedMin.Z && p.Z <= expandedMax.Z)
                    {
                        mspvPoints.Add(p);
                    }
                }
            }

            descriptors.Add(new Pm4CrossTileCompoundDescriptor(
                CompoundId: comp.CompoundId,
                TileX: comp.TileX,
                TileY: comp.TileY,
                BoundsMin: comp.WorldBoundsMin,
                BoundsMax: comp.WorldBoundsMax,
                MscnWorldPoints: mscnPoints,
                ConnectorKeys: connectorKeys,
                MspvWorldPoints: mspvPoints,
                MslkCrossTileTargets: crossTileTargets,
                OwnedSurfaceIndices: ownedSurfaceIndices));
        }

        // Cluster candidate compounds
        var clusters = Pm4SpatialClustering.ClusterCrossTileCompounds(descriptors, mscnCoincidenceTolerance, boundaryAabbTolerance);

        // Build unified compound objects for candidate compounds
        foreach (var clusterIndices in clusters.OrderByDescending(c => c.Count))
        {
            Pm4CompoundObject unified;
            if (clusterIndices.Count == 1)
            {
                var original = candidateList[clusterIndices[0]];
                unified = new Pm4CompoundObject(nextUnifiedId++, original.SpanningTiles, original.ConstituentHulls);
            }
            else
            {
                var mergedHulls = new List<Pm4OverlayObject>();
                var spanningTiles = new HashSet<(int TileX, int TileY)>();
                foreach (int idx in clusterIndices)
                {
                    var c = candidateList[idx];
                    mergedHulls.AddRange(c.ConstituentHulls);
                    foreach (var t in c.SpanningTiles)
                        spanningTiles.Add(t);
                }
                unified = new Pm4CompoundObject(nextUnifiedId++, spanningTiles, mergedHulls);
            }

            // Register in updatedTileCompounds for each spanning tile
            foreach (var tile in unified.SpanningTiles)
            {
                if (!updatedTileCompounds.TryGetValue(tile, out var list))
                {
                    list = new List<Pm4CompoundObject>();
                    updatedTileCompounds[tile] = list;
                }
                if (!list.Contains(unified))
                    list.Add(unified);
            }

            // Register each hull in reverse lookup
            foreach (var h in unified.ConstituentHulls)
            {
                if (hullToTile.TryGetValue(h, out var tile))
                {
                    updatedLookup[(tile.TileX, tile.TileY, h.Ck24, h.ObjectPartId)] = unified;
                }
            }
        }

        return (updatedTileCompounds, updatedLookup);
    }
}
