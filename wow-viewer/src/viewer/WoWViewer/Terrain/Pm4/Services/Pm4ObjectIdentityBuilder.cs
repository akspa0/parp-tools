using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;

namespace WoWViewer.Terrain.Pm4;

internal sealed record Pm4ObjectIdentityInput(
    int TileX,
    int TileY,
    uint Ck24,
    int ObjectPartId,
    byte DominantGroupKey,
    uint LinkGroupObjectId,
    int SurfaceCount,
    int TotalIndexCount,
    int TriangleCount,
    int WallTriangleCount,
    int LineCount,
    int WallLineCount,
    Vector3 BoundsMin,
    Vector3 BoundsMax,
    uint MshdField00,
    uint MshdRegionId,
    uint MshdField08,
    IReadOnlySet<int> OwnedSurfaceIndices,
    string? MatchedAssetName,
    int MatchedAssetUniqueId,
    float MatchedAssetPlacementZ,
    int CompoundId,
    bool IsCompoundCrossTile,
    IReadOnlyList<(int TileX, int TileY)> CompoundSpanningTiles,
    int CompoundHullCount,
    int CrossTileLinkCount);

public sealed record Pm4ObjectIdentitySnapshot(
    int TileX,
    int TileY,
    uint Ck24,
    int ObjectPartId,
    string? MatchedAssetName,
    int MatchedAssetUniqueId,
    float MatchedAssetPlacementZ,
    int CompoundId,
    bool IsCompoundCrossTile,
    string CompoundTilesSummary,
    int CompoundHullCount,
    bool HasPlacementZ,
    float PlacementZ,
    uint RawMsur0x1C,
    byte DominantSurfaceClass,
    string SurfaceClassSummary,
    string SurfaceClassBreakdown,
    int SurfaceCount,
    int TriangleCount,
    int WallTriangleCount,
    int LineCount,
    int WallLineCount,
    Vector3 Dimensions,
    int MslkEntryCount,
    byte CombinedMslkFlags,
    string MslkFlagsSummary,
    int MslkPortalQuadCount,
    int MslkLocalWmoCount,
    int CrossTileLinkCount,
    int MprlContactCount,
    int MprlEdgeContactCount,
    int MprlInteriorContactCount,
    int DestructibleSurfaceCount,
    uint? FirstDestructionState,
    uint? FirstDestructibleBuildingIndex,
    string? DestructibleModelName,
    uint MshdRegionId,
    bool IsMshdEmptyStubRegion,
    string MshdSummary);

internal static class Pm4ObjectIdentityBuilder
{
    public static Pm4ObjectIdentitySnapshot Build(Pm4ObjectIdentityInput input, Pm4ResearchDocument? document)
    {
        ArgumentNullException.ThrowIfNull(input);

        uint raw0x1C = input.Ck24 << 8;
        float placementZ = BitConverter.UInt32BitsToSingle(raw0x1C);
        bool hasPlacementZ = input.Ck24 != 0 && input.DominantGroupKey != 0x03 && float.IsFinite(placementZ);

        var surfaceClassCounts = new Dictionary<byte, int>();
        var mslkIndices = new HashSet<int>();
        var mprlContactIndices = new HashSet<int>();
        int mprlEdgeCount = 0;
        int mprlInteriorCount = 0;
        int destructibleSurfaceCount = 0;
        uint? firstDestructionState = null;
        uint? firstBuildingIndex = null;
        string? destructibleModelName = null;

        Pm4KnownChunkSet? chunks = document?.KnownChunks;
        if (chunks != null && input.OwnedSurfaceIndices.Count > 0)
        {
            // Aggregate MSUR surface classes & exact raw _0x1C placement Z from the first placed surface.
            bool exactZFound = false;
            foreach (int msurIndex in input.OwnedSurfaceIndices)
            {
                if ((uint)msurIndex >= (uint)chunks.Msur.Count)
                    continue;

                Pm4MsurEntry msur = chunks.Msur[msurIndex];
                surfaceClassCounts[msur.GroupKey] = surfaceClassCounts.TryGetValue(msur.GroupKey, out int c) ? c + 1 : 1;

                if (!exactZFound && msur.PackedParams != 0 && msur.GroupKey != 0x03)
                {
                    float candidateZ = BitConverter.UInt32BitsToSingle(msur.PackedParams);
                    if (float.IsFinite(candidateZ))
                    {
                        raw0x1C = msur.PackedParams;
                        placementZ = candidateZ;
                        hasPlacementZ = true;
                        exactZFound = true;
                    }
                }

                // Titi: MSUR._0x18 is mslk_first_index and MSUR._0x02 (AttributeMask) is mslk_index_count.
                int firstMslk = unchecked((int)msur._0x18);
                int countMslk = msur.AttributeMask;
                if (firstMslk >= 0 && countMslk > 0 && (long)firstMslk + countMslk <= chunks.Mslk.Count)
                {
                    for (int k = 0; k < countMslk; k++)
                        mslkIndices.Add(firstMslk + k);
                }
            }

            // Also include any MSLK entries whose RefIndex directly targets an owned MSUR surface.
            for (int i = 0; i < chunks.Mslk.Count; i++)
            {
                Pm4MslkEntry entry = chunks.Mslk[i];
                if (input.OwnedSurfaceIndices.Contains(entry.RefIndex))
                    mslkIndices.Add(i);
            }

            // Titi: MPRL._0x04 (TouchedMsurIndex) links directly to an MSUR polygon;
            // MPRL._0x14 (PolygonEdgeIndex) == -1 (and InteriorMarker == 0x3FFF) marks interior points.
            for (int i = 0; i < chunks.Mprl.Count; i++)
            {
                Pm4MprlEntry mprl = chunks.Mprl[i];
                if (!input.OwnedSurfaceIndices.Contains(mprl.TouchedMsurIndex))
                    continue;

                if (mprlContactIndices.Add(i))
                {
                    if (mprl.PolygonEdgeIndex < 0 || mprl.InteriorMarker == 0x3FFF)
                        mprlInteriorCount++;
                    else
                        mprlEdgeCount++;
                }
            }

            // Destructible metadata via MDSF (MSUR index -> MDOS index) -> MDOS -> MDBF.
            for (int i = 0; i < chunks.Mdsf.Count; i++)
            {
                Pm4MdsfEntry mdsf = chunks.Mdsf[i];
                if (!input.OwnedSurfaceIndices.Contains(unchecked((int)mdsf.MsurIndex)))
                    continue;

                destructibleSurfaceCount++;
                if (mdsf.MdosIndex < (uint)chunks.Mdos.Count)
                {
                    Pm4MdosEntry mdos = chunks.Mdos[(int)mdsf.MdosIndex];
                    firstDestructionState ??= mdos.DestructionState;
                    firstBuildingIndex ??= mdos.DestructibleBuildingIndex;

                    if (destructibleModelName == null && mdos.DestructibleBuildingIndex < (uint)chunks.Mdbf.Count)
                    {
                        string candidateName = chunks.Mdbf[(int)mdos.DestructibleBuildingIndex].Filename;
                        if (!string.IsNullOrWhiteSpace(candidateName))
                            destructibleModelName = candidateName;
                    }
                }
            }
        }

        byte combinedMslkFlags = 0;
        int portalQuadCount = 0;
        int localWmoCount = 0;
        if (chunks != null)
        {
            foreach (int idx in mslkIndices)
            {
                if ((uint)idx >= (uint)chunks.Mslk.Count)
                    continue;

                byte flags = chunks.Mslk[idx].TypeFlags;
                combinedMslkFlags |= flags;
                if ((flags & 0x02) != 0) portalQuadCount++;
                if ((flags & 0x10) != 0) localWmoCount++;
            }
        }

        string surfaceClassSummary = $"0x{input.DominantGroupKey:X2} ({Pm4SemanticLabels.DescribeSurfaceClass(input.DominantGroupKey)})";
        string surfaceClassBreakdown = surfaceClassCounts.Count == 0
            ? $"0x{input.DominantGroupKey:X2} ({input.SurfaceCount})"
            : string.Join(", ", surfaceClassCounts
                .OrderByDescending(kv => kv.Value)
                .ThenBy(kv => kv.Key)
                .Select(kv => $"0x{kv.Key:X2} {Pm4SemanticLabels.DescribeSurfaceClassShort(kv.Key)} x{kv.Value}"));

        string compoundTilesSummary = input.CompoundSpanningTiles.Count == 0
            ? $"{input.TileX:D2}_{input.TileY:D2}"
            : string.Join(" + ", input.CompoundSpanningTiles
                .OrderBy(t => t.TileX)
                .ThenBy(t => t.TileY)
                .Select(t => $"{t.TileX:D2}_{t.TileY:D2}"));

        Vector3 dimensions = Vector3.Max(Vector3.Zero, input.BoundsMax - input.BoundsMin);

        uint mshdRegionId = chunks?.Mshd?.RegionId ?? input.MshdRegionId;
        bool isEmptyStub = chunks?.Mshd?.IsEmptyStubRegion ?? (mshdRegionId == 1);
        string mshdSummary = chunks?.Mshd is { } mshd
            ? $"Region {mshd.RegionId}{(mshd.IsEmptyStubRegion ? " (empty stub)" : "")} | F00=0x{mshd.Field00:X} F08=0x{mshd.Field08:X} F0C=0x{mshd.Field0C:X} F10=0x{mshd.Field10:X}"
            : $"Region {mshdRegionId}{(isEmptyStub ? " (empty stub)" : "")} | F00=0x{input.MshdField00:X} F08=0x{input.MshdField08:X}";

        string mslkFlagsSummary = mslkIndices.Count == 0
            ? "none"
            : Pm4SemanticLabels.DescribeMslkFlags(combinedMslkFlags);

        return new Pm4ObjectIdentitySnapshot(
            TileX: input.TileX,
            TileY: input.TileY,
            Ck24: input.Ck24,
            ObjectPartId: input.ObjectPartId,
            MatchedAssetName: input.MatchedAssetName,
            MatchedAssetUniqueId: input.MatchedAssetUniqueId,
            MatchedAssetPlacementZ: input.MatchedAssetPlacementZ,
            CompoundId: input.CompoundId,
            IsCompoundCrossTile: input.IsCompoundCrossTile,
            CompoundTilesSummary: compoundTilesSummary,
            CompoundHullCount: input.CompoundHullCount,
            HasPlacementZ: hasPlacementZ,
            PlacementZ: hasPlacementZ ? placementZ : 0f,
            RawMsur0x1C: raw0x1C,
            DominantSurfaceClass: input.DominantGroupKey,
            SurfaceClassSummary: surfaceClassSummary,
            SurfaceClassBreakdown: surfaceClassBreakdown,
            SurfaceCount: input.SurfaceCount,
            TriangleCount: input.TriangleCount,
            WallTriangleCount: input.WallTriangleCount,
            LineCount: input.LineCount,
            WallLineCount: input.WallLineCount,
            Dimensions: dimensions,
            MslkEntryCount: mslkIndices.Count,
            CombinedMslkFlags: combinedMslkFlags,
            MslkFlagsSummary: mslkFlagsSummary,
            MslkPortalQuadCount: portalQuadCount,
            MslkLocalWmoCount: localWmoCount,
            CrossTileLinkCount: input.CrossTileLinkCount,
            MprlContactCount: mprlContactIndices.Count,
            MprlEdgeContactCount: mprlEdgeCount,
            MprlInteriorContactCount: mprlInteriorCount,
            DestructibleSurfaceCount: destructibleSurfaceCount,
            FirstDestructionState: firstDestructionState,
            FirstDestructibleBuildingIndex: firstBuildingIndex,
            DestructibleModelName: destructibleModelName,
            MshdRegionId: mshdRegionId,
            IsMshdEmptyStubRegion: isEmptyStub,
            MshdSummary: mshdSummary);
    }
}
