using System;
using System.Collections.Generic;
using System.Numerics;
using WoWViewer.Terrain.Pm4;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.Tests;

public sealed class Pm4IdentityAndLeafTreeTests
{
    [Fact]
    public void SemanticLabels_SurfaceClassesDecodeAuthoritativeFlags()
    {
        Assert.Contains("M2 Doodad", Pm4SemanticLabels.DescribeSurfaceClass(0x03));
        Assert.Equal("M2 Doodad", Pm4SemanticLabels.DescribeSurfaceClassShort(0x03));
        Assert.Contains("WMO Interior", Pm4SemanticLabels.DescribeSurfaceClass(0x10));
        Assert.Contains("0x01", Pm4SemanticLabels.DescribeSurfaceClass(0x11));
        Assert.Contains("counts as outdoors", Pm4SemanticLabels.DescribeSurfaceClass(0x11));
        Assert.Contains("WMO Exterior", Pm4SemanticLabels.DescribeSurfaceClass(0x12));
        Assert.Contains("0x01", Pm4SemanticLabels.DescribeSurfaceClass(0x13));
        Assert.Contains("counts as outdoors", Pm4SemanticLabels.DescribeSurfaceClass(0x13));
        Assert.Contains("Under Liquid", Pm4SemanticLabels.DescribeSurfaceClass(0x14));
        Assert.Contains("WMO liquid only", Pm4SemanticLabels.DescribeSurfaceClass(0x14));
        Assert.Contains("Under Liquid", Pm4SemanticLabels.DescribeSurfaceClass(0x15));
        Assert.Contains("WMO liquid only", Pm4SemanticLabels.DescribeSurfaceClass(0x15));
        Assert.Contains("counts as outdoors", Pm4SemanticLabels.DescribeSurfaceClass(0x15));

        string custom = Pm4SemanticLabels.DescribeSurfaceClass(0x16);
        Assert.Contains("WMO 0x10", custom);
        Assert.Contains("Under-Liquid 0x04", custom);
        Assert.Contains("WMO liquid only", custom);
        Assert.Contains("Outdoor 0x02", custom);
        Assert.Contains("counts as outdoors", Pm4SemanticLabels.DescribeSurfaceClass(0x01));
    }

    [Fact]
    public void SemanticLabels_MslkFlagsDecodeKnownBits()
    {
        Assert.Equal("none", Pm4SemanticLabels.DescribeMslkFlags(0x00));
        string combined = Pm4SemanticLabels.DescribeMslkFlags(0x01 | 0x02 | 0x10);
        Assert.Contains("0x01 Full Edge", combined);
        Assert.Contains("0x02 Portal Quad", combined);
        Assert.Contains("0x10 Destructible Building", combined);
        Assert.Contains("both ends in MDSF", combined);

        string stepped = Pm4SemanticLabels.DescribeMslkFlags(0x02 | 0x08);
        Assert.Contains("0x08 Height Step", stepped);
        Assert.Contains("with 0x02 or 0x04", stepped);
    }

    [Fact]
    public void SemanticLabels_AllSixMprrLeafTypesMapToDistinctShaderClassesAndColors()
    {
        byte[] leafTypes = Pm4SemanticLabels.KnownMprrLeafTypes;
        Assert.Equal(6, leafTypes.Length);

        var classes = new HashSet<int>();
        var colors = new HashSet<Vector4>();
        foreach (byte leafType in leafTypes)
        {
            int shaderClass = Pm4SemanticLabels.ToTerrainShaderClass(leafType);
            Assert.InRange(shaderClass, 1, 6);
            Assert.True(classes.Add(shaderClass), $"Duplicate shader class {shaderClass} for leaf 0x{leafType:X2}");

            Vector4 color = Pm4SemanticLabels.GetMprrLeafColor(shaderClass);
            Assert.True(colors.Add(color), $"Duplicate color {color} for shader class {shaderClass}");

            Assert.Equal(Pm4SemanticLabels.DescribeMprrLeafType(leafType), Pm4SemanticLabels.DescribeMprrLeafTypeByShaderClass(shaderClass));
        }
    }

    [Fact]
    public void SemanticLabels_PathCellFlagsDescribeBitSemantics()
    {
        Assert.Contains("0x01 | 0x02", Pm4SemanticLabels.DescribeMprrLeafType(0x03));
        Assert.Contains("0x01 | 0x04", Pm4SemanticLabels.DescribeMprrLeafType(0x05));
        Assert.Contains("0x01 | 0x08", Pm4SemanticLabels.DescribeMprrLeafType(0x09));

        string closed = Pm4SemanticLabels.DescribeMprrLeafType(0x11);
        Assert.Contains("0x01 | 0x10", closed);
        Assert.Contains("Closed", closed);
        Assert.Contains("dry M2", closed);

        string liquidClosed = Pm4SemanticLabels.DescribeMprrLeafType(0x19);
        Assert.Contains("0x01 | 0x08 | 0x10", liquidClosed);
        Assert.Contains("hole", liquidClosed);

        string liquidObstacle = Pm4SemanticLabels.DescribeMprrLeafType(0x29);
        Assert.Contains("0x01 | 0x08 | 0x20", liquidObstacle);
        Assert.Contains("M2 Obstacle", liquidObstacle);
        Assert.Contains("cell stays open", liquidObstacle);

        Assert.Equal(closed, Pm4SemanticLabels.DescribeMprrLeafTypeByShaderClass(4));
        Assert.Equal(liquidClosed, Pm4SemanticLabels.DescribeMprrLeafTypeByShaderClass(5));
        Assert.Equal(liquidObstacle, Pm4SemanticLabels.DescribeMprrLeafTypeByShaderClass(6));
    }

    [Fact]
    public void BuildMprrTerrainClassification_PreservesAllSixLeafTypesAtDisjointCells()
    {
        byte[] leafTypes = [0x03, 0x05, 0x09, 0x11, 0x19, 0x29];
        var blocks = new List<MprrBlock16>(leafTypes.Length);
        for (int i = 0; i < leafTypes.Length; i++)
        {
            byte type = leafTypes[i];
            bool isLiquid = (type & 0x08) != 0;
            ushort minX = (ushort)(i * 8);
            ushort maxX = (ushort)(minX + 7);
            blocks.Add(new MprrBlock16(
                BlockIndex: i,
                Pair0Low: (ushort)i,
                Pair0High: (ushort)((type << 8) | 1),
                Pair1Low: isLiquid ? (ushort)120 : (ushort)0xFFFF,
                Pair1High: 0,
                MinX: minX,
                MinY: 0,
                MaxX: maxX,
                MaxY: 7,
                Kind: isLiquid ? MprrBlockKind.FlaggedVariant : MprrBlockKind.Leaf));
        }

        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
        byte[] classification = Pm4SemanticLabels.BuildMprrTerrainClassification(grid);
        Assert.Equal(MprrTerrainGrid.GridSize * MprrTerrainGrid.GridSize, classification.Length);

        for (int i = 0; i < leafTypes.Length; i++)
        {
            int sampleX = i * 8 + 3;
            int sampleY = 3;
            byte actualClass = classification[sampleY * MprrTerrainGrid.GridSize + sampleX];
            Assert.Equal((byte)Pm4SemanticLabels.ToTerrainShaderClass(leafTypes[i]), actualClass);
        }

        // Uncovered cell defaults to class 0
        Assert.Equal((byte)0, classification[200 * MprrTerrainGrid.GridSize + 200]);
    }

    [Fact]
    public void ObjectIdentityBuilder_AggregatesMsurMslkMprlAndDestructibleMetadata()
    {
        const float expectedZ = 42.5f;
        uint raw0x1C = BitConverter.SingleToUInt32Bits(expectedZ);
        uint ck24 = (raw0x1C >> 8) & 0x00FF_FFFF;

        var mshd = new Pm4MshdHeader(534, 7, 534, 0, 0, 0, 0, 0);
        var msur = new List<Pm4MsurEntry>
        {
            new(GroupKey: 0x12, IndexCount: 3, AttributeMask: 2, Padding: 0, Normal: Vector3.UnitZ, Height: -40f, MsviFirstIndex: 0, _0x18: 0, PackedParams: raw0x1C),
            new(GroupKey: 0x10, IndexCount: 3, AttributeMask: 1, Padding: 0, Normal: Vector3.UnitZ, Height: -38f, MsviFirstIndex: 3, _0x18: 2, PackedParams: raw0x1C),
            new(GroupKey: 0x03, IndexCount: 3, AttributeMask: 0, Padding: 0, Normal: Vector3.UnitZ, Height: 0f, MsviFirstIndex: 6, _0x18: 0, PackedParams: 0),
        };
        var mslk = new List<Pm4MslkEntry>
        {
            new(TypeFlags: 0x01, Subtype: 0, Padding: 0, GroupObjectId: 0x11, MspiFirstIndex: -1, MspiIndexCount: 0, LinkId: 0xFFFF0000, RefIndex: 0, SystemFlag: 0),
            new(TypeFlags: 0x02 | 0x10, Subtype: 1, Padding: 0, GroupObjectId: 0x11, MspiFirstIndex: 0, MspiIndexCount: 4, LinkId: 0xFFFF0000, RefIndex: 0, SystemFlag: 0),
            new(TypeFlags: 0x10, Subtype: 0, Padding: 0, GroupObjectId: 0x11, MspiFirstIndex: -1, MspiIndexCount: 0, LinkId: 0xFFFF0000, RefIndex: 1, SystemFlag: 0),
        };
        var mprl = new List<Pm4MprlEntry>
        {
            new(TileId: 0x0000, Unk02: -1, TouchedMsurIndex: 0, Unk06: 0x8000, Position: new Vector3(1, 2, 3), PolygonEdgeIndex: -1, InteriorMarker: 0x3FFF),
            new(TileId: 0x0000, Unk02: -1, TouchedMsurIndex: 1, Unk06: 0x8000, Position: new Vector3(4, 5, 6), PolygonEdgeIndex: 2, InteriorMarker: 0),
            new(TileId: 0x0000, Unk02: -1, TouchedMsurIndex: 2, Unk06: 0x8000, Position: new Vector3(7, 8, 9), PolygonEdgeIndex: -1, InteriorMarker: 0x3FFF),
        };
        var mdbf = new List<Pm4MdbfEntry> { new("world\\wmo\\destructible_gate.wmo", 32) };
        var mdos = new List<Pm4MdosEntry> { new(DestructibleBuildingIndex: 0, DestructionState: 2) };
        var mdsf = new List<Pm4MdsfEntry> { new(MsurIndex: 1, MdosIndex: 0) };

        var known = new Pm4KnownChunkSet(
            Mshd: mshd,
            Mslk: mslk,
            Mspv: Array.Empty<Vector3>(),
            Mspi: Array.Empty<uint>(),
            Msvt: Array.Empty<Vector3>(),
            Msvi: Array.Empty<uint>(),
            Msur: msur,
            Mscn: Array.Empty<Vector3>(),
            Mprl: mprl,
            Mprr: Array.Empty<Pm4MprrEntry>(),
            Mdbh: new Pm4MdbhEntry(1),
            Mdbi: new[] { new Pm4MdbiEntry(0) },
            Mdbf: mdbf,
            Mdos: mdos,
            Mdsf: mdsf);

        var doc = new Pm4ResearchDocument("00_00.pm4", 48, Array.Empty<Pm4ChunkRecord>(), known, Array.Empty<string>());
        var input = new Pm4ObjectIdentityInput(
            TileX: 0,
            TileY: 0,
            Ck24: ck24,
            ObjectPartId: 4,
            DominantGroupKey: 0x12,
            LinkGroupObjectId: 0x11,
            SurfaceCount: 2,
            TotalIndexCount: 6,
            TriangleCount: 2,
            WallTriangleCount: 2,
            LineCount: 4,
            WallLineCount: 4,
            BoundsMin: new Vector3(10, 20, 30),
            BoundsMax: new Vector3(25, 45, 50),
            MshdField00: 534,
            MshdRegionId: 7,
            MshdField08: 534,
            OwnedSurfaceIndices: new HashSet<int> { 0, 1 },
            MatchedAssetName: "WORLD\\WMO\\NORTHREND\\KEEP.WMO",
            MatchedAssetUniqueId: 12345,
            MatchedAssetPlacementZ: 42.5f,
            CompoundId: 99,
            IsCompoundCrossTile: true,
            CompoundSpanningTiles: new[] { (0, 0), (1, 0) },
            CompoundHullCount: 3,
            CrossTileLinkCount: 1);

        Pm4ObjectIdentitySnapshot snap = Pm4ObjectIdentityBuilder.Build(input, doc);

        Assert.True(snap.HasPlacementZ);
        Assert.Equal(expectedZ, snap.PlacementZ, precision: 4);
        Assert.Equal(raw0x1C, snap.RawMsur0x1C);
        Assert.Contains("0x12", snap.SurfaceClassSummary);
        Assert.Contains("WMO Exterior", snap.SurfaceClassBreakdown);
        Assert.Contains("00_00 + 01_00", snap.CompoundTilesSummary);
        Assert.Equal(3, snap.MslkEntryCount);
        Assert.Equal((byte)(0x01 | 0x02 | 0x10), snap.CombinedMslkFlags);
        Assert.Equal(1, snap.MslkPortalQuadCount);
        Assert.Equal(2, snap.MslkLocalWmoCount);
        Assert.Equal(2, snap.MprlContactCount);
        Assert.Equal(1, snap.MprlInteriorContactCount);
        Assert.Equal(1, snap.MprlEdgeContactCount);
        Assert.Equal(1, snap.DestructibleSurfaceCount);
        Assert.Equal((uint)2, snap.FirstDestructionState);
        Assert.Equal("world\\wmo\\destructible_gate.wmo", snap.DestructibleModelName);
        Assert.False(snap.IsMshdEmptyStubRegion);
        Assert.Contains("Group 7", snap.MshdSummary);
    }
}
