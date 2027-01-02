using System.Numerics;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Focused alignment tests for Titi's 2027-01-01 upstream <c>PM4.md</c> delta
/// (<c>wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md</c>).
/// </summary>
public sealed class Pm4Titi20270101AlignmentTests
{
    [Fact]
    public void MverConstants_MatchTiti20270101UpstreamDelta()
    {
        Assert.Equal(0x3010u, Pm4MasteringVersion.Pm4Version);
        Assert.Equal(0x30u, Pm4MasteringVersion.Pd4Version);
        Assert.Equal((byte)(Pm4MasteringVersion.Pm4Version >> 8), (byte)Pm4MasteringVersion.Pd4Version);

        Assert.Contains("0x3010", Pm4VersionFormatter.Format(Pm4MasteringVersion.Pm4Version));
        Assert.Contains("0x0030", Pm4VersionFormatter.Format(Pm4MasteringVersion.Pd4Version));
        Assert.Equal("v16", Pm4VersionFormatter.FormatShort(Pm4MasteringVersion.Pm4Version));
        Assert.Equal("v48", Pm4VersionFormatter.FormatShort(Pm4MasteringVersion.Pd4Version));
    }

    [Fact]
    public void PathCellFlagConstants_MatchAuthoritativeBitValuesAndLegacyAliases()
    {
        Assert.Equal((byte)0x01, Pm4MprrQuadtreeBuilder.PathCellFlagEveryCell);
        Assert.Equal((byte)0x02, Pm4MprrQuadtreeBuilder.PathCellFlagWalkable);
        Assert.Equal((byte)0x04, Pm4MprrQuadtreeBuilder.PathCellFlagSteep);
        Assert.Equal((byte)0x08, Pm4MprrQuadtreeBuilder.PathCellFlagDeepLiquid);
        Assert.Equal((byte)0x10, Pm4MprrQuadtreeBuilder.PathCellFlagClosed);
        Assert.Equal((byte)0x20, Pm4MprrQuadtreeBuilder.PathCellFlagWaterObstacle);

        Assert.Equal((byte)0x03, Pm4MprrQuadtreeBuilder.TypeWalkable);
        Assert.Equal((byte)0x05, Pm4MprrQuadtreeBuilder.TypeSteep);
        Assert.Equal((byte)0x09, Pm4MprrQuadtreeBuilder.TypeDeepLiquid);
        Assert.Equal((byte)0x11, Pm4MprrQuadtreeBuilder.TypeCovered);
        Assert.Equal((byte)0x19, Pm4MprrQuadtreeBuilder.TypeDeepLiquidWmoCover);
        Assert.Equal((byte)0x29, Pm4MprrQuadtreeBuilder.TypeDeepLiquidM2Cover);
    }

    [Theory]
    [InlineData(0x03, "walkable", "0x02 walkable")]
    [InlineData(0x05, "steep", "0x04 steep")]
    [InlineData(0x09, "deep liquid", "0x08 deep liquid")]
    [InlineData(0x11, "closed", "0x10 closed")]
    [InlineData(0x19, "deep liquid + closed", "0x10 closed: WMO, hole, or impassable chunk")]
    [InlineData(0x29, "deep liquid + water obstacle", "0x20 M2 in water, cell stays open")]
    public void DescribePathCellFlags_DescribesAllSixKnownLeafTypes(
        byte flags,
        string expectedMeaning,
        string expectedBitMeaning)
    {
        string description = Pm4MprrQuadtreeBuilder.DescribePathCellFlags(flags);

        Assert.StartsWith($"0x{flags:X2} ", description);
        Assert.Contains(expectedMeaning, description);
        Assert.Contains(expectedBitMeaning, description);
        Assert.Contains("0x01 every cell", description);
    }

    [Fact]
    public void DescribePathCellFlags_HandlesInnerNodeAndUnknownValues()
    {
        Assert.Contains("inner node", Pm4MprrQuadtreeBuilder.DescribePathCellFlags(0x00));
        Assert.Contains("unclassified", Pm4MprrQuadtreeBuilder.DescribePathCellFlags(0x21));
    }

    [Fact]
    public void Build_HoleUnderDeepLiquid_Produces0x19Not0x11Or0x29()
    {
        Pm4TerrainTileInput terrain = CreateDeepLiquidTerrain();
        // Low-res 4x4 hole bit 0 in chunk (0,0) covers ADT cells (0..1, 0..1),
        // i.e. MPRR cells (0..7, 0..7).
        terrain.ChunkHoles[0] = 0x0001;

        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(terrain);

        Assert.Equal(0x19, result.CellTypes[0]);
        Assert.Equal(Pm4MprrQuadtreeBuilder.TypeDeepLiquidWmoCover, result.CellTypes[0]);
        Assert.Equal(0x09, result.CellTypes[(8 * Pm4MprrQuadtreeBuilder.GridSize) + 8]);

        Pm4MprrNode16 leaf = FindLeaf(result.Nodes, x: 0, y: 0);
        Assert.True(leaf.IsLeaf);
        Assert.Equal(0x19, leaf.Type);
        Assert.True(leaf.IsLiquid);
    }

    [Fact]
    public void Build_ImpassableChunkUnderDeepLiquid_Produces0x19()
    {
        Pm4TerrainTileInput terrain = CreateDeepLiquidTerrain();
        terrain.ChunkFlags[0] = 0x02; // MCNK impassable

        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(terrain);

        Assert.Equal(0x19, result.CellTypes[0]);
        Assert.True(result.Nodes[0].IsLeaf);
        Assert.Equal(0x19, result.Nodes[0].Type);
    }

    [Fact]
    public void MslkSmpathRef_DecomposesTileIndexAndSurfaceType()
    {
        uint tile = 0xFFFF0000u | (17u << 8) | 34u;
        Pm4MslkEntry link = new(
            TypeFlags: 0x11,
            Subtype: 0,
            Padding: 0,
            GroupObjectId: 7,
            MspiFirstIndex: -1,
            MspiIndexCount: 0,
            LinkId: tile,
            RefIndex: 0x2345,
            SystemFlag: 0x8000);

        Assert.Equal(tile, link.RefTileId);
        Assert.Equal(0x2345u, link.RefSurfaceIndex);
        Assert.Equal((byte)2, link.RefType);
        Assert.True(link.IsSurfaceRef);

        // Legacy fields remain intact.
        Assert.Equal(tile, link.LinkId);
        Assert.Equal(0x2345, link.RefIndex);
        Assert.Equal(0x8000, link.SystemFlag);

        Pm4MslkEntry pd4 = link with { LinkId = 0xFFFFFFFFu };
        Assert.Equal(0xFFFFFFFFu, pd4.RefTileId);
        Assert.Equal(0x2345u, pd4.RefSurfaceIndex);
        Assert.Equal((byte)2, pd4.RefType);
    }

    [Fact]
    public void MprlSmpathRefAndEdge_DecomposeTileSurfaceAndInteriorContact()
    {
        Pm4MprlEntry interior = new(
            TileId: 0x1122,
            Unk02: -1,
            TouchedMsurIndex: 0x2345,
            Unk06: 0x8000,
            Position: Vector3.Zero,
            PolygonEdgeIndex: -1,
            InteriorMarker: 0x3FFF);

        Assert.Equal(0xFFFF1122u, interior.RefTileId);
        Assert.Equal(0x2345u, interior.RefSurfaceIndex);
        Assert.Equal((byte)2, interior.RefType);
        Assert.Equal(-1, interior.EdgeIndex30);
        Assert.Equal((byte)0, interior.EdgeType);
        Assert.True(interior.IsInteriorContact);

        // Legacy fields remain intact.
        Assert.Equal(0x1122, interior.TileId);
        Assert.Equal((short)-1, interior.Unk02);
        Assert.Equal(0x2345, interior.TouchedMsurIndex);
        Assert.Equal(0x8000, interior.Unk06);
        Assert.Equal((short)-1, interior.PolygonEdgeIndex);
        Assert.Equal((ushort)0x3FFF, interior.InteriorMarker);

        Pm4MprlEntry edge = interior with { PolygonEdgeIndex = 7, InteriorMarker = 0 };
        Assert.Equal(0xFFFF1122u, edge.RefTileId);
        Assert.Equal(0x2345u, edge.RefSurfaceIndex);
        Assert.Equal((byte)2, edge.RefType);
        Assert.Equal(7, edge.EdgeIndex30);
        Assert.Equal((byte)0, edge.EdgeType);
        Assert.False(edge.IsInteriorContact);
    }

    private static Pm4TerrainTileInput CreateDeepLiquidTerrain()
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;

        float[,] corners = new float[outer, outer];
        float[,] inner = new float[cells, cells];
        float[,] liquidHeights = new float[outer, outer];
        bool[,] liquidWet = new bool[cells, cells];

        for (int y = 0; y < outer; y++)
        {
            for (int x = 0; x < outer; x++)
                liquidHeights[y, x] = 4f; // 4 yd over ground at 0 -> deep liquid (> 1.5 yd)
        }

        for (int y = 0; y < cells; y++)
        {
            for (int x = 0; x < cells; x++)
                liquidWet[y, x] = true;
        }

        return new Pm4TerrainTileInput(
            TileFileX: 0,
            TileFileY: 0,
            CornerHeights: corners,
            InnerHeights: inner,
            ChunkFlags: new byte[256],
            ChunkHoles: new ushort[256],
            LiquidHeights: liquidHeights,
            LiquidWet: liquidWet);
    }

    private static Pm4MprrNode16 FindLeaf(IReadOnlyList<Pm4MprrNode16> nodes, int x, int y)
    {
        int idx = 0;
        int minX = 0;
        int minY = 0;
        int size = Pm4MprrQuadtreeBuilder.GridSize;

        while (!nodes[idx].IsLeaf)
        {
            int half = size / 2;
            bool right = x >= minX + half;
            bool bottom = y >= minY + half;
            Pm4MprrNode16 node = nodes[idx];
            idx = (int)(bottom
                ? (right ? node.Child2 : node.Child3)
                : (right ? node.Child1 : node.Child0));
            if (right) minX += half;
            if (bottom) minY += half;
            size = half;
        }

        return nodes[idx];
    }
}
