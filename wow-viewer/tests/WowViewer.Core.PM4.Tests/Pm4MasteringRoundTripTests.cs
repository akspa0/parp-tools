using System.Buffers.Binary;
using System.Diagnostics;
using System.Numerics;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4MasteringRoundTripTests
{
    private const uint MogpFlag0x8000 = 0x8000;
    private const byte MopyFlagCollision = 0x08;
    private const byte McnkFlagImpassable = 0x02;

    [Fact]
    public void WriteMastered_EmitsExactBlizzardChunkOrder_16ByteMprrStride_Version0x3010_ZeroDiagnostics()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        Pm4WmoPlacementInput wmo = CreateWmoWithWalkableFloorAndLiquidSlope(
            uniqueId: 1001,
            storedOrigin: new Vector3(100f, 100f, 10f),
            groupFlags: 0);
        Pm4M2PlacementInput m2 = CreateM2Doodad(
            uniqueId: 2001,
            storedOrigin: new Vector3(220f, 220f, 10f),
            headerWidthX: 6f,
            headerWidthY: 6f);
        Pm4DestructibleBuilding destructible = new(
            ModfUniqueId: 1001,
            DamagedPath: "World\\Wmo\\Test\\bldg_damaged.wmo",
            DestroyedPath: "World\\Wmo\\Test\\bldg_destroyed.wmo",
            RebuildingPath: "World\\Wmo\\Test\\bldg_rebuilding.wmo");

        Pm4MasteredTile mastered = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [wmo],
            [m2],
            [destructible],
            Pm4MasteringOptions.Default);

        byte[] bytes = Pm4BinaryWriter.WriteMastered(mastered);
        Pm4ResearchDocument doc = Pm4ResearchReader.Read(bytes, "synthetic_00_00.pm4");

        Assert.Empty(doc.Diagnostics);
        Assert.Equal(Pm4MasteringVersion.Pm4Version, doc.Version); // 0x3010 (2027-01-01 upstream delta)

        string[] expectedOrder =
        [
            "MVER", "MPRL", "MPRR",
            "MDBH", "MDBI", "MDBF", "MDBF", "MDBF",
            "MSHD", "MSPV", "MSPI", "MSCN", "MSLK",
            "MSVT", "MSVI", "MSUR", "MDOS", "MDSF",
        ];
        Assert.Equal(expectedOrder, doc.Chunks.Select(c => c.Signature).ToArray());

        Pm4ChunkRecord mprrChunk = doc.Chunks.Single(c => c.Signature == "MPRR");
        Assert.Equal(0u, mprrChunk.Size % Pm4MprrNode16.ByteSize);
        Assert.Equal((uint)(mastered.Mprr.Count * Pm4MprrNode16.ByteSize), mprrChunk.Size);
        Assert.True(mastered.Mprr.Count >= 256);

        Assert.NotEmpty(mastered.Msur);
        Assert.Equal(mastered.Msur.Count, mastered.Provenance.Count);
        Assert.NotEmpty(doc.KnownChunks.Mdos);
        Assert.NotEmpty(doc.KnownChunks.Mdsf);
        Assert.Equal(1u, doc.KnownChunks.Mdbh?.DestructibleBuildingCount);
        Assert.Equal([1001u], doc.KnownChunks.Mdbi.Select(e => e.DestructibleBuildingIndex).ToArray());
        Assert.Equal(
            [destructible.DamagedPath, destructible.DestroyedPath, destructible.RebuildingPath],
            doc.KnownChunks.Mdbf.Select(e => e.Filename).ToArray());
    }

    [Fact]
    public void LegacyWrite_PreservesChunkSequenceAnd4ByteMprrEntries()
    {
        Pm4GenerationData legacy = new(
            Version: 0x30u,
            Mshd: new Pm4GenerationMshd(1, 2, 3, 4, 5, 6, 7, 8),
            Mspv: [new Vector3(1f, 2f, 3f), new Vector3(4f, 5f, 6f)],
            Mspi: [0u, 1u],
            Msvt: [new Vector3(10f, 20f, 30f), new Vector3(14f, 20f, 30f), new Vector3(10f, 24f, 30f)],
            Msvi: [0u, 1u, 2u],
            Msur:
            [
                new Pm4GenerationMsur(0x10, 3, 0, 0, Vector3.UnitZ, -30f, 0u, 0u, 0u),
            ],
            Mscn: [new Vector3(7f, 8f, 9f)],
            Mprl: [new Pm4GenerationMprl(0, -1, 0, 0, new Vector3(10f, 30f, 20f), 0, 0)],
            Mprr: [new Pm4GenerationMprr(0x0001, 0x0002), new Pm4GenerationMprr(0x0003, 0xFFFF)],
            Mslk: [new Pm4GenerationMslk(1, 2, 0, 42u, -1, 0, 0xFFFF0000u, 0, 0x8000)],
            Mdbh: new Pm4GenerationMdbh(1u),
            Mdbi: [77u],
            Mdbf: [new Pm4GenerationMdbf("World\\Wmo\\legacy.wmo")],
            Mdos: [new Pm4GenerationMdos(0u, 1u)],
            Mdsf: [new Pm4GenerationMdsf(0u, 0u)]);

        byte[] bytes = Pm4BinaryWriter.Write(legacy);
        Pm4ResearchDocument doc = Pm4ResearchReader.Read(bytes, "legacy.pm4");

        Assert.Empty(doc.Diagnostics);
        Assert.Equal(0x30u, doc.Version);

        string[] expectedLegacyOrder =
        [
            "MVER", "MSHD", "MSPV", "MSPI", "MSVT", "MSVI", "MSUR", "MSCN",
            "MPRL", "MPRR", "MSLK", "MDBH", "MDBI", "MDBF", "MDOS", "MDSF",
        ];
        Assert.Equal(expectedLegacyOrder, doc.Chunks.Select(c => c.Signature).ToArray());

        Pm4ChunkRecord mprrChunk = doc.Chunks.Single(c => c.Signature == "MPRR");
        Assert.Equal(8u, mprrChunk.Size);
        Assert.Equal(2, doc.KnownChunks.Mprr.Count);
        Assert.Equal((ushort)0x0001, doc.KnownChunks.Mprr[0].Value1);
        Assert.Equal((ushort)0x0002, doc.KnownChunks.Mprr[0].Value2);
        Assert.Equal((ushort)0x0003, doc.KnownChunks.Mprr[1].Value1);
        Assert.Equal((ushort)0xFFFF, doc.KnownChunks.Mprr[1].Value2);
    }

    [Fact]
    public void BuildAndWritePd4_RoundTripsVersionMcrcMslk24AndSwappedMsvt()
    {
        // Deliberately asymmetric X/Y coordinates so an unswapped MSVT fails the assertion.
        Pm4WmoGroupInput group = new(
            GroupIndex: 0,
            Flags: 0,
            BoundsMin: new Vector3(-2f, -2f, -2f),
            BoundsMax: new Vector3(20f, 30f, 10f),
            Vertices:
            [
                new Vector3(1f, 7f, 0f),
                new Vector3(11f, 7f, 0f),
                new Vector3(11f, 23f, 0f),
                new Vector3(1f, 23f, 0f),
            ],
            Indices: [0, 1, 2, 0, 2, 3],
            FaceFlags: [MopyFlagCollision, MopyFlagCollision],
            FaceMaterials: [0, 0],
            Liquid: null);

        Pm4WmoPlacementInput wmo = new(
            ModelPath: "World\\Wmo\\Test\\pd4_room.wmo",
            UniqueId: 500,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(new Vector3(100f, 100f, 5f)),
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: group.BoundsMin,
            BoundsMax: group.BoundsMax,
            Groups: [group]);

        const uint expectedMcrc = 0x1234ABCDu;
        Pd4MasteredModel built = Pm4NavmeshMasterBuilder.BuildPd4(wmo, Pm4MasteringOptions.Default)
            with { Mcrc = expectedMcrc };

        Assert.NotEmpty(built.LocalMsvt);
        Assert.NotEmpty(built.Msur);
        Assert.Contains(built.LocalMsvt, v => MathF.Abs(v.X - v.Y) > 1e-3f);

        byte[] bytes = Pm4BinaryWriter.WritePd4(built);
        Pd4ResearchDocument doc = Pd4ResearchReader.Read(bytes, "pd4_room.pd4");

        Assert.Empty(doc.Diagnostics);
        Assert.Equal(0x30u, doc.Version);
        Assert.Equal(expectedMcrc, doc.Mcrc);

        Pm4ChunkRecord mslkChunk = doc.Chunks.Single(c => c.Signature == "MSLK");
        Assert.Equal(0u, mslkChunk.Size % 24u);
        Assert.Equal((uint)(built.Mslk.Count * 24), mslkChunk.Size);
        Assert.Equal(built.Mslk.Count, doc.KnownChunks.Mslk.Count);

        // Verify raw MSVT payload stores (v.Y, v.X, v.Z).
        Pm4ChunkRecord msvtChunk = doc.Chunks.Single(c => c.Signature == "MSVT");
        Assert.Equal((uint)(built.LocalMsvt.Count * 12), msvtChunk.Size);
        for (int i = 0; i < built.LocalMsvt.Count; i++)
        {
            Vector3 expected = built.LocalMsvt[i];
            int offset = i * 12;
            float raw0 = BinaryPrimitives.ReadSingleLittleEndian(msvtChunk.Payload.AsSpan(offset, 4));
            float raw1 = BinaryPrimitives.ReadSingleLittleEndian(msvtChunk.Payload.AsSpan(offset + 4, 4));
            float raw2 = BinaryPrimitives.ReadSingleLittleEndian(msvtChunk.Payload.AsSpan(offset + 8, 4));
            Assert.Equal(expected.Y, raw0);
            Assert.Equal(expected.X, raw1);
            Assert.Equal(expected.Z, raw2);
        }

        // Verify reader swaps back to exact (v.X, v.Y, v.Z).
        Assert.Equal(built.LocalMsvt.Count, doc.KnownChunks.Msvt.Count);
        for (int i = 0; i < built.LocalMsvt.Count; i++)
            Assert.Equal(built.LocalMsvt[i], doc.KnownChunks.Msvt[i]);
    }

    [Fact]
    public void MprrQuadtree_NoGroundTile_ProducesExactly256CoveredRootLeaves()
    {
        Pm4TerrainTileInput empty = Pm4TerrainTileInput.CreateEmpty(tileFileX: 1, tileFileY: 2);
        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(empty);

        Assert.Equal(256, result.Nodes.Count);
        Assert.All(result.Nodes, node =>
        {
            Assert.True(node.IsLeaf);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeCovered, node.Type);
            Assert.Equal(Pm4MprrNode16.DryLiquidSentinel, node.LiquidHeightQuarterYards);
        });
    }

    [Fact]
    public void MprrQuadtree_FlatWalkableTile_CollapsesTo256WalkableRootLeaves()
    {
        Pm4TerrainTileInput flat = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 12f);
        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(flat);

        Assert.Equal(256, result.Nodes.Count);
        Assert.All(result.Nodes, node =>
        {
            Assert.True(node.IsLeaf);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeWalkable, node.Type);
            Assert.Equal(Pm4MprrNode16.DryLiquidSentinel, node.LiquidHeightQuarterYards);
        });
    }

    [Fact]
    public void MprrQuadtree_SteepSlopeTile_ProducesSteepLeaves()
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;

        float[,] corners = new float[outer, outer];
        float[,] inner = new float[cells, cells];
        for (int y = 0; y < outer; y++)
        {
            for (int x = 0; x < outer; x++)
                corners[y, x] = x * 10f; // dz/dx ≈ 2.4 -> normal.Z ≈ 0.385 < 0.601815
        }
        for (int y = 0; y < cells; y++)
        {
            for (int x = 0; x < cells; x++)
                inner[y, x] = (x + 0.5f) * 10f;
        }

        Pm4TerrainTileInput steep = new(
            TileFileX: 0,
            TileFileY: 0,
            CornerHeights: corners,
            InnerHeights: inner,
            ChunkFlags: new byte[256],
            ChunkHoles: new ushort[256],
            LiquidHeights: new float[outer, outer],
            LiquidWet: new bool[cells, cells]);

        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(steep);

        Assert.Equal(256, result.Nodes.Count);
        Assert.All(result.Nodes, node =>
        {
            Assert.True(node.IsLeaf);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeSteep, node.Type);
        });
    }

    [Fact]
    public void MprrQuadtree_DeepLiquidAtMinusQuarterYard_EncodesMinusOneNotDrySentinel()
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;

        Pm4TerrainTileInput baseTile = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: -5f);
        float[,] liqHeights = new float[outer, outer];
        bool[,] liqWet = new bool[cells, cells];

        for (int y = 0; y < outer; y++)
        {
            for (int x = 0; x < outer; x++)
                liqHeights[y, x] = -0.25f; // depth = 4.75 yd > 1.5 yd
        }
        for (int y = 0; y < cells; y++)
        {
            for (int x = 0; x < cells; x++)
                liqWet[y, x] = true;
        }

        Pm4TerrainTileInput wetTile = baseTile with { LiquidHeights = liqHeights, LiquidWet = liqWet };
        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(wetTile);

        Assert.Equal(256, result.Nodes.Count);
        Assert.All(result.Nodes, node =>
        {
            Assert.True(node.IsLeaf);
            Assert.True(node.IsLiquid);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeDeepLiquid, node.Type);
            Assert.Equal((short)-1, node.LiquidHeightQuarterYards);

            Span<byte> buf = stackalloc byte[Pm4MprrNode16.ByteSize];
            node.WriteTo(buf);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeDeepLiquid, buf[3]);
            Assert.Equal((ushort)0xFFFF, BinaryPrimitives.ReadUInt16LittleEndian(buf[4..6]));
        });

        // Truncation toward zero (NOT floor): -0.49 * 4 = -1.96 -> -1 (floor would be -2).
        Assert.Equal((short)-1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(-0.25f));
        Assert.Equal((short)-1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(-0.49f));
        Assert.Equal((short)1, Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(0.49f));
    }

    [Fact]
    public void MprrQuadtree_ImpassableAndHoleChunks_ProduceCoveredLeaves_WithMinimalCollapse()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        // Chunk (0, 0) impassable (flag 0x02).
        terrain.ChunkFlags[0] = McnkFlagImpassable;
        // Chunk (1, 0) has a single low-res 4x4 hole bit set -> triggers subdivision and minimal collapse.
        terrain.ChunkHoles[1] = 0x0001;

        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(terrain);

        // Impassable chunk collapses to a single 0x11 root leaf.
        Assert.True(result.Nodes[0].IsLeaf);
        Assert.Equal(Pm4MprrQuadtreeBuilder.TypeCovered, result.Nodes[0].Type);

        // Partial-hole chunk must subdivide into inner nodes containing both 0x11 and 0x03 leaves.
        Assert.True(result.Nodes[1].IsInner);
        HashSet<byte> chunk1LeafTypes = [];
        CollectLeafTypes(result.Nodes, 1, chunk1LeafTypes);
        Assert.Contains(Pm4MprrQuadtreeBuilder.TypeCovered, chunk1LeafTypes);
        Assert.Contains(Pm4MprrQuadtreeBuilder.TypeWalkable, chunk1LeafTypes);

        // Remaining untouched chunks collapse to single 0x03 root leaves.
        for (int i = 2; i < 256; i++)
        {
            Assert.True(result.Nodes[i].IsLeaf);
            Assert.Equal(Pm4MprrQuadtreeBuilder.TypeWalkable, result.Nodes[i].Type);
        }

        // Verify minimal bottom-up collapse invariant: no inner node has 4 leaf children of the same type.
        foreach (Pm4MprrNode16 node in result.Nodes)
        {
            if (node.IsLeaf)
                continue;

            Pm4MprrNode16 c0 = result.Nodes[(int)node.Child0];
            Pm4MprrNode16 c1 = result.Nodes[(int)node.Child1];
            Pm4MprrNode16 c2 = result.Nodes[(int)node.Child2];
            Pm4MprrNode16 c3 = result.Nodes[(int)node.Child3];

            bool allSameLeaf = c0.IsLeaf && c1.IsLeaf && c2.IsLeaf && c3.IsLeaf
                && c0.Type == c1.Type && c0.Type == c2.Type && c0.Type == c3.Type;
            Assert.False(allSameLeaf);
        }
    }

    [Theory]
    [InlineData(0u, (byte)0x14)]
    [InlineData(MogpFlag0x8000, (byte)0x15)]
    public void WmoLiquidFloor_SubmergedShallowSlope_KeptAsLiquidFloorClassWithSurfaceHeight(uint groupFlags, byte expectedClass)
    {
        const float modfHeight = 10f;
        const float mliqLocalHeight = 10f;
        Pm4WmoPlacementInput wmo = CreateLiquidSlopeOnlyWmo(
            uniqueId: 3001,
            storedOrigin: new Vector3(120f, 120f, modfHeight),
            groupFlags: groupFlags,
            mliqLocalHeight: mliqLocalHeight);

        Pm4Stage1WmoResult stage1 = Pm4NavmeshMasterBuilder.BuildStage1Wmo(wmo, Pm4MasteringOptions.Default);

        Assert.Single(stage1.Polygons);
        Pm4Stage1Polygon poly = stage1.Polygons[0];
        Assert.True(poly.IsLiquidFloor);
        Assert.Equal(expectedClass, poly.SurfaceClass);
        Assert.InRange(poly.Normal.Z, Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ, Pm4TitiPlacementMath.WalkableNormalZ);

        float expectedLiquidHeight = Pm4TitiPlacementMath.ComputeWmoLiquidSurfaceHeight(modfHeight, mliqLocalHeight);
        Assert.Equal(expectedLiquidHeight, BitConverter.UInt32BitsToSingle(stage1.Msur[0].PackedParams));
    }

    [Fact]
    public void M2MinWidthRule_SkipsNarrowDoodadAndEmitsWideDoodadAsClass0x03WithProvenance()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        Pm4M2PlacementInput narrow = CreateM2Doodad(
            uniqueId: 4001,
            storedOrigin: new Vector3(100f, 100f, 10f),
            headerWidthX: 0.5f,
            headerWidthY: 10f);
        Pm4M2PlacementInput wide = CreateM2Doodad(
            uniqueId: 4002,
            storedOrigin: new Vector3(200f, 200f, 10f),
            headerWidthX: 1.0f,
            headerWidthY: 1.0f);

        Pm4MasteredTile tile = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [],
            [narrow, wide],
            [],
            Pm4MasteringOptions.Default);

        Assert.NotEmpty(tile.Msur);
        Assert.Equal(tile.Msur.Count, tile.Provenance.Count);

        for (int i = 0; i < tile.Msur.Count; i++)
        {
            Assert.Equal((byte)0x03, tile.Msur[i].GroupKey);
            Assert.Equal("M2", tile.Provenance[i].AssetKind);
            Assert.Equal(4002u, tile.Provenance[i].UniqueId);
            Assert.Equal(i, tile.Provenance[i].MsurIndex);
            Assert.Equal(tile.Msur[i].GroupKey, tile.Provenance[i].SurfaceClass);
        }

        Assert.DoesNotContain(tile.Provenance, p => p.UniqueId == 4001u);
    }

    [Fact]
    public void MprrOnlyFastPath_BuildsFullQuadtreeWithCoverFlagsAndEmptyNavmesh_WhileFullBuildEmitsParallelProvenance()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        Pm4WmoPlacementInput wmo = CreateWmoWithWalkableFloorAndLiquidSlope(
            uniqueId: 5001,
            storedOrigin: new Vector3(100f, 100f, 11f),
            groupFlags: 0);
        Pm4M2PlacementInput m2 = CreateM2Doodad(
            uniqueId: 5002,
            storedOrigin: new Vector3(240f, 240f, 11f),
            headerWidthX: 6f,
            headerWidthY: 6f);

        Pm4MasteredTile mprrOnly = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [wmo],
            [m2],
            [],
            Pm4MasteringOptions.MprrOnlyDefault);

        Assert.True(mprrOnly.Mprr.Count > 256);
        Assert.Contains(mprrOnly.Mprr, n => n.IsLeaf && n.Type == Pm4MprrQuadtreeBuilder.TypeCovered);
        Assert.Contains(mprrOnly.Mprr, n => n.IsLeaf && n.Type == Pm4MprrQuadtreeBuilder.TypeWalkable);

        Assert.Empty(mprrOnly.Msvt);
        Assert.Empty(mprrOnly.Msvi);
        Assert.Empty(mprrOnly.Msur);
        Assert.Empty(mprrOnly.Mslk);
        Assert.Empty(mprrOnly.Mspv);
        Assert.Empty(mprrOnly.Mspi);
        Assert.Empty(mprrOnly.Mscn);
        Assert.Empty(mprrOnly.Mprl);
        Assert.Empty(mprrOnly.Provenance);

        Pm4MasteredTile full = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [wmo],
            [m2],
            [],
            Pm4MasteringOptions.Default);

        Assert.NotEmpty(full.Msur);
        Assert.Equal(full.Msur.Count, full.Provenance.Count);
        Assert.Contains(full.Provenance, p => p.AssetKind == "WMO");
        Assert.Contains(full.Provenance, p => p.AssetKind == "M2");

        for (int i = 0; i < full.Msur.Count; i++)
        {
            Assert.Equal(i, full.Provenance[i].MsurIndex);
            Assert.Equal(full.Msur[i].GroupKey, full.Provenance[i].SurfaceClass);
        }
    }

    [Fact]
    public void MprrQuadtree_LargeRaidWmo_IsFastAndExact()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        float tileWidth = Pm4TitiPlacementMath.TileWidthFloat32;

        // 1. Performance regression: 25,000 in-tile triangles + 500 out-of-tile triangles.
        List<Pm4MprrCoverTriangle> raidTris = new(25_500);
        const int gridDim = 112; // 112 * 112 * 2 = 25,088 triangles covering the tile
        float step = tileWidth / gridDim;
        for (int gy = 0; gy < gridDim; gy++)
        {
            for (int gx = 0; gx < gridDim; gx++)
            {
                // Leave a courtyard opening so the quadtree has both walkable and covered leaves.
                if (gx is >= 20 and < 30 && gy is >= 20 and < 30)
                    continue;
                float s0 = gy * step;
                float s1 = gx * step;
                float z = ((gx + gy) & 1) == 0 ? 11f : 40f; // Mix near-ground and overhead roof
                bool up = ((gx ^ gy) & 3) != 0;
                Vector3 v0 = new(s0, s1, z);
                Vector3 v1 = new(s0 + step, s1, z);
                Vector3 v2 = new(s0 + step, s1 + step, z);
                Vector3 v3 = new(s0, s1 + step, z);
                raidTris.Add(new Pm4MprrCoverTriangle(v0, v1, v2, v0, v1, v2, IsWmo: true, FacesUpInModel: up, FacesUpInWorld: up, GroupIndex: 0));
                raidTris.Add(new Pm4MprrCoverTriangle(v0, v2, v3, v0, v2, v3, IsWmo: true, FacesUpInModel: up, FacesUpInWorld: up, GroupIndex: 0));
            }
        }
        for (int i = 0; i < 500; i++)
        {
            Vector3 far0 = new(tileWidth + 50f + i, 50f, 12f);
            Vector3 far1 = new(tileWidth + 52f + i, 50f, 12f);
            Vector3 far2 = new(tileWidth + 50f + i, 52f, 12f);
            raidTris.Add(new Pm4MprrCoverTriangle(far0, far1, far2, far0, far1, far2, IsWmo: true, FacesUpInModel: true, FacesUpInWorld: true, GroupIndex: 0));
        }

        Pm4MprrCoverObject raidWmo = new(
            IsWmo: true,
            BoxMinStored: new Vector3(0f, 0f, 11f),
            BoxMaxStored: new Vector3(tileWidth + 600f, tileWidth, 40f),
            Triangles: raidTris);

        Stopwatch sw = Stopwatch.StartNew();
        Pm4MprrBuildResult raidResult = Pm4MprrQuadtreeBuilder.Build(terrain, [raidWmo]);
        sw.Stop();

        Assert.True(sw.ElapsedMilliseconds < 3000,
            $"Expected 25k-tri raid WMO MPRR build < 3000ms, got {sw.ElapsedMilliseconds}ms.");
        Assert.Contains(raidResult.Nodes, n => n.IsLeaf && n.Type == Pm4MprrQuadtreeBuilder.TypeCovered);
        Assert.Contains(raidResult.Nodes, n => n.IsLeaf && n.Type == Pm4MprrQuadtreeBuilder.TypeWalkable);

        // 1b. Full navmesh mastering (mprrOnly=False, GeneratePd4=True) on a large multi-story
        // raid-scale WMO (29x28x2 = 1,624 quads = 3,248 floor tris across 2 stacked stories).
        List<Vector3> wmoVerts = [];
        List<ushort> wmoIndices = [];
        List<byte> wmoFlags = [];
        List<byte> wmoMats = [];
        for (int story = 0; story < 2; story++)
        {
            float z = 12f + (story * 4f);
            for (int gy = 0; gy < 28; gy++)
            {
                for (int gx = 0; gx < 29; gx++)
                {
                    float x0 = 20f + (gx * 6f);
                    float y0 = 20f + (gy * 6f);
                    ushort b = (ushort)wmoVerts.Count;
                    wmoVerts.Add(new Vector3(x0, y0, z));
                    wmoVerts.Add(new Vector3(x0 + 6f, y0, z));
                    wmoVerts.Add(new Vector3(x0 + 6f, y0 + 6f, z));
                    wmoVerts.Add(new Vector3(x0, y0 + 6f, z));
                    wmoIndices.Add(b); wmoIndices.Add((ushort)(b + 1)); wmoIndices.Add((ushort)(b + 2));
                    wmoIndices.Add(b); wmoIndices.Add((ushort)(b + 2)); wmoIndices.Add((ushort)(b + 3));
                    wmoFlags.Add(0x20); wmoFlags.Add(0x20);
                    wmoMats.Add(0); wmoMats.Add(0);
                }
            }
        }
        Pm4WmoGroupInput bigGroup = new(
            GroupIndex: 0,
            Flags: 0x08u,
            BoundsMin: new Vector3(20f, 20f, 12f),
            BoundsMax: new Vector3(194f, 188f, 20f),
            Vertices: wmoVerts.ToArray(),
            Indices: wmoIndices.ToArray(),
            FaceFlags: wmoFlags.ToArray(),
            FaceMaterials: wmoMats.ToArray(),
            Liquid: null);
        Pm4WmoPlacementInput bigWmo = new(
            ModelPath: @"world\wmo\test\big_raid.wmo",
            UniqueId: 42u,
            Position: new Vector3(17066.6666667f - 250f, 17066.6666667f - 250f, 10f),
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: bigGroup.BoundsMin,
            BoundsMax: bigGroup.BoundsMax,
            Groups: [bigGroup]);

        Pm4MasteringOptions fullOpts = new(MprrOnly: false, GeneratePd4: true, IncludeM2Hulls: false);
        Stopwatch fullSw = Stopwatch.StartNew();
        Pm4MasteredTile fullTile = Pm4NavmeshMasterBuilder.BuildTile(terrain, [bigWmo], [], [], fullOpts);
        fullSw.Stop();

        Assert.NotEmpty(fullTile.Msur);
        Assert.NotEmpty(fullTile.Mprr);
        Assert.NotEmpty(fullTile.Mslk);
        Assert.True(fullSw.ElapsedMilliseconds < 5000,
            $"Expected full navmesh mastering on multi-story WMO < 5000ms, got {fullSw.ElapsedMilliseconds}ms.");

        // 2. Equivalence: grid-accelerated path (> 32 tris) must match linear path (<= 32 tris)
        // bit-for-bit across all cells in the test region for both WMO and M2 (incl. tie-breaking).
        foreach (bool isWmo in new[] { true, false })
        {
            List<Pm4MprrCoverTriangle> baseTris = [];
            for (int i = 0; i < 16; i++)
            {
                float s0 = 20f + (i * 11f);
                float s1 = 18f + (i * 12f);
                float zNear = 10.5f;
                float zHigh = 25f;
                // Overlapping pair at exact same Z with opposite normals to exercise tie-breaking order.
                Vector3 a0 = new(s0, s1, zNear);
                Vector3 a1 = new(s0 + 18f, s1 + 1f, zNear + 0.4f);
                Vector3 a2 = new(s0 + 2f, s1 + 17f, zNear + 0.8f);
                baseTris.Add(new Pm4MprrCoverTriangle(a0, a1, a2, a0, a1, a2, isWmo, FacesUpInModel: false, FacesUpInWorld: false, GroupIndex: 0));

                Vector3 b0 = new(s0, s1, zHigh);
                Vector3 b1 = new(s0 + 20f, s1, zHigh);
                Vector3 b2 = new(s0, s1 + 20f, zHigh);
                baseTris.Add(new Pm4MprrCoverTriangle(b0, b1, b2, b0, b1, b2, isWmo, FacesUpInModel: (i & 1) == 0, FacesUpInWorld: (i & 1) == 0, GroupIndex: 0));
            }

            List<Pm4MprrCoverTriangle> gridTris = [.. baseTris];
            for (int d = 0; d < 40; d++)
            {
                // Place padding triangles strictly in far corner chunk (15, 15) so they force CSR grid
                // construction (> 32 tris) without affecting chunks (0..12, 0..12).
                float s0 = tileWidth - 20f + (d * 0.2f);
                float s1 = tileWidth - 20f + (d * 0.2f);
                Vector3 d0 = new(s0, s1, 15f);
                Vector3 d1 = new(s0 + 0.5f, s1, 15f);
                Vector3 d2 = new(s0, s1 + 0.5f, 15f);
                gridTris.Add(new Pm4MprrCoverTriangle(d0, d1, d2, d0, d1, d2, isWmo, FacesUpInModel: true, FacesUpInWorld: true, GroupIndex: 0));
            }

            Pm4MprrCoverObject linearObj = new(isWmo, new Vector3(0f, 0f, 10f), new Vector3(260f, 260f, 30f), baseTris);
            Pm4MprrCoverObject gridObj = new(isWmo, new Vector3(0f, 0f, 10f), new Vector3(tileWidth, tileWidth, 30f), gridTris);

            Pm4MprrBuildResult linearRes = Pm4MprrQuadtreeBuilder.Build(terrain, [linearObj]);
            Pm4MprrBuildResult gridRes = Pm4MprrQuadtreeBuilder.Build(terrain, [gridObj]);

            for (int y = 0; y < 384; y++)
            {
                int row = y * Pm4MprrQuadtreeBuilder.GridSize;
                for (int x = 0; x < 384; x++)
                {
                    Assert.Equal(linearRes.CellTypes[row + x], gridRes.CellTypes[row + x]);
                }
            }
        }
    }

    private static Pm4TerrainTileInput CreateUniformTerrain(int tileFileX, int tileFileY, float height)
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;

        float[,] corners = new float[outer, outer];
        float[,] inner = new float[cells, cells];
        for (int y = 0; y < outer; y++)
            for (int x = 0; x < outer; x++)
                corners[y, x] = height;
        for (int y = 0; y < cells; y++)
            for (int x = 0; x < cells; x++)
                inner[y, x] = height;

        return new Pm4TerrainTileInput(
            TileFileX: tileFileX,
            TileFileY: tileFileY,
            CornerHeights: corners,
            InnerHeights: inner,
            ChunkFlags: new byte[256],
            ChunkHoles: new ushort[256],
            LiquidHeights: new float[outer, outer],
            LiquidWet: new bool[cells, cells]);
    }

    private static Pm4WmoPlacementInput CreateWmoWithWalkableFloorAndLiquidSlope(
        uint uniqueId,
        Vector3 storedOrigin,
        uint groupFlags)
    {
        Pm4WmoGroupInput floorGroup = new(
            GroupIndex: 0,
            Flags: groupFlags,
            BoundsMin: new Vector3(0f, 0f, -1f),
            BoundsMax: new Vector3(20f, 20f, 2f),
            Vertices:
            [
                new Vector3(0f, 0f, 0f),
                new Vector3(20f, 0f, 0f),
                new Vector3(20f, 20f, 0f),
                new Vector3(0f, 20f, 0f),
            ],
            Indices: [0, 1, 2, 0, 2, 3],
            FaceFlags: [MopyFlagCollision, MopyFlagCollision],
            FaceMaterials: [0, 0],
            Liquid: null);

        Pm4WmoGroupInput liquidGroup = CreateLiquidSlopeGroup(groupIndex: 1, groupFlags: groupFlags, mliqLocalHeight: 10f);

        return new Pm4WmoPlacementInput(
            ModelPath: "World\\Wmo\\Test\\bldg.wmo",
            UniqueId: uniqueId,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(storedOrigin),
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: new Vector3(-5f, -5f, -1f),
            BoundsMax: new Vector3(20f, 20f, 12f),
            Groups: [floorGroup, liquidGroup]);
    }

    private static Pm4WmoPlacementInput CreateLiquidSlopeOnlyWmo(
        uint uniqueId,
        Vector3 storedOrigin,
        uint groupFlags,
        float mliqLocalHeight)
    {
        Pm4WmoGroupInput liquidGroup = CreateLiquidSlopeGroup(groupIndex: 0, groupFlags: groupFlags, mliqLocalHeight: mliqLocalHeight);

        return new Pm4WmoPlacementInput(
            ModelPath: "World\\Wmo\\Test\\liquid_slope.wmo",
            UniqueId: uniqueId,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(storedOrigin),
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: liquidGroup.BoundsMin,
            BoundsMax: liquidGroup.BoundsMax,
            Groups: [liquidGroup]);
    }

    private static Pm4WmoGroupInput CreateLiquidSlopeGroup(int groupIndex, uint groupFlags, float mliqLocalHeight)
    {
        // (0,0,0), (2,0,5), (0,10,0): cross = (-50, 0, 20), normal.Z ≈ 0.37139 in [0.25, 0.601815).
        float[] heights = new float[5 * 5];
        Array.Fill(heights, mliqLocalHeight);
        byte[] tileFlags = new byte[4 * 4];

        return new Pm4WmoGroupInput(
            GroupIndex: groupIndex,
            Flags: groupFlags,
            BoundsMin: new Vector3(-5f, -5f, -1f),
            BoundsMax: new Vector3(12f, 12f, 12f),
            Vertices:
            [
                new Vector3(0f, 0f, 0f),
                new Vector3(2f, 0f, 5f),
                new Vector3(0f, 10f, 0f),
            ],
            Indices: [0, 1, 2],
            FaceFlags: [MopyFlagCollision],
            FaceMaterials: [0],
            Liquid: new Pm4WmoGroupLiquidInput(
                Origin: new Vector3(-5f, -5f, 0f),
                XVerts: 5,
                YVerts: 5,
                Heights: heights,
                TileFlags: tileFlags));
    }

    private static Pm4M2PlacementInput CreateM2Doodad(
        uint uniqueId,
        Vector3 storedOrigin,
        float headerWidthX,
        float headerWidthY)
        => new(
            ModelPath: "World\\Doodad\\Test\\box.m2",
            UniqueId: uniqueId,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(storedOrigin),
            RotationDegrees: Vector3.Zero,
            RawScale1024: 1024,
            HeaderBoundsMin: Vector3.Zero,
            HeaderBoundsMax: new Vector3(headerWidthX, headerWidthY, 5f),
            CollisionVertices:
            [
                new Vector3(0f, 0f, 0f),
                new Vector3(10f, 0f, 0f),
                new Vector3(0f, 10f, 0f),
            ],
            CollisionIndices: [0, 1, 2]);

    private static void CollectLeafTypes(IReadOnlyList<Pm4MprrNode16> nodes, int nodeIdx, HashSet<byte> types)
    {
        Pm4MprrNode16 n = nodes[nodeIdx];
        if (n.IsLeaf)
        {
            types.Add(n.Type);
            return;
        }

        CollectLeafTypes(nodes, (int)n.Child0, types);
        CollectLeafTypes(nodes, (int)n.Child1, types);
        CollectLeafTypes(nodes, (int)n.Child2, types);
        CollectLeafTypes(nodes, (int)n.Child3, types);
    }
}
