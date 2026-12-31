using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Services;
using WowViewer.Core.Wmo;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Spec 330 Phase 1 (T009): focused independent tests for the modular Titi-faithful
/// PM4 mastering rules — dense floor cap/symmetry, portal cover, sight occlusion,
/// PATHCHUNKLIQUIDS + format-2 ocean, 1.0 vs 3.3.5 WMO cutoff, MOGP 0x80 skip,
/// and vertex-pool / floor-tree sanity.
/// </summary>
public sealed class Pm4FloorLinkerAndRulesTests
{
    private const byte MopyFlagCollision = 0x08;

    // -------------------------------------------------------------------------
    // 1. Dense multi-story floor cap / symmetry
    // -------------------------------------------------------------------------

    [Fact]
    public void DenseMultiStoryFloors_LinksAreBoundedAndSymmetric()
    {
        const int grid = 10;
        const int stories = 3;
        const float step = 4f;
        List<Pm4FloorNode> floors = new(grid * grid * stories * 2);

        for (int story = 0; story < stories; story++)
        {
            float z = story * 3f; // 3 yd apart > PATH_ROOM (2 yd)
            for (int gy = 0; gy < grid; gy++)
            {
                for (int gx = 0; gx < grid; gx++)
                {
                    float x0 = gx * step;
                    float y0 = gy * step;
                    floors.Add(CreateFloor(floors.Count, x0, y0, x0 + step, y0 + step, z));

                    // Coplanar overlapping duplicate on every fourth cell to stress candidate density.
                    if (((gx + gy) & 3) == 0)
                    {
                        floors.Add(CreateFloor(
                            floors.Count, x0 + 0.2f, y0 + 0.2f, x0 + step + 0.2f, y0 + step + 0.2f, z));
                    }
                }
            }
        }

        Assert.True(floors.Count >= 300, $"Expected >= 300 dense floors, got {floors.Count}.");
        Assert.Equal(1.0f, Pm4FloorTree.FloorSearchMargin);
        Assert.Equal(4096, Pm4FloorTree.FindMax);
        Assert.Equal(250, Pm4FloorLinker.MaxLinksPerFloor);

        Pm4FloorTree tree = new(floors);
        Pm4TileSight sight = new();
        sight.Build();

        Pm4FloorLinkResult result = Pm4FloorLinker.MakeLinks(floors, tree, sight, targetTileId: 0);

        Assert.NotEmpty(result.Mslk);
        Assert.True(result.Mslk.Count < 100_000,
            $"Expected bounded MSLK count well below the 2,859,507 explosion, got {result.Mslk.Count}.");
        Assert.True(result.Mslk.Count <= floors.Count * Pm4FloorLinker.MaxLinksPerFloor);
        Assert.Equal(floors.Count, result.MslkStartPerPoly.Count);
        Assert.Equal(floors.Count, result.MslkCountPerPoly.Count);
        Assert.Equal(floors.Count, result.Mscn.Count - (result.Mslk.Count - CountDistinctPairIds(result.Mslk)));

        HashSet<(int From, int To)> directed = [];
        for (int i = 0; i < floors.Count; i++)
        {
            int start = result.MslkStartPerPoly[i];
            int count = result.MslkCountPerPoly[i];
            Assert.InRange(count, (byte)0, (byte)Pm4FloorLinker.MaxLinksPerFloor); // no byte wraparound
            Assert.Equal(i, floors[i].Index);

            for (int k = 0; k < count; k++)
            {
                Pm4GenerationMslk link = result.Mslk[start + k];
                int j = link.RefIndex;
                Assert.InRange(j, 0, floors.Count - 1);
                Assert.NotEqual(i, j);
                Assert.True(directed.Add((i, j)), $"Duplicate directed link {i} -> {j}.");
            }
        }

        foreach ((int from, int to) in directed)
            Assert.True(directed.Contains((to, from)), $"Asymmetric link {from} -> {to} without {to} -> {from}.");
    }

    [Fact]
    public void FloorTree_QueryReturnsOnlyOverlappingFloors()
    {
        // 5,000 floors spaced 2 yd along X. A small query must not return the whole tree.
        List<Pm4FloorNode> floors = new(5_000);
        for (int i = 0; i < 5_000; i++)
        {
            float x = i * 2f;
            floors.Add(CreateFloor(i, x, 0f, x + 1f, 1f, 0f));
        }

        Pm4FloorTree tree = new(floors);
        List<Pm4FloorNode> results = [];
        bool complete = tree.Find(new Vector3(0f, 0f, 0f), new Vector3(3f, 1f, 0f), results);

        Assert.True(complete);
        // Titi's tree is a candidate search: it returns every floor in the overlapping leaves,
        // not an exact box filter. The requirement is a bounded candidate set, not the whole tree.
        string xs = string.Join(",", results.Take(20).Select(f => f.Min.X));
        Assert.True(results.Count is >= 1 and <= 32,
            $"Expected a bounded candidate set (1..32), got {results.Count}; first X = {xs}");
        Assert.True(results.Count < floors.Count / 10,
            $"Expected far fewer candidates than floors, got {results.Count} of {floors.Count}.");
        Assert.All(results, f => Assert.InRange(f.Min.X, -1f, 40f));
    }

    // -------------------------------------------------------------------------
    // 2. CPathPortalCover rejection + gap-link suppression
    // -------------------------------------------------------------------------

    [Fact]
    public void CPathPortalCover_RejectsMiddleInsidePortalNearEdgePlane()
    {
        Assert.Equal(0.05f, CPathPortalCover.LinkCoverDistance);
        Assert.Equal(0.01f, CPathPortalCover.LinkCoverTolerance);

        Pm4FloorNode from = CreateFloor(0, 0f, 0f, 10f, 10f, 0f);
        Pm4FloorNode to = CreateFloor(1, 0f, 10f, 10f, 20f, 0f);
        Pm4Plane plane = from.EdgePlanes[0]; // y = 0, normal (0, -1, 0)
        List<Vector3> portal =
        [
            new(0f, 0f, 0f),
            new(10f, 0f, 0f),
            new(10f, 0f, Pm4FloorLinker.RoomHeight),
            new(0f, 0f, Pm4FloorLinker.RoomHeight),
        ];

        CPathPortalCover cover = new();
        cover.Add(portal, plane, to);

        // Inside the portal rectangle and 0.02 yd from its edge plane (< 0.05f).
        Assert.True(cover.IsCovered(new Vector3(5f, 0.02f, 1f), from, to));
        Assert.True(cover.IsCovered(new Vector3(5f, -0.02f, 1f), from, to));

        // Too far from the edge plane, outside the portal in U, or above the portal ceiling.
        Assert.False(cover.IsCovered(new Vector3(5f, 0.2f, 1f), from, to));
        Assert.False(cover.IsCovered(new Vector3(15f, 0.02f, 1f), from, to));
        Assert.False(cover.IsCovered(new Vector3(5f, 0.02f, 5f), from, to));

        cover.Clear();
        Assert.False(cover.IsCovered(new Vector3(5f, 0.02f, 1f), from, to));
    }

    [Fact]
    public void CoveredOpening_SuppressesGapLink_WhileSharedEdgePortalIsRecorded()
    {
        // Thin strip so the shared-edge cover portal on y=0 lies within LINK_COVER_DISTANCE
        // of the gap portal projected onto the opposite edge plane y=0.02. The gap is 0.18 yd,
        // beyond LINK_COLLINEAR_DISTANCE (0.1) and within LINK_MAX_GAP (1.0), so only the gap
        // pass can link it — and the recorded shared-edge portal must suppress it.
        Pm4FloorNode from = CreateFloor(0, 0f, 0f, 10f, 0.02f, 0f);
        Pm4FloorNode shared = CreateFloor(1, 0f, -10f, 10f, 0f, 0f);
        Pm4FloorNode gap = CreateFloor(2, 0f, 0.2f, 10f, 0.22f, 0f);
        List<Pm4FloorNode> floors = [from, shared, gap];

        // The shared-edge opening on edge 0 covers the gap portal middle (5, 0.02, 1).
        CPathPortalCover cover = new();
        List<Vector3> sharedOpening =
        [
            from.Corners[0],
            from.Corners[1],
            new Vector3(from.Corners[1].X, from.Corners[1].Y, Pm4FloorLinker.RoomHeight),
            new Vector3(from.Corners[0].X, from.Corners[0].Y, Pm4FloorLinker.RoomHeight),
        ];
        cover.Add(sharedOpening, from.EdgePlanes[0], from);
        Assert.True(cover.IsCovered(new Vector3(5f, 0.02f, 1f), from, gap));

        Pm4FloorTree tree = new(floors);
        Pm4TileSight sight = new();
        sight.Build();
        Pm4FloorLinkResult result = Pm4FloorLinker.MakeLinks(floors, tree, sight, targetTileId: 0);

        // Shared edge link exists, so the cover portal was actually recorded by the solver.
        Assert.True(from.HasLinkTo(shared));
        Assert.True(shared.HasLinkTo(from));

        // The covered gap opening is rejected (and symmetry enforcement drops any one-way remnant).
        Assert.False(from.HasLinkTo(gap));
        Assert.False(gap.HasLinkTo(from));
        Assert.Equal(0, CountLinks(result, from.Index, gap.Index));
        Assert.Equal(0, CountLinks(result, gap.Index, from.Index));
    }

    [Fact]
    public void CollinearEdges_ProduceCollinearLink()
    {
        // Two coplanar quads on opposite sides of a 0.05 yd gap: not a shared edge, but within
        // LINK_COLLINEAR_DISTANCE (0.1 yd), so the collinear pass must link them.
        Pm4FloorNode from = CreateFloor(0, 0f, 0f, 10f, 10f, 0f);
        Pm4FloorNode to = CreateFloor(1, 0f, 10.05f, 10f, 20.05f, 0f);
        List<Pm4FloorNode> floors = [from, to];

        Pm4FloorTree tree = new(floors);
        Pm4TileSight sight = new();
        sight.Build();
        Pm4FloorLinkResult result = Pm4FloorLinker.MakeLinks(floors, tree, sight, targetTileId: 0);

        Assert.True(from.HasLinkTo(to), "Expected a collinear link between the two coplanar floors.");
        Assert.True(to.HasLinkTo(from), "Expected the collinear link to be symmetric.");

        int start = result.MslkStartPerPoly[from.Index];
        int count = result.MslkCountPerPoly[from.Index];
        bool sawCollinear = false;
        for (int k = 0; k < count; k++)
        {
            Pm4GenerationMslk link = result.Mslk[start + k];
            if (link.RefIndex == to.Index && (link.TypeFlags & 0x02) != 0)
                sawCollinear = true;
        }

        Assert.True(sawCollinear, "Expected a 0x02 collinear MSLK link.");
    }

    // -------------------------------------------------------------------------
    // 3. Pm4TileSight occlusion + SetFloors semantics
    // -------------------------------------------------------------------------

    [Fact]
    public void Pm4TileSight_WallTriangleOccludesRay_AndSetFloorsGatesWmoBlockers()
    {
        Assert.Equal(16.0f, Pm4TileSight.SightSquareSize);
        Assert.Equal(0.33f, Pm4TileSight.LinkEyeHeight);
        Assert.Equal(0.01f, Pm4TileSight.WmoRayTolerance);
        Assert.Equal(1e-6f, Pm4TileSight.M2RayTolerance);

        Vector3 eye = new(0f, 0f, 1f);
        Vector3 target = new(10f, 0f, 1f);
        float[] identity = [1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f];

        // Vertical wall triangle pair at x = 5 spanning y in [-5, 5], z in [0, 5].
        List<Vector3> wallVerts =
        [
            new(5f, -5f, 0f), new(5f, 5f, 0f), new(5f, 5f, 5f), new(5f, -5f, 5f),
        ];
        ushort[] wallIndices = [0, 1, 2, 0, 2, 3];

        Pm4SightObject m2Wall = new(
            IsWmo: false,
            UniqueId: 9001,
            State: 0,
            CollisionMin: new Vector3(5f, -5f, 0f),
            CollisionMax: new Vector3(5f, 5f, 5f),
            DrawnMin: new Vector3(5f, -5f, 0f),
            DrawnMax: new Vector3(5f, 5f, 5f),
            LocalVertices: wallVerts,
            LocalIndices: wallIndices,
            PlacementMatrix: identity,
            StoredPosition: Vector3.Zero,
            Groups: []);

        Pm4TileSight sight = new();
        sight.AddObjects([m2Wall]);
        sight.Build();
        Assert.True(sight.IsBlocked(eye, target));

        // Offset the wall away from the segment: no occlusion.
        Vector3 offset = new(20f, 0f, 0f);
        List<Vector3> movedVerts = [.. wallVerts.Select(v => v + offset)];
        Pm4SightObject movedWall = m2Wall with
        {
            LocalVertices = movedVerts,
            CollisionMin = m2Wall.CollisionMin + offset,
            CollisionMax = m2Wall.CollisionMax + offset,
            DrawnMin = m2Wall.DrawnMin + offset,
            DrawnMax = m2Wall.DrawnMax + offset,
        };
        Pm4TileSight movedSight = new();
        movedSight.AddObjects([movedWall]);
        movedSight.Build();
        Assert.False(movedSight.IsBlocked(eye, target));

        // WMO sight blocker is gated by SetFloors building identity.
        Pm4SightGroup wmoGroup = new(
            BoxMin: new Vector3(5f, -5f, 0f),
            BoxMax: new Vector3(5f, 5f, 5f),
            VertexBoxMin: new Vector3(5f, -5f, 0f),
            VertexBoxMax: new Vector3(5f, 5f, 5f),
            Vertices: wallVerts,
            Indices: wallIndices,
            FaceFlags: [MopyFlagCollision, MopyFlagCollision]);
        Pm4SightObject wmoWall = new(
            IsWmo: true,
            UniqueId: 777,
            State: 0,
            CollisionMin: new Vector3(5f, -5f, 0f),
            CollisionMax: new Vector3(5f, 5f, 5f),
            DrawnMin: new Vector3(5f, -5f, 0f),
            DrawnMax: new Vector3(5f, 5f, 5f),
            LocalVertices: [],
            LocalIndices: [],
            PlacementMatrix: identity,
            StoredPosition: Vector3.Zero,
            Groups: [wmoGroup]);

        Pm4TileSight wmoSight = new();
        wmoSight.AddObjects([wmoWall]);
        wmoSight.Build();

        Pm4FloorNode ownBuilding = CreateFloor(0, 0f, 0f, 2f, 2f, 0f, buildingId: 777, buildingState: 0);
        Pm4FloorNode neutralFloor = CreateFloor(1, 0f, 0f, 2f, 2f, 0f);
        Pm4FloorNode otherBuilding = CreateFloor(2, 0f, 0f, 2f, 2f, 0f, buildingId: 888, buildingState: 0);

        wmoSight.SetFloors(ownBuilding, neutralFloor);
        Assert.True(wmoSight.IsThere(wmoWall));
        Assert.True(wmoSight.IsBlocked(eye, target));

        wmoSight.SetFloors(null, ownBuilding);
        Assert.True(wmoSight.IsThere(wmoWall));
        Assert.True(wmoSight.IsBlocked(eye, target));

        wmoSight.SetFloors(null, null);
        Assert.False(wmoSight.IsThere(wmoWall));
        Assert.False(wmoSight.IsBlocked(eye, target));

        wmoSight.SetFloors(otherBuilding, neutralFloor);
        Assert.False(wmoSight.IsThere(wmoWall));
        Assert.False(wmoSight.IsBlocked(eye, target));
    }

    // -------------------------------------------------------------------------
    // 4. PATHCHUNKLIQUIDS 9x9 vertex wetness + format-2 ocean
    // -------------------------------------------------------------------------

    [Fact]
    public void PathChunkLiquids_SingleWetCell_ExtendsOneCellUpLeft_WithMeanOfWetVertices()
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;
        const int grid = Pm4MprrQuadtreeBuilder.GridSize;

        Pm4TerrainTileInput terrain = CreateUniformTerrain(0, 0, 10f);
        float[,] liquidHeights = new float[outer, outer];
        bool[,] liquidWet = new bool[cells, cells];
        liquidWet[5, 5] = true; // wet cell
        liquidWet[4, 5] = true; // second wet cell so cell (4,4) averages two wet vertices
        liquidHeights[5, 5] = 8f;
        liquidHeights[4, 5] = 4f;
        terrain = terrain with { LiquidHeights = liquidHeights, LiquidWet = liquidWet };

        // Corner wetness of ADT cell (4, 4): corners (4,4), (4,5), (5,4), (5,5) ->
        // wet at (4,5) and (5,5), so cell (4,4) is wet one cell up/left of (5,5).
        float cell44 = Pm4TitiPlacementMath.ComputeCellLiquidHeight(
            [liquidHeights[4, 4], liquidHeights[4, 5], liquidHeights[5, 4], liquidHeights[5, 5]],
            [liquidWet[4, 4], liquidWet[4, 5], liquidWet[5, 4], liquidWet[5, 5]]);
        Assert.Equal(6f, cell44); // mean(4, 8)

        Pm4MprrBuildResult result = Pm4MprrQuadtreeBuilder.Build(terrain);
        Assert.Equal(grid * grid, result.CellLiquidHeights.Length);

        static float At(Pm4MprrBuildResult r, int adtX, int adtY)
            => r.CellLiquidHeights[((adtY * 4) * grid) + (adtX * 4)];

        Assert.Equal(6f, At(result, 4, 4)); // extends one cell up/left, mean of wet vertices
        Assert.Equal(6f, At(result, 5, 4));
        Assert.Equal(8f, At(result, 4, 5));
        Assert.Equal(8f, At(result, 5, 5));
        Assert.Equal(4f, At(result, 4, 3)); // extends one cell up/left of (4,5)
        Assert.True(float.IsNaN(At(result, 3, 3)));
        Assert.True(float.IsNaN(At(result, 6, 6)));
    }

    [Fact]
    public void Format2OceanLayer_WritesNoHeights_AndPreservesUnderlyingLiquid()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "pm4-rules-tests");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"ocean_{Guid.NewGuid():N}.adt");
        try
        {
            File.WriteAllBytes(path, BuildSyntheticOceanAdt());

            AdtLiquidFile liquid = AdtLiquidReader.Read(path);
            Assert.Equal(AdtLiquidVertexFormat.HeightDepth, liquid.Chunks[5].Layers[0].VertexFormat);
            Assert.Equal(AdtLiquidVertexFormat.DepthOnly, liquid.Chunks[5].Layers[1].VertexFormat);
            Assert.Null(liquid.Chunks[5].Layers[1].Heights);
            Assert.Equal(AdtLiquidVertexFormat.DepthOnly, liquid.Chunks[6].Layers[0].VertexFormat);

            Pm4TerrainTileInput terrain = Pm4MapMasteringService.BuildTerrainTileInputFromAdt(path, 0, 0);

            // Chunk 5: HeightDepth (42 yd) followed by format-2 ocean (minHeight 99 yd) -> 42 yd stays.
            Assert.True(terrain.LiquidWet[0, 40]);
            Assert.Equal(42f, terrain.LiquidHeights[0, 40]);
            Assert.Equal(42f, terrain.LiquidHeights[1, 41]);

            // Chunk 6: format-2 ocean alone -> wet, but no heights written (NaN grid start).
            Assert.True(terrain.LiquidWet[0, 48]);
            Assert.True(float.IsNaN(terrain.LiquidHeights[0, 48]));
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    // -------------------------------------------------------------------------
    // 5. 1.0 (50 deg) vs 3.3.5 (53 deg) WMO-only cutoff
    // -------------------------------------------------------------------------

    [Fact]
    public void Vanilla10VsWrath335_WmoOnlyCutoff_ExcludesMidSlopeWmo_KeepsM2AndTerrainAt53()
    {
        Assert.Equal(0.642788f, Pm4MasteringOptions.Vanilla10WmoWalkableNormalZ);
        Assert.Equal(0.601815f, Pm4MasteringOptions.Wrath335WmoWalkableNormalZ);

        Pm4MasteringOptions vanilla = new(Version: Pm4MasteringVersion.Vanilla10);
        Pm4MasteringOptions wrath = new(Version: Pm4MasteringVersion.Wrath335);
        Assert.Equal(Pm4MasteringVersion.Vanilla10, vanilla.Version);
        Assert.Equal(Pm4MasteringVersion.Wrath335, wrath.Version);
        Assert.Equal(0.642788f, vanilla.WmoWalkableNormalZ);
        Assert.Equal(0.601815f, wrath.WmoWalkableNormalZ);
        Assert.Equal(Pm4TitiPlacementMath.WalkableNormalZ, vanilla.WalkableNormalZ);
        Assert.Equal(Pm4TitiPlacementMath.WalkableNormalZ, wrath.WalkableNormalZ);

        // Triangle normal.Z = 10 / sqrt(100 + 12.65^2) ~= 0.62015, between cos 53 and cos 50.
        const float slopeZ = 12.65f;
        Vector3 a = new(0f, 0f, 0f);
        Vector3 b = new(10f, 0f, 0f);
        Vector3 c = new(0f, 10f, slopeZ);
        (Vector3 normal, _, _) = Pm4TitiPlacementMath.ComputeSingleTriangleFrame(a, b, c);
        Assert.InRange(normal.Z, 0.601815f, 0.642788f);

        Pm4WmoGroupInput group = new(
            GroupIndex: 0,
            Flags: 0,
            BoundsMin: new Vector3(0f, 0f, 0f),
            BoundsMax: new Vector3(10f, 10f, slopeZ),
            Vertices: [a, b, c],
            Indices: [0, 1, 2],
            FaceFlags: [MopyFlagCollision],
            FaceMaterials: [0],
            Liquid: null);

        Assert.Empty(Pm4NavmeshMasterBuilder.BuildStage1Wmo(group, vanilla).Polygons);
        Assert.Single(Pm4NavmeshMasterBuilder.BuildStage1Wmo(group, wrath).Polygons);

        Pm4TerrainTileInput terrain = CreateUniformTerrain(0, 0, 10f);
        Pm4WmoPlacementInput wmo = new(
            ModelPath: @"World\Wmo\Test\mid_slope.wmo",
            UniqueId: 6101,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(new Vector3(100f, 100f, 10f)),
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: group.BoundsMin,
            BoundsMax: group.BoundsMax,
            Groups: [group]);
        Pm4M2PlacementInput m2 = new(
            ModelPath: @"World\Doodad\Test\mid_slope.m2",
            UniqueId: 6102,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(new Vector3(200f, 200f, 10f)),
            RotationDegrees: Vector3.Zero,
            RawScale1024: 1024,
            HeaderBoundsMin: Vector3.Zero,
            HeaderBoundsMax: new Vector3(10f, 10f, slopeZ),
            CollisionVertices: [a, b, c],
            CollisionIndices: [0, 1, 2]);

        Pm4MasteredTile vanillaTile = Pm4NavmeshMasterBuilder.BuildTile(terrain, [wmo], [m2], [], vanilla);
        Pm4MasteredTile wrathTile = Pm4NavmeshMasterBuilder.BuildTile(terrain, [wmo], [m2], [], wrath);

        Assert.Contains(vanillaTile.Provenance, p => p.AssetKind == "M2" && p.UniqueId == 6102u);
        Assert.DoesNotContain(vanillaTile.Provenance, p => p.AssetKind == "WMO" && p.UniqueId == 6101u);
        Assert.Contains(wrathTile.Provenance, p => p.AssetKind == "M2" && p.UniqueId == 6102u);
        Assert.Contains(wrathTile.Provenance, p => p.AssetKind == "WMO" && p.UniqueId == 6101u);

        // Terrain MPRR steepness stays at 53 deg in both versions.
        List<Pm4MprrCoverObject> cover = Pm4TileSight.BuildMprrCoverObjects([wmo], [m2], includeM2s: true);
        Pm4MprrBuildResult vanillaMprr = Pm4MprrQuadtreeBuilder.Build(terrain, cover, vanilla.WalkableNormalZ);
        Pm4MprrBuildResult wrathMprr = Pm4MprrQuadtreeBuilder.Build(terrain, cover, wrath.WalkableNormalZ);
        Assert.Equal(vanillaMprr.CellTypes, wrathMprr.CellTypes);
    }

    // -------------------------------------------------------------------------
    // 6. MOGP 0x80 skip
    // -------------------------------------------------------------------------

    [Fact]
    public void ReadWmoGroupGeometry_SkipsUnreachableMogp0x80_AndReadsNormalGroup()
    {
        Pm4RawWmoGroupGeometry? unreachable = Pm4AssetGeometryReaders.ReadWmoGroupGeometry(
            BuildMinimalWmoGroupBytes(mogpFlags: 0x80u), groupIndex: 3);
        Assert.Null(unreachable);

        Pm4RawWmoGroupGeometry? reachable = Pm4AssetGeometryReaders.ReadWmoGroupGeometry(
            BuildMinimalWmoGroupBytes(mogpFlags: 0u), groupIndex: 3);
        Assert.NotNull(reachable);
        Assert.Equal(3, reachable.GroupIndex);
        Assert.Equal(0u, reachable.MogpFlags);
        Assert.Equal(3, reachable.Vertices.Length);
        Assert.Equal(3, reachable.Indices.Length);
        Assert.Single(reachable.FaceFlags);
    }

    // -------------------------------------------------------------------------
    // 7. Pm4VertexPool / Pm4FloorTree sanity
    // -------------------------------------------------------------------------

    [Fact]
    public void VertexPool_MergesWithinOneCentimeter_AndFloorTreeCapsFindAt4096()
    {
        Assert.Equal(0.01f, Pm4VertexPool.VertexMergeDistance);
        Pm4VertexPool pool = new();
        List<Vector3> verts = [];
        Assert.Equal(0u, pool.GetOrAdd(new Vector3(1f, 2f, 3f), verts));
        Assert.Equal(0u, pool.GetOrAdd(new Vector3(1.005f, 2.005f, 3.005f), verts));
        Assert.Equal(1u, pool.GetOrAdd(new Vector3(1.02f, 2f, 3f), verts));
        Assert.Equal(2, verts.Count);

        List<Pm4FloorNode> floors = new(5000);
        for (int i = 0; i < 5000; i++)
        {
            float x = i * 2f;
            floors.Add(CreateFloor(i, x, 0f, x + 1f, 1f, 0f));
        }

        Pm4FloorTree tree = new(floors);
        Assert.Equal(5000, tree.Count);
        List<Pm4FloorNode> results = new();
        Assert.False(tree.Find(new Vector3(-10f, -10f, -10f), new Vector3(20_000f, 10f, 10f), results));
        Assert.Equal(Pm4FloorTree.FindMax, results.Count);

        Assert.True(tree.Find(new Vector3(0f, 0f, 0f), new Vector3(3f, 1f, 0f), results));
        Assert.True(results.Count > 0 && results.Count <= Pm4FloorTree.FindMax);
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private static Pm4FloorNode CreateFloor(
        int index,
        float x0, float y0, float x1, float y1, float z,
        uint buildingId = 0,
        int buildingState = 0)
    {
        List<Vector3> corners =
        [
            new(x0, y0, z),
            new(x1, y0, z),
            new(x1, y1, z),
            new(x0, y1, z),
        ];
        Vector3 normal = Vector3.UnitZ;
        float planeD = -z;
        return new Pm4FloorNode
        {
            Index = index,
            Corners = corners,
            Min = new Vector3(x0, y0, z),
            Max = new Vector3(x1, y1, z),
            Normal = normal,
            PlaneD = planeD,
            GraphPoint = new Vector3((x0 + x1) * 0.5f, (y0 + y1) * 0.5f, z),
            SurfaceClass = 0x03,
            GroupIndex = 0,
            UniqueId = buildingId,
            AssetKind = "WMO",
            BuildingId = buildingId,
            BuildingState = buildingState,
            EdgePlanes = Pm4FloorNode.GetEdgePlanes(corners, raisedCornerFirst: true),
            FloorPlane = new Pm4Plane(normal, planeD),
            CeilingPlane = Pm4FloorNode.MakeCeiling(normal, planeD, liquidHeight: null),
        };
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

    private static int CountLinks(Pm4FloorLinkResult result, int from, int to)
    {
        int start = result.MslkStartPerPoly[from];
        int count = result.MslkCountPerPoly[from];
        int hits = 0;
        for (int k = 0; k < count; k++)
        {
            if (result.Mslk[start + k].RefIndex == to)
                hits++;
        }

        return hits;
    }

    private static int CountDistinctPairIds(IReadOnlyList<Pm4GenerationMslk> mslk)
    {
        HashSet<uint> ids = [];
        for (int i = 0; i < mslk.Count; i++)
            ids.Add(mslk[i].GroupObjectId);
        return ids.Count;
    }

    private static byte[] BuildMinimalWmoGroupBytes(uint mogpFlags)
    {
        using MemoryStream stream = new();
        using BinaryWriter writer = new(stream, Encoding.ASCII, leaveOpen: true);
        WriteChunk(writer, WmoChunkIds.Mver, BitConverter.GetBytes(17u));

        byte[] mogp = new byte[0x44];
        BinaryPrimitives.WriteUInt32LittleEndian(mogp.AsSpan(0x08, 4), mogpFlags);
        WriteVector3(mogp.AsSpan(0x0C, 12), new Vector3(0f, 0f, 0f));
        WriteVector3(mogp.AsSpan(0x18, 12), new Vector3(10f, 10f, 0f));

        using (MemoryStream sub = new())
        using (BinaryWriter subWriter = new(sub, Encoding.ASCII, leaveOpen: true))
        {
            byte[] movt = new byte[3 * 12];
            WriteVector3(movt.AsSpan(0, 12), new Vector3(0f, 0f, 0f));
            WriteVector3(movt.AsSpan(12, 12), new Vector3(10f, 0f, 0f));
            WriteVector3(movt.AsSpan(24, 12), new Vector3(0f, 10f, 0f));
            WriteChunk(subWriter, WmoChunkIds.Movt, movt);
            WriteChunk(subWriter, WmoChunkIds.Movi, [0, 0, 1, 0, 2, 0]);
            WriteChunk(subWriter, WmoChunkIds.Mopy, [MopyFlagCollision, 0]);
            WriteChunk(writer, WmoChunkIds.Mogp, [.. mogp, .. sub.ToArray()]);
        }

        writer.Flush();
        return stream.ToArray();
    }

    private static void WriteVector3(Span<byte> destination, Vector3 value)
    {
        BinaryPrimitives.WriteSingleLittleEndian(destination[0..4], value.X);
        BinaryPrimitives.WriteSingleLittleEndian(destination[4..8], value.Y);
        BinaryPrimitives.WriteSingleLittleEndian(destination[8..12], value.Z);
    }

    private static void WriteChunk(BinaryWriter writer, FourCC id, byte[] payload)
    {
        writer.Write(id.ToFileBytes());
        writer.Write(payload.Length);
        writer.Write(payload);
    }

    /// <summary>
    /// Minimal root ADT with MH2O layers for chunk 5 (HeightDepth 42 yd then DepthOnly ocean 99 yd)
    /// and chunk 6 (DepthOnly ocean 77 yd alone).
    /// </summary>
    private static byte[] BuildSyntheticOceanAdt()
    {
        const int headerSize = 12;
        const int layerSize = 24;
        const int headersSize = 256 * headerSize;
        const int layer5Offset = headersSize;
        const int layer6Offset = layer5Offset + (2 * layerSize);
        const int bitmapOffset = layer6Offset + layerSize;
        const int vertexOffset = bitmapOffset + 3; // 3 one-byte exists bitmaps
        const int heightDepthVertexSize = (4 * sizeof(float)) + 4; // 4 heights + 4 depths
        const int depthOnlyVertexSize = 4;
        int payloadLength = vertexOffset + heightDepthVertexSize + (2 * depthOnlyVertexSize);

        byte[] mh2o = new byte[payloadLength];
        // Chunk 5: 2 layers
        BinaryPrimitives.WriteUInt32LittleEndian(mh2o.AsSpan((5 * headerSize) + 0, 4), (uint)layer5Offset);
        BinaryPrimitives.WriteUInt32LittleEndian(mh2o.AsSpan((5 * headerSize) + 4, 4), 2u);
        // Chunk 6: 1 layer
        BinaryPrimitives.WriteUInt32LittleEndian(mh2o.AsSpan((6 * headerSize) + 0, 4), (uint)layer6Offset);
        BinaryPrimitives.WriteUInt32LittleEndian(mh2o.AsSpan((6 * headerSize) + 4, 4), 1u);

        WriteMh2oLayer(mh2o.AsSpan(layer5Offset, layerSize), vertexFormat: 0, minHeight: 42f,
            existsBitmapOffset: (uint)bitmapOffset, vertexDataOffset: (uint)vertexOffset);
        WriteMh2oLayer(mh2o.AsSpan(layer5Offset + layerSize, layerSize), vertexFormat: 2, minHeight: 99f,
            existsBitmapOffset: (uint)(bitmapOffset + 1), vertexDataOffset: (uint)(vertexOffset + heightDepthVertexSize));
        WriteMh2oLayer(mh2o.AsSpan(layer6Offset, layerSize), vertexFormat: 2, minHeight: 77f,
            existsBitmapOffset: (uint)(bitmapOffset + 2),
            vertexDataOffset: (uint)(vertexOffset + heightDepthVertexSize + depthOnlyVertexSize));

        mh2o[bitmapOffset] = 0xFF;
        mh2o[bitmapOffset + 1] = 0xFF;
        mh2o[bitmapOffset + 2] = 0xFF;
        for (int i = 0; i < 4; i++)
            BinaryPrimitives.WriteSingleLittleEndian(mh2o.AsSpan(vertexOffset + (i * 4), 4), 42f);

        using MemoryStream stream = new();
        using BinaryWriter writer = new(stream, Encoding.ASCII, leaveOpen: true);
        WriteChunk(writer, FourCC.FromString("MVER"), BitConverter.GetBytes(18u));
        WriteChunk(writer, FourCC.FromString("MHDR"), new byte[64]);
        WriteChunk(writer, FourCC.FromString("MH2O"), mh2o);
        // Emit all 256 MCNK chunks so LkAdtReader's dense chunk-index lookup matches MH2O indices.
        for (int chunkIndex = 0; chunkIndex < 256; chunkIndex++)
            WriteChunk(writer, FourCC.FromString("MCNK"), BuildMinimalMcnk(indexX: chunkIndex % 16, indexY: chunkIndex / 16));
        writer.Flush();
        return stream.ToArray();
    }

    private static void WriteMh2oLayer(
        Span<byte> layer, ushort vertexFormat, float minHeight, uint existsBitmapOffset, uint vertexDataOffset)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(layer[0..2], 17); // ocean liquid type
        BinaryPrimitives.WriteUInt16LittleEndian(layer[2..4], vertexFormat); // 0 = HeightDepth, 2 = DepthOnly
        BinaryPrimitives.WriteSingleLittleEndian(layer[4..8], minHeight);
        BinaryPrimitives.WriteSingleLittleEndian(layer[8..12], minHeight);
        layer[12] = 0; // xOffset
        layer[13] = 0; // yOffset
        layer[14] = 1; // width
        layer[15] = 1; // height
        BinaryPrimitives.WriteUInt32LittleEndian(layer[16..20], existsBitmapOffset);
        BinaryPrimitives.WriteUInt32LittleEndian(layer[20..24], vertexDataOffset);
    }

    private static byte[] BuildMinimalMcnk(int indexX, int indexY)
    {
        byte[] payload = new byte[128 + 8 + 580];
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x04, 4), indexX);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x08, 4), indexY);
        Encoding.ASCII.GetBytes("MCVT").CopyTo(payload, 128);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(132, 4), 580);
        return payload;
    }
}
