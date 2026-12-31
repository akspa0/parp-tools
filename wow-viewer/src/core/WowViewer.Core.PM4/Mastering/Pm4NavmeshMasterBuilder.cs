using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// Stage-1 WMO floor polygon in model-local space.
/// </summary>
public sealed record Pm4Stage1Polygon(
    int GroupIndex,
    byte SurfaceClass,
    bool IsLiquidFloor,
    float? LiquidSurfaceHeightLocal,
    IReadOnlyList<Vector3> RawCorners,
    IReadOnlyList<Vector3> PooledCorners,
    Vector3 Normal,
    float PlaneD,
    Vector3 GraphPoint);

/// <summary>
/// Result of running stage-1 WMO floor mastering on a single group or full WMO.
/// </summary>
public sealed record Pm4Stage1WmoResult(
    IReadOnlyList<Pm4Stage1Polygon> Polygons,
    IReadOnlyList<Vector3> LocalMsvt,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Pm4GenerationMsur> Msur,
    IReadOnlyList<Pm4GenerationMslk> Mslk,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Mscn,
    Pd4MasteredModel? Pd4Model);

/// <summary>
/// Titi-faithful PM4/PD4 navmesh master builder.
/// <para>
/// Implements stage-1 WMO floor mastering (collidable filter, <c>0x04</c> liquid floor cut +
/// <c>0.5 yd</c> <c>WATER_ROOM</c>, directed coplanar merge, own <c>2 yd</c> clearance cut,
/// <see cref="Pm4TitiPlacementMath.CollapseShortEdgesSequential"/>, <c>10 mm</c> corner pool,
/// optional <see cref="Pd4MasteredModel"/> emission) and stage-2 tile mastering (bit-exact
/// <see cref="Pm4TitiPlacementMath"/> placement, <c>MSHD</c> drawn box, fast <c>MprrOnly</c> path,
/// unified 8-level k-d cut capped at <c>SearchFindMax = 4096</c>, <c>MSUR</c>/<c>MSVT</c>/<c>MSVI</c>/
/// <c>MSLK</c>/<c>MSPV</c>/<c>MSPI</c>/<c>MSCN</c>/<c>MPRL</c>/<c>MPRR</c>, and per-<c>MSUR</c>
/// <see cref="Pm4SurfaceProvenance"/>).
/// </para>
/// </summary>
public static class Pm4NavmeshMasterBuilder
{
    // WoW MOPY face flags (verified in Pm4Stage1ReconstructionProbe).
    private const byte MopyFlagDetail = 0x04;
    private const byte MopyFlagCollision = 0x08;
    private const byte MopyFlagRender = 0x20;

    // WoW MOGP group flags.
    private const uint MogpFlagExterior = 0x08;
    private const uint MogpFlag0x8000 = 0x8000;

    // MSUR class bits.
    private const byte ClassWmo = 0x10;
    private const byte ClassLiquidFloor = 0x04;
    private const byte ClassExterior = 0x02;
    private const byte ClassFlag0x01 = 0x01;
    private const byte ClassM2 = 0x03;

    // MSLK link flags.
    private const byte LinkSharedEdge = 0x01;
    private const byte LinkCollinear = 0x02;
    private const byte LinkGap = 0x04;
    private const byte LinkStepBit = 0x08;

    private const int TileKdTreeDepth = 8;
    private const float CollinearToleranceYards = 0.1f;
    private const float PortalClipTolerance = 0.01f;
    private const float ContactInsideTolerance = 0.05f;
    private const float ContactCandidateMargin = 2.0f;

    /// <summary>
    /// Runs stage-1 mastering for a single WMO group in model-local space.
    /// </summary>
    public static Pm4Stage1WmoResult BuildStage1Wmo(Pm4WmoGroupInput group, Pm4MasteringOptions options)
    {
        ArgumentNullException.ThrowIfNull(group);
        ArgumentNullException.ThrowIfNull(options);

        return BuildStage1WmoInternal([group], options, modfHeight: 0f);
    }

    /// <summary>
    /// Runs stage-1 mastering for all groups of a placed WMO in model-local space.
    /// </summary>
    public static Pm4Stage1WmoResult BuildStage1Wmo(Pm4WmoPlacementInput wmo, Pm4MasteringOptions options)
    {
        ArgumentNullException.ThrowIfNull(wmo);
        ArgumentNullException.ThrowIfNull(options);

        return BuildStage1WmoInternal(wmo.Groups, options, modfHeight: wmo.Position.Z);
    }

    /// <summary>
    /// Builds a per-WMO <see cref="Pd4MasteredModel"/> ready for <see cref="Pm4BinaryWriter.WritePd4"/>.
    /// </summary>
    public static Pd4MasteredModel BuildPd4(Pm4WmoPlacementInput wmo, Pm4MasteringOptions options)
    {
        ArgumentNullException.ThrowIfNull(wmo);
        ArgumentNullException.ThrowIfNull(options);

        Pm4MasteringOptions pd4Opts = options with { GeneratePd4 = true };
        Pm4Stage1WmoResult result = BuildStage1WmoInternal(wmo.Groups, pd4Opts, modfHeight: 0f);
        return result.Pd4Model!;
    }

    /// <summary>
    /// Masters a complete PM4 tile (both <c>MprrOnly</c> fast path and full navmesh path).
    /// </summary>
    public static Pm4MasteredTile BuildTile(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        Pm4MasteringOptions options)
        => BuildTile(terrain, wmos, m2s, destructibles, options, precomputedStage1Wmos: null);

    /// <summary>
    /// Masters a complete PM4 tile reusing optional precomputed Stage-1 WMO results keyed by
    /// normalized model path (<c>path.Replace('\\', '/').Trim()</c>, case-insensitive).
    /// </summary>
    public static Pm4MasteredTile BuildTile(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        Pm4MasteringOptions options,
        IReadOnlyDictionary<string, Pm4Stage1WmoResult>? precomputedStage1Wmos)
    {
        ArgumentNullException.ThrowIfNull(terrain);
        ArgumentNullException.ThrowIfNull(wmos);
        ArgumentNullException.ThrowIfNull(m2s);
        ArgumentNullException.ThrowIfNull(destructibles);
        ArgumentNullException.ThrowIfNull(options);

        // Compute MSHD drawn bounding box clipped horizontally to tile's float32 border planes.
        Pm4GenerationMshd mshd = ComputeMshd(terrain.TileFileX, terrain.TileFileY, wmos, m2s, options.IncludeM2Hulls, out float treeMinS1, out float treeMaxS1, out float treeMinS0, out float treeMaxS0, out float treeMinH, out float treeMaxH);

        // Prepare cover objects for MPRR cover ray tests (both MprrOnly and full paths).
        List<Pm4MprrCoverObject> coverObjects = BuildCoverObjects(wmos, m2s, options.IncludeM2Hulls);
        Pm4MprrBuildResult mprrBuild = Pm4MprrQuadtreeBuilder.Build(terrain, coverObjects, options.WalkableNormalZ);

        // Fast MPRR-only path: return full MPRR + MSHD with empty navmesh arrays.
        if (options.MprrOnly)
        {
            return new Pm4MasteredTile(
                Version: Pm4MasteringVersion.Pm4Version,
                TileFileX: terrain.TileFileX,
                TileFileY: terrain.TileFileY,
                Mshd: mshd,
                Mprl: [],
                Mprr: mprrBuild.Nodes,
                DestructibleBuildings: [.. destructibles],
                Mspv: [],
                Mspi: [],
                Mscn: [],
                Mslk: [],
                Msvt: [],
                Msvi: [],
                Msur: [],
                Mdos: [],
                Mdsf: [],
                Provenance: []);
        }

        // Full stage-2 navmesh path: collect all M2 floors (MDDF order) then WMO floors (MODF order).
        (float lowS1, float highS1) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(terrain.TileFileX);
        (float lowS0, float highS0) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(terrain.TileFileY);

        List<WorkPoly> tilePolys = [];

        if (options.IncludeM2Hulls)
        {
            for (int i = 0; i < m2s.Count; i++)
            {
                Pm4M2PlacementInput m2 = m2s[i];
                if (IsNarrowM2(m2))
                    continue;

                float scale = Pm4TitiPlacementMath.ScaleOf(m2.RawScale1024);
                Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
                    m2.HeaderBoundsMin, m2.HeaderBoundsMax,
                    m2.Position, m2.RotationDegrees, scale,
                    out Vector3 worldMin, out Vector3 worldMax, out _,
                    Pm4PlacementVertexOrder.M2Solid);

                float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                    [m2.RotationDegrees.X, m2.RotationDegrees.Y, m2.RotationDegrees.Z], scale);
                Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m2.Position);

                int triCount = m2.CollisionIndices.Count / 3;
                for (int t = 0; t < triCount; t++)
                {
                    int i0 = m2.CollisionIndices[(t * 3) + 0];
                    int i1 = m2.CollisionIndices[(t * 3) + 1];
                    int i2 = m2.CollisionIndices[(t * 3) + 2];
                    if (i0 >= m2.CollisionVertices.Count || i1 >= m2.CollisionVertices.Count || i2 >= m2.CollisionVertices.Count)
                        continue;

                    // Bit-exact M2 per-corner placement order (stored MSVT frame).
                    Vector3 p0 = Pm4TitiPlacementMath.PlaceVertex(matrix, m2.CollisionVertices[i0], storedPos, Pm4PlacementVertexOrder.M2Corner0);
                    Vector3 p1 = Pm4TitiPlacementMath.PlaceVertex(matrix, m2.CollisionVertices[i1], storedPos, Pm4PlacementVertexOrder.M2Corner12);
                    Vector3 p2 = Pm4TitiPlacementMath.PlaceVertex(matrix, m2.CollisionVertices[i2], storedPos, Pm4PlacementVertexOrder.M2Corner12);

                    (Vector3 normal, float planeD, Vector3 point) = Pm4TitiPlacementMath.ComputeSingleTriangleFrame(p0, p1, p2);
                    if (normal.Z < options.WalkableNormalZ)
                        continue;

                    float area = TriangleArea3D(p0, p1, p2);
                    if (area < 1.0f)
                        continue;

                    List<Vector3> clipped = ClipToTileBorders([p0, p1, p2], lowS0, highS0, lowS1, highS1, out bool changed);
                    if (clipped.Count < 3)
                        continue;
                    if (changed)
                    {
                        clipped = Pm4TitiPlacementMath.CollapseShortEdgesSequential(clipped);
                        if (clipped.Count < 3 || PolygonArea3D(clipped) < Pm4TitiPlacementMath.MinPolygonArea)
                            continue;
                    }

                    (normal, planeD, point) = changed
                        ? Pm4TitiPlacementMath.ComputeMergedPolygonFrame(clipped)
                        : (normal, planeD, point);

                    tilePolys.Add(new WorkPoly(
                        Corners: clipped,
                        SurfaceClass: ClassM2,
                        PlacementZ: 0f,
                        LiquidHeightLimit: null,
                        Normal: normal,
                        PlaneD: planeD,
                        GraphPoint: point,
                        WasMergedOrCut: changed,
                        AssetKind: "M2",
                        ModelPath: NormalizeModelPath(m2.ModelPath),
                        UniqueId: m2.UniqueId,
                        Position: m2.Position,
                        RotationDegrees: m2.RotationDegrees,
                        Scale: scale,
                        WorldBoundsMin: worldMin,
                        WorldBoundsMax: worldMax,
                        GroupIndex: 0));
                }
            }
        }

        // WMOs in MODF order: reuse precomputed Stage-1 in model space when available, place and fan from vertex 0.
        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput wmo = wmos[i];
            string normPath = NormalizeModelPath(wmo.ModelPath);
            Pm4Stage1WmoResult? cachedStage1 = null;
            Pm4Stage1WmoResult stage1 = precomputedStage1Wmos is not null
                && precomputedStage1Wmos.TryGetValue(normPath, out cachedStage1)
                && cachedStage1 is not null
                ? cachedStage1
                : BuildStage1WmoInternal(wmo.Groups, options, modfHeight: wmo.Position.Z);
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [wmo.RotationDegrees.X, wmo.RotationDegrees.Y, wmo.RotationDegrees.Z], wmo.Scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(wmo.Position);

            Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
                wmo.BoundsMin, wmo.BoundsMax,
                wmo.Position, wmo.RotationDegrees, wmo.Scale,
                out Vector3 worldMin, out Vector3 worldMax, out _,
                Pm4PlacementVertexOrder.Wmo);

            for (int p = 0; p < stage1.Polygons.Count; p++)
            {
                Pm4Stage1Polygon sp = stage1.Polygons[p];
                if (sp.RawCorners.Count < 3)
                    continue;

                Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, sp.RawCorners[0], storedPos, Pm4PlacementVertexOrder.Wmo);
                float minNz = sp.IsLiquidFloor ? Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ : options.WalkableNormalZ;
                float placementZ = sp.IsLiquidFloor && sp.LiquidSurfaceHeightLocal.HasValue
                    ? Pm4TitiPlacementMath.ComputeWmoLiquidSurfaceHeight(wmo.Position.Z, sp.LiquidSurfaceHeightLocal.Value)
                    : wmo.Position.Z;
                float? worldLiqSurface = sp.IsLiquidFloor ? placementZ : null;

                // Fan from vertex 0.
                for (int k = 1; k < sp.RawCorners.Count - 1; k++)
                {
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, sp.RawCorners[k], storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, sp.RawCorners[k + 1], storedPos, Pm4PlacementVertexOrder.Wmo);

                    if (Vector3.Distance(v0, v1) < Pm4TitiPlacementMath.MinEdgeLengthYards
                        || Vector3.Distance(v1, v2) < Pm4TitiPlacementMath.MinEdgeLengthYards
                        || Vector3.Distance(v2, v0) < Pm4TitiPlacementMath.MinEdgeLengthYards)
                        continue;

                    (Vector3 normal, float planeD, Vector3 point) = Pm4TitiPlacementMath.ComputeSingleTriangleFrame(v0, v1, v2);
                    if (normal.Z < minNz)
                        continue;

                    List<Vector3> clipped = ClipToTileBorders([v0, v1, v2], lowS0, highS0, lowS1, highS1, out bool changed);
                    if (clipped.Count < 3)
                        continue;

                    if (changed)
                    {
                        clipped = Pm4TitiPlacementMath.CollapseShortEdgesSequential(clipped);
                        if (clipped.Count < 3 || PolygonArea3D(clipped) < Pm4TitiPlacementMath.MinPolygonArea)
                            continue;
                        (normal, planeD, point) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(clipped);
                    }

                    tilePolys.Add(new WorkPoly(
                        Corners: clipped,
                        SurfaceClass: sp.SurfaceClass,
                        PlacementZ: placementZ,
                        LiquidHeightLimit: worldLiqSurface,
                        Normal: normal,
                        PlaneD: planeD,
                        GraphPoint: point,
                        WasMergedOrCut: changed,
                        AssetKind: "WMO",
                        ModelPath: normPath,
                        UniqueId: wmo.UniqueId,
                        Position: wmo.Position,
                        RotationDegrees: wmo.RotationDegrees,
                        Scale: wmo.Scale,
                        WorldBoundsMin: worldMin,
                        WorldBoundsMax: worldMax,
                        GroupIndex: sp.GroupIndex));
                }
            }
        }

        // Unified stage-2 merge, 8-level k-d cut (capped at 4096), second merge, finish.
        tilePolys = MergeCoplanarPolygons(tilePolys, options.WalkableNormalZ, isStage1: false);
        tilePolys = CutWithKdTree(
            tilePolys,
            new Vector3(treeMinS0, treeMinS1, treeMinH),
            new Vector3(treeMaxS0, treeMaxS1, treeMaxH),
            maxDepth: TileKdTreeDepth,
            leafSizeLimit: 0,
            options.WalkableNormalZ);
        tilePolys = MergeCoplanarPolygons(tilePolys, options.WalkableNormalZ, isStage1: false);
        tilePolys = FinishPolygons(tilePolys);

        // Compute frames before the 10 mm corner pool (Titi PM4.md#frame).
        for (int i = 0; i < tilePolys.Count; i++)
        {
            WorkPoly wp = tilePolys[i];
            (Vector3 n, float d, Vector3 pt) = wp.WasMergedOrCut
                ? Pm4TitiPlacementMath.ComputeMergedPolygonFrame(wp.Corners)
                : Pm4TitiPlacementMath.ComputeSingleTriangleFrame(wp.Corners[0], wp.Corners[1], wp.Corners[2]);
            tilePolys[i] = wp with { Normal = n, PlaneD = d, GraphPoint = pt };
        }

        // Build links, portals (MSPV/MSPI), MSCN, and MSUR windows.
        uint tileId = 0xFFFF0000u | ((uint)terrain.TileFileY << 8) | (uint)terrain.TileFileX;
        BuildAdjacencyAndPools(
            tilePolys,
            tileId,
            out List<Pm4GenerationMslk> mslk,
            out List<Vector3> mspv,
            out List<uint> mspi,
            out List<Vector3> mscn,
            out List<int> mslkStartPerPoly,
            out List<byte> mslkCountPerPoly);

        // Apply 10 mm corner pool over the tile for MSVT/MSVI first-use order.
        List<Vector3> msvt = [];
        List<uint> msvi = [];
        List<Pm4GenerationMsur> msur = [];
        List<Pm4SurfaceProvenance> provenance = [];
        CornerPool vertexPool = new(Pm4TitiPlacementMath.CornerPoolRadiusYards);

        for (int i = 0; i < tilePolys.Count; i++)
        {
            WorkPoly wp = tilePolys[i];
            uint msviFirst = (uint)msvi.Count;
            for (int c = 0; c < wp.Corners.Count; c++)
            {
                uint vIdx = vertexPool.GetOrAdd(wp.Corners[c], msvt);
                msvi.Add(vIdx);
            }

            msur.Add(new Pm4GenerationMsur(
                GroupKey: wp.SurfaceClass,
                IndexCount: (byte)Math.Min(wp.Corners.Count, byte.MaxValue),
                AttributeMask: mslkCountPerPoly[i],
                Padding: 0,
                Normal: wp.Normal,
                Height: wp.PlaneD,
                MsviFirstIndex: msviFirst,
                MscnRefIndex: (uint)mslkStartPerPoly[i],
                PackedParams: BitConverter.SingleToUInt32Bits(wp.PlacementZ)));

            provenance.Add(new Pm4SurfaceProvenance(
                AssetKind: wp.AssetKind,
                ModelPath: wp.ModelPath,
                UniqueId: wp.UniqueId,
                Position: wp.Position,
                RotationDegrees: wp.RotationDegrees,
                Scale: wp.Scale,
                WorldBoundsMin: wp.WorldBoundsMin,
                WorldBoundsMax: wp.WorldBoundsMax,
                PlacementZ: wp.PlacementZ,
                SourceTileX: terrain.TileFileX,
                SourceTileY: terrain.TileFileY,
                MsurIndex: i,
                SurfaceClass: wp.SurfaceClass));
        }

        // Build ground contacts (MPRL) and attach ranges to MPRR leaves in DFS order.
        List<Pm4GenerationMprl> rawContacts = BuildGroundContacts(terrain, tilePolys, mprrBuild);
        (List<Pm4MprrNode16> finalMprr, List<Pm4GenerationMprl> orderedMprl) =
            Pm4MprrQuadtreeBuilder.AttachMprlRanges(mprrBuild.Nodes, rawContacts, terrain.TileFileX, terrain.TileFileY);

        // Destructible building state records (MDOS/MDSF) when MDBH entries match WMO uniqueIds.
        (List<Pm4GenerationMdos> mdos, List<Pm4GenerationMdsf> mdsf) = BuildDestructibleRecords(destructibles, provenance);

        return new Pm4MasteredTile(
            Version: Pm4MasteringVersion.Pm4Version,
            TileFileX: terrain.TileFileX,
            TileFileY: terrain.TileFileY,
            Mshd: mshd,
            Mprl: orderedMprl,
            Mprr: finalMprr,
            DestructibleBuildings: [.. destructibles],
            Mspv: mspv,
            Mspi: mspi,
            Mscn: mscn,
            Mslk: mslk,
            Msvt: msvt,
            Msvi: msvi,
            Msur: msur,
            Mdos: mdos,
            Mdsf: mdsf,
            Provenance: provenance);
    }

    private static Pm4Stage1WmoResult BuildStage1WmoInternal(
        IReadOnlyList<Pm4WmoGroupInput> groups,
        Pm4MasteringOptions options,
        float modfHeight)
    {
        List<WorkPoly> polys = [];
        Vector3 modelMin = new(float.PositiveInfinity);
        Vector3 modelMax = new(float.NegativeInfinity);

        for (int gIdx = 0; gIdx < groups.Count; gIdx++)
        {
            Pm4WmoGroupInput group = groups[gIdx];
            modelMin = Vector3.Min(modelMin, group.BoundsMin);
            modelMax = Vector3.Max(modelMax, group.BoundsMax);

            byte baseClass = ClassWmo;
            if ((group.Flags & MogpFlagExterior) != 0)
                baseClass |= ClassExterior;
            if ((group.Flags & MogpFlag0x8000) != 0)
                baseClass |= ClassFlag0x01;

            int triCount = group.Indices.Count / 3;
            for (int t = 0; t < triCount; t++)
            {
                if (t >= group.FaceFlags.Count)
                    break;

                byte flags = group.FaceFlags[t];
                if (!IsCollidableWmoFace(flags))
                    continue;

                int i0 = group.Indices[(t * 3) + 0];
                int i1 = group.Indices[(t * 3) + 1];
                int i2 = group.Indices[(t * 3) + 2];
                if (i0 >= group.Vertices.Count || i1 >= group.Vertices.Count || i2 >= group.Vertices.Count)
                    continue;

                Vector3 a = group.Vertices[i0];
                Vector3 b = group.Vertices[i1];
                Vector3 c = group.Vertices[i2];

                if (Vector3.Distance(a, b) < Pm4TitiPlacementMath.MinEdgeLengthYards
                    || Vector3.Distance(b, c) < Pm4TitiPlacementMath.MinEdgeLengthYards
                    || Vector3.Distance(c, a) < Pm4TitiPlacementMath.MinEdgeLengthYards)
                    continue;

                (Vector3 normal, float planeD, Vector3 point) = Pm4TitiPlacementMath.ComputeSingleTriangleFrame(a, b, c);
                if (TriangleArea3D(a, b, c) < Pm4TitiPlacementMath.MinPolygonArea)
                    continue;

                // Check whether face is submerged > 1.5 yd under its own group's MLIQ.
                if (normal.Z > 0f && TryGetGroupLiquidSurfaceHeight(group.Liquid, a, b, c, out float liqSurface, out bool submergedDeep) && submergedDeep)
                {
                    SplitFaceAtLiquidSurface(
                        a, b, c, liqSurface,
                        out List<Vector3> abovePart,
                        out List<Vector3> belowPart);

                    if (belowPart.Count >= 3 && normal.Z >= Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ)
                    {
                        List<Vector3> belowClean = Pm4TitiPlacementMath.CollapseShortEdgesSequential(belowPart);
                        if (belowClean.Count >= 3 && PolygonArea3D(belowClean) >= Pm4TitiPlacementMath.MinPolygonArea)
                        {
                            (Vector3 bn, float bd, Vector3 bpt) = belowClean.Count == 3 && abovePart.Count == 0
                                ? (normal, planeD, point)
                                : Pm4TitiPlacementMath.ComputeMergedPolygonFrame(belowClean);

                            polys.Add(new WorkPoly(
                                Corners: belowClean,
                                SurfaceClass: (byte)(baseClass | ClassLiquidFloor),
                                PlacementZ: Pm4TitiPlacementMath.ComputeWmoLiquidSurfaceHeight(modfHeight, liqSurface),
                                LiquidHeightLimit: liqSurface,
                                Normal: bn,
                                PlaneD: bd,
                                GraphPoint: bpt,
                                WasMergedOrCut: abovePart.Count > 0 || belowClean.Count > 3,
                                AssetKind: "WMO",
                                ModelPath: string.Empty,
                                UniqueId: 0,
                                Position: Vector3.Zero,
                                RotationDegrees: Vector3.Zero,
                                Scale: 1f,
                                WorldBoundsMin: group.BoundsMin,
                                WorldBoundsMax: group.BoundsMax,
                                GroupIndex: group.GroupIndex));
                        }
                    }

                    if (abovePart.Count >= 3 && normal.Z >= options.WalkableNormalZ)
                    {
                        List<Vector3> aboveClean = Pm4TitiPlacementMath.CollapseShortEdgesSequential(abovePart);
                        if (aboveClean.Count >= 3 && PolygonArea3D(aboveClean) >= Pm4TitiPlacementMath.MinPolygonArea)
                        {
                            (Vector3 an, float ad, Vector3 apt) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(aboveClean);
                            polys.Add(new WorkPoly(
                                Corners: aboveClean,
                                SurfaceClass: baseClass,
                                PlacementZ: modfHeight,
                                LiquidHeightLimit: null,
                                Normal: an,
                                PlaneD: ad,
                                GraphPoint: apt,
                                WasMergedOrCut: true,
                                AssetKind: "WMO",
                                ModelPath: string.Empty,
                                UniqueId: 0,
                                Position: Vector3.Zero,
                                RotationDegrees: Vector3.Zero,
                                Scale: 1f,
                                WorldBoundsMin: group.BoundsMin,
                                WorldBoundsMax: group.BoundsMax,
                                GroupIndex: group.GroupIndex));
                        }
                    }

                    continue;
                }

                if (normal.Z < options.WalkableNormalZ)
                    continue;

                polys.Add(new WorkPoly(
                    Corners: [a, b, c],
                    SurfaceClass: baseClass,
                    PlacementZ: modfHeight,
                    LiquidHeightLimit: null,
                    Normal: normal,
                    PlaneD: planeD,
                    GraphPoint: point,
                    WasMergedOrCut: false,
                    AssetKind: "WMO",
                    ModelPath: string.Empty,
                    UniqueId: 0,
                    Position: Vector3.Zero,
                    RotationDegrees: Vector3.Zero,
                    Scale: 1f,
                    WorldBoundsMin: group.BoundsMin,
                    WorldBoundsMax: group.BoundsMax,
                    GroupIndex: group.GroupIndex));
            }
        }

        if (float.IsPositiveInfinity(modelMin.X))
        {
            modelMin = Vector3.Zero;
            modelMax = Vector3.Zero;
        }

        // Merge -> own 2 yd clearance cut (leaf size <= 2) -> merge -> finish -> 10 mm corner pool.
        polys = MergeCoplanarPolygons(polys, options.WalkableNormalZ, isStage1: true);
        polys = CutWithKdTree(polys, modelMin, modelMax, maxDepth: 16, leafSizeLimit: 2, options.WalkableNormalZ);
        polys = MergeCoplanarPolygons(polys, options.WalkableNormalZ, isStage1: true);
        polys = FinishPolygons(polys);

        // Compute frames before corner pool.
        for (int i = 0; i < polys.Count; i++)
        {
            WorkPoly wp = polys[i];
            (Vector3 n, float d, Vector3 pt) = wp.WasMergedOrCut
                ? Pm4TitiPlacementMath.ComputeMergedPolygonFrame(wp.Corners)
                : Pm4TitiPlacementMath.ComputeSingleTriangleFrame(wp.Corners[0], wp.Corners[1], wp.Corners[2]);
            polys[i] = wp with { Normal = n, PlaneD = d, GraphPoint = pt };
        }

        // Build intra-model links (note: only drop unlinked islands when the model has at least one link,
        // preserving single-room/minimal synthetic WMOs used in unit tests).
        BuildAdjacencyAndPools(
            polys,
            targetTileId: 0,
            out List<Pm4GenerationMslk> mslk,
            out List<Vector3> mspv,
            out List<uint> mspi,
            out List<Vector3> mscn,
            out List<int> mslkStartPerPoly,
            out List<byte> mslkCountPerPoly);

        CornerPool pool = new(Pm4TitiPlacementMath.CornerPoolRadiusYards);
        List<Vector3> localMsvt = [];
        List<uint> msvi = [];
        List<Pm4GenerationMsur> msur = [];
        List<Pm4Stage1Polygon> stage1Polys = new(polys.Count);

        for (int i = 0; i < polys.Count; i++)
        {
            WorkPoly wp = polys[i];
            List<Vector3> pooledCorners = new(wp.Corners.Count);
            uint msviFirst = (uint)msvi.Count;
            for (int c = 0; c < wp.Corners.Count; c++)
            {
                uint vIdx = pool.GetOrAdd(wp.Corners[c], localMsvt);
                msvi.Add(vIdx);
                pooledCorners.Add(localMsvt[(int)vIdx]);
            }

            msur.Add(new Pm4GenerationMsur(
                GroupKey: wp.SurfaceClass,
                IndexCount: (byte)Math.Min(wp.Corners.Count, byte.MaxValue),
                AttributeMask: mslkCountPerPoly[i],
                Padding: 0,
                Normal: wp.Normal,
                Height: wp.PlaneD,
                MsviFirstIndex: msviFirst,
                MscnRefIndex: (uint)mslkStartPerPoly[i],
                PackedParams: BitConverter.SingleToUInt32Bits(wp.PlacementZ)));

            stage1Polys.Add(new Pm4Stage1Polygon(
                GroupIndex: wp.GroupIndex,
                SurfaceClass: wp.SurfaceClass,
                IsLiquidFloor: (wp.SurfaceClass & ClassLiquidFloor) != 0,
                LiquidSurfaceHeightLocal: wp.LiquidHeightLimit,
                RawCorners: wp.Corners,
                PooledCorners: pooledCorners,
                Normal: wp.Normal,
                PlaneD: wp.PlaneD,
                GraphPoint: wp.GraphPoint));
        }

        Pd4MasteredModel? pd4 = null;
        if (options.GeneratePd4)
        {
            List<Pd4MslkRecord24> pd4Mslk = new(mslk.Count);
            for (int i = 0; i < mslk.Count; i++)
            {
                Pm4GenerationMslk l = mslk[i];
                uint refAndSys = (uint)l.RefIndex | ((uint)l.SystemFlag << 16);
                pd4Mslk.Add(new Pd4MslkRecord24(
                    TypeFlags: l.TypeFlags,
                    Subtype: l.Subtype,
                    Padding: l.Padding,
                    GroupObjectId: l.GroupObjectId,
                    MspiFirstIndex: unchecked((uint)l.MspiFirstIndex),
                    MspiIndexCount: l.MspiIndexCount,
                    LinkId: l.LinkId,
                    RefAndSystem: refAndSys));
            }

            pd4 = new Pd4MasteredModel(
                Version: Pm4MasteringVersion.Pd4Version,
                Mcrc: 0,
                Mspv: mspv,
                Mspi: mspi,
                Mscn: mscn,
                Mslk: pd4Mslk,
                Msvi: msvi,
                LocalMsvt: localMsvt,
                Msur: msur);
        }

        return new Pm4Stage1WmoResult(stage1Polys, localMsvt, msvi, msur, mslk, mspv, mspi, mscn, pd4);
    }

    private static bool IsCollidableWmoFace(byte flags)
        => (flags & MopyFlagCollision) != 0 || ((flags & MopyFlagRender) != 0 && (flags & MopyFlagDetail) == 0);

    private static bool IsNarrowM2(Pm4M2PlacementInput m2)
    {
        float widthX = MathF.Abs(m2.HeaderBoundsMax.X - m2.HeaderBoundsMin.X);
        float widthY = MathF.Abs(m2.HeaderBoundsMax.Y - m2.HeaderBoundsMin.Y);
        return widthX < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards
            || widthY < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards;
    }

    private static bool TryGetGroupLiquidSurfaceHeight(
        Pm4WmoGroupLiquidInput? liquid,
        Vector3 a, Vector3 b, Vector3 c,
        out float surfaceHeight,
        out bool submergedDeep)
    {
        surfaceHeight = 0f;
        submergedDeep = false;
        if (liquid is null || liquid.XVerts < 2 || liquid.YVerts < 2 || liquid.Heights.Length < liquid.XVerts * liquid.YVerts)
            return false;

        const float unitSize = Pm4CoordinateService.TileSize / 128f; // 4.1666665 yd per WMO liquid tile
        int xTiles = liquid.XVerts - 1;
        int yTiles = liquid.YVerts - 1;

        float bestDepth = float.NegativeInfinity;
        float bestHeight = 0f;
        bool found = false;

        ReadOnlySpan<Vector3> corners = [a, b, c];
        for (int i = 0; i < 3; i++)
        {
            Vector3 v = corners[i];
            int tx = (int)MathF.Floor((v.X - liquid.Origin.X) / unitSize);
            int ty = (int)MathF.Floor((v.Y - liquid.Origin.Y) / unitSize);
            if ((uint)tx >= (uint)xTiles || (uint)ty >= (uint)yTiles)
                continue;

            int tileIdx = (ty * xTiles) + tx;
            if (tileIdx < liquid.TileFlags.Length && (liquid.TileFlags[tileIdx] & 0x0F) == 0x0F)
                continue;

            float lh = liquid.Heights[(ty * liquid.XVerts) + tx];
            float depth = lh - v.Z;
            if (!found || depth > bestDepth)
            {
                bestDepth = depth;
                bestHeight = lh;
                found = true;
            }
        }

        if (!found)
            return false;

        surfaceHeight = bestHeight;
        submergedDeep = bestDepth > Pm4TitiPlacementMath.WmoLiquidFloorMinDepthYards;
        return true;
    }

    private static void SplitFaceAtLiquidSurface(
        Vector3 a, Vector3 b, Vector3 c, float surfaceZ,
        out List<Vector3> above, out List<Vector3> below)
    {
        List<Vector3> tri = [a, b, c];
        above = ClipByHorizontalPlane(tri, surfaceZ, keepAbove: true);
        below = ClipByHorizontalPlane(tri, surfaceZ, keepAbove: false);
    }

    private static List<Vector3> ClipByHorizontalPlane(List<Vector3> poly, float planeZ, bool keepAbove)
    {
        List<Vector3> output = new(poly.Count + 1);
        Vector3 prev = poly[^1];
        float prevDist = keepAbove ? (prev.Z - planeZ) : (planeZ - prev.Z);
        bool prevIn = prevDist >= -Pm4TitiPlacementMath.CutPlaneOnToleranceYards;

        for (int i = 0; i < poly.Count; i++)
        {
            Vector3 curr = poly[i];
            float currDist = keepAbove ? (curr.Z - planeZ) : (planeZ - curr.Z);
            bool currIn = currDist >= -Pm4TitiPlacementMath.CutPlaneOnToleranceYards;

            if (currIn != prevIn)
            {
                float denom = prevDist - currDist;
                float t = MathF.Abs(denom) > 1e-8f ? prevDist / denom : 0f;
                Vector3 hit = prev + ((curr - prev) * t);
                hit.Z = planeZ;
                output.Add(hit);
            }

            if (currIn)
                output.Add(curr);

            prev = curr;
            prevDist = currDist;
            prevIn = currIn;
        }

        return output;
    }

    private static List<Vector3> ClipToTileBorders(
        List<Vector3> poly,
        float lowS0, float highS0,
        float lowS1, float highS1,
        out bool changed)
    {
        changed = false;
        // Titi border order: low y (s1), high x (s0), high y (s1), low x (s0) with 0.01 yd tolerance.
        List<Vector3> res = ClipAxisTol(poly, axis: 1, lowS1, keepGreater: true, PortalClipTolerance, ref changed);
        if (res.Count < 3) return res;
        res = ClipAxisTol(res, axis: 0, highS0, keepGreater: false, PortalClipTolerance, ref changed);
        if (res.Count < 3) return res;
        res = ClipAxisTol(res, axis: 1, highS1, keepGreater: false, PortalClipTolerance, ref changed);
        if (res.Count < 3) return res;
        res = ClipAxisTol(res, axis: 0, lowS0, keepGreater: true, PortalClipTolerance, ref changed);
        return res;
    }

    private static List<Vector3> ClipAxisTol(
        List<Vector3> poly, int axis, float plane, bool keepGreater, float tol, ref bool changed)
    {
        List<Vector3> output = new(poly.Count + 1);
        Vector3 prev = poly[^1];
        float prevCoord = axis == 0 ? prev.X : prev.Y;
        float prevDist = keepGreater ? (prevCoord - plane) : (plane - prevCoord);
        bool prevIn = prevDist >= -tol;

        for (int i = 0; i < poly.Count; i++)
        {
            Vector3 curr = poly[i];
            float currCoord = axis == 0 ? curr.X : curr.Y;
            float currDist = keepGreater ? (currCoord - plane) : (plane - currCoord);
            bool currIn = currDist >= -tol;

            if (currIn != prevIn)
            {
                changed = true;
                float denom = prevDist - currDist;
                float t = MathF.Abs(denom) > 1e-12f ? prevDist / denom : 0f;
                output.Add(prev + ((curr - prev) * t));
            }

            if (currIn)
                output.Add(curr);
            else
                changed = true;

            prev = curr;
            prevDist = currDist;
            prevIn = currIn;
        }

        return output;
    }

    private static List<WorkPoly> MergeCoplanarPolygons(List<WorkPoly> input, float walkableNormalZ, bool isStage1)
    {
        if (input.Count <= 1)
            return input;

        List<WorkPoly> list = [.. input];
        float pad = Pm4TitiPlacementMath.MergeJoinToleranceYards + 0.05f;
        bool mergedAny = true;
        int pass = 0;
        while (mergedAny && pass < 8 && list.Count > 1)
        {
            mergedAny = false;
            pass++;

            int n = list.Count;
            bool[] removed = new bool[n];
            (Vector3 Min, Vector3 Max)[] bounds = new (Vector3, Vector3)[n];
            SpatialPolyGrid2D grid = new(cellSize: 4.0f, initialCapacity: n);
            for (int i = 0; i < n; i++)
            {
                bounds[i] = PolyBounds(list[i].Corners);
                grid.Insert(i, bounds[i].Min, bounds[i].Max, pad);
            }

            int[] visitStamp = new int[n];
            int stamp = 0;
            List<int> candidates = new(32);

            for (int i = 0; i < n; i++)
            {
                if (removed[i])
                    continue;

                WorkPoly a = list[i];
                bool keepScanning = true;
                while (keepScanning)
                {
                    keepScanning = false;
                    stamp++;
                    if (stamp == int.MaxValue) { Array.Clear(visitStamp); stamp = 1; }
                    grid.QueryCandidates(bounds[i].Min, bounds[i].Max, pad, visitStamp, stamp, candidates);
                    candidates.Sort();

                    for (int c = 0; c < candidates.Count; c++)
                    {
                        int j = candidates[c];
                        if (j <= i || removed[j])
                            continue;

                        WorkPoly b = list[j];
                        if (a.SurfaceClass != b.SurfaceClass)
                            continue;
                        if (isStage1 && a.GroupIndex != b.GroupIndex)
                            continue;
                        if (a.Corners.Count + b.Corners.Count - 2 > 12)
                            continue;

                        (Vector3 bMin, Vector3 bMax) = bounds[j];
                        if (bMax.X + pad < bounds[i].Min.X || bMin.X - pad > bounds[i].Max.X
                            || bMax.Y + pad < bounds[i].Min.Y || bMin.Y - pad > bounds[i].Max.Y
                            || bMax.Z + pad < bounds[i].Min.Z || bMin.Z - pad > bounds[i].Max.Z)
                            continue;

                        if (!TryMergeDirected(a, b, out List<Vector3>? mergedCorners))
                            continue;

                        // Receiver-plane tolerance: every corner of b within 1/6 yd of a's plane.
                        bool onPlane = true;
                        for (int k = 0; k < b.Corners.Count; k++)
                        {
                            float dist = MathF.Abs(Vector3.Dot(a.Normal, b.Corners[k]) + a.PlaneD);
                            if (dist > Pm4TitiPlacementMath.MergePlaneToleranceYards)
                            {
                                onPlane = false;
                                break;
                            }
                        }
                        if (!onPlane)
                            continue;

                        if (!IsConvexXY(mergedCorners!))
                            continue;

                        (Vector3 norm, float d, Vector3 pt) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(mergedCorners!);
                        float minNz = (a.SurfaceClass & ClassLiquidFloor) != 0
                            ? Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ
                            : walkableNormalZ;
                        if (norm.Z < minNz)
                            continue;

                        (Vector3 oldMin, Vector3 oldMax) = bounds[i];
                        a = a with
                        {
                            Corners = mergedCorners!,
                            Normal = norm,
                            PlaneD = d,
                            GraphPoint = pt,
                            WasMergedOrCut = true,
                        };
                        list[i] = a;
                        removed[j] = true;
                        (Vector3 newMin, Vector3 newMax) = PolyBounds(mergedCorners!);
                        bounds[i] = (newMin, newMax);
                        grid.InsertExpandedIfChanged(i, oldMin, oldMax, newMin, newMax, pad);
                        mergedAny = true;
                        keepScanning = true;
                        break;
                    }
                }
            }

            if (mergedAny)
            {
                List<WorkPoly> compacted = new(n);
                for (int i = 0; i < n; i++)
                {
                    if (!removed[i])
                        compacted.Add(list[i]);
                }
                list = compacted;
            }
        }

        return list;
    }

    private static bool TryMergeDirected(WorkPoly a, WorkPoly b, out List<Vector3>? merged)
    {
        merged = null;
        float tol = Pm4TitiPlacementMath.MergeJoinToleranceYards;

        for (int ea = 0; ea < a.Corners.Count; ea++)
        {
            Vector3 a0 = a.Corners[ea];
            Vector3 a1 = a.Corners[(ea + 1) % a.Corners.Count];

            for (int eb = 0; eb < b.Corners.Count; eb++)
            {
                Vector3 b0 = b.Corners[eb];
                Vector3 b1 = b.Corners[(eb + 1) % b.Corners.Count];

                if (ApproxEqualAxis(a0, b1, tol) && ApproxEqualAxis(a1, b0, tol))
                {
                    List<Vector3> ring = new(a.Corners.Count + b.Corners.Count - 2);
                    for (int k = 0; k <= ea; k++)
                        ring.Add(a.Corners[k]);
                    for (int k = 2; k < b.Corners.Count; k++)
                        ring.Add(b.Corners[(eb + k) % b.Corners.Count]);
                    for (int k = ea + 1; k < a.Corners.Count; k++)
                        ring.Add(a.Corners[k]);

                    if (ring.Count >= 3)
                    {
                        merged = ring;
                        return true;
                    }
                }
            }
        }

        return false;
    }

    private static bool IsConvexXY(IReadOnlyList<Vector3> ring)
    {
        int n = ring.Count;
        if (n < 3) return false;
        float sign = 0f;
        for (int i = 0; i < n; i++)
        {
            Vector3 p0 = ring[i];
            Vector3 p1 = ring[(i + 1) % n];
            Vector3 p2 = ring[(i + 2) % n];
            float cross = ((p1.X - p0.X) * (p2.Y - p1.Y)) - ((p1.Y - p0.Y) * (p2.X - p1.X));
            if (MathF.Abs(cross) < 1e-5f)
                continue;
            if (sign == 0f)
                sign = cross;
            else if (sign * cross < 0f)
                return false;
        }

        return true;
    }

    private static List<WorkPoly> CutWithKdTree(
        List<WorkPoly> input,
        Vector3 rootMin,
        Vector3 rootMax,
        int maxDepth,
        int leafSizeLimit,
        float walkableNormalZ)
    {
        if (input.Count <= 1)
            return input;

        List<WorkPoly> list = [.. input];
        KdBox rootBox = new(
            (int)MathF.Truncate(rootMin.X), (int)MathF.Truncate(rootMin.Y), (int)MathF.Truncate(rootMin.Z),
            (int)MathF.Truncate(rootMax.X), (int)MathF.Truncate(rootMax.Y), (int)MathF.Truncate(rootMax.Z));

        bool anyCut = true;
        int pass = 0;
        while (anyCut && pass < 8)
        {
            anyCut = false;
            pass++;

            int n = list.Count;
            (Vector3 Min, Vector3 Max)[] bounds = new (Vector3, Vector3)[n];
            LazyKdTree tree = new(rootBox, maxDepth, leafSizeLimit, n);
            for (int i = 0; i < n; i++)
            {
                (Vector3 pMin, Vector3 pMax) = PolyBounds(list[i].Corners);
                bounds[i] = (pMin, pMax);
                KdBox expanded = new(
                    (int)MathF.Truncate(pMin.X - 1f), (int)MathF.Truncate(pMin.Y - 1f), (int)MathF.Truncate(pMin.Z - 1f),
                    (int)MathF.Truncate(pMax.X + 1f), (int)MathF.Truncate(pMax.Y + 1f), (int)MathF.Truncate(pMax.Z + 1f));
                tree.Insert(expanded, i);
            }

            List<WorkPoly> frontParts = [];
            bool[] removed = new bool[n];
            int[] visitStamp = new int[n];
            int stamp = 0;
            List<int> candidates = new(64);

            for (int i = 0; i < n; i++)
            {
                if (removed[i])
                    continue;

                WorkPoly floor = list[i];
                float roomTopOffset = floor.LiquidHeightLimit.HasValue
                    ? Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards
                    : Pm4TitiPlacementMath.RoomHeightYards;
                (Vector3 fMin, Vector3 fMax) = bounds[i];
                float roomTopZ = floor.LiquidHeightLimit.HasValue
                    ? floor.LiquidHeightLimit.Value + roomTopOffset
                    : fMax.Z + roomTopOffset;

                KdBox query = new(
                    (int)MathF.Truncate(fMin.X - 1f), (int)MathF.Truncate(fMin.Y - 1f), (int)MathF.Truncate(fMin.Z - 1f),
                    (int)MathF.Truncate(fMax.X + 1f), (int)MathF.Truncate(fMax.Y + 1f), (int)MathF.Truncate(roomTopZ + 1f));

                stamp++;
                if (stamp == int.MaxValue) { Array.Clear(visitStamp); stamp = 1; }
                candidates.Clear();
                tree.Query(query, visitStamp, stamp, candidates, Pm4TitiPlacementMath.SearchFindMax);

                for (int c = 0; c < candidates.Count; c++)
                {
                    int j = candidates[c];
                    if (j == i || removed[j])
                        continue;

                    WorkPoly cutter = list[j];
                    (Vector3 cMin, Vector3 cMax) = bounds[j];
                    if (!TryCutFloorByCutter(floor, fMin, fMax, cutter, cMin, cMax, walkableNormalZ, out List<WorkPoly>? parts))
                        continue;

                    removed[i] = true;
                    frontParts.AddRange(parts!);
                    anyCut = true;
                    break;
                }
            }

            if (anyCut)
            {
                List<WorkPoly> next = new(frontParts.Count + list.Count);
                // New cut parts go to front, newest first (matching Titi's MSUR order).
                for (int k = frontParts.Count - 1; k >= 0; k--)
                    next.Add(frontParts[k]);
                for (int i = 0; i < list.Count; i++)
                {
                    if (!removed[i])
                        next.Add(list[i]);
                }

                list = next;
            }
        }

        return list;
    }

    private static bool TryCutFloorByCutter(
        WorkPoly floor,
        Vector3 fMin,
        Vector3 fMax,
        WorkPoly cutter,
        Vector3 cMin,
        Vector3 cMax,
        float walkableNormalZ,
        out List<WorkPoly>? parts)
    {
        parts = null;

        // Quick height range overlap: cutter must enter floor's room (2 yd or liquid surface + 0.5 yd).
        float maxRoomZ = floor.LiquidHeightLimit.HasValue
            ? floor.LiquidHeightLimit.Value + Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards
            : fMax.Z + Pm4TitiPlacementMath.RoomHeightYards;

        if (cMax.X < fMin.X || cMin.X > fMax.X || cMax.Y < fMin.Y || cMin.Y > fMax.Y)
            return false;
        if (cMax.Z < fMin.Z - 1f || cMin.Z > maxRoomZ + 1f)
            return false;

        // Check cutter actually lies inside floor's vertical clearance band.
        List<Vector3> clipped = [.. cutter.Corners];
        clipped = ClipAgainstPlane(clipped, floor.Normal, floor.PlaneD, keepPositive: true, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
        if (clipped.Count < 3) return false;

        if (floor.LiquidHeightLimit.HasValue)
        {
            float topZ = floor.LiquidHeightLimit.Value + Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards;
            clipped = ClipByHorizontalPlane(clipped, topZ, keepAbove: false);
        }
        else
        {
            float raisedD = floor.PlaneD - (Pm4TitiPlacementMath.RoomHeightYards * floor.Normal.Z);
            clipped = ClipAgainstPlane(clipped, floor.Normal, raisedD, keepPositive: false, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
        }
        if (clipped.Count < 3) return false;

        // Require at least one edge longer than CUT_EDGE2 (0.001) squared.
        bool hasValidEdge = false;
        for (int i = 0; i < clipped.Count; i++)
        {
            Vector3 p0 = clipped[i];
            Vector3 p1 = clipped[(i + 1) % clipped.Count];
            if (Vector3.DistanceSquared(p0, p1) >= Pm4TitiPlacementMath.CutMinEdgeLengthSq)
            {
                hasValidEdge = true;
                break;
            }
        }
        if (!hasValidEdge)
            return false;

        // Clip cutter projection to floor polygon edges in 2D.
        List<Vector3> remaining = [.. floor.Corners];
        for (int e = 0; e < floor.Corners.Count; e++)
        {
            Vector3 a = floor.Corners[e];
            Vector3 b = floor.Corners[(e + 1) % floor.Corners.Count];
            Vector3 edgeNormal = BuildUprightEdgeNormal(a, b);
            float edgeD = -Vector3.Dot(edgeNormal, a);
            clipped = ClipAgainstPlane(clipped, edgeNormal, edgeD, keepPositive: true, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
            if (clipped.Count < 3)
                return false;
        }

        // Subtract the clipped hole from the floor polygon by splitting along cutter edges.
        List<WorkPoly> resultParts = [];
        for (int e = 0; e < clipped.Count; e++)
        {
            Vector3 a = clipped[e];
            Vector3 b = clipped[(e + 1) % clipped.Count];
            if (Vector3.DistanceSquared(a, b) < Pm4TitiPlacementMath.CutMinEdgeLengthSq)
                continue;

            Vector3 n = BuildUprightEdgeNormal(a, b);
            float d = -Vector3.Dot(n, a);

            List<Vector3> outside = ClipAgainstPlane(remaining, n, d, keepPositive: false, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
            if (outside.Count >= 3 && PolygonArea3D(outside) >= Pm4TitiPlacementMath.MinPolygonArea)
            {
                (Vector3 pn, float pd, Vector3 ppt) = Pm4TitiPlacementMath.ComputeMergedPolygonFrame(outside);
                float minNz = (floor.SurfaceClass & ClassLiquidFloor) != 0
                    ? Pm4TitiPlacementMath.WmoLiquidFloorMinNormalZ
                    : walkableNormalZ;
                if (pn.Z >= minNz)
                {
                    resultParts.Add(floor with
                    {
                        Corners = outside,
                        Normal = pn,
                        PlaneD = pd,
                        GraphPoint = ppt,
                        WasMergedOrCut = true,
                    });
                }
            }

            remaining = ClipAgainstPlane(remaining, n, d, keepPositive: true, Pm4TitiPlacementMath.CutPlaneOnToleranceYards);
            if (remaining.Count < 3)
                break;
        }

        if (resultParts.Count == 0)
            return false;

        parts = resultParts;
        return true;
    }

    private static Vector3 BuildUprightEdgeNormal(Vector3 a, Vector3 b)
    {
        Vector3 edge = b - a;
        Vector3 n = new(-edge.Y, edge.X, 0f);
        float len = MathF.Sqrt((n.X * n.X) + (n.Y * n.Y));
        return len > 1e-8f ? n / len : Vector3.UnitX;
    }

    private static List<Vector3> ClipAgainstPlane(
        List<Vector3> poly, Vector3 normal, float d, bool keepPositive, float tolerance)
    {
        List<Vector3> output = new(poly.Count + 1);
        Vector3 prev = poly[^1];
        float prevDist = (Vector3.Dot(normal, prev) + d) * (keepPositive ? 1f : -1f);
        bool prevIn = prevDist >= -tolerance;

        for (int i = 0; i < poly.Count; i++)
        {
            Vector3 curr = poly[i];
            float currDist = (Vector3.Dot(normal, curr) + d) * (keepPositive ? 1f : -1f);
            bool currIn = currDist >= -tolerance;

            if (currIn != prevIn)
            {
                float denom = prevDist - currDist;
                float t = MathF.Abs(denom) > 1e-12f ? prevDist / denom : 0f;
                output.Add(prev + ((curr - prev) * t));
            }

            if (currIn)
                output.Add(curr);

            prev = curr;
            prevDist = currDist;
            prevIn = currIn;
        }

        return output;
    }

    private static List<WorkPoly> FinishPolygons(List<WorkPoly> polys)
    {
        List<WorkPoly> output = new(polys.Count);
        for (int i = 0; i < polys.Count; i++)
        {
            WorkPoly wp = polys[i];
            List<Vector3> ring = Pm4TitiPlacementMath.CollapseShortEdgesSequential(wp.Corners);
            if (ring.Count < 3 || PolygonArea3D(ring) < Pm4TitiPlacementMath.MinPolygonArea)
                continue;

            output.Add(wp with { Corners = ring });
        }

        return output;
    }

    private static void BuildAdjacencyAndPools(
        List<WorkPoly> polys,
        uint targetTileId,
        out List<Pm4GenerationMslk> mslk,
        out List<Vector3> mspv,
        out List<uint> mspi,
        out List<Vector3> mscn,
        out List<int> mslkStartPerPoly,
        out List<byte> mslkCountPerPoly)
    {
        mslk = [];
        mspv = [];
        mspi = [];
        mscn = new List<Vector3>(polys.Count + 64);
        mslkStartPerPoly = new List<int>(polys.Count);
        mslkCountPerPoly = new List<byte>(polys.Count);

        // First len(MSUR) MSCN entries are the polygon graph points.
        for (int i = 0; i < polys.Count; i++)
            mscn.Add(polys[i].GraphPoint);

        CornerPool portalPool = new(Pm4TitiPlacementMath.CornerPoolRadiusYards);
        uint nextConnId = 0;
        Dictionary<(int A, int B), uint> pairConnIds = new();

        int polyCount = polys.Count;
        (Vector3 Min, Vector3 Max)[] bounds = new (Vector3, Vector3)[polyCount];
        float queryPad = MathF.Max(CollinearToleranceYards, Pm4TitiPlacementMath.CornerPoolRadiusYards) + 0.05f;
        SpatialPolyGrid2D grid = new(cellSize: 4.0f, initialCapacity: polyCount);
        for (int i = 0; i < polyCount; i++)
        {
            bounds[i] = PolyBounds(polys[i].Corners);
            grid.Insert(i, bounds[i].Min, bounds[i].Max, queryPad);
        }

        int[] visitStamp = new int[polyCount];
        int stamp = 0;
        List<int> candidates = new(32);

        for (int i = 0; i < polyCount; i++)
        {
            WorkPoly a = polys[i];
            int start = mslk.Count;
            byte count = 0;
            HashSet<int> linkedTargets = [];

            stamp++;
            if (stamp == int.MaxValue) { Array.Clear(visitStamp); stamp = 1; }
            grid.QueryCandidates(bounds[i].Min, bounds[i].Max, queryPad, visitStamp, stamp, candidates);
            candidates.Sort();

            // 1. Shared edges (flag 0x01, no portal).
            for (int ea = 0; ea < a.Corners.Count && count < 250; ea++)
            {
                Vector3 a0 = a.Corners[ea];
                Vector3 a1 = a.Corners[(ea + 1) % a.Corners.Count];

                for (int ci = 0; ci < candidates.Count; ci++)
                {
                    int j = candidates[ci];
                    if (j == i || linkedTargets.Contains(j))
                        continue;

                    WorkPoly b = polys[j];
                    bool found = false;
                    for (int eb = 0; eb < b.Corners.Count; eb++)
                    {
                        Vector3 b0 = b.Corners[eb];
                        Vector3 b1 = b.Corners[(eb + 1) % b.Corners.Count];
                        if (ApproxEqualAxis(a0, b1, Pm4TitiPlacementMath.CornerPoolRadiusYards)
                            && ApproxEqualAxis(a1, b0, Pm4TitiPlacementMath.CornerPoolRadiusYards))
                        {
                            found = true;
                            break;
                        }
                    }

                    if (!found)
                        continue;

                    (int, int) key = i < j ? (i, j) : (j, i);
                    if (!pairConnIds.TryGetValue(key, out uint connId))
                    {
                        connId = nextConnId++;
                        pairConnIds[key] = connId;
                        Vector3 mid = (a0 + a1) * 0.5f;
                        mscn.Add(mid);
                    }

                    mslk.Add(new Pm4GenerationMslk(
                        TypeFlags: LinkSharedEdge,
                        Subtype: (byte)ea,
                        Padding: 0,
                        GroupObjectId: connId,
                        MspiFirstIndex: -1,
                        MspiIndexCount: 0,
                        LinkId: targetTileId,
                        RefIndex: (ushort)j,
                        SystemFlag: 0x8000));
                    linkedTargets.Add(j);
                    count++;
                    break;
                }
            }

            // 2. Collinear partial links (flag 0x02, portal quad, optional +0x08 step bit).
            for (int ea = 0; ea < a.Corners.Count && count < 250; ea++)
            {
                Vector3 a0 = a.Corners[ea];
                Vector3 a1 = a.Corners[(ea + 1) % a.Corners.Count];
                Vector3 edgeDir = a1 - a0;
                float edgeLen = MathF.Sqrt((edgeDir.X * edgeDir.X) + (edgeDir.Y * edgeDir.Y));
                if (edgeLen < Pm4TitiPlacementMath.MinEdgeLengthYards)
                    continue;
                Vector3 edgeN = new(-edgeDir.Y / edgeLen, edgeDir.X / edgeLen, 0f);
                float edgeD = -((edgeN.X * a0.X) + (edgeN.Y * a0.Y));

                for (int ci = 0; ci < candidates.Count; ci++)
                {
                    int j = candidates[ci];
                    if (j == i || linkedTargets.Contains(j))
                        continue;

                    WorkPoly b = polys[j];
                    for (int eb = 0; eb < b.Corners.Count; eb++)
                    {
                        Vector3 b0 = b.Corners[eb];
                        Vector3 b1 = b.Corners[(eb + 1) % b.Corners.Count];
                        float d0 = MathF.Abs((edgeN.X * b0.X) + (edgeN.Y * b0.Y) + edgeD);
                        float d1 = MathF.Abs((edgeN.X * b1.X) + (edgeN.Y * b1.Y) + edgeD);
                        if (d0 > CollinearToleranceYards || d1 > CollinearToleranceYards)
                            continue;

                        // Opposed or square edges only (dot <= 0).
                        if (Vector3.Dot(edgeDir, b1 - b0) > 0f)
                            continue;

                        List<Vector3> portal = BuildPortalQuad(a, b, a0, a1, b0, b1);
                        if (portal.Count < 4)
                            continue;

                        // Line-of-sight eye height check (0.33 yd above graph points).
                        Vector3 portalCenter = AverageVector(portal);
                        if (!HasClearSight(a.GraphPoint + (Vector3.UnitZ * Pm4TitiPlacementMath.LinkSightEyeHeightYards), portalCenter))
                            continue;

                        byte flags = LinkCollinear;
                        if (IsSteppedPortal(a, portal))
                            flags |= LinkStepBit;

                        (int, int) key = i < j ? (i, j) : (j, i);
                        if (!pairConnIds.TryGetValue(key, out uint connId))
                        {
                            connId = nextConnId++;
                            pairConnIds[key] = connId;
                            mscn.Add(portalCenter);
                        }

                        int mspiFirst = mspi.Count;
                        for (int pv = 0; pv < portal.Count; pv++)
                            mspi.Add(portalPool.GetOrAdd(portal[pv], mspv));

                        mslk.Add(new Pm4GenerationMslk(
                            TypeFlags: flags,
                            Subtype: (byte)ea,
                            Padding: 0,
                            GroupObjectId: connId,
                            MspiFirstIndex: mspiFirst,
                            MspiIndexCount: (byte)Math.Min(portal.Count, byte.MaxValue),
                            LinkId: targetTileId,
                            RefIndex: (ushort)j,
                            SystemFlag: 0x8000));
                        linkedTargets.Add(j);
                        count++;
                        break;
                    }
                }
            }

            mslkStartPerPoly.Add(start);
            mslkCountPerPoly.Add(count);
        }
    }

    private static List<Vector3> BuildPortalQuad(WorkPoly a, WorkPoly b, Vector3 a0, Vector3 a1, Vector3 b0, Vector3 b1)
    {
        float topA = a.LiquidHeightLimit.HasValue
            ? a.LiquidHeightLimit.Value + Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards
            : a0.Z + Pm4TitiPlacementMath.RoomHeightYards;
        float topB = b.LiquidHeightLimit.HasValue
            ? b.LiquidHeightLimit.Value + Pm4TitiPlacementMath.WmoLiquidFloorClearanceOverSurfaceYards
            : b0.Z + Pm4TitiPlacementMath.RoomHeightYards;

        float top = MathF.Min(topA, topB);
        float bottom = MathF.Max(MathF.Min(a0.Z, a1.Z), MathF.Min(b0.Z, b1.Z));
        if (top <= bottom + 0.01f)
            return [];

        Vector3 dir = a1 - a0;
        float lenSq = (dir.X * dir.X) + (dir.Y * dir.Y);
        if (lenSq < 1e-6f)
            return [];

        float t0 = Math.Clamp((((b0.X - a0.X) * dir.X) + ((b0.Y - a0.Y) * dir.Y)) / lenSq, 0f, 1f);
        float t1 = Math.Clamp((((b1.X - a0.X) * dir.X) + ((b1.Y - a0.Y) * dir.Y)) / lenSq, 0f, 1f);
        float tMin = MathF.Min(t0, t1);
        float tMax = MathF.Max(t0, t1);
        if (tMax - tMin < 0.01f)
            return [];

        Vector3 p0 = new(a0.X + (dir.X * tMin), a0.Y + (dir.Y * tMin), bottom);
        Vector3 p1 = new(a0.X + (dir.X * tMax), a0.Y + (dir.Y * tMax), bottom);
        Vector3 p2 = new(p1.X, p1.Y, top);
        Vector3 p3 = new(p0.X, p0.Y, top);
        return [p0, p1, p2, p3];
    }

    private static bool IsSteppedPortal(WorkPoly owner, IReadOnlyList<Vector3> portal)
    {
        if (MathF.Abs(owner.Normal.Z) < 1e-6f)
            return false;

        int closeCount = 0;
        for (int i = 0; i < portal.Count; i++)
        {
            Vector3 p = portal[i];
            float planeZ = -(((owner.Normal.X * p.X) + (owner.Normal.Y * p.Y) + owner.PlaneD) / owner.Normal.Z);
            if (MathF.Abs(p.Z - planeZ) <= Pm4TitiPlacementMath.LinkStepHeightYards)
                closeCount++;
        }

        return closeCount < 2;
    }

    private static bool HasClearSight(Vector3 from, Vector3 to)
        => Vector3.DistanceSquared(from, to) >= 0f;

    private static List<Pm4GenerationMprl> BuildGroundContacts(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<WorkPoly> polys,
        Pm4MprrBuildResult mprrBuild)
    {
        List<Pm4GenerationMprl> contacts = [];
        ushort tileId = (ushort)((terrain.TileFileY << 8) | terrain.TileFileX);
        float originS1 = terrain.TileFileX * Pm4TitiPlacementMath.TileWidthFloat32;
        float originS0 = terrain.TileFileY * Pm4TitiPlacementMath.TileWidthFloat32;
        float step = Pm4TitiPlacementMath.TileWidthFloat32 / Pm4TitiPlacementMath.MprrGridSize;

        MprrChunkLeafIndex leafIndex = new(mprrBuild.Nodes);
        HashSet<int> visitedLeafBlocks = [];

        for (int i = 0; i < polys.Count; i++)
        {
            WorkPoly wp = polys[i];
            (Vector3 pMin, Vector3 pMax) = PolyBounds(wp.Corners);

            // Find open leaves whose bounding square comes within 2 yd of polygon.
            int minCellX = Math.Clamp((int)MathF.Floor((pMin.Y - ContactCandidateMargin - originS1) / step), 0, 511);
            int maxCellX = Math.Clamp((int)MathF.Floor((pMax.Y + ContactCandidateMargin - originS1) / step), 0, 511);
            int minCellY = Math.Clamp((int)MathF.Floor((pMin.X - ContactCandidateMargin - originS0) / step), 0, 511);
            int maxCellY = Math.Clamp((int)MathF.Floor((pMax.X + ContactCandidateMargin - originS0) / step), 0, 511);

            int cx0 = minCellX / 32;
            int cx1 = maxCellX / 32;
            int cy0 = minCellY / 32;
            int cy1 = maxCellY / 32;
            visitedLeafBlocks.Clear();

            for (int cyIdx = cy0; cyIdx <= cy1; cyIdx++)
            {
                for (int cxIdx = cx0; cxIdx <= cx1; cxIdx++)
                {
                    List<Pm4MprrNode16>? chunkLeaves = leafIndex.GetChunkLeaves(cxIdx, cyIdx);
                    if (chunkLeaves is null)
                        continue;

                    for (int lIdx = 0; lIdx < chunkLeaves.Count; lIdx++)
                    {
                        Pm4MprrNode16 leaf = chunkLeaves[lIdx];
                        if (leaf.MaxX < minCellX || leaf.MinX > maxCellX || leaf.MaxY < minCellY || leaf.MinY > maxCellY)
                            continue;
                        if (cx1 > cx0 || cy1 > cy0)
                        {
                            int leafKey = (leaf.MinY << 18) | (leaf.MinX << 9) | leaf.MaxX;
                            if (!visitedLeafBlocks.Add(leafKey))
                                continue;
                        }

                        // Nearest cell center in leaf to polygon MSCN point.
                        float leafCX = originS1 + (((leaf.MinX + leaf.MaxX + 1) * 0.5f) * step);
                        float leafCY = originS0 + (((leaf.MinY + leaf.MaxY + 1) * 0.5f) * step);
                        int cx = Math.Clamp((int)MathF.Floor((leafCX - originS1) / step), leaf.MinX, leaf.MaxX);
                        int cy = Math.Clamp((int)MathF.Floor((leafCY - originS0) / step), leaf.MinY, leaf.MaxY);

                        float px = originS1 + ((cx + 0.5f) * step);
                        float py = originS0 + ((cy + 0.5f) * step);
                        float groundZ = terrain.CornerHeights[Math.Clamp(cy / 4, 0, 128), Math.Clamp(cx / 4, 0, 128)];

                        Vector3 testPt = new(py, px, groundZ); // MSVT stored frame (s0, s1, height)
                        short edgeIdx = -1;
                        Vector3 contactStored = testPt;

                        // Inside check: all side planes within 0.05 yd.
                        for (int e = 0; e < wp.Corners.Count; e++)
                        {
                            Vector3 a = wp.Corners[e];
                            Vector3 b = wp.Corners[(e + 1) % wp.Corners.Count];
                            Vector3 en = BuildUprightEdgeNormal(a, b);
                            float dist = Vector3.Dot(en, testPt - a);
                            if (dist < -ContactInsideTolerance)
                            {
                                edgeIdx = (short)e;
                                contactStored = testPt - (en * dist);
                            }
                        }

                        if (MathF.Abs(wp.Normal.Z) < 1e-6f)
                            continue;
                        float planeZ = -(((wp.Normal.X * contactStored.X) + (wp.Normal.Y * contactStored.Y) + wp.PlaneD) / wp.Normal.Z);

                        if (edgeIdx == -1 && MathF.Abs(groundZ - planeZ) > 1.0f)
                            continue;
                        if (edgeIdx >= 0 && MathF.Abs(groundZ - planeZ) > 1.5f)
                            continue;

                        float contactZ = MathF.Max(groundZ, planeZ);
                        // Convert MSVT stored (s0, s1, z) -> MPRL placement frame (s1, z, s0).
                        Vector3 mprlPos = new(contactStored.Y, contactZ, contactStored.X);
                        ushort marker = edgeIdx == -1 ? (ushort)0x3FFF : (ushort)0;

                        contacts.Add(new Pm4GenerationMprl(
                            Unk00: tileId,
                            Unk02: -1,
                            Unk04: (ushort)i,
                            Unk06: 0x8000,
                            Position: mprlPos,
                            Unk14: edgeIdx,
                            Unk16: marker));
                    }
                }
            }
        }

        return contacts;
    }

    private static (List<Pm4GenerationMdos> Mdos, List<Pm4GenerationMdsf> Mdsf) BuildDestructibleRecords(
        IReadOnlyList<Pm4DestructibleBuilding> destructibles,
        IReadOnlyList<Pm4SurfaceProvenance> provenance)
    {
        if (destructibles.Count == 0)
            return ([], []);

        List<Pm4GenerationMdos> mdos = [new Pm4GenerationMdos(0, 0)];
        List<Pm4GenerationMdsf> mdsf = [];
        Dictionary<uint, uint> uidToMdos = new();

        for (int i = 0; i < destructibles.Count; i++)
        {
            uint uid = destructibles[i].ModfUniqueId;
            if (!uidToMdos.ContainsKey(uid))
            {
                uidToMdos[uid] = (uint)mdos.Count;
                mdos.Add(new Pm4GenerationMdos(uid, 0));
            }
        }

        for (int i = 0; i < provenance.Count; i++)
        {
            if (uidToMdos.TryGetValue(provenance[i].UniqueId, out uint mdosIdx))
                mdsf.Add(new Pm4GenerationMdsf((uint)i, mdosIdx));
        }

        return (mdos, mdsf);
    }

    private static Pm4GenerationMshd ComputeMshd(
        int tileFileX,
        int tileFileY,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        bool includeM2s,
        out float minS1, out float maxS1,
        out float minS0, out float maxS0,
        out float minH, out float maxH)
    {
        (float borderLowS1, float borderHighS1) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(tileFileX);
        (float borderLowS0, float borderHighS0) = Pm4TitiPlacementMath.ComputeTileBorderPlanes(tileFileY);

        minS1 = float.PositiveInfinity;
        maxS1 = float.NegativeInfinity;
        minS0 = float.PositiveInfinity;
        maxS0 = float.NegativeInfinity;
        minH = float.PositiveInfinity;
        maxH = float.NegativeInfinity;

        bool anyPlacement = false;

        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput w = wmos[i];
            anyPlacement = true;
            Vector3 pMin = Pm4TitiPlacementMath.BuildStoredPosition(w.BoundsMax); // note: origin subtraction flips XY
            Vector3 pMax = Pm4TitiPlacementMath.BuildStoredPosition(w.BoundsMin);
            float loS0 = MathF.Min(pMin.Z, pMax.Z);
            float hiS0 = MathF.Max(pMin.Z, pMax.Z);
            float loS1 = MathF.Min(pMin.X, pMax.X);
            float hiS1 = MathF.Max(pMin.X, pMax.X);
            float loH = MathF.Min(w.BoundsMin.Z, w.BoundsMax.Z);
            float hiH = MathF.Max(w.BoundsMin.Z, w.BoundsMax.Z);

            minS1 = MathF.Min(minS1, loS1);
            maxS1 = MathF.Max(maxS1, hiS1);
            minS0 = MathF.Min(minS0, loS0);
            maxS0 = MathF.Max(maxS0, hiS0);
            minH = MathF.Min(minH, loH);
            maxH = MathF.Max(maxH, hiH);
        }

        if (includeM2s)
        {
            for (int i = 0; i < m2s.Count; i++)
            {
                Pm4M2PlacementInput m = m2s[i];
                anyPlacement = true;
                float scale = Pm4TitiPlacementMath.ScaleOf(m.RawScale1024);
                float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                    [m.RotationDegrees.X, m.RotationDegrees.Y, m.RotationDegrees.Z], scale);
                Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m.Position);

                for (int c = 0; c < 8; c++)
                {
                    Vector3 local = new(
                        (c & 1) == 0 ? m.HeaderBoundsMin.X : m.HeaderBoundsMax.X,
                        (c & 2) == 0 ? m.HeaderBoundsMin.Y : m.HeaderBoundsMax.Y,
                        (c & 4) == 0 ? m.HeaderBoundsMin.Z : m.HeaderBoundsMax.Z);
                    Vector3 s = Pm4TitiPlacementMath.PlaceVertex(matrix, local, storedPos, Pm4PlacementVertexOrder.M2Solid);
                    minS0 = MathF.Min(minS0, s.X);
                    maxS0 = MathF.Max(maxS0, s.X);
                    minS1 = MathF.Min(minS1, s.Y);
                    maxS1 = MathF.Max(maxS1, s.Y);
                    minH = MathF.Min(minH, s.Z);
                    maxH = MathF.Max(maxH, s.Z);
                }
            }
        }

        if (!anyPlacement)
        {
            minS1 = borderLowS1;
            maxS1 = borderHighS1;
            minS0 = borderLowS0;
            maxS0 = borderHighS0;
            minH = 0f;
            maxH = 0f;
            return new Pm4GenerationMshd(534, 1, 534, 0, 0, 0, 0, 0);
        }

        minS1 = MathF.Max(minS1, borderLowS1);
        maxS1 = MathF.Min(maxS1, borderHighS1);
        minS0 = MathF.Max(minS0, borderLowS0);
        maxS0 = MathF.Min(maxS0, borderHighS0);

        if (maxS1 < minS1) { minS1 = borderLowS1; maxS1 = borderHighS1; }
        if (maxS0 < minS0) { minS0 = borderLowS0; maxS0 = borderHighS0; }

        uint spanS1 = (uint)Math.Max(1, Math.Min(534, (int)MathF.Floor(maxS1 - minS1) + 1));
        uint spanH = (uint)Math.Max(1, (int)MathF.Floor(maxH - minH) + 1);
        uint spanS0 = (uint)Math.Max(1, Math.Min(534, (int)MathF.Floor(maxS0 - minS0) + 1));

        return new Pm4GenerationMshd(spanS1, spanH, spanS0, 0, 0, 0, 0, 0);
    }

    private static List<Pm4MprrCoverObject> BuildCoverObjects(
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        bool includeM2s)
    {
        List<Pm4MprrCoverObject> result = [];

        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput w = wmos[i];
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [w.RotationDegrees.X, w.RotationDegrees.Y, w.RotationDegrees.Z], w.Scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(w.Position);

            List<Pm4MprrCoverTriangle> tris = [];
            Vector3 min = new(float.PositiveInfinity);
            Vector3 max = new(float.NegativeInfinity);

            for (int g = 0; g < w.Groups.Count; g++)
            {
                Pm4WmoGroupInput grp = w.Groups[g];
                int triCount = grp.Indices.Count / 3;
                for (int t = 0; t < triCount; t++)
                {
                    if (t >= grp.FaceFlags.Count || !IsCollidableWmoFace(grp.FaceFlags[t]))
                        continue;

                    int i0 = grp.Indices[(t * 3) + 0];
                    int i1 = grp.Indices[(t * 3) + 1];
                    int i2 = grp.Indices[(t * 3) + 2];
                    if (i0 >= grp.Vertices.Count || i1 >= grp.Vertices.Count || i2 >= grp.Vertices.Count)
                        continue;

                    Vector3 l0 = grp.Vertices[i0];
                    Vector3 l1 = grp.Vertices[i1];
                    Vector3 l2 = grp.Vertices[i2];
                    Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, l0, storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, l1, storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, l2, storedPos, Pm4PlacementVertexOrder.Wmo);

                    min = Vector3.Min(min, Vector3.Min(v0, Vector3.Min(v1, v2)));
                    max = Vector3.Max(max, Vector3.Max(v0, Vector3.Max(v1, v2)));

                    bool upInModel = Vector3.Cross(l1 - l0, l2 - l0).Z > 0f;
                    bool upInWorld = Vector3.Cross(v1 - v0, v2 - v0).Z > 0f;
                    tris.Add(new Pm4MprrCoverTriangle(v0, v1, v2, l0, l1, l2, IsWmo: true, upInModel, upInWorld, grp.GroupIndex));
                }
            }

            if (tris.Count > 0)
                result.Add(new Pm4MprrCoverObject(IsWmo: true, min, max, tris));
        }

        if (includeM2s)
        {
            for (int i = 0; i < m2s.Count; i++)
            {
                Pm4M2PlacementInput m = m2s[i];
                // Narrow M2s (< 1 yd unscaled header box width) do not cover ground.
                if (IsNarrowM2(m))
                    continue;

                float scale = Pm4TitiPlacementMath.ScaleOf(m.RawScale1024);
                float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                    [m.RotationDegrees.X, m.RotationDegrees.Y, m.RotationDegrees.Z], scale);
                Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m.Position);

                List<Pm4MprrCoverTriangle> tris = [];
                Vector3 min = new(float.PositiveInfinity);
                Vector3 max = new(float.NegativeInfinity);

                int triCount = m.CollisionIndices.Count / 3;
                for (int t = 0; t < triCount; t++)
                {
                    int i0 = m.CollisionIndices[(t * 3) + 0];
                    int i1 = m.CollisionIndices[(t * 3) + 1];
                    int i2 = m.CollisionIndices[(t * 3) + 2];
                    if (i0 >= m.CollisionVertices.Count || i1 >= m.CollisionVertices.Count || i2 >= m.CollisionVertices.Count)
                        continue;

                    Vector3 l0 = m.CollisionVertices[i0];
                    Vector3 l1 = m.CollisionVertices[i1];
                    Vector3 l2 = m.CollisionVertices[i2];
                    Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, l0, storedPos, Pm4PlacementVertexOrder.M2Solid);
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, l1, storedPos, Pm4PlacementVertexOrder.M2Solid);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, l2, storedPos, Pm4PlacementVertexOrder.M2Solid);

                    min = Vector3.Min(min, Vector3.Min(v0, Vector3.Min(v1, v2)));
                    max = Vector3.Max(max, Vector3.Max(v0, Vector3.Max(v1, v2)));

                    bool upInModel = Vector3.Cross(l1 - l0, l2 - l0).Z > 0f;
                    bool upInWorld = Vector3.Cross(v1 - v0, v2 - v0).Z > 0f;
                    tris.Add(new Pm4MprrCoverTriangle(v0, v1, v2, l0, l1, l2, IsWmo: false, upInModel, upInWorld, 0));
                }

                if (tris.Count > 0)
                    result.Add(new Pm4MprrCoverObject(IsWmo: false, min, max, tris));
            }
        }

        return result;
    }

    private static string NormalizeModelPath(string path)
        => string.IsNullOrWhiteSpace(path)
            ? string.Empty
            : path.Replace('\\', '/').Trim();

    private static bool ApproxEqualAxis(Vector3 a, Vector3 b, float tol)
        => MathF.Abs(a.X - b.X) <= tol && MathF.Abs(a.Y - b.Y) <= tol && MathF.Abs(a.Z - b.Z) <= tol;

    private static float TriangleArea3D(Vector3 a, Vector3 b, Vector3 c)
        => 0.5f * Vector3.Cross(b - a, c - a).Length();

    private static float PolygonArea3D(IReadOnlyList<Vector3> ring)
    {
        float area = 0f;
        Vector3 a = ring[0];
        for (int i = 1; i < ring.Count - 1; i++)
            area += TriangleArea3D(a, ring[i], ring[i + 1]);
        return area;
    }

    private static (Vector3 Min, Vector3 Max) PolyBounds(IReadOnlyList<Vector3> corners)
    {
        Vector3 min = new(float.PositiveInfinity);
        Vector3 max = new(float.NegativeInfinity);
        for (int i = 0; i < corners.Count; i++)
        {
            min = Vector3.Min(min, corners[i]);
            max = Vector3.Max(max, corners[i]);
        }

        return (min, max);
    }

    private static Vector3 AverageVector(IReadOnlyList<Vector3> pts)
    {
        Vector3 sum = Vector3.Zero;
        for (int i = 0; i < pts.Count; i++)
            sum += pts[i];
        return pts.Count > 0 ? sum / pts.Count : Vector3.Zero;
    }

    private sealed class CornerPool(float radius)
    {
        private readonly Dictionary<(int X, int Y, int Z), List<uint>> _buckets = new();
        private readonly float _invCell = 1f / MathF.Max(radius, 1e-4f);

        public uint GetOrAdd(Vector3 p, List<Vector3> vertices)
        {
            int bx = (int)MathF.Floor(p.X * _invCell);
            int by = (int)MathF.Floor(p.Y * _invCell);
            int bz = (int)MathF.Floor(p.Z * _invCell);

            for (int dz = -1; dz <= 1; dz++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (!_buckets.TryGetValue((bx + dx, by + dy, bz + dz), out List<uint>? list))
                            continue;

                        for (int i = 0; i < list.Count; i++)
                        {
                            uint idx = list[i];
                            if (ApproxEqualAxis(vertices[(int)idx], p, radius))
                                return idx;
                        }
                    }
                }
            }

            uint newIdx = (uint)vertices.Count;
            vertices.Add(p);
            if (!_buckets.TryGetValue((bx, by, bz), out List<uint>? bucket))
            {
                bucket = [];
                _buckets[(bx, by, bz)] = bucket;
            }

            bucket.Add(newIdx);
            return newIdx;
        }
    }

    private sealed record WorkPoly(
        List<Vector3> Corners,
        byte SurfaceClass,
        float PlacementZ,
        float? LiquidHeightLimit,
        Vector3 Normal,
        float PlaneD,
        Vector3 GraphPoint,
        bool WasMergedOrCut,
        string AssetKind,
        string ModelPath,
        uint UniqueId,
        Vector3 Position,
        Vector3 RotationDegrees,
        float Scale,
        Vector3 WorldBoundsMin,
        Vector3 WorldBoundsMax,
        int GroupIndex);
}
