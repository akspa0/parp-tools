using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// One collision triangle prepared for MPRR object-cover queries.
/// World/stored positions use Titi's MSVT stored frame <c>(s0, s1, height)</c>;
/// local positions are in object model space (for WMO <c>inside</c> rays and upright sign checks).
/// </summary>
public readonly record struct Pm4MprrCoverTriangle(
    Vector3 V0,
    Vector3 V1,
    Vector3 V2,
    Vector3 LocalV0,
    Vector3 LocalV1,
    Vector3 LocalV2,
    bool IsWmo,
    bool FacesUpInModel,
    bool FacesUpInWorld,
    int GroupIndex);

/// <summary>
/// Placed WMO or M2 collision object prepared for MPRR object-cover queries.
/// Bounds are in Titi's MSVT stored frame <c>(s0, s1, height)</c>.
/// </summary>
public sealed record Pm4MprrCoverObject(
    bool IsWmo,
    Vector3 BoxMinStored,
    Vector3 BoxMaxStored,
    IReadOnlyList<Pm4MprrCoverTriangle> Triangles,
    IReadOnlyList<(Vector3 Min, Vector3 Max)>? GroupBoxesStored = null);

/// <summary>
/// Result of building a tile's 512x512 <c>MPRR</c> quadtree.
/// </summary>
public sealed record Pm4MprrBuildResult(
    List<Pm4MprrNode16> Nodes,
    byte[] CellTypes,
    float[] CellLiquidHeights);

/// <summary>
/// Titi-faithful 512x512 <c>MPRR</c> quadtree builder implementing:
/// <list type="bullet">
/// <item>5x5 <c>cell_ground</c> lattice per ADT cell with the 3 <c>b</c>-substitutions (<c>PM4.md#bake-ground</c>);</item>
/// <item>float32 slope test (<c>normal.Z &lt; 0.601815f</c> -&gt; <c>0x05</c> steep vs <c>0x03</c> walkable);</item>
/// <item>deep liquid (&gt; <c>1.5 yd</c>) setting bit <c>0x08</c> with quarter-yard truncation toward zero (<c>-0.25 yd -&gt; -1</c>);</item>
/// <item>hole and impassable chunk (<c>MCNK 0x02</c>) marking as <c>0x11</c> (or <c>0x19</c> under deep liquid, before WMO/M2 cover checks);</item>
/// <item>object cover queries: box-touch + 6-plane box clip (<c>0.01 yd</c> tolerance) + 1,000 yd vertical ray (<c>WmoRaySlack</c>/<c>M2RaySlack</c>), with WMO plane-crossing distance from a double-precision normal length (<c>PathTerrain.cpp:GetPlaneCrossing</c>);</item>
/// <item>steep/deep split rule for squares &gt;= 4 cells;</item>
/// <item>empty-ground 256 <c>0x11</c> root leaves;</item>
/// <item>minimal bottom-up collapse by type byte (liquid height and MPRL never prevent collapse);</item>
/// <item>256 chunk roots at indices 0..255 followed by DFS children in quadrant order <c>(0,0), (1,0), (1,1), (0,1)</c>.</item>
/// </list>
/// <para>
/// Leaf type bytes are <c>PATHCELL_FLAGS</c> bitfields (Titi's 2027-01-01 upstream delta,
/// <c>PM4.md#cell-flags</c>), distinct from <c>PATHSURFACE_FLAGS</c> on MSUR: <c>0x01</c> every cell
/// (0 marks an inner node), <c>0x02</c> walkable, <c>0x04</c> steep, <c>0x08</c> deep liquid (then
/// neither 0x02 nor 0x04), <c>0x10</c> closed (WMO, hole, impassable chunk, or M2 on dry ground),
/// <c>0x20</c> with 0x08 alone = M2 obstacle in water where the cell stays open. Holes and
/// impassable chunks under deep liquid are <c>0x19</c> (0x08 + 0x10), not <c>0x11</c> or <c>0x29</c>.
/// </para>
/// </summary>
public static class Pm4MprrQuadtreeBuilder
{
    public const int GridSize = Pm4TitiPlacementMath.MprrGridSize; // 512
    public const int ChunkCountPerSide = Pm4TerrainTileInput.ChunksPerSide; // 16
    public const int ChunkCellSize = GridSize / ChunkCountPerSide; // 32
    public const int AdtCellsPerSide = Pm4TerrainTileInput.CellsPerTileSide; // 128
    public const int MprrCellsPerAdtCell = GridSize / AdtCellsPerSide; // 4

    /// <summary><c>PATHCELL_FLAGS</c> bit 0: set on every leaf cell; 0 tells an inner quadtree node.</summary>
    public const byte PathCellFlagEveryCell = 0x01;

    /// <summary><c>PATHCELL_FLAGS</c> bit 1: walkable ground (mutually exclusive with steep and deep liquid).</summary>
    public const byte PathCellFlagWalkable = 0x02;

    /// <summary><c>PATHCELL_FLAGS</c> bit 2: steep ground (mutually exclusive with walkable and deep liquid).</summary>
    public const byte PathCellFlagSteep = 0x04;

    /// <summary><c>PATHCELL_FLAGS</c> bit 3: deep liquid (> 1.5 yd); then neither 0x02 nor 0x04, whatever the slope.</summary>
    public const byte PathCellFlagDeepLiquid = 0x08;

    /// <summary>
    /// <c>PATHCELL_FLAGS</c> bit 4: closed, no way over the ground (under a WMO, in a hole or
    /// impassable chunk, or under an M2 on dry ground). Not "a WMO": closed cells are excluded
    /// from the contact search.
    /// </summary>
    public const byte PathCellFlagClosed = 0x10;

    /// <summary>
    /// <c>PATHCELL_FLAGS</c> bit 5: with <see cref="PathCellFlagDeepLiquid"/> alone, an M2 object
    /// in the water; the cell stays open (the open counterpart of <see cref="PathCellFlagClosed"/>).
    /// </summary>
    public const byte PathCellFlagWaterObstacle = 0x20;

    /// <summary>0x03 = every cell + walkable (legacy alias, source-compatible).</summary>
    public const byte TypeWalkable = PathCellFlagEveryCell | PathCellFlagWalkable;

    /// <summary>0x05 = every cell + steep (legacy alias, source-compatible).</summary>
    public const byte TypeSteep = PathCellFlagEveryCell | PathCellFlagSteep;

    /// <summary>0x09 = every cell + deep liquid (legacy alias, source-compatible).</summary>
    public const byte TypeDeepLiquid = PathCellFlagEveryCell | PathCellFlagDeepLiquid;

    /// <summary>0x11 = every cell + closed (legacy alias, source-compatible).</summary>
    public const byte TypeCovered = PathCellFlagEveryCell | PathCellFlagClosed;

    /// <summary>
    /// 0x19 = every cell + deep liquid + closed: WMO cover, hole or impassable chunk under deep
    /// liquid (legacy alias, source-compatible). Holes under deep liquid are 0x19, not 0x29.
    /// </summary>
    public const byte TypeDeepLiquidWmoCover = PathCellFlagEveryCell | PathCellFlagDeepLiquid | PathCellFlagClosed;

    /// <summary>
    /// 0x29 = every cell + deep liquid + water obstacle: an M2 in the water, cell stays open
    /// (legacy alias, source-compatible).
    /// </summary>
    public const byte TypeDeepLiquidM2Cover = PathCellFlagEveryCell | PathCellFlagDeepLiquid | PathCellFlagWaterObstacle;

    /// <summary>
    /// Describes an <c>MPRR</c> leaf type byte in terms of Titi's 2027-01-01
    /// <c>PATHCELL_FLAGS</c> bits. Only six leaf values occur in the 616-file corpus; 0x00 marks
    /// an inner quadtree node.
    /// </summary>
    public static string DescribePathCellFlags(byte flags) => flags switch
    {
        0x00 => "0x00 inner node (PATHCELL_FLAGS 0x01 clear)",
        TypeWalkable => "0x03 walkable (0x01 every cell | 0x02 walkable)",
        TypeSteep => "0x05 steep (0x01 every cell | 0x04 steep)",
        TypeDeepLiquid => "0x09 deep liquid (0x01 every cell | 0x08 deep liquid)",
        TypeCovered => "0x11 closed (0x01 every cell | 0x10 closed: WMO, hole, impassable chunk, or M2 on dry ground)",
        TypeDeepLiquidWmoCover => "0x19 deep liquid + closed (0x01 every cell | 0x08 deep liquid | 0x10 closed: WMO, hole, or impassable chunk)",
        TypeDeepLiquidM2Cover => "0x29 deep liquid + water obstacle (0x01 every cell | 0x08 deep liquid | 0x20 M2 in water, cell stays open)",
        _ => $"0x{flags:X2} unclassified PATHCELL_FLAGS",
    };

    private const byte McnkFlagImpassable = 0x02;
    private const float ClipTolerance = 0.01f;
    private const float M2MinHeightAboveBottom = 0.1f;
    private const int SpatialGridBins = 64;
    private const int SpatialGridMinTriangles = 32;

    /// <summary>
    /// Builds the 512x512 <c>MPRR</c> quadtree for <paramref name="terrain"/> and optional placed cover objects.
    /// </summary>
    public static Pm4MprrBuildResult Build(
        Pm4TerrainTileInput terrain,
        IReadOnlyList<Pm4MprrCoverObject>? coverObjects = null,
        float walkableNormalZ = Pm4TitiPlacementMath.WalkableNormalZ)
    {
        ArgumentNullException.ThrowIfNull(terrain);

        byte[] cellTypes = new byte[GridSize * GridSize];
        float[] cellLiquidHeights = new float[GridSize * GridSize];
        Array.Fill(cellLiquidHeights, float.NaN);

        // No-ground tile: emit 256 0x11 root leaves (32x32 each).
        if (!terrain.HasAnyGround)
        {
            Array.Fill(cellTypes, TypeCovered);
            List<Pm4MprrNode16> emptyNodes = new(ChunkCountPerSide * ChunkCountPerSide);
            for (int cy = 0; cy < ChunkCountPerSide; cy++)
            {
                for (int cx = 0; cx < ChunkCountPerSide; cx++)
                {
                    ushort minX = (ushort)(cx * ChunkCellSize);
                    ushort minY = (ushort)(cy * ChunkCellSize);
                    emptyNodes.Add(Pm4MprrNode16.Leaf(
                        firstMprl: 0,
                        mprlCount: 0,
                        type: TypeCovered,
                        liquidQuarterYards: Pm4MprrNode16.DryLiquidSentinel,
                        minX: minX,
                        minY: minY,
                        maxX: (ushort)(minX + ChunkCellSize - 1),
                        maxY: (ushort)(minY + ChunkCellSize - 1)));
                }
            }

            return new Pm4MprrBuildResult(emptyNodes, cellTypes, cellLiquidHeights);
        }

        // Precompute 512x512 cell ground heights using Titi's 5x5 lattice with 3 b-substitutions.
        float[] cellGround = new float[GridSize * GridSize];
        bool[] cellIsHoleOrImpassable = new bool[GridSize * GridSize];
        bool[] cellIsDeepLiquid = new bool[GridSize * GridSize];
        bool[] adtCellSteep2x2 = new bool[AdtCellsPerSide * 2 * AdtCellsPerSide * 2]; // 256x256 2x2 squares

        float tileOriginX = terrain.TileFileX * Pm4TitiPlacementMath.TileWidthFloat32; // s1 / MPRL.X
        float tileOriginY = terrain.TileFileY * Pm4TitiPlacementMath.TileWidthFloat32; // s0 / MPRL.Z
        float adtCellStep = Pm4TitiPlacementMath.TileWidthFloat32 / AdtCellsPerSide;
        float mprrCellStep = Pm4TitiPlacementMath.TileWidthFloat32 / GridSize;

        Span<float> cornerLiquidHeights = stackalloc float[4];
        Span<bool> cornerLiquidWet = stackalloc bool[4];

        for (int ay = 0; ay < AdtCellsPerSide; ay++)
        {
            int chunkY = ay / Pm4TerrainTileInput.CellsPerChunkSide;
            int localY = ay % Pm4TerrainTileInput.CellsPerChunkSide;

            for (int ax = 0; ax < AdtCellsPerSide; ax++)
            {
                int chunkX = ax / Pm4TerrainTileInput.CellsPerChunkSide;
                int localX = ax % Pm4TerrainTileInput.CellsPerChunkSide;
                int chunkIdx = (chunkY * ChunkCountPerSide) + chunkX;

                bool hasGround = terrain.ChunkHasGround(chunkX, chunkY);
                bool impassable = (terrain.ChunkFlags[chunkIdx] & McnkFlagImpassable) != 0;
                int holeBit = ((localY / 2) * 4) + (localX / 2);
                bool isHole = (terrain.ChunkHoles[chunkIdx] & (1 << holeBit)) != 0;

                float a = terrain.CornerHeights[ay, ax];
                float b = terrain.CornerHeights[ay, ax + 1];
                float c = terrain.CornerHeights[ay + 1, ax];
                float d = terrain.CornerHeights[ay + 1, ax + 1];
                float m = terrain.InnerHeights[ay, ax];

                // Compute Titi's 5x5 lattice points (with the 3 b-substitutions).
                float p00 = a;
                float p02 = (a + b) * 0.5f;
                float p04 = b;
                float p11 = (a + m) * 0.5f;
                float p13 = (b + m) * 0.5f;
                float p20 = (b + c) * 0.5f; // substitution: b for a
                float p22 = m;
                float p24 = (b + d) * 0.5f;
                float p31 = (b + m) * 0.5f; // substitution: b for c
                float p33 = (d + m) * 0.5f;
                float p40 = c;
                float p42 = (b + d) * 0.5f; // substitution: b for c
                float p44 = d;

                // Titi PATHCHUNKLIQUIDS (PM4.md#liquid-height): 9x9 vertex wetness per chunk.
                // A vertex (vy, vx) has liquid when its own cell (vy, vx) has liquid; for the
                // layer's last row/column the last cell there counts (clamped to 127).
                // An ADT cell is wet when ANY of its 4 corner vertices has liquid, and its height
                // is the mean of those wet vertices (extending water one cell up and left).
                int lastCell = AdtCellsPerSide - 1;
                int vy1 = Math.Min(ay + 1, lastCell);
                int vx1 = Math.Min(ax + 1, lastCell);

                cornerLiquidHeights[0] = terrain.LiquidHeights[ay, ax];
                cornerLiquidHeights[1] = terrain.LiquidHeights[ay, ax + 1];
                cornerLiquidHeights[2] = terrain.LiquidHeights[ay + 1, ax];
                cornerLiquidHeights[3] = terrain.LiquidHeights[ay + 1, ax + 1];

                cornerLiquidWet[0] = terrain.LiquidWet[ay, ax];
                cornerLiquidWet[1] = terrain.LiquidWet[ay, vx1];
                cornerLiquidWet[2] = terrain.LiquidWet[vy1, ax];
                cornerLiquidWet[3] = terrain.LiquidWet[vy1, vx1];

                float cellLiq = Pm4TitiPlacementMath.ComputeCellLiquidHeight(cornerLiquidHeights, cornerLiquidWet);

                // 4 triangle normal Z values for float32 slope test (from stored tile origin + offset).
                float x0 = tileOriginX + (ax * adtCellStep);
                float x1 = tileOriginX + ((ax + 1) * adtCellStep);
                float xm = tileOriginX + ((ax + 0.5f) * adtCellStep);
                float y0 = tileOriginY + (ay * adtCellStep);
                float y1 = tileOriginY + ((ay + 1) * adtCellStep);
                float ym = tileOriginY + ((ay + 0.5f) * adtCellStep);

                Vector3 va = new(x0, y0, a);
                Vector3 vb = new(x1, y0, b);
                Vector3 vc = new(x0, y1, c);
                Vector3 vd = new(x1, y1, d);
                Vector3 vm = new(xm, ym, m);

                float nzNorth = TriangleNormalZ(va, vm, vb);
                float nzEast = TriangleNormalZ(vb, vm, vd);
                float nzSouth = TriangleNormalZ(vd, vm, vc);
                float nzWest = TriangleNormalZ(vc, vm, va);

                // 4 2x2 squares inside this ADT cell (each holds parts of the two triangles at its corner).
                adtCellSteep2x2[((ay * 2) * 256) + (ax * 2)] = MathF.Min(nzNorth, nzWest) < walkableNormalZ;
                adtCellSteep2x2[((ay * 2) * 256) + (ax * 2) + 1] = MathF.Min(nzNorth, nzEast) < walkableNormalZ;
                adtCellSteep2x2[(((ay * 2) + 1) * 256) + (ax * 2)] = MathF.Min(nzSouth, nzWest) < walkableNormalZ;
                adtCellSteep2x2[(((ay * 2) + 1) * 256) + (ax * 2) + 1] = MathF.Min(nzSouth, nzEast) < walkableNormalZ;

                for (int r = 0; r < 4; r++)
                {
                    int gy = (ay * 4) + r;
                    for (int col = 0; col < 4; col++)
                    {
                        int gx = (ax * 4) + col;
                        int idx = (gy * GridSize) + gx;

                        float g = EvaluateLatticeGround(
                            r, col,
                            p00, p02, p04,
                            p11, p13,
                            p20, p22, p24,
                            p31, p33,
                            p40, p42, p44);

                        cellGround[idx] = g;
                        cellLiquidHeights[idx] = cellLiq;

                        bool holeOrBlocked = !hasGround || impassable || isHole;
                        cellIsHoleOrImpassable[idx] = holeOrBlocked;
                        cellIsDeepLiquid[idx] = !float.IsNaN(cellLiq)
                            && (cellLiq - g) > Pm4TitiPlacementMath.WmoLiquidFloorMinDepthYards;
                    }
                }
            }
        }

        // Convert cover objects into MPRR square frame (x = s1, y = s0, z = height) with tile-footprint
        // culling and per-object 64x64 CSR 2D spatial grids for fast, bit-identical queries.
        float tileWidth = Pm4TitiPlacementMath.TileWidthFloat32;
        float tilePad = MathF.Max(ClipTolerance, Pm4TitiPlacementMath.WmoRaySlack) + 1e-4f;
        List<CoverObjFrame> preparedCover = PrepareCoverObjects(
            coverObjects, tileOriginX, tileOriginY, tileWidth, tilePad, out int maxTriCount);
        int[] visitStamp = maxTriCount > 0 ? new int[maxTriCount] : [];
        int stampToken = 0;
        List<CoverObjFrame> chunkCover = preparedCover.Count > 0 ? new(preparedCover.Count) : [];

        // Classify each chunk top-down using Titi's quadtree cover & steep/deep split rules.
        for (int chunkY = 0; chunkY < ChunkCountPerSide; chunkY++)
        {
            float chunkMinY = tileOriginY + ((chunkY * ChunkCellSize) * mprrCellStep) - tilePad;
            float chunkMaxY = tileOriginY + (((chunkY + 1) * ChunkCellSize) * mprrCellStep) + tilePad;
            for (int chunkX = 0; chunkX < ChunkCountPerSide; chunkX++)
            {
                if (!terrain.ChunkHasGround(chunkX, chunkY))
                {
                    FillSquareType(cellTypes, chunkX * ChunkCellSize, chunkY * ChunkCellSize, ChunkCellSize, TypeCovered);
                    continue;
                }

                chunkCover.Clear();
                if (preparedCover.Count > 0)
                {
                    float chunkMinX = tileOriginX + ((chunkX * ChunkCellSize) * mprrCellStep) - tilePad;
                    float chunkMaxX = tileOriginX + (((chunkX + 1) * ChunkCellSize) * mprrCellStep) + tilePad;
                    for (int i = 0; i < preparedCover.Count; i++)
                    {
                        CoverObjFrame obj = preparedCover[i];
                        if (obj.MaxX >= chunkMinX && obj.MinX <= chunkMaxX
                            && obj.MaxY >= chunkMinY && obj.MinY <= chunkMaxY)
                        {
                            chunkCover.Add(obj);
                        }
                    }
                }

                ClassifySquare(
                    chunkX * ChunkCellSize,
                    chunkY * ChunkCellSize,
                    ChunkCellSize,
                    tileOriginX,
                    tileOriginY,
                    mprrCellStep,
                    cellGround,
                    cellIsHoleOrImpassable,
                    cellIsDeepLiquid,
                    adtCellSteep2x2,
                    chunkCover,
                    visitStamp,
                    ref stampToken,
                    cellTypes);
            }
        }

        // Build minimal bottom-up quadtree nodes: 256 roots first (indices 0..255), then DFS children.
        BuildNode?[] chunkTrees = new BuildNode?[ChunkCountPerSide * ChunkCountPerSide];
        for (int chunkY = 0; chunkY < ChunkCountPerSide; chunkY++)
        {
            for (int chunkX = 0; chunkX < ChunkCountPerSide; chunkX++)
            {
                chunkTrees[(chunkY * ChunkCountPerSide) + chunkX] = BuildMinimalTree(
                    chunkX * ChunkCellSize,
                    chunkY * ChunkCellSize,
                    ChunkCellSize,
                    cellTypes,
                    cellLiquidHeights);
            }
        }

        List<Pm4MprrNode16> nodes = new(chunkTrees.Length * 4);
        // Reserve indices 0..255 for chunk roots.
        for (int i = 0; i < chunkTrees.Length; i++)
            nodes.Add(default);

        // Emit DFS children in counterclockwise quadrant order (0,0), (1,0), (1,1), (0,1).
        for (int i = 0; i < chunkTrees.Length; i++)
        {
            BuildNode root = chunkTrees[i]!;
            nodes[i] = EmitNode(root, nodes);
        }

        return new Pm4MprrBuildResult(nodes, cellTypes, cellLiquidHeights);
    }

    /// <summary>
    /// Buckets <paramref name="contacts"/> to their owning DFS leaves in <paramref name="nodes"/>,
    /// returns the contacts ordered in DFS leaf order, and stamps each leaf's
    /// <c>(firstMprlIndex, mprlCount)</c>.
    /// </summary>
    public static (List<Pm4MprrNode16> Nodes, List<Pm4GenerationMprl> OrderedContacts) AttachMprlRanges(
        IReadOnlyList<Pm4MprrNode16> nodes,
        IReadOnlyList<Pm4GenerationMprl> contacts,
        int tileFileX,
        int tileFileY)
    {
        ArgumentNullException.ThrowIfNull(nodes);
        ArgumentNullException.ThrowIfNull(contacts);

        List<Pm4MprrNode16> updated = [.. nodes];
        if (updated.Count < ChunkCountPerSide * ChunkCountPerSide)
            return (updated, [.. contacts]);

        Dictionary<int, List<Pm4GenerationMprl>> byLeafNode = new();
        for (int i = 0; i < contacts.Count; i++)
        {
            Pm4GenerationMprl c = contacts[i];
            (int cx, int cy) = Pm4TitiPlacementMath.MprrCellFromPlacementPoint(c.Position, tileFileX, tileFileY);
            cx = Math.Clamp(cx, 0, GridSize - 1);
            cy = Math.Clamp(cy, 0, GridSize - 1);
            int leafIdx = FindLeafNodeIndex(updated, cx, cy);
            if (leafIdx < 0)
                continue;

            if (!byLeafNode.TryGetValue(leafIdx, out List<Pm4GenerationMprl>? list))
            {
                list = [];
                byLeafNode[leafIdx] = list;
            }

            list.Add(c);
        }

        List<Pm4GenerationMprl> ordered = new(contacts.Count);
        for (int rootIdx = 0; rootIdx < ChunkCountPerSide * ChunkCountPerSide; rootIdx++)
            AttachDfs(rootIdx, updated, byLeafNode, ordered);

        return (updated, ordered);
    }

    private static void AttachDfs(
        int nodeIdx,
        List<Pm4MprrNode16> nodes,
        Dictionary<int, List<Pm4GenerationMprl>> byLeafNode,
        List<Pm4GenerationMprl> ordered)
    {
        Pm4MprrNode16 node = nodes[nodeIdx];
        if (node.IsLeaf)
        {
            ushort first = (ushort)Math.Min(ordered.Count, ushort.MaxValue);
            byte count = 0;
            if (byLeafNode.TryGetValue(nodeIdx, out List<Pm4GenerationMprl>? bucket) && bucket.Count > 0)
            {
                count = (byte)Math.Min(bucket.Count, byte.MaxValue);
                ordered.AddRange(bucket);
            }

            nodes[nodeIdx] = node.WithMprlRange(first, count);
            return;
        }

        AttachDfs((int)node.Child0, nodes, byLeafNode, ordered);
        AttachDfs((int)node.Child1, nodes, byLeafNode, ordered);
        AttachDfs((int)node.Child2, nodes, byLeafNode, ordered);
        AttachDfs((int)node.Child3, nodes, byLeafNode, ordered);
    }

    private static int FindLeafNodeIndex(IReadOnlyList<Pm4MprrNode16> nodes, int cellX, int cellY)
    {
        int chunkX = cellX / ChunkCellSize;
        int chunkY = cellY / ChunkCellSize;
        int idx = (chunkY * ChunkCountPerSide) + chunkX;
        int ox = chunkX * ChunkCellSize;
        int oy = chunkY * ChunkCellSize;
        int size = ChunkCellSize;

        while (idx >= 0 && idx < nodes.Count)
        {
            Pm4MprrNode16 n = nodes[idx];
            if (n.IsLeaf)
                return idx;

            int half = size / 2;
            bool right = cellX >= ox + half;
            bool bottom = cellY >= oy + half;
            if (right) ox += half;
            if (bottom) oy += half;
            size = half;

            // Quadrant order: (0,0)=Child0, (1,0)=Child1, (1,1)=Child2, (0,1)=Child3.
            idx = (right, bottom) switch
            {
                (false, false) => (int)n.Child0,
                (true, false) => (int)n.Child1,
                (true, true) => (int)n.Child2,
                _ => (int)n.Child3,
            };
        }

        return -1;
    }

    private static float EvaluateLatticeGround(
        int r,
        int col,
        float p00, float p02, float p04,
        float p11, float p13,
        float p20, float p22, float p24,
        float p31, float p33,
        float p40, float p42, float p44)
    {
        static float Get(
            int rr, int cc,
            float q00, float q02, float q04,
            float q11, float q13,
            float q20, float q22, float q24,
            float q31, float q33,
            float q40, float q42, float q44)
            => (rr, cc) switch
            {
                (0, 0) => q00,
                (0, 2) => q02,
                (0, 4) => q04,
                (1, 1) => q11,
                (1, 3) => q13,
                (2, 0) => q20,
                (2, 2) => q22,
                (2, 4) => q24,
                (3, 1) => q31,
                (3, 3) => q33,
                (4, 0) => q40,
                (4, 2) => q42,
                (4, 4) => q44,
                _ => 0f,
            };

        if (((r + col) & 1) == 0)
        {
            float g0 = Get(r, col, p00, p02, p04, p11, p13, p20, p22, p24, p31, p33, p40, p42, p44);
            float g1 = Get(r + 1, col + 1, p00, p02, p04, p11, p13, p20, p22, p24, p31, p33, p40, p42, p44);
            return (g0 + g1) * 0.5f;
        }
        else
        {
            float g0 = Get(r, col + 1, p00, p02, p04, p11, p13, p20, p22, p24, p31, p33, p40, p42, p44);
            float g1 = Get(r + 1, col, p00, p02, p04, p11, p13, p20, p22, p24, p31, p33, p40, p42, p44);
            return (g0 + g1) * 0.5f;
        }
    }

    private static float TriangleNormalZ(Vector3 a, Vector3 b, Vector3 c)
    {
        Vector3 cross = Vector3.Cross(b - a, c - a);
        float lenSq = ((cross.X * cross.X) + (cross.Y * cross.Y)) + (cross.Z * cross.Z);
        if (lenSq <= 1e-12f)
            return 1f;
        return MathF.Abs(cross.Z) / MathF.Sqrt(lenSq);
    }

    private static void ClassifySquare(
        int minX,
        int minY,
        int size,
        float tileOriginX,
        float tileOriginY,
        float mprrCellStep,
        float[] cellGround,
        bool[] cellIsHoleOrImpassable,
        bool[] cellIsDeepLiquid,
        bool[] adtCellSteep2x2,
        IReadOnlyList<CoverObjFrame> coverObjects,
        int[] visitStamp,
        ref int stampToken,
        byte[] cellTypes)
    {
        bool anyHole = false;
        bool allHole = true;
        bool anyDeep = false;
        bool allDeep = true;
        bool anySteep = false;
        float lowG = float.PositiveInfinity;
        float highG = float.NegativeInfinity;

        for (int y = minY; y < minY + size; y++)
        {
            for (int x = minX; x < minX + size; x++)
            {
                int idx = (y * GridSize) + x;
                float g = cellGround[idx];
                if (g < lowG) lowG = g;
                if (g > highG) highG = g;

                if (cellIsHoleOrImpassable[idx]) anyHole = true;
                else allHole = false;

                if (cellIsDeepLiquid[idx]) anyDeep = true;
                else allDeep = false;

                if (adtCellSteep2x2[((y / 2) * 256) + (x / 2)])
                    anySteep = true;
            }
        }

        // Box bounds in MPRR square frame (x = s1, y = s0, z = height).
        float boxMinX = tileOriginX + (minX * mprrCellStep);
        float boxMaxX = tileOriginX + ((minX + size) * mprrCellStep);
        float boxMinY = tileOriginY + (minY * mprrCellStep);
        float boxMaxY = tileOriginY + ((minY + size) * mprrCellStep);
        float boxMinZ = lowG;
        float boxMaxZ = highG + Pm4TitiPlacementMath.RoomHeightYards;

        float centerX = (boxMinX + boxMaxX) * 0.5f;
        float centerY = (boxMinY + boxMaxY) * 0.5f;

        bool wmoNear = false;
        bool m2Near = false;
        bool wmoInside = false;
        bool m2Inside = false;

        if (coverObjects.Count > 0)
        {
            float rayMaxZ = lowG + Pm4TitiPlacementMath.CoverRayLengthYards;
            for (int i = 0; i < coverObjects.Count; i++)
            {
                CoverObjFrame obj = coverObjects[i];
                bool nearBox = BoxesTouch(boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, obj.MinX, obj.MinY, obj.MinZ, obj.MaxX, obj.MaxY, obj.MaxZ);
                bool rayBox = centerX >= obj.MinX && centerX <= obj.MaxX
                    && centerY >= obj.MinY && centerY <= obj.MaxY
                    && obj.MaxZ >= lowG && obj.MinZ <= rayMaxZ;
                if (!nearBox && !rayBox)
                    continue;

                if (obj.IsWmo)
                {
                    if (nearBox && !wmoNear && AnyTriangleNear(obj, boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, isM2: false, visitStamp, ref stampToken))
                        wmoNear = true;
                    if (rayBox && !wmoInside && RayCoversSquare(obj, centerX, centerY, lowG))
                        wmoInside = true;
                }
                else
                {
                    if (nearBox && !m2Near && AnyTriangleNear(obj, boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, isM2: true, visitStamp, ref stampToken))
                        m2Near = true;
                    if (rayBox && !m2Inside && RayCoversSquare(obj, centerX, centerY, lowG))
                        m2Inside = true;
                }

                if (wmoNear && wmoInside && m2Near && m2Inside)
                    break;
            }
        }

        if (size == 1)
        {
            bool hole = cellIsHoleOrImpassable[(minY * GridSize) + minX];
            bool deep = cellIsDeepLiquid[(minY * GridSize) + minX];
            bool steep = adtCellSteep2x2[((minY / 2) * 256) + (minX / 2)];
            bool coveredWmo = wmoInside || (wmoNear && !deep);
            bool coveredM2 = m2Inside || m2Near;

            byte type;
            if (deep)
            {
                // 2027-01-01 PATHCELL_FLAGS: a hole or impassable chunk under deep liquid is
                // 0x19 (0x08 + 0x10), not 0x11 or 0x29; check it before WMO/M2 cover.
                if (hole)
                    type = TypeDeepLiquidWmoCover;
                else if (coveredWmo)
                    type = TypeDeepLiquidWmoCover;
                else if (coveredM2)
                    type = TypeDeepLiquidM2Cover;
                else
                    type = TypeDeepLiquid;
            }
            else
            {
                if (hole || coveredWmo || coveredM2)
                    type = TypeCovered;
                else if (steep)
                    type = TypeSteep;
                else
                    type = TypeWalkable;
            }

            cellTypes[(minY * GridSize) + minX] = type;
            return;
        }

        bool anyCoverNearOrInside = wmoNear || m2Near || wmoInside || m2Inside;

        // Pure hole/impassable square with no deep liquid splits or covers directly.
        if (allHole && !anyDeep)
        {
            FillSquareType(cellTypes, minX, minY, size, TypeCovered);
            return;
        }

        // At 2x2 cells: if nothing is near/inside and no hole mismatch, assign single 2x2 type.
        if (size == 2 && !anyCoverNearOrInside && !(anyHole && !allHole))
        {
            byte type;
            if (allDeep)
                type = anyHole ? TypeDeepLiquidWmoCover : TypeDeepLiquid;
            else if (anyHole)
                type = TypeCovered;
            else if (anySteep)
                type = TypeSteep;
            else
                type = TypeWalkable;

            FillSquareType(cellTypes, minX, minY, 2, type);
            return;
        }

        // For squares >= 4 cells: open as a whole only when nothing is near, center is not inside,
        // no hole/impassable mix, and all ground is walkable (steep/deep keeps splitting).
        if (size >= 4 && !anyCoverNearOrInside && !anyHole && !anySteep && !anyDeep)
        {
            FillSquareType(cellTypes, minX, minY, size, TypeWalkable);
            return;
        }

        // Otherwise split into 4 quadrants in counterclockwise order.
        int half = size / 2;
        ClassifySquare(minX, minY, half, tileOriginX, tileOriginY, mprrCellStep, cellGround, cellIsHoleOrImpassable, cellIsDeepLiquid, adtCellSteep2x2, coverObjects, visitStamp, ref stampToken, cellTypes);
        ClassifySquare(minX + half, minY, half, tileOriginX, tileOriginY, mprrCellStep, cellGround, cellIsHoleOrImpassable, cellIsDeepLiquid, adtCellSteep2x2, coverObjects, visitStamp, ref stampToken, cellTypes);
        ClassifySquare(minX + half, minY + half, half, tileOriginX, tileOriginY, mprrCellStep, cellGround, cellIsHoleOrImpassable, cellIsDeepLiquid, adtCellSteep2x2, coverObjects, visitStamp, ref stampToken, cellTypes);
        ClassifySquare(minX, minY + half, half, tileOriginX, tileOriginY, mprrCellStep, cellGround, cellIsHoleOrImpassable, cellIsDeepLiquid, adtCellSteep2x2, coverObjects, visitStamp, ref stampToken, cellTypes);
    }

    private static void FillSquareType(byte[] cellTypes, int minX, int minY, int size, byte type)
    {
        for (int y = minY; y < minY + size; y++)
        {
            int row = y * GridSize;
            for (int x = minX; x < minX + size; x++)
                cellTypes[row + x] = type;
        }
    }

    private static BuildNode BuildMinimalTree(int minX, int minY, int size, byte[] cellTypes, float[] cellLiquidHeights)
    {
        if (size == 1)
        {
            byte type = cellTypes[(minY * GridSize) + minX];
            short liq = (type & 0x08) != 0
                ? ComputeMeanLiquidQuarterYards(minX, minY, 1, cellLiquidHeights)
                : Pm4MprrNode16.DryLiquidSentinel;
            return BuildNode.MakeLeaf(type, liq, (ushort)minX, (ushort)minY, (ushort)minX, (ushort)minY);
        }

        int half = size / 2;
        BuildNode c0 = BuildMinimalTree(minX, minY, half, cellTypes, cellLiquidHeights);
        BuildNode c1 = BuildMinimalTree(minX + half, minY, half, cellTypes, cellLiquidHeights);
        BuildNode c2 = BuildMinimalTree(minX + half, minY + half, half, cellTypes, cellLiquidHeights);
        BuildNode c3 = BuildMinimalTree(minX, minY + half, half, cellTypes, cellLiquidHeights);

        // Minimal by type: collapse 4 leaf children sharing the exact same type byte.
        // Liquid height and MPRL never prevent collapse.
        if (c0.IsLeaf && c1.IsLeaf && c2.IsLeaf && c3.IsLeaf
            && c0.Type == c1.Type && c0.Type == c2.Type && c0.Type == c3.Type)
        {
            short liq = (c0.Type & 0x08) != 0
                ? ComputeMeanLiquidQuarterYards(minX, minY, size, cellLiquidHeights)
                : Pm4MprrNode16.DryLiquidSentinel;
            return BuildNode.MakeLeaf(
                c0.Type,
                liq,
                (ushort)minX,
                (ushort)minY,
                (ushort)(minX + size - 1),
                (ushort)(minY + size - 1));
        }

        return BuildNode.MakeInner(c0, c1, c2, c3);
    }

    private static short ComputeMeanLiquidQuarterYards(int minX, int minY, int size, float[] cellLiquidHeights)
    {
        float sum = 0f;
        int count = 0;
        for (int y = minY; y < minY + size; y++)
        {
            int row = y * GridSize;
            for (int x = minX; x < minX + size; x++)
            {
                float h = cellLiquidHeights[row + x];
                if (!float.IsNaN(h))
                {
                    sum += h;
                    count++;
                }
            }
        }

        float mean = count > 0 ? sum / count : 0f;
        return Pm4TitiPlacementMath.EncodeMprrLiquidHeightQuarterYards(mean);
    }

    private static Pm4MprrNode16 EmitNode(BuildNode node, List<Pm4MprrNode16> outNodes)
    {
        if (node.IsLeaf)
        {
            return Pm4MprrNode16.Leaf(
                firstMprl: 0,
                mprlCount: 0,
                type: node.Type,
                liquidQuarterYards: node.LiquidQuarterYards,
                minX: node.MinX,
                minY: node.MinY,
                maxX: node.MaxX,
                maxY: node.MaxY);
        }

        int baseIdx = outNodes.Count;
        outNodes.Add(default);
        outNodes.Add(default);
        outNodes.Add(default);
        outNodes.Add(default);

        outNodes[baseIdx + 0] = EmitNode(node.Child0!, outNodes);
        outNodes[baseIdx + 1] = EmitNode(node.Child1!, outNodes);
        outNodes[baseIdx + 2] = EmitNode(node.Child2!, outNodes);
        outNodes[baseIdx + 3] = EmitNode(node.Child3!, outNodes);

        return Pm4MprrNode16.Inner(baseIdx, baseIdx + 1, baseIdx + 2, baseIdx + 3);
    }

    private static List<CoverObjFrame> PrepareCoverObjects(
        IReadOnlyList<Pm4MprrCoverObject>? coverObjects,
        float tileOriginX,
        float tileOriginY,
        float tileWidth,
        float tilePad,
        out int maxTriCount)
    {
        List<CoverObjFrame> result = [];
        maxTriCount = 0;
        if (coverObjects is null || coverObjects.Count == 0)
            return result;

        float tileMinX = tileOriginX - tilePad;
        float tileMaxX = tileOriginX + tileWidth + tilePad;
        float tileMinY = tileOriginY - tilePad;
        float tileMaxY = tileOriginY + tileWidth + tilePad;
        float invBinWidth = SpatialGridBins / tileWidth;

        for (int i = 0; i < coverObjects.Count; i++)
        {
            Pm4MprrCoverObject obj = coverObjects[i];
            if (obj.Triangles.Count == 0)
                continue;

            // Convert stored MSVT (s0, s1, height) -> MPRR frame (x = s1, y = s0, z = height).
            float minX = obj.BoxMinStored.Y;
            float maxX = obj.BoxMaxStored.Y;
            float minY = obj.BoxMinStored.X;
            float maxY = obj.BoxMaxStored.X;
            float minZ = obj.BoxMinStored.Z;
            float maxZ = obj.BoxMaxStored.Z;

            if (maxX < tileMinX || minX > tileMaxX || maxY < tileMinY || minY > tileMaxY)
                continue;

            List<CoverTriFrame> keptTris = new(obj.Triangles.Count);
            for (int t = 0; t < obj.Triangles.Count; t++)
            {
                Pm4MprrCoverTriangle tr = obj.Triangles[t];
                Vector3 a = new(tr.V0.Y, tr.V0.X, tr.V0.Z);
                Vector3 b = new(tr.V1.Y, tr.V1.X, tr.V1.Z);
                Vector3 c = new(tr.V2.Y, tr.V2.X, tr.V2.Z);
                Vector3 tMin = Vector3.Min(a, Vector3.Min(b, c));
                Vector3 tMax = Vector3.Max(a, Vector3.Max(b, c));
                if (tMax.X < tileMinX || tMin.X > tileMaxX || tMax.Y < tileMinY || tMin.Y > tileMaxY)
                    continue;

                keptTris.Add(new CoverTriFrame(a, b, c, tMin, tMax, tr.IsWmo, tr.FacesUpInModel, tr.FacesUpInWorld, tr.GroupIndex));
            }

            if (keptTris.Count == 0)
                continue;

            CoverTriFrame[] tris = keptTris.ToArray();
            CoverSpatialGrid? grid = tris.Length > SpatialGridMinTriangles
                ? BuildSpatialGrid(tris, obj.IsWmo, tileOriginX, tileOriginY, invBinWidth)
                : null;

            if (grid is not null && tris.Length > maxTriCount)
                maxTriCount = tris.Length;

            result.Add(new CoverObjFrame(obj.IsWmo, minX, minY, minZ, maxX, maxY, maxZ, tris, grid));
        }

        return result;
    }

    private static CoverSpatialGrid BuildSpatialGrid(
        CoverTriFrame[] tris,
        bool isWmo,
        float tileOriginX,
        float tileOriginY,
        float invBinWidth)
    {
        float pad = MathF.Max(ClipTolerance, isWmo ? Pm4TitiPlacementMath.WmoRaySlack : Pm4TitiPlacementMath.M2RaySlack) + 1e-4f;
        int binCount = SpatialGridBins * SpatialGridBins;
        int[] counts = new int[binCount];

        for (int t = 0; t < tris.Length; t++)
        {
            CoverTriFrame tr = tris[t];
            int bx0 = Math.Clamp((int)MathF.Floor(((tr.Min.X - pad) - tileOriginX) * invBinWidth), 0, SpatialGridBins - 1);
            int bx1 = Math.Clamp((int)MathF.Floor(((tr.Max.X + pad) - tileOriginX) * invBinWidth), 0, SpatialGridBins - 1);
            int by0 = Math.Clamp((int)MathF.Floor(((tr.Min.Y - pad) - tileOriginY) * invBinWidth), 0, SpatialGridBins - 1);
            int by1 = Math.Clamp((int)MathF.Floor(((tr.Max.Y + pad) - tileOriginY) * invBinWidth), 0, SpatialGridBins - 1);

            for (int by = by0; by <= by1; by++)
            {
                int row = by * SpatialGridBins;
                for (int bx = bx0; bx <= bx1; bx++)
                    counts[row + bx]++;
            }
        }

        int[] cellOffsets = new int[binCount + 1];
        for (int i = 0; i < binCount; i++)
            cellOffsets[i + 1] = cellOffsets[i] + counts[i];

        int[] writeCursor = new int[binCount];
        Array.Copy(cellOffsets, 0, writeCursor, 0, binCount);

        int[] triIndices = new int[cellOffsets[binCount]];
        // Iterate in strict ascending triangle order so every bin slice preserves Titi's tie-break order.
        for (int t = 0; t < tris.Length; t++)
        {
            CoverTriFrame tr = tris[t];
            int bx0 = Math.Clamp((int)MathF.Floor(((tr.Min.X - pad) - tileOriginX) * invBinWidth), 0, SpatialGridBins - 1);
            int bx1 = Math.Clamp((int)MathF.Floor(((tr.Max.X + pad) - tileOriginX) * invBinWidth), 0, SpatialGridBins - 1);
            int by0 = Math.Clamp((int)MathF.Floor(((tr.Min.Y - pad) - tileOriginY) * invBinWidth), 0, SpatialGridBins - 1);
            int by1 = Math.Clamp((int)MathF.Floor(((tr.Max.Y + pad) - tileOriginY) * invBinWidth), 0, SpatialGridBins - 1);

            for (int by = by0; by <= by1; by++)
            {
                int row = by * SpatialGridBins;
                for (int bx = bx0; bx <= bx1; bx++)
                {
                    int bin = row + bx;
                    triIndices[writeCursor[bin]++] = t;
                }
            }
        }

        return new CoverSpatialGrid(tileOriginX, tileOriginY, invBinWidth, cellOffsets, triIndices);
    }

    private static bool BoxesTouch(
        float aMinX, float aMinY, float aMinZ, float aMaxX, float aMaxY, float aMaxZ,
        float bMinX, float bMinY, float bMinZ, float bMaxX, float bMaxY, float bMaxZ)
        => aMinX <= bMaxX && aMaxX >= bMinX
        && aMinY <= bMaxY && aMaxY >= bMinY
        && aMinZ <= bMaxZ && aMaxZ >= bMinZ;

    private static bool AnyTriangleNear(
        CoverObjFrame obj,
        float boxMinX, float boxMinY, float boxMinZ,
        float boxMaxX, float boxMaxY, float boxMaxZ,
        bool isM2,
        int[] visitStamp,
        ref int stampToken)
    {
        CoverTriFrame[] tris = obj.Triangles;
        CoverSpatialGrid? grid = obj.Grid;
        float padMinX = boxMinX - ClipTolerance;
        float padMaxX = boxMaxX + ClipTolerance;
        float padMinY = boxMinY - ClipTolerance;
        float padMaxY = boxMaxY + ClipTolerance;
        float padMinZ = boxMinZ - ClipTolerance;
        float padMaxZ = boxMaxZ + ClipTolerance;

        if (grid is null)
        {
            for (int i = 0; i < tris.Length; i++)
            {
                CoverTriFrame tr = tris[i];
                if (!BoxesTouch(
                    padMinX, padMinY, padMinZ, padMaxX, padMaxY, padMaxZ,
                    tr.Min.X, tr.Min.Y, tr.Min.Z, tr.Max.X, tr.Max.Y, tr.Max.Z))
                    continue;

                if (TriangleClipsIntoBox(tr.A, tr.B, tr.C, boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, isM2))
                    return true;
            }

            return false;
        }

        int bx0 = Math.Clamp((int)MathF.Floor((padMinX - grid.OriginX) * grid.InvBinWidth), 0, SpatialGridBins - 1);
        int bx1 = Math.Clamp((int)MathF.Floor((padMaxX - grid.OriginX) * grid.InvBinWidth), 0, SpatialGridBins - 1);
        int by0 = Math.Clamp((int)MathF.Floor((padMinY - grid.OriginY) * grid.InvBinWidth), 0, SpatialGridBins - 1);
        int by1 = Math.Clamp((int)MathF.Floor((padMaxY - grid.OriginY) * grid.InvBinWidth), 0, SpatialGridBins - 1);

        int[] offsets = grid.CellOffsets;
        int[] indices = grid.TriIndices;

        // Fast single-bin path (no visit deduplication needed).
        if (bx0 == bx1 && by0 == by1)
        {
            int bin = (by0 * SpatialGridBins) + bx0;
            int start = offsets[bin];
            int end = offsets[bin + 1];
            for (int k = start; k < end; k++)
            {
                CoverTriFrame tr = tris[indices[k]];
                if (!BoxesTouch(
                    padMinX, padMinY, padMinZ, padMaxX, padMaxY, padMaxZ,
                    tr.Min.X, tr.Min.Y, tr.Min.Z, tr.Max.X, tr.Max.Y, tr.Max.Z))
                    continue;

                if (TriangleClipsIntoBox(tr.A, tr.B, tr.C, boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, isM2))
                    return true;
            }

            return false;
        }

        if (stampToken == int.MaxValue)
        {
            Array.Clear(visitStamp, 0, visitStamp.Length);
            stampToken = 1;
        }
        else
        {
            stampToken++;
        }

        int token = stampToken;
        for (int by = by0; by <= by1; by++)
        {
            int row = by * SpatialGridBins;
            for (int bx = bx0; bx <= bx1; bx++)
            {
                int bin = row + bx;
                int start = offsets[bin];
                int end = offsets[bin + 1];
                for (int k = start; k < end; k++)
                {
                    int triIdx = indices[k];
                    if (visitStamp[triIdx] == token)
                        continue;
                    visitStamp[triIdx] = token;

                    CoverTriFrame tr = tris[triIdx];
                    if (!BoxesTouch(
                        padMinX, padMinY, padMinZ, padMaxX, padMaxY, padMaxZ,
                        tr.Min.X, tr.Min.Y, tr.Min.Z, tr.Max.X, tr.Max.Y, tr.Max.Z))
                        continue;

                    if (TriangleClipsIntoBox(tr.A, tr.B, tr.C, boxMinX, boxMinY, boxMinZ, boxMaxX, boxMaxY, boxMaxZ, isM2))
                        return true;
                }
            }
        }

        return false;
    }

    /// <summary>
    /// Sutherland-Hodgman clip against the 6 box sides in Titi's exact order:
    /// x low, y low, x high, y high, bottom, top, with 0.01 yd on-plane tolerance.
    /// For M2 triangles, the clipped remainder must reach 0.1 yd above box bottom.
    /// </summary>
    private static bool TriangleClipsIntoBox(
        Vector3 a, Vector3 b, Vector3 c,
        float minX, float minY, float minZ,
        float maxX, float maxY, float maxZ,
        bool isM2)
    {
        Span<Vector3> bufA = stackalloc Vector3[16];
        Span<Vector3> bufB = stackalloc Vector3[16];
        bufA[0] = a;
        bufA[1] = b;
        bufA[2] = c;

        int count = ClipAxis(bufA, 3, bufB, axis: 0, plane: minX, keepGreater: true);
        if (count == 0) return false;
        count = ClipAxis(bufB, count, bufA, axis: 1, plane: minY, keepGreater: true);
        if (count == 0) return false;
        count = ClipAxis(bufA, count, bufB, axis: 0, plane: maxX, keepGreater: false);
        if (count == 0) return false;
        count = ClipAxis(bufB, count, bufA, axis: 1, plane: maxY, keepGreater: false);
        if (count == 0) return false;
        count = ClipAxis(bufA, count, bufB, axis: 2, plane: minZ, keepGreater: true);
        if (count == 0) return false;
        count = ClipAxis(bufB, count, bufA, axis: 2, plane: maxZ, keepGreater: false);
        if (count == 0) return false;

        if (isM2)
        {
            float reqZ = minZ + M2MinHeightAboveBottom;
            for (int i = 0; i < count; i++)
            {
                if (bufA[i].Z >= reqZ)
                    return true;
            }

            return false;
        }

        return true;
    }

    private static int ClipAxis(
        ReadOnlySpan<Vector3> input,
        int inputCount,
        Span<Vector3> output,
        int axis,
        float plane,
        bool keepGreater)
    {
        int outCount = 0;
        Vector3 prev = input[inputCount - 1];
        float prevCoord = axis == 0 ? prev.X : axis == 1 ? prev.Y : prev.Z;
        float prevDist = keepGreater ? (prevCoord - plane) : (plane - prevCoord);
        bool prevIn = prevDist >= -ClipTolerance;

        for (int i = 0; i < inputCount; i++)
        {
            Vector3 curr = input[i];
            float currCoord = axis == 0 ? curr.X : axis == 1 ? curr.Y : curr.Z;
            float currDist = keepGreater ? (currCoord - plane) : (plane - currCoord);
            bool currIn = currDist >= -ClipTolerance;

            if (currIn != prevIn && outCount < output.Length)
            {
                float denom = prevDist - currDist;
                float t = MathF.Abs(denom) > 1e-12f ? prevDist / denom : 0f;
                output[outCount++] = curr + ((prev - curr) * (1f - t));
            }

            if (currIn && outCount < output.Length)
                output[outCount++] = curr;

            prev = curr;
            prevDist = currDist;
            prevIn = currIn;
        }

        return outCount;
    }

    private static bool RayCoversSquare(CoverObjFrame obj, float rayX, float rayY, float startZ)
    {
        if (rayX < obj.MinX - Pm4TitiPlacementMath.WmoRaySlack || rayX > obj.MaxX + Pm4TitiPlacementMath.WmoRaySlack
            || rayY < obj.MinY - Pm4TitiPlacementMath.WmoRaySlack || rayY > obj.MaxY + Pm4TitiPlacementMath.WmoRaySlack)
            return false;

        float slack = obj.IsWmo ? Pm4TitiPlacementMath.WmoRaySlack : Pm4TitiPlacementMath.M2RaySlack;
        float rayLen = Pm4TitiPlacementMath.CoverRayLengthYards;
        Vector3 origin = new(rayX, rayY, startZ);
        Vector3 dir = Vector3.UnitZ;

        float bestT = float.PositiveInfinity;
        bool bestFacesUp = false;
        bool hit = false;

        CoverTriFrame[] tris = obj.Triangles;
        CoverSpatialGrid? grid = obj.Grid;
        if (grid is null)
        {
            for (int i = 0; i < tris.Length; i++)
            {
                TestRayTriangle(tris[i], obj.IsWmo, rayX, rayY, startZ, origin, dir, slack, rayLen, ref bestT, ref bestFacesUp, ref hit);
            }
        }
        else
        {
            int bx = Math.Clamp((int)MathF.Floor((rayX - grid.OriginX) * grid.InvBinWidth), 0, SpatialGridBins - 1);
            int by = Math.Clamp((int)MathF.Floor((rayY - grid.OriginY) * grid.InvBinWidth), 0, SpatialGridBins - 1);
            int bin = (by * SpatialGridBins) + bx;
            int start = grid.CellOffsets[bin];
            int end = grid.CellOffsets[bin + 1];
            int[] indices = grid.TriIndices;
            for (int k = start; k < end; k++)
            {
                TestRayTriangle(tris[indices[k]], obj.IsWmo, rayX, rayY, startZ, origin, dir, slack, rayLen, ref bestT, ref bestFacesUp, ref hit);
            }
        }

        return hit && bestFacesUp;
    }

    private static void TestRayTriangle(
        CoverTriFrame tr,
        bool isWmo,
        float rayX,
        float rayY,
        float startZ,
        Vector3 origin,
        Vector3 dir,
        float slack,
        float rayLen,
        ref float bestT,
        ref bool bestFacesUp,
        ref bool hit)
    {
        if (rayX < tr.Min.X - slack || rayX > tr.Max.X + slack
            || rayY < tr.Min.Y - slack || rayY > tr.Max.Y + slack
            || tr.Max.Z < startZ)
            return;

        if (!IntersectVerticalRay(origin, dir, tr.A, tr.B, tr.C, slack, out float dist))
            return;

        if (isWmo)
        {
            // Titi's WMO cover ray (PathTerrain.cpp:GetPlaneCrossing) measures the nearest face
            // with a / (a - b) from the face plane, whose normal is normalized by the reciprocal
            // of its length computed in double precision and rounded once to float32.
            Vector3 end = origin + (dir * rayLen);
            dist = GetPlaneCrossing(tr.A, tr.B, tr.C, origin, end) * rayLen;
            if (dist < 0f || dist > rayLen)
                return;

            // WMO: last of equals wins.
            if (dist <= bestT)
            {
                bestT = dist;
                bestFacesUp = tr.FacesUpInModel;
                hit = true;
            }
        }
        else
        {
            // M2: face at distance 0 does not count; first of equals wins.
            if (dist <= 0f || dist > rayLen)
                return;

            if (dist < bestT)
            {
                bestT = dist;
                bestFacesUp = tr.FacesUpInWorld;
                hit = true;
            }
        }
    }

    private static bool IntersectVerticalRay(
        Vector3 origin, Vector3 dir, Vector3 v0, Vector3 v1, Vector3 v2, float slack, out float t)
    {
        t = 0f;
        Vector3 e1 = v1 - v0;
        Vector3 e2 = v2 - v0;
        Vector3 p = Vector3.Cross(dir, e2);
        float det = Vector3.Dot(e1, p);
        if (MathF.Abs(det) < 1e-8f)
            return false;

        float invDet = 1f / det;
        Vector3 s = origin - v0;
        float u = Vector3.Dot(s, p) * invDet;
        if (u < -slack || u > 1f + slack)
            return false;

        Vector3 q = Vector3.Cross(s, e1);
        float v = Vector3.Dot(dir, q) * invDet;
        if (v < -slack || u + v > 1f + slack)
            return false;

        t = Vector3.Dot(e2, q) * invDet;
        return true;
    }

    /// <summary>
    /// Titi's <c>CPathCover::GetPlaneCrossing</c> (<c>PathTerrain.cpp:582</c>): the fraction along
    /// the cover segment where the triangle's plane is crossed. The reciprocal of the cross-product
    /// normal's length is evaluated in double precision and rounded once to float32 before the
    /// plane distance and the two deliberately differently ordered dot products.
    /// </summary>
    private static float GetPlaneCrossing(Vector3 a, Vector3 b, Vector3 c, Vector3 start, Vector3 end)
    {
        Vector3 normal = Vector3.Cross(b - a, c - a);
        double x = normal.X;
        double y = normal.Y;
        double z = normal.Z;
        double lenSq = (x * x) + (y * y) + (z * z);
        if (lenSq <= 0.0)
            return 0f;

        normal *= (float)(1.0 / Math.Sqrt(lenSq));

        float distance = -(((normal.Y * a.Y) + (normal.Z * a.Z)) + (normal.X * a.X));
        float startDist = (((normal.X * start.X) + (normal.Y * start.Y)) + (normal.Z * start.Z)) + distance;
        float endDist = (((normal.X * end.X) + (normal.Z * end.Z)) + (normal.Y * end.Y)) + distance;
        return startDist / (startDist - endDist);
    }

    private sealed record CoverTriFrame(
        Vector3 A,
        Vector3 B,
        Vector3 C,
        Vector3 Min,
        Vector3 Max,
        bool IsWmo,
        bool FacesUpInModel,
        bool FacesUpInWorld,
        int GroupIndex);

    private sealed record CoverSpatialGrid(
        float OriginX,
        float OriginY,
        float InvBinWidth,
        int[] CellOffsets,
        int[] TriIndices);

    private sealed record CoverObjFrame(
        bool IsWmo,
        float MinX,
        float MinY,
        float MinZ,
        float MaxX,
        float MaxY,
        float MaxZ,
        CoverTriFrame[] Triangles,
        CoverSpatialGrid? Grid);

    private sealed class BuildNode
    {
        public bool IsLeaf { get; private init; }
        public byte Type { get; private init; }
        public short LiquidQuarterYards { get; private init; }
        public ushort MinX { get; private init; }
        public ushort MinY { get; private init; }
        public ushort MaxX { get; private init; }
        public ushort MaxY { get; private init; }
        public BuildNode? Child0 { get; private init; }
        public BuildNode? Child1 { get; private init; }
        public BuildNode? Child2 { get; private init; }
        public BuildNode? Child3 { get; private init; }

        public static BuildNode MakeLeaf(byte type, short liq, ushort minX, ushort minY, ushort maxX, ushort maxY)
            => new()
            {
                IsLeaf = true,
                Type = type,
                LiquidQuarterYards = liq,
                MinX = minX,
                MinY = minY,
                MaxX = maxX,
                MaxY = maxY,
            };

        public static BuildNode MakeInner(BuildNode c0, BuildNode c1, BuildNode c2, BuildNode c3)
            => new()
            {
                IsLeaf = false,
                Child0 = c0,
                Child1 = c1,
                Child2 = c2,
                Child3 = c3,
            };
    }
}
