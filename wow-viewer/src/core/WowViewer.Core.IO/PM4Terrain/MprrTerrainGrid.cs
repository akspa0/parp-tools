using System.Numerics;
using System.Threading;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>One reconstructed 512×512 terrain cell from an MPRR leaf.</summary>
public readonly record struct MprrTerrainCell(byte TypeFlags, float LiquidHeightYards, bool HasLiquid)
{
    public bool IsWalkable => (TypeFlags & 0x03) != 0;
    public bool IsSteep => (TypeFlags & 0x05) == 0x05;
    public bool IsObjectCovered => (TypeFlags & 0x10) != 0;
}

/// <summary>
/// Titi's MPRR leaf: a maximal aligned square of one type. Field names and meanings follow
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> section "Terrain: MPRR";
/// local verification receipt:
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md</c>.
/// </summary>
/// <param name="BlockIndex">Index of this 16-byte node in the MPRR chunk.</param>
/// <param name="FirstMprlIndex">Titi's 0x00 "first MPRL index".</param>
/// <param name="MprlCount">Titi's 0x02 "MPRL count".</param>
/// <param name="Type">Titi's 0x03 "type (flags)"; never 0, which distinguishes a leaf from an inner node.</param>
/// <param name="LiquidHeightQuarterYards">
/// Titi's 0x04 "liquid surface height in quarter yards": <c>i16</c> truncated toward zero
/// (<c>int(4 * mean)</c>) on liquid leaves (bit <c>0x08</c> set; <c>-1</c> = <c>-0.25 yd</c> is valid);
/// <c>0xFFFF</c> sentinel only on non-liquid leaves.
/// </param>
/// <param name="FirstCellX">Titi's 0x08 first cell x.</param>
/// <param name="FirstCellY">Titi's 0x08 first cell y.</param>
/// <param name="LastCellX">Titi's 0x0C last cell x.</param>
/// <param name="LastCellY">Titi's 0x0C last cell y.</param>
public sealed record MprrLeaf(
    int BlockIndex,
    ushort FirstMprlIndex,
    byte MprlCount,
    byte Type,
    short LiquidHeightQuarterYards,
    ushort FirstCellX,
    ushort FirstCellY,
    ushort LastCellX,
    ushort LastCellY)
{
    /// <summary>Side length in cells; a power of two from 1 to 32.</summary>
    public int Side => LastCellX - FirstCellX + 1;

    /// <summary>Depth below a 32×32 chunk root: 0 for side 32, 5 for side 1.</summary>
    public int Depth => 5 - BitOperations.Log2((uint)Side);

    /// <summary>True for a tile's ADT chunk root (nodes 0–255 in Titi's numbering).</summary>
    public bool IsRoot => Side == MprrTerrainGrid.CellsPerChunk
        && FirstCellX % MprrTerrainGrid.CellsPerChunk == 0
        && FirstCellY % MprrTerrainGrid.CellsPerChunk == 0;

    /// <summary>Titi's type 0x03 "walkable ground".</summary>
    public bool IsWalkable => Type == 0x03;

    /// <summary>Titi's type 0x05 "too steep".</summary>
    public bool IsTooSteep => Type == 0x05;

    /// <summary>Titi's liquid types: 0x09 "deep liquid (&gt; 1.5 yd)", 0x19 "deep liquid + WMO cover", 0x29 "deep liquid + M2 cover".</summary>
    public bool IsLiquid => Type is 0x09 or 0x19 or 0x29;

    /// <summary>Titi's covered types: 0x11 "object, ADT hole, or impassable chunk (MCNK flag 0x2)", 0x19 "deep liquid + WMO cover", 0x29 "deep liquid + M2 cover".</summary>
    public bool IsCoveredByObject => Type is 0x11 or 0x19 or 0x29;
}

/// <summary>
/// Titi's MPRR inner node: <c>u32 child[4]</c> holding the node indices of the four quadrants in
/// counterclockwise order <c>(x, y), (x+1, y), (x+1, y+1), (x, y+1)</c>. Naming authority:
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> section "Terrain: MPRR";
/// local receipt:
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md</c>.
/// </summary>
public sealed record MprrInnerNode(int BlockIndex, int Child0, int Child1, int Child2, int Child3)
{
    /// <summary>The four child node indices in Titi's quadrant order.</summary>
    public IReadOnlyList<int> Child => [Child0, Child1, Child2, Child3];
}

/// <summary>
/// Expands MPRR quadtree leaves into the tile's 512×512 terrain-cell grid. Leaf rectangles are
/// inclusive cell bounds; type flags come from the leaf type byte and liquid height is converted
/// from quarter yards to yards. This is the classification layer of Amendment A1 (Spec 304).
/// </summary>
public sealed class MprrTerrainGrid
{
    public const int GridSize = 512;
    public const int CellsPerChunk = GridSize / 16; // 32

    /// <summary>
    /// Titi's verified 53° steepness limit (normal Z &lt; 0.601815 in float32 from corners as stored;
    /// sharp in [0.6018145, 0.601816], 2026-12-29). The older 0.6 / 0.6018 approximations are retired.
    /// </summary>
    public const float SteepNormalZThreshold = 0.601815f;

    public static bool IsSteepNormalZ(float normalZ) => normalZ < SteepNormalZThreshold;

    private readonly MprrTerrainCell[] _cells = new MprrTerrainCell[GridSize * GridSize];

    public int CoveredCellCount { get; private set; }
    public int LiquidCellCount { get; private set; }
    public int LeafCount { get; private set; }

    private readonly List<MprrLeaf> _leaves = [];
    private readonly List<MprrInnerNode> _innerNodes = [];
    private readonly SortedDictionary<int, int> _leafSizeHistogram = new();
    private Lazy<MprrLeaf?[]>? _ownerIndex;

    /// <summary>Titi's MPRR leaves, in MPRR block order.</summary>
    public IReadOnlyList<MprrLeaf> Leaves => _leaves;

    /// <summary>Titi's MPRR inner nodes, in MPRR block order.</summary>
    public IReadOnlyList<MprrInnerNode> InnerNodes => _innerNodes;

    /// <summary>Count of leaves by square side length (1, 2, 4, 8, 16, 32).</summary>
    public IReadOnlyDictionary<int, int> LeafSizeHistogram => _leafSizeHistogram;

    /// <summary>Deepest leaf below a 32×32 chunk root; 0 when no chunk is subdivided.</summary>
    public int MaxDepth { get; private set; }

    public static MprrTerrainGrid Build(IEnumerable<MprrBlock16> blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        var grid = new MprrTerrainGrid();
        // Materialise once: the quadtree needs both leaf and inner-node passes over the same blocks.
        List<MprrBlock16> allBlocks = blocks.ToList();
        foreach (MprrBlock16 block in allBlocks)
        {
            if (block.IsInternalQuadtree)
            {
                IReadOnlyList<int> child = block.ChildBlockIndices;
                grid._innerNodes.Add(new MprrInnerNode(
                    block.BlockIndex, child[0], child[1], child[2], child[3]));
                continue;
            }

            if (!block.IsLeaf || !block.BoundsOrdered)
                continue;

            grid.LeafCount++;
            bool hasLiquid = block.IsLiquid;
            float liquidYards = hasLiquid ? block.LiquidHeightQuarterYards / 4f : 0f;
            var cell = new MprrTerrainCell(block.HighFlags, liquidYards, hasLiquid);

            for (int y = block.MinY; y <= block.MaxY; y++)
            {
                for (int x = block.MinX; x <= block.MaxX; x++)
                {
                    int index = (y * GridSize) + x;
                    if (grid._cells[index].TypeFlags == 0 && !grid._cells[index].HasLiquid)
                        grid.CoveredCellCount++;
                    if (hasLiquid && !grid._cells[index].HasLiquid)
                        grid.LiquidCellCount++;
                    grid._cells[index] = cell;
                }
            }

            var leaf = new MprrLeaf(
                block.BlockIndex,
                block.MprlFirstIndex,
                block.MprlCount,
                block.HighFlags,
                block.LiquidHeightQuarterYards,
                block.MinX, block.MinY, block.MaxX, block.MaxY);
            grid._leaves.Add(leaf);
            grid._leafSizeHistogram.TryGetValue(leaf.Side, out int sideCount);
            grid._leafSizeHistogram[leaf.Side] = sideCount + 1;
            if (leaf.Depth > grid.MaxDepth)
                grid.MaxDepth = leaf.Depth;
        }

        return grid;
    }

    public MprrTerrainCell this[int x, int y]
    {
        get
        {
            if ((uint)x >= GridSize || (uint)y >= GridSize)
                return default;
            return _cells[(y * GridSize) + x];
        }
    }

    /// <summary>Returns the 32×32 classification cells owned by one MCNK chunk.</summary>
    public MprrTerrainCell[] SampleChunk(int chunkX, int chunkY)
    {
        if ((uint)chunkX >= 16u || (uint)chunkY >= 16u)
            throw new ArgumentOutOfRangeException(nameof(chunkX));

        var result = new MprrTerrainCell[CellsPerChunk * CellsPerChunk];
        for (int y = 0; y < CellsPerChunk; y++)
        {
            for (int x = 0; x < CellsPerChunk; x++)
                result[(y * CellsPerChunk) + x] = this[(chunkX * CellsPerChunk) + x, (chunkY * CellsPerChunk) + y];
        }

        return result;
    }

    /// <summary>True when any cell in the chunk carries a liquid leaf.</summary>
    public bool ChunkHasLiquid(int chunkX, int chunkY)
        => SampleChunk(chunkX, chunkY).Any(static cell => cell.HasLiquid);

    /// <summary>
    /// Returns the MPRR leaf owning a cell, or <see langword="null"/> when no leaf covers it.
    /// The 512×512 owner index is built lazily on first use.
    /// </summary>
    public MprrLeaf? LeafAt(int cellX, int cellY)
    {
        if ((uint)cellX >= GridSize || (uint)cellY >= GridSize)
            return null;

        Lazy<MprrLeaf?[]> lazy = _ownerIndex ??= new Lazy<MprrLeaf?[]>(
            BuildOwnerIndex, LazyThreadSafetyMode.ExecutionAndPublication);
        return lazy.Value[(cellY * GridSize) + cellX];
    }

    private MprrLeaf?[] BuildOwnerIndex()
    {
        var owners = new MprrLeaf?[GridSize * GridSize];
        foreach (MprrLeaf leaf in _leaves)
        {
            for (int y = leaf.FirstCellY; y <= leaf.LastCellY; y++)
            {
                for (int x = leaf.FirstCellX; x <= leaf.LastCellX; x++)
                    owners[(y * GridSize) + x] = leaf;
            }
        }

        return owners;
    }
}
