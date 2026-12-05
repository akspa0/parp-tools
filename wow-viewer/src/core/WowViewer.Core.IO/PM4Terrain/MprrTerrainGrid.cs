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
/// Expands MPRR quadtree leaves into the tile's 512×512 terrain-cell grid. Leaf rectangles are
/// inclusive cell bounds; type flags come from the leaf type byte and liquid height is converted
/// from quarter yards to yards. This is the classification layer of Amendment A1 (Spec 304).
/// </summary>
public sealed class MprrTerrainGrid
{
    public const int GridSize = 512;
    public const int CellsPerChunk = GridSize / 16; // 32

    /// <summary>
    /// Titi's verified 53° steepness limit (normal Z < 0.6018), used when cross-checking
    /// MPRR steep cells against donor ADT normals. The older 0.6 approximation is retired.
    /// </summary>
    public const float SteepNormalZThreshold = 0.6018f;

    public static bool IsSteepNormalZ(float normalZ) => normalZ < SteepNormalZThreshold;

    private readonly MprrTerrainCell[] _cells = new MprrTerrainCell[GridSize * GridSize];

    public int CoveredCellCount { get; private set; }
    public int LiquidCellCount { get; private set; }
    public int LeafCount { get; private set; }

    public static MprrTerrainGrid Build(IEnumerable<MprrBlock16> blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        var grid = new MprrTerrainGrid();
        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf || !block.BoundsOrdered)
                continue;

            grid.LeafCount++;
            bool hasLiquid = block.IsLiquid && block.LiquidHeightQuarterYards != -1;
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
}
