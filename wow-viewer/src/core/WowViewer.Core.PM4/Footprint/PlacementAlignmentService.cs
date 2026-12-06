using System.Numerics;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Core.PM4.Footprint;

/// <summary>
/// Aligns authenticated placements to the PM4 MPRR class grid. Reuses the existing footprint
/// services without modifying them; the object-covered MPRR flag is the predicted footprint mask.
/// </summary>
public static class PlacementAlignmentService
{
    public const int GridSize = 512;
    public const float TileSpanYards = 533.33333f;
    public const float YardsPerCell = TileSpanYards / GridSize;

    public static bool[,] BuildObjectCoveredMask(IReadOnlyList<MprrBlock16> blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        var mask = new bool[GridSize, GridSize];
        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf || !block.BoundsOrdered || (block.HighFlags & 0x10) == 0)
                continue;

            for (int y = block.MinY; y <= block.MaxY; y++)
                for (int x = block.MinX; x <= block.MaxX; x++)
                    mask[y, x] = true;
        }

        return mask;
    }

    /// <summary>
    /// Projects a placement's approximate footprint cells from its tile-local position and scale.
    /// Axis convention (Titi PM4.md §Coordinates, verified): MPRR cell x runs along world −Y and
    /// cell y along world −X, with cell (0,0) at the tile's corner of largest world X and Y — so
    /// grid x derives from the placement's Y and grid y from its X. Corrected 2026-12-06: the
    /// previous X→x / Y→y mapping was transposed relative to the MPRR grid (see the correction
    /// section of <c>specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md</c>).
    /// </summary>
    public static IReadOnlyList<(int X, int Y)> ProjectFootprintCells(AuthenticatedPlacement placement)
    {
        ArgumentNullException.ThrowIfNull(placement);

        float centreX = (TileSpanYards - placement.Position.Y) / YardsPerCell;
        float centreY = (TileSpanYards - placement.Position.X) / YardsPerCell;
        float radiusCells = MathF.Max(1f, placement.Scale * 2f / YardsPerCell);
        int minX = Math.Max(0, (int)MathF.Floor(centreX - radiusCells));
        int maxX = Math.Min(GridSize - 1, (int)MathF.Ceiling(centreX + radiusCells));
        int minY = Math.Max(0, (int)MathF.Floor(centreY - radiusCells));
        int maxY = Math.Min(GridSize - 1, (int)MathF.Ceiling(centreY + radiusCells));

        var cells = new List<(int, int)>();
        for (int y = minY; y <= maxY; y++)
            for (int x = minX; x <= maxX; x++)
                cells.Add((x, y));
        return cells;
    }

    public static bool IsCovered(bool[,] mask, int x, int y)
        => (uint)x < GridSize && (uint)y < GridSize && mask[y, x];
}
