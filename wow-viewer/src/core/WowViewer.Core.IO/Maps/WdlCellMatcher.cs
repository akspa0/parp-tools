using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Absolute native WDL cell and the transform from target coordinates to donor coordinates.</summary>
public sealed record CellHit(string Map, int X, int Y, DonorDihedralTransform Transform);

/// <summary>Index native cells once, retaining the first location and count for each five-height key.</summary>
public sealed class WdlCellMatcher
{
    private readonly record struct Key(short NW, short NE, short SW, short SE, short Center)
    {
        public bool Flat => NW == NE && NW == SW && NW == SE && NW == Center;
    }

    private readonly record struct Entry(string Map, int X, int Y, int Count);
    private readonly Dictionary<Key, Entry> _index = new();
    private static readonly DonorDihedralTransform[] Transforms = Enum.GetValues<DonorDihedralTransform>();

    private static Key Read(WdlTileSummary tile, int x, int y) =>
        new(tile.GetOuterHeight(x, y), tile.GetOuterHeight(x + 1, y),
            tile.GetOuterHeight(x, y + 1), tile.GetOuterHeight(x + 1, y + 1), tile.GetInnerHeight(x, y));

    public void Add(string map, WdlTileSummary tile)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(map);
        ArgumentNullException.ThrowIfNull(tile);
        for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++)
        {
            var key = Read(tile, x, y);
            if (key.Flat) continue;
            if (_index.TryGetValue(key, out var entry))
                _index[key] = entry with { Count = entry.Count + 1 };
            else
                _index.Add(key, new Entry(map, tile.TileX * 16 + x, tile.TileY * 16 + y, 1));
        }
    }

    /// <summary>Multiplicity counts location and orientation pairs. Flat targets return -1.</summary>
    public CellHit? Find(WdlTileSummary target, int cx, int cy, int divisor, out int multiplicity)
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(divisor);
        var cell = Read(target, cx, cy);
        multiplicity = cell.Flat ? -1 : 0;
        if (cell.Flat) return null;

        Span<short> samples = stackalloc short[] { cell.NW, cell.NE, cell.SW, cell.SE, cell.Center };
        for (int i = 0; i < samples.Length; i++)
        {
            if (samples[i] % divisor != 0) return null;
            samples[i] = (short)(samples[i] / divisor);
        }

        Entry winner = default;
        var direction = DonorDihedralTransform.Identity;
        Span<short> corners = stackalloc short[4];
        foreach (var transform in Transforms)
        {
            // Scatter target corners to their donor positions. The center is invariant under D4.
            for (int i = 0; i < 4; i++)
            {
                var (x, y) = DonorHeight257Sampler.TransformDensePoint(i % 2, i / 2, transform, 1);
                corners[(int)y * 2 + (int)x] = samples[i];
            }
            var key = new Key(corners[0], corners[1], corners[2], corners[3], samples[4]);
            if (!_index.TryGetValue(key, out var entry)) continue;
            multiplicity += entry.Count;
            winner = entry;
            direction = transform;
        }
        return multiplicity == 1 ? new CellHit(winner.Map, winner.X, winner.Y, direction) : null;
    }
}
