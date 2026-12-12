using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Absolute native WDL cell and the transform from target coordinates to donor coordinates.</summary>
public sealed record CellHit(string Map, int X, int Y, DonorDihedralTransform Transform);

/// <summary>Scale/offset-aware candidate: donor cell, D4 transform, fitted Z map and residual MAE.</summary>
public sealed record CellCandidate(
    string Map, int X, int Y, DonorDihedralTransform Transform,
    float HeightMaeYd, float ZScale, float ZOffset);

/// <summary>Index native cells once, retaining the first location and count for each five-height key.</summary>
public sealed class WdlCellMatcher
{
    private readonly record struct Key(short NW, short NE, short SW, short SE, short Center)
    {
        public bool Flat => NW == NE && NW == SW && NW == SE && NW == Center;
    }

    private readonly record struct Entry(string Map, int X, int Y, int Count, Key Anchors);

    /// <summary>
    /// D4-invariant, scale/offset-invariant shape key: the four corner deviations from the center,
    /// sorted (D4 permutes corners) and divided by their GCD. Dividing by the GCD makes the key
    /// EXACT under any integer Z scale (and offset), with no quantization collisions — unlike a
    /// coarse normalized/quantized key, which puts tens of thousands of unrelated cells in one
    /// bucket and makes a corpus sweep CPU-bound. Flat cells carry the Flat flag and no deviations.
    /// </summary>
    private readonly record struct ShapeKey(int D0, int D1, int D2, int D3, bool Flat)
    {
        public static ShapeKey From(short nw, short ne, short sw, short se, short center)
        {
            Span<int> d = stackalloc int[4] { nw - center, ne - center, sw - center, se - center };
            int gcd = 0;
            for (int i = 0; i < d.Length; i++) gcd = Gcd(gcd, Math.Abs(d[i]));
            if (gcd == 0) return new ShapeKey(0, 0, 0, 0, true);
            d.Sort();
            return new ShapeKey(d[0] / gcd, d[1] / gcd, d[2] / gcd, d[3] / gcd, false);
        }

        private static int Gcd(int a, int b)
        {
            while (b != 0) (a, b) = (b, a % b);
            return a;
        }
    }

    private readonly Dictionary<Key, Entry> _index = new();
    private readonly Dictionary<ShapeKey, List<Entry>> _shapeIndex = new();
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
                _index.Add(key, new Entry(map, tile.TileX * 16 + x, tile.TileY * 16 + y, 1, key));

            var shape = ShapeKey.From(key.NW, key.NE, key.SW, key.SE, key.Center);
            if (!_shapeIndex.TryGetValue(shape, out var list))
                _shapeIndex[shape] = list = new List<Entry>();
            list.Add(new Entry(map, tile.TileX * 16 + x, tile.TileY * 16 + y, 1, key));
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

    /// <summary>
    /// Enumerates scale/offset-aware candidates under all 8 D4 transforms. Flat targets return -1;
    /// <paramref name="candidateCount"/> is the number of donor entries in the matching shape bucket.
    /// </summary>
    public IReadOnlyList<CellCandidate> FindScaledCandidates(
        WdlTileSummary target, int cx, int cy, float maxMaeYd, out int candidateCount)
    {
        ArgumentNullException.ThrowIfNull(target);
        var cell = Read(target, cx, cy);
        var shape = ShapeKey.From(cell.NW, cell.NE, cell.SW, cell.SE, cell.Center);
        if (shape.Flat)
        {
            candidateCount = -1;
            return Array.Empty<CellCandidate>();
        }
        if (!_shapeIndex.TryGetValue(shape, out var entries))
        {
            candidateCount = 0;
            return Array.Empty<CellCandidate>();
        }

        candidateCount = entries.Count;
        Span<short> targetAnchors = stackalloc short[] { cell.NW, cell.NE, cell.SW, cell.SE, cell.Center };
        Span<short> donor = stackalloc short[5];
        Span<short> donorSpaceTarget = stackalloc short[5];
        var results = new List<CellCandidate>();
        foreach (var entry in entries)
        {
            donor[0] = entry.Anchors.NW;
            donor[1] = entry.Anchors.NE;
            donor[2] = entry.Anchors.SW;
            donor[3] = entry.Anchors.SE;
            donor[4] = entry.Anchors.Center;
            foreach (var transform in Transforms)
            {
                // Scatter target corners into donor positions, matching Find's transform convention.
                for (int i = 0; i < 4; i++)
                {
                    var (x, y) = DonorHeight257Sampler.TransformDensePoint(i % 2, i / 2, transform, 1);
                    donorSpaceTarget[(int)y * 2 + (int)x] = targetAnchors[i];
                }
                donorSpaceTarget[4] = targetAnchors[4]; // center is invariant under D4

                var fit = DonorBrushMatcher.FitZScale(donor, donorSpaceTarget, maxMaeYd);
                if (fit is null) continue;
                results.Add(new CellCandidate(
                    entry.Map, entry.X, entry.Y, transform, fit.Value.Mae, fit.Value.ZScale, fit.Value.ZOffset));
            }
        }

        return results
            .OrderBy(c => c.HeightMaeYd)
            .ThenBy(c => c.Map, StringComparer.Ordinal)
            .ThenBy(c => c.X)
            .ThenBy(c => c.Y)
            .ThenBy(c => c.Transform)
            .ToArray();
    }

}
