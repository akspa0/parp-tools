using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Exact sub-tile WDL search over the occupied ADTs of a single donor map.</summary>
public static class DonorTileMatcher
{
    private const int Pitch = 16, Side = Pitch + 1, Count = Side * Side, Width = 64 * Pitch + 1;
    // Integer units of 1/24 yard represent both development eighths and seam averages of 1–4 tiles.
    private const int Scale = 24;
    private static readonly string[] Names =
        ["identity", "rot90", "rot180", "rot270", "mirrorH", "mirrorV", "transpose", "antiTranspose"];
    private readonly record struct Window(int Position, int Sum);

    public static DonorLedgerRow[] Match(string map, string build, IReadOnlyList<WdlHeightTile> donors,
        IReadOnlyList<WdlTileSummary> targets)
    {
        if (donors.Count == 0 || targets.Count == 0)
            return [];
        var field = new int[Width * Width];
        var counts = new byte[field.Length];
        var occupied = new bool[65, 65];
        foreach (var tile in donors)
        {
            int tx = tile.TileX, ty = tile.TileY;
            if (tx >= 64 || ty >= 64 || occupied[tx, ty])
                throw new InvalidDataException($"Invalid or duplicate donor {map}_{tx}_{ty}.");
            occupied[tx, ty] = true;
            for (int y = 0; y < Side; y++)
            for (int x = 0; x < Side; x++)
            {
                int index = (ty * Pitch + y) * Width + tx * Pitch + x;
                field[index] += tile.OuterHeights[y * Side + x] * Scale;
                counts[index]++;
            }
        }
        for (int i = 0; i < field.Length; i++)
            if (counts[i] > 0)
                field[i] /= counts[i];

        var windows = new List<Window>();
        foreach (var tile in donors)
        {
            int tx = tile.TileX, ty = tile.TileY;
            int rows = occupied[tx, ty + 1] ? Pitch : 1;
            for (int y = 0; y < rows; y++)
            {
                int columns = occupied[tx + 1, ty] && (y == 0 || occupied[tx + 1, ty + 1]) ? Pitch : 1;
                int start = (ty * Pitch + y) * Width + tx * Pitch;
                int sum = 0;
                for (int j = 0; j < Side; j++)
                for (int i = 0; i < Side; i++)
                    sum += field[start + j * Width + i];
                windows.Add(new(start, sum));
                for (int x = 1; x < columns; x++)
                {
                    for (int j = 0; j < Side; j++)
                    {
                        int left = start + j * Width + x - 1;
                        sum += field[left + Side] - field[left];
                    }
                    windows.Add(new(start + x, sum));
                }
            }
        }
        var sorted = windows.OrderBy(w => w.Sum).ThenBy(w => w.Position).ToArray();
        var results = new DonorLedgerRow[targets.Count];
        Parallel.For(0, targets.Count, i => results[i] = Search(map, build, targets[i], field, sorted));
        return results;
    }

    private static DonorLedgerRow Search(string map, string build, WdlTileSummary target, int[] field, Window[] windows)
    {
        var patches = new int[Names.Length][];
        for (int t = 0; t < Names.Length; t++)
        {
            if (!DonorHeight257Sampler.TryParseTransform(Names[t], out var transform))
                throw new InvalidOperationException(Names[t]);
            patches[t] = new int[Count];
            for (int y = 0; y < Side; y++)
            for (int x = 0; x < Side; x++)
            {
                var (sx, sy) = DonorHeight257Sampler.TransformDensePoint(x, y, transform, Pitch);
                patches[t][y * Side + x] = target.GetOuterHeight((int)sx, (int)sy) * (Scale / 8);
            }
        }
        int sum = patches[0].Sum();
        int lo = 0, hi = windows.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (windows[mid].Sum < sum) lo = mid + 1;
            else hi = mid;
        }

        // Search closest sums first. Cauchy-Schwarz gives SSD >= (sum difference)^2 / Count
        // for all eight transforms, so once the nearest remaining sum fails we can stop.
        int left = lo - 1, right = lo, bestTransform = 0, position = 0;
        long best = long.MaxValue;
        while (left >= 0 || right < windows.Length)
        {
            var window = right == windows.Length || (left >= 0 && sum - windows[left].Sum < windows[right].Sum - sum)
                ? windows[left--] : windows[right++];
            long diff = window.Sum - sum;
            if (best != long.MaxValue && diff * diff > best * Count)
                break;
            for (int t = 0; t < patches.Length; t++)
            {
                bool preferTie = t < bestTransform || (t == bestTransform && window.Position < position);
                if (best == 0 && !preferTie)
                    continue;
                long ssd = 0;
                int[] patch = patches[t];
                for (int row = 0; row < Side; row++)
                {
                    int start = window.Position + row * Width;
                    for (int x = 0; x < Side; x++)
                    {
                        long d = field[start + x] - patch[row * Side + x];
                        ssd += d * d;
                    }
                    if (ssd > best || (ssd == best && !preferTie))
                        break;
                }
                if (ssd < best || (ssd == best && preferTie))
                    (best, bestTransform, position) = (ssd, t, window.Position);
            }
            if (best == 0 && bestTransform == 0)
                break; // Exact sums lie on the right, ordered by position.
        }
        int maximum = 0;
        for (int i = 0; i < Count; i++)
            maximum = Math.Max(maximum, Math.Abs(field[position + i / Side * Width + i % Side] - patches[bestTransform][i]));
        double squared = best / (double)(Scale * Scale);
        // The historical meanAbsZd ledger field stores RMS error.
        return new($"{target.TileX}_{target.TileY}", position / Width, position % Width, squared,
            Math.Sqrt(squared / Count), maximum / (double)Scale, Names[bestTransform], best == 0, map, build);
    }
}
