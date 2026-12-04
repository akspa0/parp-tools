using System.Numerics;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Read-only Exp W1 probe: discovers the geometric meaning of WL* Data[0..63] weld slots.
/// </summary>
/// <remarks>
/// Each 8-byte record is { int32 neighborBlockIndex, uint32 subIndex }. The probe tests, for every
/// slot 0..15, which block edge (S/E/N/W) and which sub-index ordering makes the two blocks share a
/// boundary vertex. A deterministic shuffled-neighbour control is reported alongside the real hit
/// rate so a coincidental mapping cannot be mistaken for the weld graph.
/// </remarks>
public static class WlWeldSlotProbe
{
    private const float SnapTolerance = 0.1f;

    public static WlWeldSlotReport AnalyzeDirectory(string inputDirectory, int maxFiles = 0)
    {
        var files = Directory
            .EnumerateFiles(inputDirectory, "*.wl*", SearchOption.TopDirectoryOnly)
            .Where(static path => path.EndsWith(".wlw", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wll", StringComparison.OrdinalIgnoreCase))
            .OrderBy(Path.GetFileName)
            .ToList();
        if (maxFiles > 0 && files.Count > maxFiles)
            files = files.Take(maxFiles).ToList();

        var slotAccumulators = Enumerable.Range(0, 16).Select(static i => new SlotAccumulator(i)).ToArray();
        var rng = new Random(20261204);
        long filesRead = 0, blocks = 0, links = 0, validNeighbors = 0, missingNeighbors = 0;
        long subIndexOutOfRange = 0, trailingPaddingNonZero = 0;
        var subIndexCounts = new Dictionary<int, int>();
        var versionCounts = new Dictionary<int, int>();

        foreach (string path in files)
        {
            WlFile file;
            try
            {
                file = WlFileReader.Read(path);
            }
            catch (Exception)
            {
                continue;
            }

            filesRead++;
            AddCount(versionCounts, file.Header.Version);
            blocks += file.Blocks.Count;

            for (int i = 0; i < file.Blocks.Count; i++)
            {
                WlBlock block = file.Blocks[i];
                for (int d = 64; d < 80; d++)
                {
                    if (block.Data[d] != 0)
                        trailingPaddingNonZero++;
                }

                for (int slot = 0; slot < 16; slot++)
                {
                    int neighbor = DecodeNeighbor(block.Data, slot);
                    int subIndex = block.Data[slot * 4 + 2];
                    links++;
                    AddCount(subIndexCounts, subIndex);
                    if (subIndex is < 0 or > 3)
                        subIndexOutOfRange++;
                    if (neighbor < 0)
                    {
                        missingNeighbors++;
                        continue;
                    }
                    if (neighbor >= file.Blocks.Count)
                    {
                        missingNeighbors++;
                        continue;
                    }

                    validNeighbors++;
                    WlBlock other = file.Blocks[neighbor];
                    slotAccumulators[slot].Observe(block, other, subIndex);

                    // Negative control: substitute a different block from the same file.
                    int shuffled = rng.Next(file.Blocks.Count);
                    if (shuffled != neighbor)
                        slotAccumulators[slot].ObserveControl(block, file.Blocks[shuffled], subIndex);
                }
            }
        }

        var slots = slotAccumulators.Select(static accumulator => accumulator.ToResult()).ToList();
        double realHitRate = slots.Sum(static s => s.BestHits) == 0
            ? 0
            : (double)slots.Sum(static s => s.BestHits) / Math.Max(1, slots.Sum(static s => s.BestSamples));
        double controlHitRate = slots.Sum(static s => s.ControlHits) == 0
            ? 0
            : (double)slots.Sum(static s => s.ControlHits) / Math.Max(1, slots.Sum(static s => s.ControlSamples));

        return new WlWeldSlotReport(
            inputDirectory,
            filesRead,
            blocks,
            links,
            validNeighbors,
            missingNeighbors,
            subIndexOutOfRange,
            trailingPaddingNonZero,
            realHitRate,
            controlHitRate,
            slots,
            subIndexCounts.OrderBy(static kv => kv.Key).Select(static kv =>
                new WlValueFrequency(kv.Key.ToString(), kv.Value)).ToList(),
            versionCounts.OrderBy(static kv => kv.Key).Select(static kv =>
                new WlValueFrequency(kv.Key.ToString(), kv.Value)).ToList());
    }

    private static int DecodeNeighbor(ushort[] data, int slot)
    {
        uint raw = (uint)data[slot * 4] | ((uint)data[slot * 4 + 1] << 16);
        return unchecked((int)raw);
    }

    private static void AddCount(Dictionary<int, int> counts, int key)
    {
        counts.TryGetValue(key, out int existing);
        counts[key] = existing + 1;
    }

    /// <summary>Vertex index for an edge (0=S,1=E,2=N,3=W) and position 0..3 along it.</summary>
    private static int VertexIndex(int edge, int position)
        => edge switch
        {
            0 => position,             // south row: (row 0, col position)
            1 => position * 4 + 3,     // east column: (row position, col 3)
            2 => 12 + position,        // north row: (row 3, col position)
            _ => position * 4          // west column: (row position, col 0)
        };

    private static int OppositeEdge(int edge) => (edge + 2) % 4;

    private static Vector3 Center(WlBlock block)
    {
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 vertex in block.Vertices)
            sum += vertex;
        return sum / block.Vertices.Length;
    }

    private sealed class SlotAccumulator(int slot)
    {
        // 4 edges x 4 positions x 2 orders = 32 configurations per slot.
        private readonly int[] _hits = new int[32];
        private readonly int[] _samples = new int[32];
        private int _controlHits;
        private int _controlSamples;
        private long _controlSharedHits, _controlSharedSamples;
        private long _sharedVertexLinks;
        private long _links;
        private readonly Dictionary<(int, int), int> _centerOffsets = [];
        private readonly Dictionary<int, int> _sharedSourceVertices = [];

        public void Observe(WlBlock source, WlBlock neighbor, int subIndex)
        {
            _links++;
            bool shared = false;
            for (int vi = 0; vi < source.Vertices.Length; vi++)
            {
                Vector3 a = source.Vertices[vi];
                foreach (Vector3 b in neighbor.Vertices)
                {
                    if (Vector3.Distance(a, b) <= SnapTolerance)
                    {
                        shared = true;
                        _sharedSourceVertices.TryGetValue(vi, out int vertexCount);
                        _sharedSourceVertices[vi] = vertexCount + 1;
                        break;
                    }
                }
                if (shared)
                    break;
            }
            if (shared)
                _sharedVertexLinks++;

            Vector3 ca = Center(source), cb = Center(neighbor);
            var offset = ((int)MathF.Round(cb.X - ca.X), (int)MathF.Round(cb.Y - ca.Y));
            _centerOffsets.TryGetValue(offset, out int count);
            _centerOffsets[offset] = count + 1;

            for (int edge = 0; edge < 4; edge++)
            {
                for (int position = 0; position < 4; position++)
                {
                    for (int order = 0; order < 2; order++)
                    {
                        int config = (edge * 4 + position) * 2 + order;
                        int neighborPosition = order == 0 ? position : 3 - position;
                        Vector3 a = source.Vertices[VertexIndex(edge, position)];
                        Vector3 b = neighbor.Vertices[VertexIndex(OppositeEdge(edge), neighborPosition)];
                        _samples[config]++;
                        if (Vector3.Distance(a, b) <= SnapTolerance)
                            _hits[config]++;
                    }
                }
            }
        }

        public void ObserveControl(WlBlock source, WlBlock neighbor, int subIndex)
        {
            _controlSharedSamples++;
            foreach (Vector3 a in source.Vertices)
            {
                foreach (Vector3 b in neighbor.Vertices)
                {
                    if (Vector3.Distance(a, b) <= SnapTolerance)
                    {
                        _controlSharedHits++;
                        goto controlDone;
                    }
                }
            }
        controlDone:
            for (int edge = 0; edge < 4; edge++)
            {
                int position = subIndex;
                Vector3 a = source.Vertices[VertexIndex(edge, position)];
                Vector3 b = neighbor.Vertices[VertexIndex(OppositeEdge(edge), position)];
                _controlSamples++;
                if (Vector3.Distance(a, b) <= SnapTolerance)
                    _controlHits++;
            }
        }

        public WlWeldSlotResult ToResult()
        {
            int best = 0;
            for (int i = 1; i < 32; i++)
            {
                double rate = _samples[i] == 0 ? 0 : (double)_hits[i] / _samples[i];
                double bestRate = _samples[best] == 0 ? 0 : (double)_hits[best] / _samples[best];
                if (rate > bestRate)
                    best = i;
            }

            string[] edgeNames = ["S", "E", "N", "W"];
            int edge = best / 8;
            int position = (best / 2) % 4;
            return new WlWeldSlotResult(
                slot,
                edgeNames[edge],
                $"pos{position}:{(best % 2 == 0 ? "same" : "reversed")}",
                _hits[best],
                _samples[best],
                _samples[best] == 0 ? 0 : (double)_hits[best] / _samples[best],
                _controlHits,
                _controlSamples,
                _controlSamples == 0 ? 0 : (double)_controlHits / _controlSamples,
                _links == 0 ? 0 : (double)_sharedVertexLinks / _links,
                _centerOffsets.OrderByDescending(static kv => kv.Value).Take(3)
                    .Select(static kv => new WlValueFrequency($"({kv.Key.Item1},{kv.Key.Item2})", kv.Value)).ToList(),
                _sharedSourceVertices.OrderByDescending(static kv => kv.Value).Take(4)
                    .Select(static kv => new WlValueFrequency($"v{kv.Key}", kv.Value)).ToList(),
                _controlSharedSamples == 0 ? 0 : (double)_controlSharedHits / _controlSharedSamples);
        }
    }
}

public sealed record WlValueFrequency(string Value, long Count);

public sealed record WlWeldSlotResult(
    int Slot,
    string BestEdge,
    string PositionOrder,
    long BestHits,
    long BestSamples,
    double BestHitFraction,
    long ControlHits,
    long ControlSamples,
    double ControlHitFraction,
    double SharedVertexFraction,
    IReadOnlyList<WlValueFrequency> TopCenterOffsets,
    IReadOnlyList<WlValueFrequency> TopSharedSourceVertices,
    double ControlSharedVertexFraction);

public sealed record WlWeldSlotReport(
    string InputDirectory,
    long FilesRead,
    long Blocks,
    long Links,
    long ValidNeighbors,
    long MissingNeighbors,
    long SubIndexOutOfRange,
    long TrailingPaddingNonZero,
    double RealHitFraction,
    double ControlHitFraction,
    IReadOnlyList<WlWeldSlotResult> Slots,
    IReadOnlyList<WlValueFrequency> SubIndexCounts,
    IReadOnlyList<WlValueFrequency> VersionCounts);
