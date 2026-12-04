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

    private sealed class SlotAccumulator(int slot)
    {
        private readonly int[] _hits = new int[8];
        private readonly int[] _samples = new int[8];
        private int _controlHits;
        private int _controlSamples;

        public void Observe(WlBlock source, WlBlock neighbor, int subIndex)
        {
            for (int edge = 0; edge < 4; edge++)
            {
                for (int order = 0; order < 2; order++)
                {
                    int config = edge * 2 + order;
                    int position = order == 0 ? subIndex : 3 - subIndex;
                    Vector3 a = source.Vertices[VertexIndex(edge, position)];
                    Vector3 b = neighbor.Vertices[VertexIndex(OppositeEdge(edge), position)];
                    _samples[config]++;
                    if (Vector3.Distance(a, b) <= SnapTolerance)
                        _hits[config]++;
                }
            }
        }

        public void ObserveControl(WlBlock source, WlBlock neighbor, int subIndex)
        {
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
            for (int i = 1; i < 8; i++)
            {
                double rate = _samples[i] == 0 ? 0 : (double)_hits[i] / _samples[i];
                double bestRate = _samples[best] == 0 ? 0 : (double)_hits[best] / _samples[best];
                if (rate > bestRate)
                    best = i;
            }

            string[] edgeNames = ["S", "E", "N", "W"];
            return new WlWeldSlotResult(
                slot,
                edgeNames[best / 2],
                best % 2 == 0 ? "same" : "reversed",
                _hits[best],
                _samples[best],
                _samples[best] == 0 ? 0 : (double)_hits[best] / _samples[best],
                _controlHits,
                _controlSamples,
                _controlSamples == 0 ? 0 : (double)_controlHits / _controlSamples);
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
    double ControlHitFraction);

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
