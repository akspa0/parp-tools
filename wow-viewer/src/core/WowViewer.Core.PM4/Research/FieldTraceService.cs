using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Traces registered candidate fields from PM4 bytes to spatial support. Raw observations,
/// classification and liquid values remain independently attributable by <see cref="ObservationKind"/>.
/// </summary>
public static class FieldTraceService
{
    private const float YardsPerMprrCell = 533.33333f / 512f;

    public static IReadOnlyList<FieldObservation> TraceFile(
        string pm4Path,
        string tileLabel,
        string sourceDigest,
        int maxRawBytesPerChunk = 16)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Path);

        Pm4ResearchDocument document = Pm4ResearchReader.ReadFile(pm4Path);
        var observations = new List<FieldObservation>();

        Pm4ChunkRecord? mprr = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        if (mprr is not null)
        {
            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprr.Payload);
            foreach (MprrBlock16 block in blocks.Where(static b => b.IsLeaf && b.BoundsOrdered).Take(256))
            {
                int offset = block.BlockIndex * 16;
                float cellX = (block.MinX + 0.5f) * YardsPerMprrCell;
                float cellY = (block.MinY + 0.5f) * YardsPerMprrCell;

                observations.Add(new FieldObservation(
                    "H-01", ObservationKind.Classification, tileLabel, sourceDigest,
                    cellX, cellY, null, null, false, false,
                    $"MPRR+{offset}+0x03 flags=0x{block.HighFlags:X2}"));

                observations.Add(new FieldObservation(
                    "H-02", ObservationKind.Classification, tileLabel, sourceDigest,
                    cellX, cellY, null, null, false, false,
                    $"MPRR+{offset} bounds=({block.MinX},{block.MinY})..({block.MaxX},{block.MaxY})"));

                if (block.IsLiquid && block.LiquidHeightQuarterYards != -1)
                {
                    observations.Add(new FieldObservation(
                        "H-02", ObservationKind.LiquidSurface, tileLabel, sourceDigest,
                        cellX, cellY, block.LiquidHeightQuarterYards / 4f, "yards", false, false,
                        $"MPRR+{offset}+0x04 quarterYards={block.LiquidHeightQuarterYards}"));
                }
            }
        }

        AddRawBytes(observations, document, "MPRL", "H-03", tileLabel, sourceDigest, maxRawBytesPerChunk);
        AddRawBytes(observations, document, "MSLK", "H-04", tileLabel, sourceDigest, maxRawBytesPerChunk);
        AddRawBytes(observations, document, "MSCN", "H-05", tileLabel, sourceDigest, maxRawBytesPerChunk);

        return observations;
    }

    private static void AddRawBytes(
        List<FieldObservation> observations,
        Pm4ResearchDocument document,
        string signature,
        string hypothesisId,
        string tileLabel,
        string sourceDigest,
        int maxBytes)
    {
        Pm4ChunkRecord? chunk = document.Chunks.FirstOrDefault(c => c.Signature == signature);
        if (chunk is null || chunk.Payload.Length == 0)
            return;

        int count = Math.Min(maxBytes, chunk.Payload.Length);
        for (int i = 0; i < count; i++)
        {
            observations.Add(new FieldObservation(
                hypothesisId, ObservationKind.RawByte, tileLabel, sourceDigest,
                null, null, null, null, false, false,
                $"{signature}+0x{i:X2}=0x{chunk.Payload[i]:X2} (chunk data offset 0x{chunk.DataOffset:X})"));
        }
    }
}
