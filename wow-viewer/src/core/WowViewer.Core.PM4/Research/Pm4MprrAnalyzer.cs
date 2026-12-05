using System.Buffers.Binary;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Parses <c>MPRR</c> as the fixed 16-byte quadtree it is, instead of slicing it on
/// <c>Value1 == 0xFFFF</c>.
/// </summary>
/// <remarks>
/// The previous analyzer treated <c>MPRR</c> as a sentinel-delimited run list. That framing cut
/// through the middle of 16-byte blocks (<c>0xFFFF</c> sits at word pair <c>[1]</c>, index
/// <c>% 4 == 1</c>) and fused leaf bounds, child pointers, and leaf ranges into illusory
/// <c>4k + 3</c> runs. Phase 0 measured every <c>MPRR</c> chunk as an exact multiple of 16 bytes:
/// leaves carry an <c>MPRL</c> range plus a 512x512 cell rectangle, and internal nodes carry four
/// 16-byte block indices. This analyzer reports that structure directly.
/// </remarks>
public static class Pm4MprrAnalyzer
{
    /// <summary>Parses a raw <c>MPRR</c> payload into fixed 16-byte blocks.</summary>
    public static IReadOnlyList<MprrBlock16> ParseBlocks(ReadOnlySpan<byte> payload)
    {
        int blockCount = payload.Length / 16;
        var blocks = new List<MprrBlock16>(blockCount);
        for (int index = 0; index < blockCount; index++)
        {
            int offset = index * 16;
            ushort pair0Low = BinaryPrimitives.ReadUInt16LittleEndian(payload[offset..(offset + 2)]);
            ushort pair0High = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 2)..(offset + 4)]);
            ushort pair1Low = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 4)..(offset + 6)]);
            ushort pair1High = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 6)..(offset + 8)]);
            ushort pair2Low = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 8)..(offset + 10)]);
            ushort pair2High = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 10)..(offset + 12)]);
            ushort pair3Low = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 12)..(offset + 14)]);
            ushort pair3High = BinaryPrimitives.ReadUInt16LittleEndian(payload[(offset + 14)..(offset + 16)]);

            MprrBlockKind kind = MprrBlock16.Classify(
                pair0Low, pair0High,
                pair1Low, pair1High,
                pair2Low, pair2High,
                pair3Low, pair3High,
                blockCount);

            blocks.Add(new MprrBlock16(
                index,
                pair0Low, pair0High,
                pair1Low, pair1High,
                pair2Low, pair2High,
                pair3Low, pair3High,
                kind));
        }

        return blocks;
    }

    /// <summary>Parses one PM4 file's <c>MPRR</c> chunk into fixed 16-byte blocks.</summary>
    public static IReadOnlyList<MprrBlock16> ParseFile(string path)
    {
        Pm4ResearchDocument document = Pm4ResearchReader.ReadFile(path);
        Pm4ChunkRecord? chunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        return chunk is null ? [] : ParseBlocks(chunk.Payload);
    }

    public static Pm4MprrReport AnalyzeDirectory(string inputDirectory)
    {
        string resolvedDirectory = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);

        int filesWithMprr = 0;
        long totalBlocks = 0;
        long leafBlocks = 0, internalBlocks = 0, flaggedVariantBlocks = 0, unclassifiedBlocks = 0;
        long orderedLeafBounds = 0, leafBoundsIn512Grid = 0;
        long liquidLeaves = 0, liquidLeavesWithHeight = 0;
        long mprlRangeCovered = 0, mprlRangeTotal = 0, mprlRangeOverlaps = 0, mprlRangeOutOfRange = 0;
        long internalPointerValid = 0, internalPointerTotal = 0;
        var leafTypes = new Dictionary<byte, int>();
        var blockKinds = new Dictionary<MprrBlockKind, int>();

        foreach (string path in Directory
            .EnumerateFiles(resolvedDirectory, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName))
        {
            Pm4ResearchDocument document = Pm4ResearchReader.ReadFile(path);
            Pm4ChunkRecord? chunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (chunk is null || chunk.Payload.Length == 0)
                continue;

            filesWithMprr++;
            IReadOnlyList<MprrBlock16> blocks = ParseBlocks(chunk.Payload);
            totalBlocks += blocks.Count;

            int mprlCount = document.KnownChunks.Mprl.Count;
            mprlRangeTotal += mprlCount;
            var coverage = new int[mprlCount];

            foreach (MprrBlock16 block in blocks)
            {
                AddCount(blockKinds, block.Kind);
                switch (block.Kind)
                {
                    case MprrBlockKind.Leaf:
                    case MprrBlockKind.FlaggedVariant:
                        leafBlocks++;
                        AddCount(leafTypes, block.HighFlags);
                        if (block.BoundsOrdered)
                            orderedLeafBounds++;
                        if (block.MaxX < 512 && block.MaxY < 512)
                            leafBoundsIn512Grid++;
                        if (block.IsLiquid)
                        {
                            liquidLeaves++;
                            if (block.LiquidHeightQuarterYards != -1)
                                liquidLeavesWithHeight++;
                        }

                        if (block.MprlCount > 0)
                        {
                            int first = block.MprlFirstIndex;
                            int end = first + block.MprlCount;
                            if (first < 0 || end > mprlCount)
                            {
                                mprlRangeOutOfRange++;
                            }
                            else
                            {
                                for (int i = first; i < end; i++)
                                    coverage[i]++;
                            }
                        }

                        if (block.Kind == MprrBlockKind.FlaggedVariant)
                            flaggedVariantBlocks++;
                        break;

                    case MprrBlockKind.InternalQuadtree:
                        internalBlocks++;
                        foreach (int child in block.ChildBlockIndices)
                        {
                            internalPointerTotal++;
                            if (child >= 0 && child < blocks.Count)
                                internalPointerValid++;
                        }
                        break;

                    default:
                        unclassifiedBlocks++;
                        break;
                }
            }

            foreach (int count in coverage)
            {
                if (count == 1)
                    mprlRangeCovered++;
                else if (count > 1)
                    mprlRangeOverlaps++;
            }
        }

        IReadOnlyList<Pm4ValueFrequency> leafTypeHistogram = leafTypes
            .OrderByDescending(static kv => kv.Value)
            .ThenBy(static kv => kv.Key)
            .Select(static kv => new Pm4ValueFrequency($"0x{kv.Key:X2}", kv.Value))
            .ToList();

        IReadOnlyList<Pm4ValueFrequency> blockKindHistogram = blockKinds
            .OrderBy(static kv => kv.Key)
            .Select(static kv => new Pm4ValueFrequency(kv.Key.ToString(), kv.Value))
            .ToList();

        return new Pm4MprrReport(
            resolvedDirectory,
            filesWithMprr,
            totalBlocks,
            leafBlocks,
            internalBlocks,
            flaggedVariantBlocks,
            unclassifiedBlocks,
            orderedLeafBounds,
            leafBoundsIn512Grid,
            liquidLeaves,
            liquidLeavesWithHeight,
            mprlRangeCovered,
            mprlRangeTotal,
            mprlRangeOverlaps,
            mprlRangeOutOfRange,
            internalPointerValid,
            internalPointerTotal,
            leafTypeHistogram,
            blockKindHistogram,
            [
                "MPRR is parsed as fixed 16-byte blocks; no 0xFFFF run slicing is performed.",
                "Leaf type is the byte at +0x03 (high byte of Pair0High); 0 marks an internal quadtree node.",
                "Leaf Pair[1] == (0xFFFF, 0x0000) is a non-liquid leaf; liquid leaves carry type bit 0x08 and a quarter-yard height at +0x04.",
                "Internal nodes store four 16-byte block indices in the low words of each pair.",
                "Leaf rectangles are 512x512 tile-grid cells (0..511), not 768x768."
            ]);
    }

    private static void AddCount<TKey>(Dictionary<TKey, int> counts, TKey key)
        where TKey : notnull
    {
        counts.TryGetValue(key, out int existing);
        counts[key] = existing + 1;
    }
}
