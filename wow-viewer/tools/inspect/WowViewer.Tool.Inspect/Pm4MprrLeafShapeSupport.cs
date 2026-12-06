using System.Buffers.Binary;
using System.Globalization;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Read-only Spec 279 T022 probe for the MPRR adaptive quadtree. Reports per tile: leaf-rectangle
/// size histogram, quadtree depth distribution, an exact 512x512 partition test, and the association
/// between small leaves and steep donor-ADT normals when a companion ADT exists.
/// </summary>
/// <remarks>
/// Inputs are opened read-only; no production reader, terrain grid or mesh is modified. Leaf bounds
/// and child pointers come from <see cref="Pm4MprrAnalyzer.ParseFile"/>. Donor normals are decoded
/// from the companion ADT's MCNR subchunks with the era-correct component order (alpha v4 stores
/// X,Z,Y non-interleaved; LK v18 stores X,Y,Z interleaved). Steepness uses the same threshold as
/// <see cref="MprrTerrainGrid.SteepNormalZThreshold"/> so the result is comparable to Spec 304.
/// </remarks>
internal static class Pm4MprrLeafShapeSupport
{
    private const int GridSize = 512;
    private const int CellCount = GridSize * GridSize;
    private const int ChunkCells = 32;
    private const int McnkHeaderSize = 128;
    private const int NormalSampleCount = 145;
    private const int ShuffleSeed = 279;

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <file.pm4|directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        HashSet<string>? tiles = ParseTileFilter(Option(args, "--tiles"));
        string? adtDir = Option(args, "--adt-dir");

        var files = new List<string>();
        if (Directory.Exists(input))
        {
            adtDir ??= input;
            files.AddRange(Directory
                .GetFiles(input, "*.pm4", SearchOption.TopDirectoryOnly)
                .Where(p => tiles is null || tiles.Contains(TileOf(p)))
                .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase));
        }
        else if (File.Exists(input))
        {
            adtDir ??= Path.GetDirectoryName(Path.GetFullPath(input))!;
            files.Add(input);
        }
        else
        {
            Console.Error.WriteLine($"Error: input path not found: {input}");
            Environment.ExitCode = 1;
            return;
        }

        if (files.Count == 0)
        {
            Console.Error.WriteLine("Error: no PM4 files matched the requested tiles.");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine("MPRR adaptive-leaf-shape probe (read-only; Spec 279 T022)");
        Console.WriteLine($"steep criterion: donor normal Z < {MprrTerrainGrid.SteepNormalZThreshold:0.0000} (Titi 53 deg)");
        Console.WriteLine($"files: {files.Count}");
        Console.WriteLine();

        foreach (string file in files)
            AnalyzeFile(file, adtDir!);
    }

    private static void AnalyzeFile(string path, string adtDir)
    {
        string tile = TileOf(path);
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(path);
        int blockCount = blocks.Count;

        int leafCount = 0, internalCount = 0, unclassifiedCount = 0, unorderedLeaves = 0;
        long nonSquareLeaves = 0, nonPowerOfTwoLeaves = 0;
        var sizes = new Dictionary<(int W, int H), (int Leaves, long Cells)>();

        foreach (MprrBlock16 block in blocks)
        {
            if (block.IsLeaf)
            {
                leafCount++;
                if (!block.BoundsOrdered)
                {
                    unorderedLeaves++;
                    continue;
                }

                int w = block.MaxX - block.MinX + 1;
                int h = block.MaxY - block.MinY + 1;
                sizes.TryGetValue((w, h), out var current);
                sizes[(w, h)] = (current.Leaves + 1, current.Cells + ((long)w * h));
                if (w != h)
                    nonSquareLeaves++;
                if (!IsPowerOfTwo(w) || !IsPowerOfTwo(h))
                    nonPowerOfTwoLeaves++;
            }
            else if (block.IsInternalQuadtree)
            {
                internalCount++;
            }
            else
            {
                unclassifiedCount++;
            }
        }

        Console.WriteLine($"=== tile {tile}  file={Path.GetFileName(path)}");
        Console.WriteLine($"blocks={blockCount} leaves={leafCount} internal={internalCount} unclassified={unclassifiedCount}");
        Console.WriteLine($"leaf shapes: distinct={sizes.Count} nonSquare={nonSquareLeaves} nonPowerOfTwo={nonPowerOfTwoLeaves} unordered={unorderedLeaves}");

        Console.WriteLine("leaf size histogram (w x h : leaves : cells):");
        foreach (var row in sizes.OrderByDescending(static kv => kv.Key.W).ThenBy(static kv => kv.Key.H))
            Console.WriteLine($"  {row.Key.W,2}x{row.Key.H,-2} : {row.Value.Leaves,6} : {row.Value.Cells,8}");

        PrintPartition(blocks);
        PrintDepth(blocks, leafCount);

        string adtPath = Path.Combine(adtDir, $"development_{tile}.adt");
        float[]? normalZ = TryReadDonorNormalZ(adtPath, out string donorInfo);
        if (normalZ is null)
        {
            Console.WriteLine($"donor ADT: none ({donorInfo})");
        }
        else
        {
            Console.WriteLine($"donor ADT: {donorInfo}");
            PrintNormalCorrelation(blocks, normalZ);
        }

        Console.WriteLine();
    }

    private static void PrintPartition(IReadOnlyList<MprrBlock16> blocks)
    {
        var coverage = new int[CellCount];
        long areaSum = 0;
        int includedLeaves = 0;

        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf || !block.BoundsOrdered)
                continue;

            includedLeaves++;
            for (int y = block.MinY; y <= block.MaxY; y++)
            {
                for (int x = block.MinX; x <= block.MaxX; x++)
                {
                    coverage[(y * GridSize) + x]++;
                    areaSum++;
                }
            }
        }

        int gaps = 0, overlapCells = 0, maxCoverage = 0;
        foreach (int count in coverage)
        {
            if (count == 0)
                gaps++;
            else if (count > 1)
                overlapCells++;
            if (count > maxCoverage)
                maxCoverage = count;
        }

        bool exact = areaSum == CellCount && gaps == 0 && overlapCells == 0 && maxCoverage == 1;
        Console.WriteLine($"partition: leavesIncluded={includedLeaves} leafAreaSum={areaSum} expected={CellCount} " +
                          $"gaps={gaps} overlapCells={overlapCells} maxCoverage={maxCoverage} exactOnce={exact}");
    }

    private static void PrintDepth(IReadOnlyList<MprrBlock16> blocks, int leafCount)
    {
        int blockCount = blocks.Count;
        var inDegree = new int[blockCount];
        int childTotal = 0, childValid = 0, childSelf = 0;

        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsInternalQuadtree)
                continue;

            foreach (int child in block.ChildBlockIndices)
            {
                childTotal++;
                if (child == block.BlockIndex)
                    childSelf++;
                if (child >= 0 && child < blockCount)
                {
                    inDegree[child]++;
                    childValid++;
                }
            }
        }

        int[] roots = Enumerable.Range(0, blockCount).Where(i => inDegree[i] == 0).ToArray();
        var depth = new int[blockCount];
        Array.Fill(depth, -1);
        var queue = new Queue<(int Index, int Depth)>();
        foreach (int root in roots)
            queue.Enqueue((root, 0));

        var depthHistogram = new Dictionary<int, (int Leaves, long Cells)>();
        int reachableLeaves = 0, maxDepth = -1, multiParent = 0, repeatedEdge = 0;

        while (queue.Count > 0)
        {
            (int index, int nodeDepth) = queue.Dequeue();
            if (depth[index] >= 0)
            {
                if (depth[index] != nodeDepth)
                    multiParent++;
                else
                    repeatedEdge++;
                continue;
            }

            depth[index] = nodeDepth;
            MprrBlock16 block = blocks[index];
            if (block.IsLeaf)
            {
                reachableLeaves++;
                if (nodeDepth > maxDepth)
                    maxDepth = nodeDepth;
                long cells = block.BoundsOrdered
                    ? (long)(block.MaxX - block.MinX + 1) * (block.MaxY - block.MinY + 1)
                    : 0;
                depthHistogram.TryGetValue(nodeDepth, out var current);
                depthHistogram[nodeDepth] = (current.Leaves + 1, current.Cells + cells);
            }
            else if (block.IsInternalQuadtree)
            {
                foreach (int child in block.ChildBlockIndices)
                {
                    if (child >= 0 && child < blockCount)
                        queue.Enqueue((child, nodeDepth + 1));
                }
            }
        }

        Console.WriteLine($"quadtree: roots={roots.Length} rootIdx=[{string.Join(",", roots.Take(8))}] " +
                          $"childPtrs={childTotal} valid={childValid} selfRefs={childSelf} " +
                          $"multiParent={multiParent} repeatedEdge={repeatedEdge}");
        Console.WriteLine($"depth: reachableLeaves={reachableLeaves} unreachableLeaves={leafCount - reachableLeaves} maxDepth={maxDepth}");
        Console.WriteLine("depth histogram (depth : leaves : cells):");
        foreach (var row in depthHistogram.OrderBy(static kv => kv.Key))
            Console.WriteLine($"  {row.Key,2} : {row.Value.Leaves,6} : {row.Value.Cells,8}");
    }

    private static void PrintNormalCorrelation(IReadOnlyList<MprrBlock16> blocks, float[] normalZ)
    {
        var cellClass = new int[CellCount];
        Array.Fill(cellClass, -1);
        var leafCounts = new long[7];

        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf || !block.BoundsOrdered)
                continue;

            int width = block.MaxX - block.MinX + 1;
            int cls = width switch
            {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                16 => 4,
                32 => 5,
                _ => -2
            };
            int countIndex = cls == -2 ? 6 : cls;
            leafCounts[countIndex]++;

            for (int y = block.MinY; y <= block.MaxY; y++)
            {
                for (int x = block.MinX; x <= block.MaxX; x++)
                    cellClass[(y * GridSize) + x] = cls;
            }
        }

        var stats = new BucketStat[7];
        for (int i = 0; i < stats.Length; i++)
            stats[i] = new BucketStat();

        long baseCells = 0, baseSteep = 0;
        double baseZSum = 0;
        var steepFlags = new List<bool>(CellCount);
        var smallFlags = new List<bool>(CellCount);

        for (int i = 0; i < CellCount; i++)
        {
            int cls = cellClass[i];
            if (cls < -1)
                continue;

            float z = normalZ[i];
            if (float.IsNaN(z))
                continue;

            bool steep = z < MprrTerrainGrid.SteepNormalZThreshold;
            baseCells++;
            if (steep)
                baseSteep++;
            baseZSum += z;

            int index = cls == -2 ? 6 : cls;
            stats[index].Cells++;
            if (steep)
                stats[index].Steep++;
            stats[index].ZSum += z;

            steepFlags.Add(steep);
            smallFlags.Add(cls is >= 0 and <= 1);
        }

        Console.WriteLine($"donor normals: coveredCellsWithNormal={baseCells} steepCells={baseSteep} " +
                          $"steepFrac={(baseCells == 0 ? "n/a" : (baseSteep / (double)baseCells).ToString("0.0000", CultureInfo.InvariantCulture))} " +
                          $"meanZ={(baseCells == 0 ? "n/a" : (baseZSum / baseCells).ToString("0.0000", CultureInfo.InvariantCulture))}");
        Console.WriteLine("size bucket | leaves | cells | steepCells | steepFrac | meanZ");
        string[] labels = ["1x1", "2x2", "4x4", "8x8", "16x16", "32x32", "other"];
        for (int i = 0; i < stats.Length; i++)
        {
            BucketStat stat = stats[i];
            if (stat.Cells == 0)
                continue;
            Console.WriteLine($"  {labels[i],-6} | {leafCounts[i],6} | {stat.Cells,6} | {stat.Steep,10} | " +
                              $"{(stat.Steep / (double)stat.Cells):0.0000} | {(stat.ZSum / stat.Cells):0.0000}");
        }

        double smallFrac = Fraction(stats[0].Steep + stats[1].Steep, stats[0].Cells + stats[1].Cells);
        double largeFrac = Fraction(stats[4].Steep + stats[5].Steep, stats[4].Cells + stats[5].Cells);
        Console.WriteLine($"small(1x1+2x2) steepFrac={smallFrac:0.0000} large(16x16+32x32) steepFrac={largeFrac:0.0000} " +
                          $"ratio={(largeFrac > 0 ? smallFrac / largeFrac : double.NaN):0.00}");

        // Control with power: keep steepness fixed at each cell, shuffle the size labels with a
        // deterministic seed. A real size/steepness association must disappear under this control.
        int count = steepFlags.Count;
        int[] order = Enumerable.Range(0, count).ToArray();
        var rng = new Random(ShuffleSeed);
        for (int i = count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        long controlSmall = 0, controlSmallSteep = 0, controlLarge = 0, controlLargeSteep = 0;
        for (int i = 0; i < count; i++)
        {
            bool steep = steepFlags[i];
            if (smallFlags[order[i]])
            {
                controlSmall++;
                if (steep)
                    controlSmallSteep++;
            }
            else
            {
                controlLarge++;
                if (steep)
                    controlLargeSteep++;
            }
        }

        double controlSmallFrac = Fraction(controlSmallSteep, controlSmall);
        double controlLargeFrac = Fraction(controlLargeSteep, controlLarge);
        Console.WriteLine($"control shuffled-size-labels seed={ShuffleSeed}: small={controlSmallFrac:0.0000} " +
                          $"large={controlLargeFrac:0.0000} diff={controlSmallFrac - controlLargeFrac:+0.0000;-0.0000;0.0000}");
    }

    private static float[]? TryReadDonorNormalZ(string path, out string info)
    {
        info = "";
        if (!File.Exists(path))
        {
            info = $"no companion file at {path}";
            return null;
        }

        byte[] data = File.ReadAllBytes(path);
        if (data.Length < 8)
        {
            info = "truncated ADT";
            return null;
        }

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(4, 4));
        var descriptors = new List<(int Offset, int Size, int X, int Y)>();
        int position = 0;

        while (position + 8 <= data.Length)
        {
            string signature = ReadFourCc(data, position);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size > (uint)(data.Length - position - 8))
                break;

            if (signature == "MCNK")
            {
                int payload = position + 8;
                int end = payload + (int)size;
                int chunkX = -1, chunkY = -1;
                if (payload + 12 <= end)
                {
                    chunkX = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 4, 4));
                    chunkY = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 8, 4));
                }

                bool found = false;
                int sub = payload + McnkHeaderSize;
                while (sub + 8 <= end)
                {
                    string subSignature = ReadFourCc(data, sub);
                    uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(sub + 4, 4));
                    if (subSize > (uint)(end - sub - 8))
                        break;
                    if (subSignature == "MCNR")
                    {
                        found = true;
                        if (subSize >= 435 && IsChunkIndex(chunkX, chunkY))
                            descriptors.Add((sub + 8, (int)subSize, chunkX, chunkY));
                        break;
                    }
                    sub += 8 + (int)subSize;
                }

                if (!found && IsChunkIndex(chunkX, chunkY))
                {
                    // Sparse chunks can omit padding; fall back to a signature scan inside MCNK.
                    int scan = payload + McnkHeaderSize;
                    while (scan + 8 <= end)
                    {
                        if (ReadFourCc(data, scan) == "MCNR")
                        {
                            uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(scan + 4, 4));
                            if (subSize >= 435 && scan + 8 + 435 <= end)
                                descriptors.Add((scan + 8, (int)subSize, chunkX, chunkY));
                            break;
                        }
                        scan++;
                    }
                }
            }

            position += 8 + (int)size;
        }

        if (descriptors.Count == 0)
        {
            info = $"{Path.GetFileName(path)} MVER={version}: no usable MCNR subchunks";
            return null;
        }

        // MVER alone does not decide MCNR component order in this corpus: the development ADTs
        // declare MVER=4 but store flat normals as (0,0,127), i.e. up at byte +2. Detect the up
        // byte from the data (largest mean absolute component) instead of trusting the version.
        (int Offset, int Size, int X, int Y) first = descriptors[0];
        var magnitude = new long[3];
        for (int i = 0; i < NormalSampleCount; i++)
        {
            int source = first.Offset + (i * 3);
            for (int component = 0; component < 3; component++)
                magnitude[component] += Math.Abs((int)(sbyte)data[source + component]);
        }

        int upByte = 0;
        if (magnitude[1] > magnitude[upByte]) upByte = 1;
        if (magnitude[2] > magnitude[upByte]) upByte = 2;
        bool alphaLayout = upByte == 1; // alpha X,Z,Y is non-interleaved; LK X,Y,Z is interleaved

        var field = new float[CellCount];
        Array.Fill(field, float.NaN);
        foreach (var descriptor in descriptors)
            FillChunkNormals(field, data, descriptor.Offset, descriptor.Size, descriptor.X, descriptor.Y, upByte, alphaLayout);

        info = $"{Path.GetFileName(path)} MVER={version} MCNR upByte=+{upByte} " +
               $"({(alphaLayout ? "alpha XZY non-interleaved" : "LK XYZ interleaved")}), " +
               $"chunks={descriptors.Count}, samples={descriptors.Count * NormalSampleCount}";
        return field;
    }

    private static void FillChunkNormals(
        float[] field, byte[] data, int mcnrOffset, int mcnrSize, int chunkX, int chunkY, int upByte, bool alphaLayout)
    {
        Span<float> z = stackalloc float[NormalSampleCount];
        int end = mcnrOffset + mcnrSize;

        if (alphaLayout)
        {
            // Alpha MCNR is non-interleaved: 81 outer normals (rows 0,2,...,16) then 64 inner
            // normals (rows 1,3,...,15). Up component is byte +1 (X,Z,Y disk order).
            int destination = 0;
            for (int row = 0; row < 17; row++)
            {
                if ((row & 1) == 0)
                {
                    int outerRow = row / 2;
                    for (int col = 0; col < 9; col++)
                    {
                        int source = mcnrOffset + ((outerRow * 9) + col) * 3;
                        z[destination++] = source + upByte < end ? (sbyte)data[source + upByte] / 127f : float.NaN;
                    }
                }
                else
                {
                    int innerRow = row / 2;
                    for (int col = 0; col < 8; col++)
                    {
                        int source = mcnrOffset + (81 * 3) + ((innerRow * 8) + col) * 3;
                        z[destination++] = source + upByte < end ? (sbyte)data[source + upByte] / 127f : float.NaN;
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < NormalSampleCount; i++)
            {
                int source = mcnrOffset + (i * 3);
                z[i] = source + upByte < end ? (sbyte)data[source + upByte] / 127f : float.NaN;
            }
        }

        // Staggered lattice: even rows sample x = 0,4,...,32; odd rows x = 2,6,...,30.
        // Nearest-sample fill gives every 1-yard MPRR cell a donor normal Z.
        for (int localY = 0; localY < ChunkCells; localY++)
        {
            int row = Math.Clamp((localY + 1) / 2, 0, 16);
            for (int localX = 0; localX < ChunkCells; localX++)
            {
                int sample;
                if ((row & 1) == 0)
                {
                    int col = Math.Clamp((localX + 2) / 4, 0, 8);
                    sample = (row / 2 * 9) + col;
                }
                else
                {
                    int col = Math.Clamp(localX / 4, 0, 7);
                    sample = 81 + (row / 2 * 8) + col;
                }

                int globalX = (chunkX * ChunkCells) + localX;
                int globalY = (chunkY * ChunkCells) + localY;
                field[(globalY * GridSize) + globalX] = z[sample];
            }
        }
    }

    private static string ReadFourCc(byte[] data, int offset)
        => new([(char)data[offset + 3], (char)data[offset + 2], (char)data[offset + 1], (char)data[offset]]);

    private static bool IsChunkIndex(int x, int y) => x >= 0 && x < 16 && y >= 0 && y < 16;

    private static bool IsPowerOfTwo(int value) => value > 0 && (value & (value - 1)) == 0;

    private static double Fraction(long numerator, long denominator)
        => denominator == 0 ? double.NaN : numerator / (double)denominator;

    private static string TileOf(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        string[] parts = name.Split('_');
        return parts.Length >= 3 ? $"{parts[^2]}_{parts[^1]}" : name;
    }

    private static HashSet<string>? ParseTileFilter(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return null;

        return value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
    }

    private static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            foreach (string name in names)
            {
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                    return args[i + 1];
            }
        }

        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: inspect pm4 mprr-leaf-shape --input <file.pm4|directory> [--tiles <x_y[,x_y...]>] [--adt-dir <dir>]");
        Console.WriteLine("  Read-only MPRR leaf-size histogram, quadtree depth, 512x512 partition test and donor-ADT steep-normal correlation.");
    }

    private sealed class BucketStat
    {
        public long Cells;
        public long Steep;
        public double ZSum;
    }
}
