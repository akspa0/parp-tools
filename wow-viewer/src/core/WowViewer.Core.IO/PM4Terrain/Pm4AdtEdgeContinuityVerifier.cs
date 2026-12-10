using System.Buffers.Binary;
using System.Text;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Edge counters for one axis of one tile (or a total across tiles).</summary>
/// <param name="Edges">Number of shared-edge vertex pairs examined.</param>
/// <param name="Exact">Pairs whose absolute Z values are bit-identical.</param>
/// <param name="MaxAbsDz">Largest absolute Z difference over all pairs (diagnostic).</param>
/// <param name="MaxFailDz">Largest difference over pairs that count toward pass/fail.</param>
/// <param name="WorstEdge">Location of the largest difference, for diagnosis.</param>
public sealed record Pm4EdgeAxisCounts(
    long Edges, long Exact, double MaxAbsDz, double MaxFailDz = 0, string WorstEdge = "");

/// <summary>Edge-continuity result for one generated ADT tile.</summary>
public sealed record Pm4TileEdgeContinuity(
    string TileId,
    Pm4EdgeAxisCounts WithinX,
    Pm4EdgeAxisCounts WithinY,
    Pm4EdgeAxisCounts Across,
    bool Passed);

/// <summary>Aggregate edge-continuity report for a generated-ADT folder.</summary>
public sealed record Pm4AdtEdgeContinuityReport(
    string Directory,
    string MapName,
    double Tolerance,
    int TilesLoaded,
    int GeneratedTiles,
    Pm4EdgeAxisCounts WithinXTotal,
    Pm4EdgeAxisCounts WithinYTotal,
    Pm4EdgeAxisCounts AcrossTotal,
    int TilesPassed,
    int TilesFailed,
    IReadOnlyList<Pm4TileEdgeContinuity> Tiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 Slice H follow-up: byte-level verifier for ADT terrain continuity. Reconstructs each
/// MCNK's dense 17x17 MCVT lattice and compares absolute Z (MCNK BaseHeight + relative float) on
/// shared edges: within-tile X, within-tile Y and across-tile boundaries where a neighbour exists.
/// Reads bytes directly; no LkAdtReader/LkAdtWriter round-trip and no mutation of the input files.
///
/// A corner shared by two authored tiles can carry an authored discontinuity: no single generated
/// Z can match both authored neighbours. Such corner vertices are reported in MaxAbsDz but excluded
/// from MaxFailDz when at least one member of the pair is authored.
/// </summary>
public static class Pm4AdtEdgeContinuityVerifier
{
    private const int TileChunks = 16;
    private const int McvtFloats = 145;
    private const int McvtBytes = McvtFloats * 4;
    private const int DenseSize = 17;
    private const int McnkHeaderSize = 0x80;
    private const int OfMcvt = 0x14;
    private const int OfBaseHeight = 0x70;

    private sealed class TileData
    {
        public required string Path;
        public required string TileId;
        public required byte[] Bytes;
        public required int[] McvtOffsets; // absolute byte offset of the 145-float payload, -1 if absent
        public required float[] BaseHeights;
        public required bool IsGenerated;
        public required int TileX;
        public required int TileY;
    }

    /// <summary>
    /// Verifies edge continuity for every generated tile in <paramref name="directory"/>.
    /// A pair fails when |dZ| > <paramref name="tolerance"/>; exact matches are counted separately.
    /// </summary>
    public static Pm4AdtEdgeContinuityReport Verify(
        string directory,
        string mapName,
        IReadOnlySet<string> generatedTileIds,
        double tolerance = 0.01)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentNullException.ThrowIfNull(generatedTileIds);
        if (tolerance < 0 || !double.IsFinite(tolerance))
            throw new ArgumentOutOfRangeException(nameof(tolerance));
        if (!Directory.Exists(directory))
            throw new DirectoryNotFoundException(directory);

        var warnings = new List<string>();
        var tiles = new Dictionary<(int X, int Y), TileData>();
        string prefix = mapName + "_";

        foreach (string path in Directory.EnumerateFiles(directory, "*.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            if (!stem.StartsWith(prefix, StringComparison.Ordinal)) continue;
            string[] parts = stem[prefix.Length..].Split('_');
            if (parts.Length != 2 || !int.TryParse(parts[0], out int tx) || !int.TryParse(parts[1], out int ty))
                continue;

            if (!TryLoad(path, out byte[]? bytes, out int[]? offsets, out float[]? bases))
            {
                warnings.Add($"{stem}: strict MCNK/MCVT parse failed, skipped");
                continue;
            }

            tiles[(tx, ty)] = new TileData
            {
                Path = path, TileId = $"{tx}_{ty}", Bytes = bytes!, McvtOffsets = offsets!, BaseHeights = bases!,
                IsGenerated = generatedTileIds.Contains($"{tx}_{ty}"), TileX = tx, TileY = ty
            };
        }

        HashSet<(int GX, int GY)> authoredDiscontinuities =
            FindAuthoredDiscontinuousCorners(tiles, tolerance);
        if (authoredDiscontinuities.Count > 0)
            warnings.Add($"{authoredDiscontinuities.Count} authored corner discontinuities excluded from pass/fail " +
                         "(no single generated Z can match two disagreeing authored neighbours)");

        var results = new List<Pm4TileEdgeContinuity>();
        var withinX = new Accumulator();
        var withinY = new Accumulator();
        var across = new Accumulator();

        foreach (TileData tile in tiles.Values.OrderBy(static t => t.TileY).ThenBy(static t => t.TileX))
        {
            if (!tile.IsGenerated) continue;

            Pm4EdgeAxisCounts tx = VerifyWithinTile(tile, EdgeAxis.X, tolerance);
            Pm4EdgeAxisCounts ty = VerifyWithinTile(tile, EdgeAxis.Y, tolerance);
            Pm4EdgeAxisCounts ta = VerifyAcrossTile(tiles, tile, tolerance, authoredDiscontinuities, warnings);

            withinX.Add(tx);
            withinY.Add(ty);
            across.Add(ta);

            bool passed = IsPass(tx, tolerance) && IsPass(ty, tolerance) && IsPass(ta, tolerance);
            results.Add(new Pm4TileEdgeContinuity(tile.TileId, tx, ty, ta, passed));
        }

        int failed = results.Count(static r => !r.Passed);
        return new Pm4AdtEdgeContinuityReport(
            directory, mapName, tolerance, tiles.Count, results.Count,
            withinX.Snapshot(), withinY.Snapshot(), across.Snapshot(),
            results.Count - failed, failed, results, warnings);
    }

    private static bool IsPass(Pm4EdgeAxisCounts counts, double tolerance)
        => counts.MaxFailDz <= tolerance;

    private enum EdgeAxis { X, Y }

    private static Pm4EdgeAxisCounts VerifyWithinTile(TileData tile, EdgeAxis axis, double tolerance)
    {
        var acc = new Accumulator();
        if (axis == EdgeAxis.X)
        {
            for (int cy = 0; cy < TileChunks; cy++)
            for (int cx = 0; cx < TileChunks - 1; cx++)
            {
                float[] left = ReadDense(tile, cx, cy);
                float[] right = ReadDense(tile, cx + 1, cy);
                if (left is null || right is null) continue;
                for (int row = 0; row < DenseSize; row += 2)
                    acc.Observe(
                        tile.BaseHeights[(cy * TileChunks) + cx] + left[(row * DenseSize) + 16],
                        tile.BaseHeights[(cy * TileChunks) + cx + 1] + right[row * DenseSize],
                        tolerance, $"cx={cx},cy={cy},row={row}");
            }
        }
        else
        {
            for (int cy = 0; cy < TileChunks - 1; cy++)
            for (int cx = 0; cx < TileChunks; cx++)
            {
                float[] top = ReadDense(tile, cx, cy);
                float[] bottom = ReadDense(tile, cx, cy + 1);
                if (top is null || bottom is null) continue;
                for (int col = 0; col < DenseSize; col += 2)
                    acc.Observe(
                        tile.BaseHeights[(cy * TileChunks) + cx] + top[(16 * DenseSize) + col],
                        tile.BaseHeights[((cy + 1) * TileChunks) + cx] + bottom[col],
                        tolerance, $"cx={cx},cy={cy},col={col}");
            }
        }
        return acc.Snapshot();
    }

    private static Pm4EdgeAxisCounts VerifyAcrossTile(
        Dictionary<(int X, int Y), TileData> tiles,
        TileData tile,
        double tolerance,
        HashSet<(int GX, int GY)> authoredDiscontinuities,
        List<string> warnings)
    {
        var acc = new Accumulator();

        // Called only for generated tiles. +X/+Y adjacencies are examined here; -X/-Y are
        // examined when the generated neighbour (if any) processes its own +X/+Y. An authored
        // -X/-Y neighbour is never examined elsewhere, so cover it explicitly below.
        foreach ((int nx, int ny, EdgeAxis axis) in new[]
                 {
                     (tile.TileX + 1, tile.TileY, EdgeAxis.X),
                     (tile.TileX, tile.TileY + 1, EdgeAxis.Y)
                 })
        {
            if (tiles.TryGetValue((nx, ny), out TileData? neighbour))
                ComparePair(acc, tile, neighbour, axis, tolerance, authoredDiscontinuities);
        }

        foreach ((int nx, int ny, EdgeAxis axis) in new[]
                 {
                     (tile.TileX - 1, tile.TileY, EdgeAxis.X),
                     (tile.TileX, tile.TileY - 1, EdgeAxis.Y)
                 })
        {
            if (!tiles.TryGetValue((nx, ny), out TileData? neighbour)) continue;
            if (neighbour.IsGenerated) continue; // covered from that neighbour's +X/+Y pass
            ComparePair(acc, neighbour, tile, axis, tolerance, authoredDiscontinuities);
        }

        if (acc.Edges == 0)
            warnings.Add($"{tile.TileId}: no across-tile neighbour ADT found");
        return acc.Snapshot();
    }

    private static void ComparePair(
        Accumulator acc, TileData a, TileData b, EdgeAxis axis, double tolerance,
        HashSet<(int GX, int GY)> authoredDiscontinuities)
    {
        bool mixed = !a.IsGenerated || !b.IsGenerated;
        if (axis == EdgeAxis.X)
        {
            for (int cy = 0; cy < TileChunks; cy++)
            {
                float[] left = ReadDense(a, 15, cy);
                float[] right = ReadDense(b, 0, cy);
                if (left is null || right is null) continue;
                for (int row = 0; row < DenseSize; row += 2)
                {
                    (int gx, int gy) = (a.TileX + 1, row == 0 ? a.TileY : a.TileY + 1);
                    bool authoredCorner = mixed && authoredDiscontinuities.Contains((gx, gy));
                    acc.Observe(
                        a.BaseHeights[(cy * TileChunks) + 15] + left[(row * DenseSize) + 16],
                        b.BaseHeights[cy * TileChunks] + right[row * DenseSize],
                        tolerance, $"X {a.TileX}_{a.TileY}->{b.TileX}_{b.TileY} cy={cy},row={row}",
                        authoredCorner);
                }
            }
        }
        else
        {
            for (int cx = 0; cx < TileChunks; cx++)
            {
                float[] top = ReadDense(a, cx, 15);
                float[] bottom = ReadDense(b, cx, 0);
                if (top is null || bottom is null) continue;
                for (int col = 0; col < DenseSize; col += 2)
                {
                    (int gx, int gy) = (col == 0 ? a.TileX : a.TileX + 1, a.TileY + 1);
                    bool authoredCorner = mixed && authoredDiscontinuities.Contains((gx, gy));
                    acc.Observe(
                        a.BaseHeights[(15 * TileChunks) + cx] + top[(16 * DenseSize) + col],
                        b.BaseHeights[cx] + bottom[col],
                        tolerance, $"Y {a.TileX}_{a.TileY}->{b.TileX}_{b.TileY} cx={cx},col={col}",
                        authoredCorner);
                }
            }
        }
    }

    /// <summary>
    /// Grid corners where two or more authored tiles carry mutually inconsistent corner Z values.
    /// A generated tile cannot match both, so those corner vertices are diagnostic only.
    /// </summary>
    private static HashSet<(int GX, int GY)> FindAuthoredDiscontinuousCorners(
        Dictionary<(int X, int Y), TileData> tiles, double tolerance)
    {
        var result = new HashSet<(int GX, int GY)>();
        var candidates = new HashSet<(int GX, int GY)>();
        foreach (TileData tile in tiles.Values.Where(static t => !t.IsGenerated))
        {
            candidates.Add((tile.TileX, tile.TileY));
            candidates.Add((tile.TileX + 1, tile.TileY));
            candidates.Add((tile.TileX, tile.TileY + 1));
            candidates.Add((tile.TileX + 1, tile.TileY + 1));
        }

        foreach ((int gx, int gy) in candidates)
        {
            var authoredZ = new List<float>();
            foreach (TileData tile in tiles.Values.Where(static t => !t.IsGenerated))
            {
                if (TryCornerZ(tile, gx, gy, out float z)) authoredZ.Add(z);
            }
            if (authoredZ.Count < 2) continue;
            if (authoredZ.Max() - authoredZ.Min() > tolerance) result.Add((gx, gy));
        }
        return result;
    }

    private static bool TryCornerZ(TileData tile, int gx, int gy, out float z)
    {
        z = 0f;
        int cx, cy, index;
        if (tile.TileX == gx && tile.TileY == gy) { cx = 0; cy = 0; index = 0; }
        else if (tile.TileX == gx - 1 && tile.TileY == gy) { cx = 15; cy = 0; index = 8; }
        else if (tile.TileX == gx && tile.TileY == gy - 1) { cx = 0; cy = 15; index = 136; }
        else if (tile.TileX == gx - 1 && tile.TileY == gy - 1) { cx = 15; cy = 15; index = 144; }
        else return false;

        int chunk = (cy * TileChunks) + cx;
        int offset = tile.McvtOffsets[chunk];
        if (offset < 0 || offset + McvtBytes > tile.Bytes.Length) return false;
        z = tile.BaseHeights[chunk] +
            BinaryPrimitives.ReadSingleLittleEndian(tile.Bytes.AsSpan(offset + (index * 4), 4));
        return float.IsFinite(z);
    }

    /// <summary>Reconstructs a chunk's dense 17x17 MCVT lattice from its 145 interleaved floats.</summary>
    private static float[]? ReadDense(TileData tile, int cx, int cy)
    {
        int chunk = (cy * TileChunks) + cx;
        int offset = tile.McvtOffsets[chunk];
        if (offset < 0 || offset + McvtBytes > tile.Bytes.Length) return null;

        var dense = new float[DenseSize * DenseSize];
        for (int i = 0; i < McvtFloats; i++)
        {
            int row = 0, remaining = i;
            while (true)
            {
                int count = (row & 1) == 0 ? 9 : 8;
                if (remaining < count) break;
                remaining -= count;
                row++;
            }
            int x = (row & 1) == 0 ? remaining * 2 : (remaining * 2) + 1;
            dense[(row * DenseSize) + x] =
                BinaryPrimitives.ReadSingleLittleEndian(tile.Bytes.AsSpan(offset + (i * 4), 4));
        }
        return dense;
    }

    private static bool TryLoad(string path, out byte[]? bytes, out int[]? mcvtOffsets, out float[]? baseHeights)
    {
        bytes = null; mcvtOffsets = null; baseHeights = null;
        byte[] data = File.ReadAllBytes(path);
        var offsets = new int[TileChunks * TileChunks];
        Array.Fill(offsets, -1);
        var bases = new float[TileChunks * TileChunks];

        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            int dataStart = pos + 8;
            if (size < 0 || dataStart + size > data.Length) return false;

            if (tag is "MCNK" or "KNCM" && size >= McnkHeaderSize)
            {
                int cx = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(dataStart + 0x04, 4));
                int cy = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(dataStart + 0x08, 4));
                int ofsMcvt = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(dataStart + OfMcvt, 4));
                float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(dataStart + OfBaseHeight, 4));
                if ((uint)cx < TileChunks && (uint)cy < TileChunks &&
                    ofsMcvt >= McnkHeaderSize && ofsMcvt + McvtBytes <= size)
                {
                    int chunk = (cy * TileChunks) + cx;
                    offsets[chunk] = dataStart + ofsMcvt;
                    bases[chunk] = baseHeight;
                }
            }

            int next = Advance(data, pos, size);
            if (next <= pos) break;
            pos = next;
        }

        bytes = data; mcvtOffsets = offsets; baseHeights = bases;
        return true;
    }

    /// <summary>
    /// Mirrors LkAdtReader.AdvanceChunkPosition: generated ADTs pack chunks without alignment
    /// padding, so an odd-sized chunk's successor can start at an odd offset.
    /// </summary>
    private static int Advance(byte[] data, int headerOffset, int size)
    {
        long unpadded = (long)headerOffset + 8 + size;
        if (unpadded > data.Length) return -1;
        if ((size & 1) == 0) return (int)unpadded;

        long padded = unpadded + 1;
        bool plain = LooksLikeChunkHeader(data, unpadded);
        bool shifted = LooksLikeChunkHeader(data, padded);
        if (plain && !shifted) return (int)unpadded;
        if (shifted && !plain) return (int)padded;
        if (plain) return (int)unpadded;
        return padded <= data.Length ? (int)padded : (int)unpadded;
    }

    private static bool LooksLikeChunkHeader(byte[] data, long offset)
    {
        if (offset < 0 || offset + 8 > data.Length) return false;
        int p = (int)offset;
        for (int i = 0; i < 4; i++)
        {
            byte v = data[p + i];
            if (!((v >= (byte)'A' && v <= (byte)'Z') ||
                  (v >= (byte)'0' && v <= (byte)'9') || v == (byte)'_'))
                return false;
        }
        int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(p + 4, 4));
        return size >= 0 && p + 8 + size <= data.Length;
    }

    private sealed class Accumulator
    {
        public long Edges;
        public long Exact;
        public double MaxAbsDz;
        public double MaxFailDz;
        public string WorstEdge = "";

        public void Observe(float a, float b, double tolerance, string location = "", bool diagnosticOnly = false)
        {
            Edges++;
            double dz = Math.Abs(a - b);
            if (a == b) Exact++;
            if (dz > MaxAbsDz)
            {
                MaxAbsDz = dz;
                WorstEdge = location;
            }
            if (!diagnosticOnly && dz > MaxFailDz) MaxFailDz = dz;
        }

        public void Add(Pm4EdgeAxisCounts other)
        {
            Edges += other.Edges;
            Exact += other.Exact;
            if (other.MaxAbsDz > MaxAbsDz)
            {
                MaxAbsDz = other.MaxAbsDz;
                WorstEdge = other.WorstEdge;
            }
            if (other.MaxFailDz > MaxFailDz) MaxFailDz = other.MaxFailDz;
        }

        public Pm4EdgeAxisCounts Snapshot() => new(Edges, Exact, MaxAbsDz, MaxFailDz, WorstEdge);
    }
}
