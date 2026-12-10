using System.Buffers.Binary;
using System.Text;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Outcome of one tile-boundary stitching pass over a generated-ADT folder.</summary>
public sealed record Pm4TileBoundaryStitchResult(
    int TilesLoaded,
    int GeneratedTiles,
    int EdgesStitched,
    int CornersStitched,
    int VerticesChanged,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 Slice H follow-up: ties adjacent ADT tiles into one continuous map mesh by forcing
/// shared boundary MCVT vertices to one absolute Z. Patches only the 4-byte MCVT floats in place —
/// no LkAdtReader→LkAdtWriter round-trip — so MCCV, MTEX, MCLY/MCAL and all other bytes survive.
///
/// Policy: a generated tile adjacent to an authored (base) tile is anchored to the authored edge;
/// two generated neighbours are averaged; two authored neighbours are left untouched. Tile corners
/// are guided by every adjacent tile that meets there (up to four), so the four corners of a tile
/// agree with all of their neighbours.
/// </summary>
public static class Pm4TileBoundaryStitcher
{
    private const int TileChunks = 16;
    private const int McvtFloats = 145;
    private const int McvtBytes = McvtFloats * 4;
    private const int McnkHeaderSize = 0x80;
    private const int OfMcvt = 0x14;
    private const int OfBaseHeight = 0x70;

    // Stitched absolute Z is snapped to this grid. It is orders of magnitude coarser than a
    // float ULP at terrain heights, yet far finer than the 0.01 yd continuity tolerance.
    // Snapping makes the target stable under the base+relative float round-trip, so a second
    // application of the stitcher is byte-identical to the first.
    private const float HeightGrid = 1e-4f;

    private sealed class TileData
    {
        public required string Path;
        public required byte[] Bytes;
        public required int[] McvtOffsets; // absolute byte offset of the 145-float payload, -1 if absent
        public required float[] BaseHeights;
        public required bool IsGenerated;
        public required int TileX;
        public required int TileY;
    }

    /// <summary>
    /// Stitches shared edges and corners across all ADTs in <paramref name="directory"/>. Only tiles
    /// whose id is in <paramref name="generatedTileIds"/> are modified; authored tiles are anchors.
    /// When <paramref name="apply"/> is false the pass is a dry run: counts are computed but no file
    /// is written.
    /// </summary>
    public static Pm4TileBoundaryStitchResult StitchDirectory(
        string directory, string mapName, IReadOnlySet<string> generatedTileIds, bool apply = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(generatedTileIds);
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
                Path = path, Bytes = bytes!, McvtOffsets = offsets!, BaseHeights = bases!,
                IsGenerated = generatedTileIds.Contains($"{tx}_{ty}"), TileX = tx, TileY = ty
            };
        }

        int edges = 0, corners = 0;
        // Chunk identity is part of the key: corner indices (0, 8, 136, 144) also occur as edge
        // indices, so (tile, index) alone undercounts and collides across the 256 chunks.
        var changed = new HashSet<(int X, int Y, int Chunk, int Index)>();

        // Edges: process each adjacency once (+X and +Y neighbours only).
        foreach (TileData tile in tiles.Values.OrderBy(static t => t.TileY).ThenBy(static t => t.TileX))
        {
            if (tiles.TryGetValue((tile.TileX + 1, tile.TileY), out TileData? right))
                edges += StitchPair(tile, right, EdgeAxis.X, changed);
            if (tiles.TryGetValue((tile.TileX, tile.TileY + 1), out TileData? bottom))
                edges += StitchPair(tile, bottom, EdgeAxis.Y, changed);
        }

        // Corners: every grid corner shared by up to four tiles.
        var processedCorners = new HashSet<(int GX, int GY)>();
        foreach (TileData tile in tiles.Values)
        {
            for (int dx = 0; dx <= 1; dx++)
            for (int dy = 0; dy <= 1; dy++)
                StitchCorner(tiles, processedCorners, tile.TileX + dx, tile.TileY + dy, changed, ref corners);
        }

        int verticesChanged = 0;
        foreach (TileData tile in tiles.Values)
        {
            if (!tile.IsGenerated) continue; // authored tiles are read-only anchors
            int before = changed.Count(c => c.X == tile.TileX && c.Y == tile.TileY);
            if (before == 0) continue;
            if (apply) File.WriteAllBytes(tile.Path, tile.Bytes);
            verticesChanged += before;
        }

        return new Pm4TileBoundaryStitchResult(
            tiles.Count, tiles.Values.Count(static t => t.IsGenerated), edges, corners,
            verticesChanged, warnings);
    }

    private enum EdgeAxis { X, Y }

    private static (int X, int Y, int Chunk, int Index) Key(TileData tile, int cx, int cy, int index)
        => (tile.TileX, tile.TileY, (cy * TileChunks) + cx, index);

    private static int StitchPair(
        TileData a, TileData b, EdgeAxis axis, HashSet<(int X, int Y, int Chunk, int Index)> changed)
    {
        if (!a.IsGenerated && !b.IsGenerated) return 0; // both authored: leave authored seams alone

        int count = 0;
        if (axis == EdgeAxis.X)
        {
            // a's right edge (chunk cx=15, outer col 8) meets b's left edge (chunk cx=0, outer col 0).
            for (int cy = 0; cy < TileChunks; cy++)
            for (int row = 0; row < 9; row++)
            {
                int ia = (row * 17) + 8; // Outer(row, 8)
                int ib = row * 17;       // Outer(row, 0)
                if (!ApplyPair(a, 15, cy, ia, b, 0, cy, ib, changed)) continue;
                count++;
            }
        }
        else
        {
            // a's bottom edge (chunk cy=15, outer row 8) meets b's top edge (chunk cy=0, outer row 0).
            for (int cx = 0; cx < TileChunks; cx++)
            for (int col = 0; col < 9; col++)
            {
                int ia = (8 * 17) + col; // Outer(8, col)
                int ib = col;            // Outer(0, col)
                if (!ApplyPair(a, cx, 15, ia, b, cx, 0, ib, changed)) continue;
                count++;
            }
        }
        return count;
    }

    private static bool ApplyPair(
        TileData a, int acx, int acy, int ia, TileData b, int bcx, int bcy, int ib,
        HashSet<(int X, int Y, int Chunk, int Index)> changed)
    {
        if (!TryGetAbsZ(a, acx, acy, ia, out float za) || !TryGetAbsZ(b, bcx, bcy, ib, out float zb))
            return false;

        bool changedA = false, changedB = false;
        if (a.IsGenerated && b.IsGenerated)
        {
            float mean = SnapHeight((za + zb) * 0.5f);
            changedA = SetAbsZ(a, acx, acy, ia, mean);
            changedB = SetAbsZ(b, bcx, bcy, ib, mean);
        }
        else if (a.IsGenerated) // b authored: anchor a to b
        {
            changedA = SetAbsZ(a, acx, acy, ia, SnapHeight(zb));
        }
        else // b generated, a authored: anchor b to a
        {
            changedB = SetAbsZ(b, bcx, bcy, ib, SnapHeight(za));
        }

        if (changedA) changed.Add(Key(a, acx, acy, ia));
        if (changedB) changed.Add(Key(b, bcx, bcy, ib));
        return true;
    }

    private static void StitchCorner(
        Dictionary<(int X, int Y), TileData> tiles,
        HashSet<(int GX, int GY)> processed,
        int gx, int gy,
        HashSet<(int X, int Y, int Chunk, int Index)> changed,
        ref int corners)
    {
        if (!processed.Add((gx, gy))) return;

        // The four tiles meeting at grid corner (gx,gy) and their corner MCVT indices.
        Span<(int TX, int TY, int Index)> slots =
        [
            (gx - 1, gy - 1, 144), // tile's +X,+Y corner (chunk 15,15)
            (gx, gy - 1, 136),     // tile's +Y corner at x=0 (chunk 0,15)
            (gx - 1, gy, 8),       // tile's +X corner at y=0 (chunk 15,0)
            (gx, gy, 0)            // tile's origin corner (chunk 0,0)
        ];

        var present = new List<(TileData Tile, int Cx, int Cy, int Index, float Z)>();
        foreach ((int tx, int ty, int index) in slots)
        {
            if (!tiles.TryGetValue((tx, ty), out TileData? tile)) continue;
            int cx = index is 144 or 8 ? 15 : 0;
            int cy = index is 144 or 136 ? 15 : 0;
            if (TryGetAbsZ(tile, cx, cy, index, out float z))
                present.Add((tile, cx, cy, index, z));
        }
        if (present.Count <= 1) return;

        // Authored corners anchor generated ones; otherwise average all generated corners.
        var authored = present.Where(static p => !p.Tile.IsGenerated).ToList();
        float target = SnapHeight(authored.Count > 0
            ? authored.Average(static p => p.Z)
            : present.Average(static p => p.Z));

        foreach ((TileData tile, int cx, int cy, int index, float _) in present)
        {
            if (!tile.IsGenerated) continue;
            if (SetAbsZ(tile, cx, cy, index, target))
                changed.Add(Key(tile, cx, cy, index));
        }
        corners++;
    }

    private static bool TryGetAbsZ(TileData tile, int cx, int cy, int index, out float z)
    {
        z = 0f;
        int chunk = (cy * TileChunks) + cx;
        int offset = tile.McvtOffsets[chunk];
        if (offset < 0 || offset + McvtBytes > tile.Bytes.Length) return false;
        z = tile.BaseHeights[chunk] + BinaryPrimitives.ReadSingleLittleEndian(tile.Bytes.AsSpan(offset + (index * 4), 4));
        return float.IsFinite(z);
    }

    /// <summary>Snaps an absolute Z to a grid coarser than float round-trip error at terrain heights.</summary>
    private static float SnapHeight(float z) => MathF.Round(z / HeightGrid) * HeightGrid;

    /// <summary>Writes an absolute Z as a base-relative MCVT float. Returns true only if bits changed.</summary>
    private static bool SetAbsZ(TileData tile, int cx, int cy, int index, float absoluteZ)
    {
        int chunk = (cy * TileChunks) + cx;
        int offset = tile.McvtOffsets[chunk];
        if (offset < 0 || offset + McvtBytes > tile.Bytes.Length) return false;
        float relative = absoluteZ - tile.BaseHeights[chunk];
        int p = offset + (index * 4);
        uint oldBits = BinaryPrimitives.ReadUInt32LittleEndian(tile.Bytes.AsSpan(p, 4));
        uint newBits = BitConverter.SingleToUInt32Bits(relative);
        if (oldBits == newBits) return false;
        BinaryPrimitives.WriteUInt32LittleEndian(tile.Bytes.AsSpan(p, 4), newBits);
        return true;
    }

    private static bool TryLoad(
        string path, out byte[]? bytes, out int[]? mcvtOffsets, out float[]? baseHeights)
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
}
