using System.Numerics;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Full 8-element dihedral symmetry group (D4) on the 257x257 dense tile height lattice.
/// Because <c>256</c> is even, every transform preserves <c>(x &amp; 1) == (y &amp; 1)</c> parity,
/// mapping outer MCVT vertices (even/even) to outer vertices and inner center vertices (odd/odd)
/// to inner center vertices.
/// </summary>
public enum DonorDihedralTransform
{
    Identity = 0,
    Rot90 = 1,
    Rot180 = 2,
    Rot270 = 3,
    FlipX = 4,
    FlipY = 5,
    Transpose = 6,
    AntiTranspose = 7,
}

/// <summary>
/// Resampling kernel used when mapping a donor <c>height_257</c> lattice to 145 MCVT vertices.
/// </summary>
public enum DonorSamplingKernel
{
    /// <summary>
    /// Piecewise-linear barycentric interpolation across the 4 triangles of each 2x2 outer ADT cell
    /// using only authentic same-parity MCVT vertices (<c>(x &amp; 1) == (y &amp; 1)</c>). Immune to
    /// <c>AdtTensorPackBuilder.FillHeightmapGaps</c> nearest-neighbour fill on mixed-parity nodes.
    /// </summary>
    AdtTriangles = 0,

    /// <summary>
    /// Standard bilinear interpolation directly across all 257x257 dense grid nodes.
    /// </summary>
    DenseBilinear = 1,
}

/// <summary>
/// Sampled 145-float interleaved LK MCVT payload and 448-byte MCNR normal payload for one MCNK chunk.
/// </summary>
public sealed record DonorSampledChunk(
    int ChunkX,
    int ChunkY,
    float BaseHeight,
    float[] AbsoluteHeights,
    float[] RelativeHeights,
    byte[] Normals);

/// <summary>
/// Complete 256-chunk sampled terrain mesh for one target tile from a donor <c>height_257</c> source.
/// </summary>
public sealed record DonorSampledTile(
    IReadOnlyList<DonorSampledChunk> Chunks,
    DonorDihedralTransform Transform,
    DonorSamplingKernel Kernel,
    float OffsetCellX,
    float OffsetCellY,
    int ClampedSampleCount,
    int MissingTileSampleCount);

/// <summary>
/// Maps a donor <c>257x257</c> dense height field (or multi-tile <c>height_257</c> neighborhood) into
/// 256 MCNK chunks of 145 interleaved MCVT heights and 448-byte MCNR surface normals (Spec 307 T020).
///
/// <para><b>Answer to Spec 307 Open Question Q1 (<c>height_257</c> vs development MCVT resolution):</b></para>
/// <para>
/// Donor <c>height_257</c> has the <b>exact 1:1 half-outer-cell pitch</b> of an ADT tile's MCVT lattice:
/// <c>16</c> MCNK chunks × <c>16</c> half-steps + <c>1</c> shared edge = <c>257x257</c>
/// (<c>533.33333 / 256 = 2.0833333</c> yd per dense step). Specifically, for chunk <c>(cx, cy)</c>:
/// <list type="bullet">
///   <item>Outer <c>9x9</c> vertices <c>(r, c)</c> (<c>0..8</c>) sit at even/even dense coordinates
///   <c>(gy, gx) = (cy*16 + 2*r, cx*16 + 2*c)</c>.</item>
///   <item>Inner <c>8x8</c> center vertices <c>(r, c)</c> (<c>0..7</c>) sit at odd/odd dense coordinates
///   <c>(gy, gx) = (cy*16 + 2*r + 1, cx*16 + 2*c + 1)</c>.</item>
/// </list>
/// Thus the <c>33,025</c> same-parity nodes (<c>(gx &amp; 1) == (gy &amp; 1)</c>) are authentic MCVT vertices,
/// whereas in v60 stores built by <c>AdtTensorPackBuilder</c> the <c>33,024</c> mixed-parity nodes
/// (<c>(gx &amp; 1) != (gy &amp; 1)</c>) are nearest-neighbour gap-filled from <c>(gx - 1, gy)</c>.
/// Consequently:
/// <list type="number">
///   <item>No scale/resolution change exists between donor <c>height_257</c> and development MCVT.</item>
///   <item>Even-integer dense-cell shifts (including WDL outer-cell shifts of <c>16</c> dense steps) hit
///   authentic donor MCVT vertices bit-for-bit without resampling.</item>
///   <item>Odd-parity and fractional sub-cell shifts (from PM4 object anchoring) require an explicit
///   interpolation kernel; <see cref="DonorSamplingKernel.AdtTriangles"/> evaluates the exact 4-triangle
///   ADT cell surface from the 5 authentic MCVT vertices per <c>2x2</c> outer quad without reading
///   gap-filled mixed-parity cells, while <see cref="DonorSamplingKernel.DenseBilinear"/> provides raw
///   257-grid bilinear interpolation.</item>
/// </list>
/// </para>
/// </summary>
public static class DonorHeight257Sampler
{
    public const int DenseSize = TerrainVertexLattice.DenseGridSize; // 257
    public const int TilePitch = DenseSize - 1;                      // 256
    public const int ChunksPerAxis = TerrainVertexLattice.ChunksPerAxis; // 16
    public const int ChunkCount = ChunksPerAxis * ChunksPerAxis;     // 256
    public const int McvtFloatCount = TerrainVertexLattice.SamplesPerChunk; // 145
    public const int McnrByteCount = 448;                            // 145 * 3 + 13 padding
    public const float TileWorldSize = 533.33333f;
    public const float HalfStepWorldSize = TileWorldSize / TilePitch;

    /// <summary>
    /// Maps an on-disk interleaved LK MCVT index (<c>0..144</c>) to chunk-local dense half-step
    /// coordinates <c>(LocalX, LocalY)</c> in <c>0..16</c>. Matches <c>MuseumPm4MapMerger.McvtToDense</c>
    /// and <see cref="TerrainVertexLattice.ResolveLocalHalfStepCoordinates"/>.
    /// </summary>
    public static (int LocalX, int LocalY) McvtToLocalDense(int mcvtIndex)
    {
        TerrainVertexLattice.ResolveLocalHalfStepCoordinates(mcvtIndex, out int localX, out int localY);
        return (localX, localY);
    }

    /// <summary>
    /// Inverse of <see cref="McvtToLocalDense"/>: maps chunk-local half-step coordinates
    /// <c>(localX, localY)</c> (even/even outer or odd/odd inner) to the interleaved MCVT index <c>0..144</c>.
    /// </summary>
    public static int LocalDenseToMcvtIndex(int localX, int localY)
        => TerrainVertexLattice.ResolveSampleIndex(localX, localY);

    public static bool TryParseTransform(string? name, out DonorDihedralTransform transform)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            transform = DonorDihedralTransform.Identity;
            return false;
        }

        switch (name.Trim().ToLowerInvariant())
        {
            case "identity":
                transform = DonorDihedralTransform.Identity;
                return true;
            case "rot90":
                transform = DonorDihedralTransform.Rot90;
                return true;
            case "rot180":
                transform = DonorDihedralTransform.Rot180;
                return true;
            case "rot270":
                transform = DonorDihedralTransform.Rot270;
                return true;
            case "flipx":
            case "mirrorh":
                transform = DonorDihedralTransform.FlipX;
                return true;
            case "flipy":
            case "mirrorv":
                transform = DonorDihedralTransform.FlipY;
                return true;
            case "transpose":
                transform = DonorDihedralTransform.Transpose;
                return true;
            case "antitranspose":
                transform = DonorDihedralTransform.AntiTranspose;
                return true;
            default:
                transform = DonorDihedralTransform.Identity;
                return false;
        }
    }

    public static DonorDihedralTransform ParseTransform(string? name)
        => TryParseTransform(name, out DonorDihedralTransform t)
            ? t
            : throw new ArgumentException($"Unknown dihedral transform '{name}'.", nameof(name));

    /// <summary>
    /// Maps target dense coordinates <c>(x, y)</c> in <c>[0, maxCoord]</c> to donor coordinates
    /// <c>(sx, sy)</c> such that <c>transformed[y, x] == source[sy, sx]</c>.
    /// </summary>
    public static (float SourceX, float SourceY) TransformDensePoint(
        float x,
        float y,
        DonorDihedralTransform transform,
        float maxCoord = TilePitch)
    {
        return transform switch
        {
            DonorDihedralTransform.Identity => (x, y),
            DonorDihedralTransform.Rot90 => (maxCoord - y, x),
            DonorDihedralTransform.Rot180 => (maxCoord - x, maxCoord - y),
            DonorDihedralTransform.Rot270 => (y, maxCoord - x),
            DonorDihedralTransform.FlipX => (maxCoord - x, y),
            DonorDihedralTransform.FlipY => (x, maxCoord - y),
            DonorDihedralTransform.Transpose => (y, x),
            DonorDihedralTransform.AntiTranspose => (maxCoord - y, maxCoord - x),
            _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, null),
        };
    }

    /// <summary>
    /// Materializes a transformed <c>257x257</c> lattice under one of the 8 D4 dihedral symmetries.
    /// </summary>
    public static float[,] ApplyTransform(float[,] source257, DonorDihedralTransform transform)
    {
        ValidateHeight257(source257, nameof(source257));
        var result = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
        {
            for (int x = 0; x < DenseSize; x++)
            {
                (float sx, float sy) = TransformDensePoint(x, y, transform, TilePitch);
                result[y, x] = source257[(int)MathF.Round(sy), (int)MathF.Round(sx)];
            }
        }
        return result;
    }

    /// <summary>
    /// Samples all 256 MCNK chunks (145 interleaved MCVT heights + 448 MCNR bytes each) from a single
    /// donor <c>257x257</c> height lattice. Coordinates shifted outside <c>[0, 256]</c> are clamped and
    /// counted in <see cref="DonorSampledTile.ClampedSampleCount"/>.
    /// </summary>
    public static DonorSampledTile SampleTile(
        float[,] donorHeight257,
        float offsetCellX = 0f,
        float offsetCellY = 0f,
        DonorDihedralTransform transform = DonorDihedralTransform.Identity,
        DonorSamplingKernel kernel = DonorSamplingKernel.AdtTriangles,
        IReadOnlyList<float>? existingChunkBaseHeights = null)
    {
        ValidateHeight257(donorHeight257, nameof(donorHeight257));
        if (existingChunkBaseHeights is not null && existingChunkBaseHeights.Count != ChunkCount)
            throw new ArgumentException($"Expected {ChunkCount} chunk base heights.", nameof(existingChunkBaseHeights));

        int clampedCount = 0;
        var chunks = new DonorSampledChunk[ChunkCount];

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                int chunkIndex = (cy * ChunksPerAxis) + cx;
                var absolute = new float[McvtFloatCount];

                for (int v = 0; v < McvtFloatCount; v++)
                {
                    (int lx, int ly) = McvtToLocalDense(v);
                    int targetX = (cx * 16) + lx;
                    int targetY = (cy * 16) + ly;
                    (float tx, float ty) = TransformDensePoint(targetX, targetY, transform, TilePitch);
                    float sx = tx + offsetCellX;
                    float sy = ty + offsetCellY;

                    if (sx < 0f || sx > TilePitch || sy < 0f || sy > TilePitch)
                        clampedCount++;

                    absolute[v] = SampleSingleTilePoint(donorHeight257, sx, sy, kernel);
                }

                float baseHeight = existingChunkBaseHeights is not null
                    ? existingChunkBaseHeights[chunkIndex]
                    : absolute[0];
                var relative = new float[McvtFloatCount];
                for (int v = 0; v < McvtFloatCount; v++)
                    relative[v] = absolute[v] - baseHeight;

                byte[] normals = EncodeChunkNormals(absolute);
                chunks[chunkIndex] = new DonorSampledChunk(cx, cy, baseHeight, absolute, relative, normals);
            }
        }

        return new DonorSampledTile(chunks, transform, kernel, offsetCellX, offsetCellY, clampedCount, 0);
    }

    /// <summary>
    /// Samples all 256 MCNK chunks across a multi-tile donor <c>height_257</c> neighborhood anchored at
    /// <c>(anchorDonorTileX, anchorDonorTileY)</c>, seamlessly crossing donor tile boundaries at pitch
    /// <c>256</c> when <c>(offsetCellX, offsetCellY)</c> is non-zero.
    /// </summary>
    public static DonorSampledTile SampleFromTileNeighborhood(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> donorTiles,
        int anchorDonorTileX,
        int anchorDonorTileY,
        float offsetCellX = 0f,
        float offsetCellY = 0f,
        DonorDihedralTransform transform = DonorDihedralTransform.Identity,
        DonorSamplingKernel kernel = DonorSamplingKernel.AdtTriangles,
        IReadOnlyList<float>? existingChunkBaseHeights = null,
        float missingTileFallbackZ = 0f)
    {
        ArgumentNullException.ThrowIfNull(donorTiles);
        if (donorTiles.Count == 0)
            throw new ArgumentException("Donor tile neighborhood cannot be empty.", nameof(donorTiles));
        if (existingChunkBaseHeights is not null && existingChunkBaseHeights.Count != ChunkCount)
            throw new ArgumentException($"Expected {ChunkCount} chunk base heights.", nameof(existingChunkBaseHeights));

        foreach (var (_, grid) in donorTiles)
            ValidateHeight257(grid, nameof(donorTiles));

        int clampedCount = 0;
        int missingCount = 0;
        var chunks = new DonorSampledChunk[ChunkCount];

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                int chunkIndex = (cy * ChunksPerAxis) + cx;
                var absolute = new float[McvtFloatCount];

                for (int v = 0; v < McvtFloatCount; v++)
                {
                    (int lx, int ly) = McvtToLocalDense(v);
                    int targetX = (cx * 16) + lx;
                    int targetY = (cy * 16) + ly;
                    (float tx, float ty) = TransformDensePoint(targetX, targetY, transform, TilePitch);

                    float globalX = (anchorDonorTileX * TilePitch) + offsetCellX + tx;
                    float globalY = (anchorDonorTileY * TilePitch) + offsetCellY + ty;

                    if (TrySampleNeighborhoodPoint(donorTiles, globalX, globalY, kernel, out float sampledZ))
                    {
                        absolute[v] = sampledZ;
                    }
                    else
                    {
                        missingCount++;
                        clampedCount++;
                        absolute[v] = SampleNearestAvailableTilePoint(
                            donorTiles, anchorDonorTileX, anchorDonorTileY, globalX, globalY, kernel, missingTileFallbackZ);
                    }
                }

                float baseHeight = existingChunkBaseHeights is not null
                    ? existingChunkBaseHeights[chunkIndex]
                    : absolute[0];
                var relative = new float[McvtFloatCount];
                for (int v = 0; v < McvtFloatCount; v++)
                    relative[v] = absolute[v] - baseHeight;

                byte[] normals = EncodeChunkNormals(absolute);
                chunks[chunkIndex] = new DonorSampledChunk(cx, cy, baseHeight, absolute, relative, normals);
            }
        }

        return new DonorSampledTile(chunks, transform, kernel, offsetCellX, offsetCellY, clampedCount, missingCount);
    }

    /// <summary>
    /// Reconstructs a <c>257x257</c> dense lattice from 256 sampled chunks. Authentic same-parity MCVT
    /// vertices are written directly; mixed-parity edge midpoints are linearly averaged along their
    /// owning outer triangle edge when <paramref name="interpolateMixedParity"/> is true.
    /// </summary>
    public static float[,] ChunksToHeight257(
        IReadOnlyList<DonorSampledChunk> chunks,
        bool interpolateMixedParity = true)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        if (chunks.Count != ChunkCount)
            throw new ArgumentException($"Expected {ChunkCount} chunks.", nameof(chunks));

        var dense = new float[DenseSize, DenseSize];
        foreach (DonorSampledChunk chunk in chunks)
        {
            if ((uint)chunk.ChunkX >= ChunksPerAxis || (uint)chunk.ChunkY >= ChunksPerAxis)
                throw new ArgumentException($"Invalid chunk coordinates ({chunk.ChunkX}, {chunk.ChunkY}).", nameof(chunks));
            if (chunk.RelativeHeights.Length != McvtFloatCount)
                throw new ArgumentException($"Chunk ({chunk.ChunkX}, {chunk.ChunkY}) must carry {McvtFloatCount} heights.", nameof(chunks));

            for (int v = 0; v < McvtFloatCount; v++)
            {
                (int lx, int ly) = McvtToLocalDense(v);
                dense[(chunk.ChunkY * 16) + ly, (chunk.ChunkX * 16) + lx] = chunk.BaseHeight + chunk.RelativeHeights[v];
            }
        }

        if (interpolateMixedParity)
        {
            for (int y = 0; y < DenseSize; y += 2)
            {
                for (int x = 1; x < DenseSize; x += 2)
                    dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]);
            }

            for (int y = 1; y < DenseSize; y += 2)
            {
                for (int x = 0; x < DenseSize; x += 2)
                    dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]);
            }
        }

        return dense;
    }

    /// <summary>
    /// Encodes 448 MCNR bytes (145 interleaved 3-byte signed normals + 13 trailing zero padding bytes)
    /// from 145 interleaved MCVT heights (either absolute or relative to a constant chunk base height).
    /// Central differences are scaled by the physical dense half-step size (<c>533.33333 / 256</c> yd).
    /// </summary>
    public static byte[] EncodeChunkNormals(ReadOnlySpan<float> interleavedHeights145)
    {
        if (interleavedHeights145.Length != McvtFloatCount)
            throw new ArgumentException($"Expected {McvtFloatCount} MCVT heights.", nameof(interleavedHeights145));

        Span<float> grid = stackalloc float[17 * 17];
        for (int v = 0; v < McvtFloatCount; v++)
        {
            (int lx, int ly) = McvtToLocalDense(v);
            grid[(ly * 17) + lx] = interleavedHeights145[v];
        }

        // Fill mixed-parity edge midpoints on the 17x17 chunk lattice so step-1 central differences
        // around every outer and inner vertex lie on the exact piecewise-linear ADT surface.
        for (int r = 0; r < 17; r += 2)
        {
            for (int c = 1; c < 17; c += 2)
                grid[(r * 17) + c] = 0.5f * (grid[(r * 17) + (c - 1)] + grid[(r * 17) + (c + 1)]);
        }
        for (int r = 1; r < 17; r += 2)
        {
            for (int c = 0; c < 17; c += 2)
                grid[(r * 17) + c] = 0.5f * (grid[((r - 1) * 17) + c] + grid[((r + 1) * 17) + c]);
        }

        var normals = new byte[McnrByteCount];
        for (int v = 0; v < McvtFloatCount; v++)
        {
            (int c, int r) = McvtToLocalDense(v);
            int r0 = Math.Max(0, r - 1), r1 = Math.Min(16, r + 1);
            int c0 = Math.Max(0, c - 1), c1 = Math.Min(16, c + 1);

            // ADT world X decreases with row (r) and world Y decreases with col (c),
            // so -dZ/d(worldX) = +dZ/(dr * step) and -dZ/d(worldY) = +dZ/(dc * step).
            float dzDrYd = (grid[(r1 * 17) + c] - grid[(r0 * 17) + c]) / ((r1 - r0) * HalfStepWorldSize);
            float dzDcYd = (grid[(r * 17) + c1] - grid[(r * 17) + c0]) / ((c1 - c0) * HalfStepWorldSize);

            Vector3 n = Vector3.Normalize(new Vector3(dzDrYd, dzDcYd, 1f));
            normals[v * 3] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127));
            normals[(v * 3) + 1] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127));
            normals[(v * 3) + 2] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127));
        }

        return normals;
    }

    public static float SampleSingleTilePoint(
        float[,] tile257,
        float localX,
        float localY,
        DonorSamplingKernel kernel = DonorSamplingKernel.AdtTriangles)
    {
        float fx = Math.Clamp(localX, 0f, TilePitch);
        float fy = Math.Clamp(localY, 0f, TilePitch);
        return kernel == DonorSamplingKernel.DenseBilinear
            ? SampleDenseBilinear(tile257, fx, fy)
            : SampleAdtTriangles(tile257, fx, fy);
    }

    private static float SampleAdtTriangles(float[,] tile257, float fx, float fy)
    {
        int ox = Math.Clamp(((int)MathF.Floor(fx / 2f)) * 2, 0, TilePitch - 2);
        int oy = Math.Clamp(((int)MathF.Floor(fy / 2f)) * 2, 0, TilePitch - 2);

        float u = Math.Clamp(fx - (ox + 1f), -1f, 1f);
        float v = Math.Clamp(fy - (oy + 1f), -1f, 1f);

        float z00 = tile257[oy, ox];
        float z10 = tile257[oy, ox + 2];
        float z01 = tile257[oy + 2, ox];
        float z11 = tile257[oy + 2, ox + 2];
        float zc = tile257[oy + 1, ox + 1];

        float absU = MathF.Abs(u);
        float absV = MathF.Abs(v);

        if (v <= -absU)
        {
            float wC = 1f + v;
            float wTR = (-v + u) * 0.5f;
            float wTL = (-v - u) * 0.5f;
            return (wC * zc) + (wTL * z00) + (wTR * z10);
        }

        if (v >= absU)
        {
            float wC = 1f - v;
            float wBR = (v + u) * 0.5f;
            float wBL = (v - u) * 0.5f;
            return (wC * zc) + (wBL * z01) + (wBR * z11);
        }

        if (u < 0f)
        {
            float wC = 1f + u;
            float wBL = (-u + v) * 0.5f;
            float wTL = (-u - v) * 0.5f;
            return (wC * zc) + (wTL * z00) + (wBL * z01);
        }
        else
        {
            float wC = 1f - u;
            float wBR = (u + v) * 0.5f;
            float wTR = (u - v) * 0.5f;
            return (wC * zc) + (wTR * z10) + (wBR * z11);
        }
    }

    private static float SampleDenseBilinear(float[,] tile257, float fx, float fy)
    {
        int x0 = Math.Clamp((int)MathF.Floor(fx), 0, TilePitch);
        int y0 = Math.Clamp((int)MathF.Floor(fy), 0, TilePitch);
        int x1 = Math.Min(x0 + 1, TilePitch);
        int y1 = Math.Min(y0 + 1, TilePitch);
        float tx = fx - x0;
        float ty = fy - y0;

        float top = tile257[y0, x0] + ((tile257[y0, x1] - tile257[y0, x0]) * tx);
        float bottom = tile257[y1, x0] + ((tile257[y1, x1] - tile257[y1, x0]) * tx);
        return top + ((bottom - top) * ty);
    }

    private static bool TrySampleNeighborhoodPoint(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> donorTiles,
        float globalX,
        float globalY,
        DonorSamplingKernel kernel,
        out float z)
    {
        // Because 256 is divisible by 2, every 2x2 outer cell [2k, 2k+2] lies completely inside
        // a single donor tile of pitch 256. On an exact tile upper edge (globalX == (tx+1)*256),
        // fall back to tile tx at localX = 256 when tile (tx+1) is outside the neighborhood.
        int tx = FloorDiv((int)MathF.Floor(globalX), TilePitch);
        int ty = FloorDiv((int)MathF.Floor(globalY), TilePitch);
        float lx = globalX - (tx * TilePitch);
        float ly = globalY - (ty * TilePitch);

        if (!donorTiles.ContainsKey((tx, ty)))
        {
            if (lx == 0f && donorTiles.ContainsKey((tx - 1, ty)))
            {
                tx--;
                lx = TilePitch;
            }
            if (ly == 0f && donorTiles.ContainsKey((tx, ty - 1)))
            {
                ty--;
                ly = TilePitch;
            }
            if (lx == TilePitch && ly == 0f && !donorTiles.ContainsKey((tx, ty)) && donorTiles.ContainsKey((tx, ty - 1)))
            {
                ty--;
                ly = TilePitch;
            }
            // Far corner of a single tile: both local coordinates are 0, so the point belongs to
            // the diagonal neighbour (tx-1, ty-1) at local (TilePitch, TilePitch).
            if (lx == 0f && ly == 0f && donorTiles.ContainsKey((tx - 1, ty - 1)))
            {
                tx--;
                ty--;
                lx = TilePitch;
                ly = TilePitch;
            }
        }

        if (donorTiles.TryGetValue((tx, ty), out float[,]? tile))
        {
            z = SampleSingleTilePoint(tile, lx, ly, kernel);
            return true;
        }

        z = 0f;
        return false;
    }

    private static float SampleNearestAvailableTilePoint(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> donorTiles,
        int anchorTileX,
        int anchorTileY,
        float globalX,
        float globalY,
        DonorSamplingKernel kernel,
        float fallbackZ)
    {
        if (donorTiles.TryGetValue((anchorTileX, anchorTileY), out float[,]? anchor))
        {
            return SampleSingleTilePoint(
                anchor,
                globalX - (anchorTileX * TilePitch),
                globalY - (anchorTileY * TilePitch),
                kernel);
        }

        (int TileX, int TileY) bestKey = default;
        float[,]? bestGrid = null;
        float bestDistSq = float.PositiveInfinity;
        foreach (var (key, grid) in donorTiles)
        {
            float cx = (key.TileX + 0.5f) * TilePitch;
            float cy = (key.TileY + 0.5f) * TilePitch;
            float dx = globalX - cx;
            float dy = globalY - cy;
            float distSq = (dx * dx) + (dy * dy);
            if (distSq < bestDistSq)
            {
                bestDistSq = distSq;
                bestKey = key;
                bestGrid = grid;
            }
        }

        return bestGrid is not null
            ? SampleSingleTilePoint(bestGrid, globalX - (bestKey.TileX * TilePitch), globalY - (bestKey.TileY * TilePitch), kernel)
            : fallbackZ;
    }

    private static int FloorDiv(int a, int b)
    {
        int q = a / b;
        int r = a % b;
        return (r != 0 && ((r < 0) ^ (b < 0))) ? q - 1 : q;
    }

    private static void ValidateHeight257(float[,] grid, string paramName)
    {
        ArgumentNullException.ThrowIfNull(grid, paramName);
        if (grid.GetLength(0) != DenseSize || grid.GetLength(1) != DenseSize)
            throw new ArgumentException($"Expected a {DenseSize}x{DenseSize} height lattice.", paramName);
    }
}
