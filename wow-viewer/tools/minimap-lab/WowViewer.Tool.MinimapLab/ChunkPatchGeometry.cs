using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Rectangular chunk-patch geometry helpers and all-or-nothing sub-block agreement verification
/// for 4x4 and 8x2 donor patches. A patch is accepted only when every constituent 1x1 chunk
/// carries non-flat signal and positively correlates with the same donor transform.
/// </summary>
public static class ChunkPatchGeometry
{
    /// <summary>Non-flat signal floor for an individual 1x1 chunk sub-block (2x2 outer heights / 2x2 RGB).</summary>
    public const float MinSubBlockSignalStd = 1e-3f;

    /// <summary>
    /// Extracts a <c>(heightChunks + 1) x (widthChunks + 1)</c> row-major outer height sub-grid
    /// from a 17x17 outer height array.
    /// </summary>
    public static float[] ExtractOuterRect(float[] outer17, int chunkX, int chunkY, int widthChunks, int heightChunks)
    {
        ArgumentNullException.ThrowIfNull(outer17);
        if (outer17.Length != DonorClientIndex.OuterHeightCount)
            throw new ArgumentException($"Expected {DonorClientIndex.OuterHeightCount} outer heights.", nameof(outer17));
        ValidateRect(chunkX, chunkY, widthChunks, heightChunks);

        int rows = heightChunks + 1;
        int cols = widthChunks + 1;
        float[] dst = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            int srcRow = (chunkY + r) * DonorClientIndex.OuterGridSize;
            int dstRow = r * cols;
            for (int c = 0; c < cols; c++)
                dst[dstRow + c] = outer17[srcRow + chunkX + c];
        }
        return dst;
    }

    /// <summary>
    /// Extracts a <c>(heightChunks * pxPerChunk) x (widthChunks * pxPerChunk) x 3</c> RGB sub-patch
    /// from a square thumbnail whose side is a multiple of 16.
    /// </summary>
    public static byte[] ExtractThumbRect(byte[] thumbRgb, int thumbSize, int chunkX, int chunkY, int widthChunks, int heightChunks)
    {
        ArgumentNullException.ThrowIfNull(thumbRgb);
        if (thumbSize <= 0 || (thumbSize % TerrainVertexLattice.ChunksPerAxis) != 0)
            throw new ArgumentOutOfRangeException(nameof(thumbSize));
        if (thumbRgb.Length != thumbSize * thumbSize * 3)
            throw new ArgumentException($"Expected {thumbSize * thumbSize * 3} RGB bytes.", nameof(thumbRgb));
        ValidateRect(chunkX, chunkY, widthChunks, heightChunks);

        int pxPerChunk = thumbSize / TerrainVertexLattice.ChunksPerAxis;
        int dstW = widthChunks * pxPerChunk;
        int dstH = heightChunks * pxPerChunk;
        int startX = chunkX * pxPerChunk;
        int startY = chunkY * pxPerChunk;
        byte[] dst = new byte[dstW * dstH * 3];
        int rowBytes = dstW * 3;
        for (int y = 0; y < dstH; y++)
        {
            int srcOff = (((startY + y) * thumbSize) + startX) * 3;
            Buffer.BlockCopy(thumbRgb, srcOff, dst, y * rowBytes, rowBytes);
        }
        return dst;
    }

    /// <summary>
    /// Applies a D4 transform to a rectangular row-major height grid. 90-degree rotations are
    /// only valid on square grids; rectangular patches use the four axis-preserving transforms.
    /// </summary>
    public static float[] TransformFlatRect(float[] src, int width, int height, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(src);
        if (width <= 0 || height <= 0 || src.Length != width * height)
            throw new ArgumentException("Invalid rectangular grid dimensions.", nameof(src));
        if (width != height && !IsAxisPreserving(transform))
            throw new ArgumentException($"Transform {transform} swaps axes and cannot be applied to a {width}x{height} grid.", nameof(transform));

        if (width == height)
            return DonorClientIndex.TransformFlatGrid(src, width, transform);

        float[] dst = new float[src.Length];
        for (int r = 0; r < height; r++)
        {
            for (int c = 0; c < width; c++)
            {
                int sc = transform switch
                {
                    DonorDihedralTransform.Identity => c,
                    DonorDihedralTransform.Rot180 => width - 1 - c,
                    DonorDihedralTransform.FlipX => width - 1 - c,
                    DonorDihedralTransform.FlipY => c,
                    _ => c,
                };
                int sr = transform switch
                {
                    DonorDihedralTransform.Identity => r,
                    DonorDihedralTransform.Rot180 => height - 1 - r,
                    DonorDihedralTransform.FlipX => r,
                    DonorDihedralTransform.FlipY => height - 1 - r,
                    _ => r,
                };
                dst[(r * width) + c] = src[(sr * width) + sc];
            }
        }
        return dst;
    }

    /// <summary>
    /// Applies a D4 transform to a rectangular row-major RGB grid.
    /// </summary>
    public static byte[] TransformThumbRect(byte[] srcRgb, int width, int height, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(srcRgb);
        if (width <= 0 || height <= 0 || srcRgb.Length != width * height * 3)
            throw new ArgumentException("Invalid rectangular RGB grid dimensions.", nameof(srcRgb));
        if (width != height && !IsAxisPreserving(transform))
            throw new ArgumentException($"Transform {transform} swaps axes and cannot be applied to a {width}x{height} RGB grid.", nameof(transform));

        if (width == height)
            return DonorClientIndex.TransformThumb(srcRgb, width, transform);

        byte[] dst = new byte[srcRgb.Length];
        int rowBytes = width * 3;
        for (int r = 0; r < height; r++)
        {
            for (int c = 0; c < width; c++)
            {
                int sc = transform is DonorDihedralTransform.Rot180 or DonorDihedralTransform.FlipX ? width - 1 - c : c;
                int sr = transform is DonorDihedralTransform.Rot180 or DonorDihedralTransform.FlipY ? height - 1 - r : r;
                int srcOff = (sr * rowBytes) + (sc * 3);
                int dstOff = (r * rowBytes) + (c * 3);
                dst[dstOff + 0] = srcRgb[srcOff + 0];
                dst[dstOff + 1] = srcRgb[srcOff + 1];
                dst[dstOff + 2] = srcRgb[srcOff + 2];
            }
        }
        return dst;
    }

    /// <summary>
    /// Applies a D4 transform to a rectangular row-major float RGB vector (3 floats per pixel).
    /// </summary>
    public static float[] TransformFloatRgbRect(float[] srcRgb, int width, int height, DonorDihedralTransform transform)
    {
        ArgumentNullException.ThrowIfNull(srcRgb);
        if (width <= 0 || height <= 0 || srcRgb.Length != width * height * 3)
            throw new ArgumentException("Invalid rectangular float RGB dimensions.", nameof(srcRgb));
        if (width != height && !IsAxisPreserving(transform))
            throw new ArgumentException($"Transform {transform} swaps axes for a {width}x{height} RGB grid.", nameof(transform));

        if (width == height)
        {
            float[] square = new float[srcRgb.Length];
            for (int i = 0; i < srcRgb.Length; i++)
                square[i] = srcRgb[i];
            return DonorClientIndex.TransformFlatGrid(square, width, transform);
        }

        float[] dst = new float[srcRgb.Length];
        int rowFloats = width * 3;
        for (int r = 0; r < height; r++)
        {
            for (int c = 0; c < width; c++)
            {
                int sc = transform is DonorDihedralTransform.Rot180 or DonorDihedralTransform.FlipX ? width - 1 - c : c;
                int sr = transform is DonorDihedralTransform.Rot180 or DonorDihedralTransform.FlipY ? height - 1 - r : r;
                int srcOff = (sr * rowFloats) + (sc * 3);
                int dstOff = (r * rowFloats) + (c * 3);
                dst[dstOff + 0] = srcRgb[srcOff + 0];
                dst[dstOff + 1] = srcRgb[srcOff + 1];
                dst[dstOff + 2] = srcRgb[srcOff + 2];
            }
        }
        return dst;
    }

    public static bool IsAxisPreserving(DonorDihedralTransform transform) =>
        transform is DonorDihedralTransform.Identity
            or DonorDihedralTransform.Rot180
            or DonorDihedralTransform.FlipX
            or DonorDihedralTransform.FlipY;

    /// <summary>
    /// Maps a target sub-block coordinate <c>(sx, sy)</c> inside a patch to the corresponding
    /// donor sub-block coordinate under <paramref name="transform"/>.
    /// </summary>
    public static (int Dx, int Dy) MapSubBlock(int sx, int sy, int widthChunks, int heightChunks, DonorDihedralTransform transform)
    {
        if (widthChunks == heightChunks)
        {
            (float fx, float fy) = DonorHeight257Sampler.TransformDensePoint(
                sx, sy, transform, widthChunks - 1);
            return ((int)MathF.Round(fx), (int)MathF.Round(fy));
        }

        if (!IsAxisPreserving(transform))
            throw new ArgumentException($"Transform {transform} swaps axes for {widthChunks}x{heightChunks} patches.", nameof(transform));

        return transform switch
        {
            DonorDihedralTransform.Identity => (sx, sy),
            DonorDihedralTransform.Rot180 => (widthChunks - 1 - sx, heightChunks - 1 - sy),
            DonorDihedralTransform.FlipX => (widthChunks - 1 - sx, sy),
            DonorDihedralTransform.FlipY => (sx, heightChunks - 1 - sy),
            _ => (sx, sy),
        };
    }

    /// <summary>
    /// All-or-nothing agreement gate: every constituent 1x1 chunk of the patch must have
    /// non-flat signal on both sides and positive correlation under the same donor transform.
    /// Returns false if any single sub-block fails, so partial matches are never painted.
    /// </summary>
    public static bool VerifyAllChunksAgree(
        float[]? targetOuter17,
        float[]? donorOuter17,
        byte[]? targetThumb32,
        byte[]? donorThumb32,
        int targetChunkX,
        int targetChunkY,
        int donorChunkX,
        int donorChunkY,
        int widthChunks,
        int heightChunks,
        DonorDihedralTransform transform)
    {
        if (targetOuter17 is null || donorOuter17 is null)
            return false;
        ValidateRect(targetChunkX, targetChunkY, widthChunks, heightChunks);
        ValidateRect(donorChunkX, donorChunkY, widthChunks, heightChunks);

        byte[]? tThumb = targetThumb32 is { Length: DonorClientIndex.ThumbRgbByteCount }
            ? targetThumb32
            : null;
        byte[]? dThumb = donorThumb32 is { Length: DonorClientIndex.ThumbRgbByteCount }
            ? donorThumb32
            : null;

        for (int sy = 0; sy < heightChunks; sy++)
        {
            for (int sx = 0; sx < widthChunks; sx++)
            {
                (int dx, int dy) = MapSubBlock(sx, sy, widthChunks, heightChunks, transform);
                int tx = targetChunkX + sx;
                int ty = targetChunkY + sy;
                int ddx = donorChunkX + dx;
                int ddy = donorChunkY + dy;

                float[] tH = ExtractOuterRect(targetOuter17, tx, ty, 1, 1);
                float[] dH = TransformFlatRect(ExtractOuterRect(donorOuter17, ddx, ddy, 1, 1), 2, 2, transform);
                DonorClientIndex.ComputeHeightStats(tH, out _, out float tHStd);
                DonorClientIndex.ComputeHeightStats(dH, out _, out float dHStd);
                bool tHasH = tHStd >= MinSubBlockSignalStd;
                bool dHasH = dHStd >= MinSubBlockSignalStd;

                bool tHasV = false;
                bool dHasV = false;
                byte[]? tV = null;
                byte[]? dV = null;
                if (tThumb is not null && dThumb is not null)
                {
                    tV = ExtractThumbRect(tThumb, DonorClientIndex.ThumbSize, tx, ty, 1, 1);
                    dV = TransformThumbRect(
                        ExtractThumbRect(dThumb, DonorClientIndex.ThumbSize, ddx, ddy, 1, 1), 2, 2, transform);
                    tHasV = DonorClientIndex.ComputeThumbLumaStd(tV) >= MinSubBlockSignalStd;
                    dHasV = DonorClientIndex.ComputeThumbLumaStd(dV) >= MinSubBlockSignalStd;
                }

                if ((!tHasH && !tHasV) || (!dHasH && !dHasV))
                    return false;

                bool compared = false;
                if (tHasH && dHasH)
                {
                    float[]? tUnit = DonorChunkMatcherKernel.BuildUnitCenteredVector(tH, out _, out _);
                    float[]? dUnit = DonorChunkMatcherKernel.BuildUnitCenteredVector(dH, out _, out _);
                    if (tUnit is null || dUnit is null || DonorChunkMatcherKernel.DotProduct(tUnit, dUnit) <= 0f)
                        return false;
                    compared = true;
                }

                if (tHasV && dHasV && tV is not null && dV is not null)
                {
                    float[]? tUnit = DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(tV);
                    float[]? dUnit = DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(dV);
                    if (tUnit is null || dUnit is null || DonorChunkMatcherKernel.DotProduct(tUnit, dUnit) <= 0f)
                        return false;
                    compared = true;
                }

                if (!compared)
                    return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Loads a rectangular <c>(heightChunks * 16 + 1) x (widthChunks * 16 + 1)</c> donor height
    /// patch and applies an axis-preserving D4 transform.
    /// </summary>
    public static float[,]? LoadDonorChunkRect(
        ViewerClientSession session,
        string mapName,
        string format,
        int tileX,
        int tileY,
        int donorChunkX,
        int donorChunkY,
        int widthChunks,
        int heightChunks,
        DonorDihedralTransform transform = DonorDihedralTransform.Identity)
    {
        ArgumentNullException.ThrowIfNull(session);
        ValidateRect(donorChunkX, donorChunkY, widthChunks, heightChunks);
        if (!IsAxisPreserving(transform))
            throw new ArgumentException($"Transform {transform} swaps axes for rectangular patches.", nameof(transform));

        float[,]? dense257 = DonorClientIndex.LoadDonorHeight257(
            session, mapName, format, tileX, tileY, DonorDihedralTransform.Identity);
        if (dense257 is null)
            return null;

        int rows = (heightChunks * 16) + 1;
        int cols = (widthChunks * 16) + 1;
        int startX = donorChunkX * 16;
        int startY = donorChunkY * 16;
        float[] flat = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
                flat[(r * cols) + c] = dense257[startY + r, startX + c];
        }

        float[] oriented = TransformFlatRect(flat, cols, rows, transform);
        float[,] result = new float[rows, cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                result[r, c] = oriented[(r * cols) + c];
        return result;
    }

    private static void ValidateRect(int chunkX, int chunkY, int widthChunks, int heightChunks)
    {
        if (widthChunks <= 0 || heightChunks <= 0 ||
            widthChunks > TerrainVertexLattice.ChunksPerAxis || heightChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(widthChunks), "Patch dimensions must be in 1..16.");
        if (chunkX < 0 || chunkX + widthChunks > TerrainVertexLattice.ChunksPerAxis ||
            chunkY < 0 || chunkY + heightChunks > TerrainVertexLattice.ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkX), "Patch exceeds the 16x16 chunk tile.");
    }
}
