namespace WowViewer.Tool.MinimapLab;

public sealed record GuidedDonorTile(
    float[,]? Height257,
    bool HasTargetWdlAnchor,
    bool[,]? Mask257 = null,
    bool[,]? AnchoredMask257 = null,
    float[,]? DetailOnlyHeight257 = null,
    float[,]? DetailWeight257 = null,
    float[]? VerbatimGxEdge = null,
    float[]? VerbatimGyEdge = null,
    bool[]? VerbatimGxMask = null,
    bool[]? VerbatimGyMask = null,
    float[,]? VerbatimInnerDev128 = null,
    bool[,]? VerbatimInnerMask128 = null);

/// <summary>
/// Accumulates Z-invariant per-patch verbatim donor gradients (<c>VerbatimGxEdge</c>, <c>VerbatimGyEdge</c>,
/// <c>VerbatimInnerDev128</c>) and feathered micro-relief detail patches for a single target tile.
/// Computing gradients strictly inside each individual donor patch eliminates cross-patch Z-step cliffs
/// when adjacent patches originate from donor maps at wildly different world elevations.
/// </summary>
public sealed class GuidedDonorTileAccumulator
{
    private const int DenseGridSize = GuidedDonorGeometryBuilder.DenseGridSize;
    private const int OuterCells = GuidedDonorGeometryBuilder.OuterCells;
    private const int OuterGridSize = GuidedDonorGeometryBuilder.OuterGridSize;
    private const int ChunksPerAxis = 16;
    private const int OuterCellsPerChunk = 8;

    private float[]? _gxWeightedSum;
    private float[]? _gxWeightSum;
    private float[]? _gyWeightedSum;
    private float[]? _gyWeightSum;
    private float[,]? _innerDevWeightedSum;
    private float[,]? _innerDevWeightSum;

    private float[,]? _detailWeightedSum;
    private float[,]? _detailBlendWeightSum;
    private float[,]? _detailMaxWeight;

    public bool HasVerbatim { get; private set; }
    public bool HasDetail { get; private set; }
    public bool HasAnyData => HasVerbatim || HasDetail;

    /// <summary>
    /// Stamps a single verbatim donor patch (<c>257x257</c> whole tile, <c>65x65</c> 4x4 chunk patch,
    /// or <c>33x33</c> 2x2 chunk patch) by accumulating its internal outer-edge gradients and inner-diamond
    /// deviations. Donor absolute world Z cancels identically within every patch.
    /// Returns <see langword="false"/> if the patch is rejected as a void-drop shark-fin spike against
    /// a flat/gentle <paramref name="targetWdl257"/> footprint.
    /// </summary>
    public bool AddVerbatimPatch(
        float[,] sub,
        int dstChunkX,
        int dstChunkY,
        int sizeChunks,
        float zScale = 1.0f,
        float weight = 1.0f,
        float[,]? targetWdl257 = null,
        float maxAllowedCellStep = GuidedDonorGeometryBuilder.DefaultMaxAllowedCellStep)
    {
        ArgumentNullException.ThrowIfNull(sub);
        if (sizeChunks <= 0 || sizeChunks > ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(sizeChunks), $"sizeChunks must be in [1, {ChunksPerAxis}], got {sizeChunks}.");
        if (dstChunkX < 0 || dstChunkX + sizeChunks > ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(dstChunkX), $"dstChunkX={dstChunkX} with sizeChunks={sizeChunks} exceeds [0, {ChunksPerAxis}].");
        if (dstChunkY < 0 || dstChunkY + sizeChunks > ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(dstChunkY), $"dstChunkY={dstChunkY} with sizeChunks={sizeChunks} exceeds [0, {ChunksPerAxis}].");
        if (!float.IsFinite(weight) || weight <= 0f)
            throw new ArgumentOutOfRangeException(nameof(weight), $"weight must be finite and > 0, got {weight}.");

        int expectedDim = (sizeChunks * 16) + 1;
        if (sub.GetLength(0) != expectedDim || sub.GetLength(1) != expectedDim)
            throw new ArgumentException($"Expected {expectedDim}x{expectedDim} patch for sizeChunks={sizeChunks}, got {sub.GetLength(0)}x{sub.GetLength(1)}.", nameof(sub));
        if (targetWdl257 is not null &&
            (targetWdl257.GetLength(0) != DenseGridSize || targetWdl257.GetLength(1) != DenseGridSize))
            throw new ArgumentException($"Expected {DenseGridSize}x{DenseGridSize} targetWdl257 grid, got {targetWdl257.GetLength(0)}x{targetWdl257.GetLength(1)}.", nameof(targetWdl257));

        float scale = float.IsFinite(zScale) ? zScale : 1.0f;
        float baseMaxStep = float.IsFinite(maxAllowedCellStep) && maxAllowedCellStep > 0f
            ? maxAllowedCellStep
            : GuidedDonorGeometryBuilder.DefaultMaxAllowedCellStep;

        int cellSpan = sizeChunks * OuterCellsPerChunk;
        int r0 = dstChunkY * OuterCellsPerChunk;
        int c0 = dstChunkX * OuterCellsPerChunk;

        // Void-spike patch rejection: reject Outland/dungeon void-drop cliff patches stamped onto flat/gentle WDL footprints.
        if (targetWdl257 is not null)
        {
            float donorMaxStep = GuidedDonorGeometryBuilder.ComputeMaxAbsOuterStep(sub, scale);
            float wdlMaxStep = GuidedDonorGeometryBuilder.ComputeTargetWdlMaxOuterStep(targetWdl257, r0, c0, cellSpan);
            if (wdlMaxStep < GuidedDonorGeometryBuilder.VoidSpikeFlatWdlMaxStep &&
                donorMaxStep > GuidedDonorGeometryBuilder.VoidSpikeDonorMaxStep)
            {
                return false;
            }
        }

        EnsureVerbatimBuffers();

        float[] gxSum = _gxWeightedSum!;
        float[] gxW = _gxWeightSum!;
        float[] gySum = _gyWeightedSum!;
        float[] gyW = _gyWeightSum!;
        float[,] devSum = _innerDevWeightedSum!;
        float[,] devW = _innerDevWeightSum!;

        // Horizontal outer edges strictly inside this patch: r in [0..cellSpan], c in [0..cellSpan-1].
        for (int r = 0; r <= cellSpan; r++)
        {
            int sy = r * 2;
            int wdlY = (r0 + r) * 2;
            int dstRow = (r0 + r) * OuterCells;
            for (int c = 0; c < cellSpan; c++)
            {
                float a = sub[sy, c * 2];
                float b = sub[sy, (c + 1) * 2];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float rawGx = (b - a) * scale;
                float edgeCap = baseMaxStep;
                if (targetWdl257 is not null)
                {
                    float wa = targetWdl257[wdlY, (c0 + c) * 2];
                    float wb = targetWdl257[wdlY, (c0 + c + 1) * 2];
                    if (float.IsFinite(wa) && float.IsFinite(wb))
                        edgeCap = MathF.Max(baseMaxStep, GuidedDonorGeometryBuilder.WdlStepClampMultiplier * MathF.Abs(wb - wa));
                }
                float clampedGx = Math.Clamp(rawGx, -edgeCap, edgeCap);
                int idx = dstRow + c0 + c;
                gxSum[idx] += clampedGx * weight;
                gxW[idx] += weight;
            }
        }

        // Vertical outer edges strictly inside this patch: r in [0..cellSpan-1], c in [0..cellSpan].
        for (int r = 0; r < cellSpan; r++)
        {
            int sy0 = r * 2;
            int sy1 = (r + 1) * 2;
            int wdlY0 = (r0 + r) * 2;
            int wdlY1 = (r0 + r + 1) * 2;
            int dstRow = (r0 + r) * OuterGridSize;
            for (int c = 0; c <= cellSpan; c++)
            {
                int sx = c * 2;
                float a = sub[sy0, sx];
                float b = sub[sy1, sx];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float rawGy = (b - a) * scale;
                float edgeCap = baseMaxStep;
                if (targetWdl257 is not null)
                {
                    int wdlX = (c0 + c) * 2;
                    float wa = targetWdl257[wdlY0, wdlX];
                    float wb = targetWdl257[wdlY1, wdlX];
                    if (float.IsFinite(wa) && float.IsFinite(wb))
                        edgeCap = MathF.Max(baseMaxStep, GuidedDonorGeometryBuilder.WdlStepClampMultiplier * MathF.Abs(wb - wa));
                }
                float clampedGy = Math.Clamp(rawGy, -edgeCap, edgeCap);
                int idx = dstRow + c0 + c;
                gySum[idx] += clampedGy * weight;
                gyW[idx] += weight;
            }
        }

        // Inner-diamond chisel deviations strictly inside this patch: r, c in [0..cellSpan-1].
        for (int r = 0; r < cellSpan; r++)
        {
            int sy0 = r * 2;
            int sy1 = sy0 + 2;
            int syMid = sy0 + 1;
            int dstR = r0 + r;
            for (int c = 0; c < cellSpan; c++)
            {
                int sx0 = c * 2;
                int sx1 = sx0 + 2;
                float vTL = sub[sy0, sx0];
                float vTR = sub[sy0, sx1];
                float vBL = sub[sy1, sx0];
                float vBR = sub[sy1, sx1];
                float vMid = sub[syMid, sx0 + 1];
                if (!float.IsFinite(vMid) || !float.IsFinite(vTL) || !float.IsFinite(vTR) || !float.IsFinite(vBL) || !float.IsFinite(vBR))
                    continue;
                float dev = Math.Clamp((vMid - (0.25f * (vTL + vTR + vBL + vBR))) * scale, -baseMaxStep, baseMaxStep);
                int dstC = c0 + c;
                devSum[dstR, dstC] += dev * weight;
                devW[dstR, dstC] += weight;
            }
        }

        HasVerbatim = true;
        return true;
    }

    /// <summary>
    /// Extracts high-frequency micro-relief from <paramref name="rawSub"/> and stamps it with border
    /// feathering at dense vertex origin (<paramref name="dstX0"/>, <paramref name="dstY0"/>).
    /// Returns <see langword="false"/> if the patch is rejected as a void-drop shark-fin spike against
    /// a flat/gentle <paramref name="targetWdl257"/> footprint.
    /// </summary>
    public bool AddDetailPatch(
        float[,] rawSub,
        int dstX0,
        int dstY0,
        float zScale = 1.0f,
        float confidenceWeight = 1.0f,
        float[,]? targetWdl257 = null,
        float maxAllowedCellStep = GuidedDonorGeometryBuilder.DefaultMaxAllowedCellStep)
    {
        ArgumentNullException.ThrowIfNull(rawSub);
        if (confidenceWeight <= 0f) return false;

        int dim = rawSub.GetLength(0);
        if (targetWdl257 is not null &&
            targetWdl257.GetLength(0) == DenseGridSize &&
            targetWdl257.GetLength(1) == DenseGridSize &&
            dim >= 3 && (dim & 1) == 1 && rawSub.GetLength(1) == dim &&
            (dstX0 & 1) == 0 && (dstY0 & 1) == 0 &&
            dstX0 >= 0 && dstY0 >= 0 &&
            dstX0 + dim <= DenseGridSize && dstY0 + dim <= DenseGridSize)
        {
            float scale = float.IsFinite(zScale) ? zScale : 1.0f;
            int cellSpan = (dim - 1) / 2;
            float donorMaxStep = GuidedDonorGeometryBuilder.ComputeMaxAbsOuterStep(rawSub, scale);
            float wdlMaxStep = GuidedDonorGeometryBuilder.ComputeTargetWdlMaxOuterStep(targetWdl257, dstY0 / 2, dstX0 / 2, cellSpan);
            if (wdlMaxStep < GuidedDonorGeometryBuilder.VoidSpikeFlatWdlMaxStep &&
                donorMaxStep > GuidedDonorGeometryBuilder.VoidSpikeDonorMaxStep)
            {
                return false;
            }
        }

        float[,] detailSub = GuidedDonorGeometryBuilder.ExtractMicroReliefDetail(rawSub, zScale, maxAllowedCellStep);
        AddExtractedDetailPatch(detailSub, dstX0, dstY0, confidenceWeight);
        return true;
    }

    /// <summary>
    /// Stamps a pre-extracted micro-relief detail patch with border feathering at dense vertex origin
    /// (<paramref name="dstX0"/>, <paramref name="dstY0"/>).
    /// </summary>
    public void AddExtractedDetailPatch(
        float[,] detailSub,
        int dstX0,
        int dstY0,
        float confidenceWeight)
    {
        ArgumentNullException.ThrowIfNull(detailSub);
        if (confidenceWeight <= 0f) return;

        EnsureDetailBuffers();
        GuidedDonorGeometryBuilder.StampDetailIntoBuffers(
            _detailWeightedSum!,
            _detailBlendWeightSum!,
            _detailMaxWeight!,
            detailSub,
            dstX0,
            dstY0,
            confidenceWeight);
        HasDetail = true;
    }

    /// <summary>
    /// Builds an immutable Z-floating <see cref="GuidedDonorTile"/> (<c>HasTargetWdlAnchor = false</c>,
    /// <c>AnchoredMask257 = null</c>) so donor relief floats cleanly at the target map's absolute elevation.
    /// </summary>
    public GuidedDonorTile Build()
    {
        float[]? gxEdge = null;
        float[]? gyEdge = null;
        bool[]? gxMask = null;
        bool[]? gyMask = null;
        float[,]? innerDev = null;
        bool[,]? innerMask = null;

        if (HasVerbatim)
        {
            int gxLen = OuterGridSize * OuterCells;
            int gyLen = OuterCells * OuterGridSize;
            gxEdge = new float[gxLen];
            gxMask = new bool[gxLen];
            gyEdge = new float[gyLen];
            gyMask = new bool[gyLen];
            innerDev = new float[OuterCells, OuterCells];
            innerMask = new bool[OuterCells, OuterCells];

            float[] gxSum = _gxWeightedSum!;
            float[] gxW = _gxWeightSum!;
            for (int i = 0; i < gxLen; i++)
            {
                if (gxW[i] > 0f)
                {
                    gxEdge[i] = gxSum[i] / gxW[i];
                    gxMask[i] = true;
                }
            }

            float[] gySum = _gyWeightedSum!;
            float[] gyW = _gyWeightSum!;
            for (int i = 0; i < gyLen; i++)
            {
                if (gyW[i] > 0f)
                {
                    gyEdge[i] = gySum[i] / gyW[i];
                    gyMask[i] = true;
                }
            }

            float[,] devSum = _innerDevWeightedSum!;
            float[,] devW = _innerDevWeightSum!;
            for (int r = 0; r < OuterCells; r++)
            {
                for (int c = 0; c < OuterCells; c++)
                {
                    if (devW[r, c] > 0f)
                    {
                        innerDev[r, c] = devSum[r, c] / devW[r, c];
                        innerMask[r, c] = true;
                    }
                }
            }
        }

        float[,]? detailOnly = null;
        float[,]? detailWeight = null;
        if (HasDetail)
        {
            detailOnly = new float[DenseGridSize, DenseGridSize];
            detailWeight = new float[DenseGridSize, DenseGridSize];
            float[,] dSum = _detailWeightedSum!;
            float[,] dBlend = _detailBlendWeightSum!;
            float[,] dMax = _detailMaxWeight!;
            for (int y = 0; y < DenseGridSize; y++)
            {
                for (int x = 0; x < DenseGridSize; x++)
                {
                    float bw = dBlend[y, x];
                    if (bw > 0f)
                        detailOnly[y, x] = dSum[y, x] / bw;
                    detailWeight[y, x] = Math.Clamp(dMax[y, x], 0f, 1f);
                }
            }
        }

        return new GuidedDonorTile(
            Height257: null,
            HasTargetWdlAnchor: false,
            Mask257: null,
            AnchoredMask257: null,
            DetailOnlyHeight257: detailOnly,
            DetailWeight257: detailWeight,
            VerbatimGxEdge: gxEdge,
            VerbatimGyEdge: gyEdge,
            VerbatimGxMask: gxMask,
            VerbatimGyMask: gyMask,
            VerbatimInnerDev128: innerDev,
            VerbatimInnerMask128: innerMask);
    }

    private void EnsureVerbatimBuffers()
    {
        if (_gxWeightedSum is not null) return;
        _gxWeightedSum = new float[OuterGridSize * OuterCells];
        _gxWeightSum = new float[OuterGridSize * OuterCells];
        _gyWeightedSum = new float[OuterCells * OuterGridSize];
        _gyWeightSum = new float[OuterCells * OuterGridSize];
        _innerDevWeightedSum = new float[OuterCells, OuterCells];
        _innerDevWeightSum = new float[OuterCells, OuterCells];
    }

    private void EnsureDetailBuffers()
    {
        if (_detailWeightedSum is not null) return;
        _detailWeightedSum = new float[DenseGridSize, DenseGridSize];
        _detailBlendWeightSum = new float[DenseGridSize, DenseGridSize];
        _detailMaxWeight = new float[DenseGridSize, DenseGridSize];
    }
}

/// <summary>
/// Shared helper utilities for Z-invariant donor micro-relief extraction, border feathering,
/// and <see cref="GuidedDonorTile"/> validation and coverage inspection.
/// </summary>
public static class GuidedDonorGeometryBuilder
{
    public const int DenseGridSize = 257;
    public const int OuterCells = 128;
    public const int OuterGridSize = 129;
    public const float DefaultMaxAllowedCellStep = 24.0f;
    public const float VoidSpikeFlatWdlMaxStep = 8.0f;
    public const float VoidSpikeDonorMaxStep = 35.0f;
    public const float WdlStepClampMultiplier = 2.5f;
    private const int DonorDetailFeatherVertices = 4;
    private const int DonorDetailSmoothPasses = 4;

    /// <summary>
    /// Computes the maximum absolute single-cell outer height step across all internal horizontal and
    /// vertical outer edges of a dense donor patch (<c>sub</c>).
    /// </summary>
    public static float ComputeMaxAbsOuterStep(float[,] sub, float zScale = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(sub);
        int dim = sub.GetLength(0);
        if (dim < 3 || (dim & 1) == 0 || sub.GetLength(1) != dim)
            throw new ArgumentException($"Expected an odd square grid of size >= 3, got {sub.GetLength(0)}x{sub.GetLength(1)}.", nameof(sub));

        float absScale = float.IsFinite(zScale) ? MathF.Abs(zScale) : 1.0f;
        int cellSpan = (dim - 1) / 2;
        float maxStep = 0f;

        for (int r = 0; r <= cellSpan; r++)
        {
            int sy = r * 2;
            for (int c = 0; c < cellSpan; c++)
            {
                float a = sub[sy, c * 2];
                float b = sub[sy, (c + 1) * 2];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float step = MathF.Abs(b - a) * absScale;
                if (step > maxStep) maxStep = step;
            }
        }

        for (int r = 0; r < cellSpan; r++)
        {
            int sy0 = r * 2;
            int sy1 = (r + 1) * 2;
            for (int c = 0; c <= cellSpan; c++)
            {
                int sx = c * 2;
                float a = sub[sy0, sx];
                float b = sub[sy1, sx];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float step = MathF.Abs(b - a) * absScale;
                if (step > maxStep) maxStep = step;
            }
        }

        return maxStep;
    }

    /// <summary>
    /// Computes the maximum absolute single-cell outer height step of <paramref name="targetWdl257"/>
    /// over the outer-cell footprint starting at (<paramref name="r0"/>, <paramref name="c0"/>) with span <paramref name="cellSpan"/>.
    /// </summary>
    public static float ComputeTargetWdlMaxOuterStep(float[,] targetWdl257, int r0, int c0, int cellSpan)
    {
        ArgumentNullException.ThrowIfNull(targetWdl257);
        float maxStep = 0f;

        for (int r = 0; r <= cellSpan; r++)
        {
            int wy = (r0 + r) * 2;
            for (int c = 0; c < cellSpan; c++)
            {
                float a = targetWdl257[wy, (c0 + c) * 2];
                float b = targetWdl257[wy, (c0 + c + 1) * 2];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float step = MathF.Abs(b - a);
                if (step > maxStep) maxStep = step;
            }
        }

        for (int r = 0; r < cellSpan; r++)
        {
            int wy0 = (r0 + r) * 2;
            int wy1 = (r0 + r + 1) * 2;
            for (int c = 0; c <= cellSpan; c++)
            {
                int wx = (c0 + c) * 2;
                float a = targetWdl257[wy0, wx];
                float b = targetWdl257[wy1, wx];
                if (!float.IsFinite(a) || !float.IsFinite(b)) continue;
                float step = MathF.Abs(b - a);
                if (step > maxStep) maxStep = step;
            }
        }

        return maxStep;
    }

    public static float[,] ExtractMicroReliefDetail(
        float[,] sub,
        float zScale = 1.0f,
        float maxAllowedCellStep = DefaultMaxAllowedCellStep)
    {
        ArgumentNullException.ThrowIfNull(sub);
        int dim = sub.GetLength(0);
        if (dim < 3 || (dim & 1) == 0 || sub.GetLength(1) != dim)
            throw new ArgumentException($"Expected an odd square grid of size >= 3 (e.g., 33, 65, 257), got {sub.GetLength(0)}x{sub.GetLength(1)}.", nameof(sub));

        float maxStep = float.IsFinite(maxAllowedCellStep) && maxAllowedCellStep > 0f
            ? maxAllowedCellStep
            : DefaultMaxAllowedCellStep;
        float maxDetailAmp = 0.5f * maxStep;

        int outerDim = (dim + 1) / 2;
        float[,] smoothOuter = new float[outerDim, outerDim];
        float[,] scratch = new float[outerDim, outerDim];

        for (int r = 0; r < outerDim; r++)
            for (int c = 0; c < outerDim; c++)
            {
                float v = sub[r * 2, c * 2];
                smoothOuter[r, c] = float.IsFinite(v) ? v * zScale : 0f;
            }

        for (int pass = 0; pass < DonorDetailSmoothPasses; pass++)
        {
            for (int r = 0; r < outerDim; r++)
                for (int c = 0; c < outerDim; c++)
                {
                    float left = smoothOuter[r, c > 0 ? c - 1 : 0];
                    float center = smoothOuter[r, c];
                    float right = smoothOuter[r, c + 1 < outerDim ? c + 1 : outerDim - 1];
                    scratch[r, c] = (0.25f * left) + (0.50f * center) + (0.25f * right);
                }

            for (int r = 0; r < outerDim; r++)
                for (int c = 0; c < outerDim; c++)
                {
                    float up = scratch[r > 0 ? r - 1 : 0, c];
                    float center = scratch[r, c];
                    float down = scratch[r + 1 < outerDim ? r + 1 : outerDim - 1, c];
                    smoothOuter[r, c] = (0.25f * up) + (0.50f * center) + (0.25f * down);
                }
        }

        float[,] detail = new float[dim, dim];

        // Outer vertices: high-frequency ridge/valley relief = sub - smoothOuter, clamped against void spikes.
        for (int r = 0; r < outerDim; r++)
            for (int c = 0; c < outerDim; c++)
            {
                float v = sub[r * 2, c * 2];
                float scaled = float.IsFinite(v) ? v * zScale : 0f;
                detail[r * 2, c * 2] = Math.Clamp(scaled - smoothOuter[r, c], -maxDetailAmp, maxDetailAmp);
            }

        // Inner diamond vertices: subtract bilinear average of smoothOuter so
        // (detail[dy, dx] - avg4(detailOuter)) equals exact Blizzard inner chisel (sub[dy, dx] - avg4(subOuter)).
        for (int r = 0; r < outerDim - 1; r++)
        {
            int dy = (r * 2) + 1;
            for (int c = 0; c < outerDim - 1; c++)
            {
                int dx = (c * 2) + 1;
                float v = sub[dy, dx];
                float scaled = float.IsFinite(v) ? v * zScale : 0f;
                float smoothInner = 0.25f * (smoothOuter[r, c] + smoothOuter[r, c + 1] + smoothOuter[r + 1, c] + smoothOuter[r + 1, c + 1]);
                detail[dy, dx] = Math.Clamp(scaled - smoothInner, -maxDetailAmp, maxDetailAmp);
            }
        }

        // Mixed-parity checkerboard entries: exact linear midpoint along outer edges.
        for (int y = 0; y < dim; y++)
        {
            if ((y & 1) == 0)
            {
                for (int x = 1; x < dim; x += 2)
                    detail[y, x] = 0.5f * (detail[y, x - 1] + detail[y, x + 1]);
            }
            else
            {
                for (int x = 0; x < dim; x += 2)
                    detail[y, x] = 0.5f * (detail[y - 1, x] + detail[y + 1, x]);
            }
        }

        return detail;
    }

    public static float ComputeDonorDetailConfidenceWeight(
        float score,
        float detailMinScore,
        float detailBandSpan,
        float detailStrength)
    {
        float ramp = Math.Clamp((score - detailMinScore) / detailBandSpan, 0.25f, 1.0f);
        return Math.Clamp(detailStrength * ramp, 0f, 1f);
    }

    internal static void StampDonorDetailPatch(
        Dictionary<(int TileX, int TileY), (float[,] DetailWeightedSum, float[,] BlendWeightSum, float[,] MaxWeight)> detailAccum,
        (int TileX, int TileY) key,
        float[,] detailSub,
        int dstX0,
        int dstY0,
        float confidenceWeight)
    {
        if (confidenceWeight <= 0f)
            return;

        if (!detailAccum.TryGetValue(key, out var dAcc))
        {
            dAcc = (
                new float[DenseGridSize, DenseGridSize],
                new float[DenseGridSize, DenseGridSize],
                new float[DenseGridSize, DenseGridSize]);
            detailAccum[key] = dAcc;
        }

        StampDetailIntoBuffers(dAcc.DetailWeightedSum, dAcc.BlendWeightSum, dAcc.MaxWeight, detailSub, dstX0, dstY0, confidenceWeight);
    }

    internal static void StampDetailIntoBuffers(
        float[,] detailWeightedSum,
        float[,] blendWeightSum,
        float[,] maxWeight,
        float[,] detailSub,
        int dstX0,
        int dstY0,
        float confidenceWeight)
    {
        int subDim = detailSub.GetLength(0);
        for (int sy = 0; sy < subDim; sy++)
        {
            int dy = dstY0 + sy;
            if ((uint)dy >= DenseGridSize) continue;
            float fy = ComputeBorderFeather(sy, subDim, DonorDetailFeatherVertices);
            for (int sx = 0; sx < subDim; sx++)
            {
                int dx = dstX0 + sx;
                if ((uint)dx >= DenseGridSize) continue;
                float fx = ComputeBorderFeather(sx, subDim, DonorDetailFeatherVertices);
                float w = confidenceWeight * fx * fy;
                // Keep a tiny floor on detail averaging weight so border outer corners (w == 0)
                // still carry true local detail values for neighboring inner-diamond residuals.
                float blendW = MathF.Max(w, 1e-4f);
                detailWeightedSum[dy, dx] += detailSub[sy, sx] * blendW;
                blendWeightSum[dy, dx] += blendW;
                if (w > maxWeight[dy, dx])
                    maxWeight[dy, dx] = w;
            }
        }
    }

    private static float ComputeBorderFeather(int coord, int dim, int featherWidth)
    {
        int dist = Math.Min(coord, (dim - 1) - coord);
        if (dist <= 0) return 0f;
        if (dist >= featherWidth) return 1f;
        return 0.5f * (1f - MathF.Cos(MathF.PI * dist / featherWidth));
    }

    internal static bool IsValidDonorTile(GuidedDonorTile donor)
    {
        bool hasVerbatimGradients =
            donor.VerbatimGxEdge is not null ||
            donor.VerbatimGyEdge is not null ||
            donor.VerbatimGxMask is not null ||
            donor.VerbatimGyMask is not null;

        if (hasVerbatimGradients)
        {
            if (donor.VerbatimGxEdge is null || donor.VerbatimGxEdge.Length != OuterGridSize * OuterCells ||
                donor.VerbatimGyEdge is null || donor.VerbatimGyEdge.Length != OuterCells * OuterGridSize ||
                donor.VerbatimGxMask is null || donor.VerbatimGxMask.Length != OuterGridSize * OuterCells ||
                donor.VerbatimGyMask is null || donor.VerbatimGyMask.Length != OuterCells * OuterGridSize)
                return false;
        }

        bool hasVerbatimInner = donor.VerbatimInnerDev128 is not null || donor.VerbatimInnerMask128 is not null;
        if (hasVerbatimInner)
        {
            if (donor.VerbatimInnerDev128 is null ||
                donor.VerbatimInnerDev128.GetLength(0) != OuterCells || donor.VerbatimInnerDev128.GetLength(1) != OuterCells ||
                donor.VerbatimInnerMask128 is null ||
                donor.VerbatimInnerMask128.GetLength(0) != OuterCells || donor.VerbatimInnerMask128.GetLength(1) != OuterCells)
                return false;
        }

        bool hasHeight = donor.Height257 is not null;
        bool hasDetail = donor.DetailOnlyHeight257 is not null && donor.DetailWeight257 is not null;
        if (!hasHeight && !hasVerbatimGradients && !hasDetail)
            return false;

        return
            (donor.Height257 is null || (donor.Height257.GetLength(0) == DenseGridSize && donor.Height257.GetLength(1) == DenseGridSize)) &&
            (donor.Mask257 is null || (donor.Mask257.GetLength(0) == DenseGridSize && donor.Mask257.GetLength(1) == DenseGridSize)) &&
            (donor.AnchoredMask257 is null || (donor.AnchoredMask257.GetLength(0) == DenseGridSize && donor.AnchoredMask257.GetLength(1) == DenseGridSize)) &&
            (donor.DetailOnlyHeight257 is null || (donor.DetailOnlyHeight257.GetLength(0) == DenseGridSize && donor.DetailOnlyHeight257.GetLength(1) == DenseGridSize)) &&
            (donor.DetailWeight257 is null || (donor.DetailWeight257.GetLength(0) == DenseGridSize && donor.DetailWeight257.GetLength(1) == DenseGridSize));
    }

    internal static bool IsDonorAnchored(GuidedDonorTile donor, int denseY, int denseX) =>
        donor.Height257 is not null &&
        (donor.Mask257 is null || donor.Mask257[denseY, denseX]) &&
        (donor.AnchoredMask257 is not null ? donor.AnchoredMask257[denseY, denseX] : donor.HasTargetWdlAnchor);

    internal static void InspectDonorCoverage(
        GuidedDonorTile donor,
        out bool anyCovered,
        out bool allCovered,
        out bool anyAnchored,
        out bool hasDetail)
    {
        hasDetail = false;
        if (donor.DetailOnlyHeight257 is not null && donor.DetailWeight257 is not null)
        {
            for (int y = 0; y < DenseGridSize && !hasDetail; y++)
                for (int x = 0; x < DenseGridSize; x++)
                    if (donor.DetailWeight257[y, x] > 0f && float.IsFinite(donor.DetailWeight257[y, x])) { hasDetail = true; break; }
        }

        if (donor.VerbatimGxMask is not null && donor.VerbatimGyMask is not null)
        {
            bool anyGx = false, allGx = true;
            foreach (bool m in donor.VerbatimGxMask) { if (m) anyGx = true; else allGx = false; }
            bool anyGy = false, allGy = true;
            foreach (bool m in donor.VerbatimGyMask) { if (m) anyGy = true; else allGy = false; }
            bool allInner = true;
            if (donor.VerbatimInnerMask128 is not null)
            {
                for (int r = 0; r < OuterCells && allInner; r++)
                    for (int c = 0; c < OuterCells; c++)
                        if (!donor.VerbatimInnerMask128[r, c]) { allInner = false; break; }
            }

            anyCovered = anyGx || anyGy;
            allCovered = allGx && allGy && allInner;
            anyAnchored = false;
            if (donor.Height257 is not null)
            {
                if (donor.AnchoredMask257 is not null)
                {
                    for (int y = 0; y < DenseGridSize && !anyAnchored; y++)
                        for (int x = 0; x < DenseGridSize; x++)
                            if (donor.AnchoredMask257[y, x]) { anyAnchored = true; break; }
                }
                else
                {
                    anyAnchored = donor.HasTargetWdlAnchor;
                }
            }
            return;
        }

        if (donor.Height257 is null) { anyCovered = allCovered = anyAnchored = false; return; }
        bool[,]? mask = donor.Mask257, anchoredMask = donor.AnchoredMask257;
        if (mask is null && anchoredMask is null) { anyCovered = allCovered = true; anyAnchored = donor.HasTargetWdlAnchor; return; }
        anyCovered = anyAnchored = false; allCovered = true;
        for (int y = 0; y < DenseGridSize; y++)
            for (int x = 0; x < DenseGridSize; x++)
                if (mask is null || mask[y, x])
                {
                    anyCovered = true;
                    if (anchoredMask is not null ? anchoredMask[y, x] : donor.HasTargetWdlAnchor) anyAnchored = true;
                }
                else
                {
                    allCovered = false;
                }
    }

    internal static bool IsDenseVertexInVerbatimDonor(GuidedDonorTile donor, int denseY, int denseX)
    {
        if (donor.VerbatimInnerMask128 is not null)
        {
            if ((denseY & 1) == 1 && (denseX & 1) == 1)
                return donor.VerbatimInnerMask128[denseY >> 1, denseX >> 1];
            if ((denseY & 1) == 0 && (denseX & 1) == 0)
            {
                int r = denseY >> 1, c = denseX >> 1;
                if (donor.VerbatimGxMask is not null)
                {
                    if (c > 0 && donor.VerbatimGxMask[(r * OuterCells) + c - 1]) return true;
                    if (c < OuterCells && donor.VerbatimGxMask[(r * OuterCells) + c]) return true;
                }
                if (donor.VerbatimGyMask is not null)
                {
                    if (r > 0 && donor.VerbatimGyMask[((r - 1) * OuterGridSize) + c]) return true;
                    if (r < OuterCells && donor.VerbatimGyMask[(r * OuterGridSize) + c]) return true;
                }
                return false;
            }
            return false;
        }
        return donor.Mask257 is null ? donor.Height257 is not null : donor.Mask257[denseY, denseX];
    }

    internal static float ComputeAnchoredDonorMeanZ(GuidedDonorTile donor)
    {
        if (donor.Height257 is null) return 0f;
        double sum = 0.0; int cnt = 0; float[,] h = donor.Height257;
        for (int y = 0; y < DenseGridSize; y += 8)
            for (int x = 0; x < DenseGridSize; x += 8)
                if (IsDonorAnchored(donor, y, x) && float.IsFinite(h[y, x])) { sum += h[y, x]; cnt++; }
        return cnt > 0 ? (float)(sum / cnt) : 0f;
    }
}
