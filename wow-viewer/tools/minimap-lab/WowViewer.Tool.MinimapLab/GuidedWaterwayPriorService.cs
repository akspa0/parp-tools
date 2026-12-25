namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Provides a shallow-channel waterway bed/bank prior for <see cref="GuidedTerrainFusionService"/>
/// using a <c>5.333-yd</c> (<c>16/3 yd</c>, <c>±2.667 yd</c> around <c>WL*</c> <c>surfaceZ</c>)
/// transition band plus an empirical buried-plane guard on WDL-backed tiles.
/// Real Blizzard water depths vary widely (0.5.3/3.0.1 median ~9.5–10.6 yd, p25 ~3.9–4.1 yd) and
/// rectangular <c>WL*</c> bounding boxes frequently extend underground beneath dry hillsides
/// (57.2% of pixels on 107 <c>original_development</c> tiles sit above <c>surfaceZ</c>), so
/// WDL-backed carving smoothly gates to zero above <c>surfaceZ + 2.667 yd</c> to avoid cratering dry terrain.
/// </summary>
public static class GuidedWaterwayPriorService
{
    /// <summary>Shallow-channel bank-to-bed transition band (<c>16/3 = 5.3333333 yd</c>).</summary>
    public const float CanonicalWaterBandHeightYards = 16.0f / 3.0f;

    /// <summary>Half-band (<c>8/3 = 2.6666667 yd</c>) bed depth below / bank collar above <c>surfaceZ</c>.</summary>
    public const float CanonicalWaterHalfBandYards = 8.0f / 3.0f;

    /// <summary>
    /// Ceiling above <c>WL*</c> <c>surfaceZ</c> on WDL-backed tiles beyond which the <c>WL*</c> plane is treated
    /// as buried underground beneath a dry hillside and left untouched.
    /// </summary>
    public const float WdlBuriedPlaneCeilingYards = CanonicalWaterHalfBandYards;

    /// <summary>Smooth shallow depression right inside the <c>WL*</c> shoreline edge.</summary>
    public const float ShoreEdgeSubmergeYards = 0.6f;

    /// <summary>Maximum wide-channel center depth below <c>surfaceZ</c> (keeps <c>surfaceZ = 120</c> in <c>[115.5, 119.0]</c>).</summary>
    public const float MaxChannelCenterDepthYards = 3.6f;

    internal const float MaxSignedDistanceCells = 16.0f;

    private const int DenseGridSize = GuidedTerrainFusionService.DenseGridSize;
    private const int OuterCells = GuidedTerrainFusionService.OuterCells;
    private const int OuterGridSize = GuidedTerrainFusionService.OuterGridSize;

    private const float OrthoStep = 1.0f;
    private const float DiagStep = 1.41421356f;
    private const float WdlLessBankCollarMaxCoverage = 0.70f;
    private const float WdlLessBankCollarWidthCells = 2.0f;
    private const float WdlLessBankCollarWeightScale = 0.20f;
    private const float PostCarveShoreBlend = 0.55f;
    private const float PostCarveChannelBlend = 0.90f;
    private const float PostCarveBlendRampCells = 2.0f;

    /// <summary>Standard cubic Hermite SmoothStep mapped onto <c>[0, 1]</c>.</summary>
    public static float SmoothStep(float edge0, float edge1, float x)
    {
        float t = Math.Clamp((x - edge0) / (edge1 - edge0), 0f, 1f);
        return t * t * (3f - (2f * t));
    }

    /// <summary>
    /// Computes the canonical distance-graded channel bed target elevation below <paramref name="surfaceZ"/>
    /// for a wet vertex at distance <paramref name="insideDistCells"/> outer cells (1 cell = 4.1667 yd) from shore.
    /// </summary>
    public static float ComputeTargetBedZ(float surfaceZ, float insideDistCells)
    {
        float d = MathF.Max(0f, insideDistCells);
        float depth = ShoreEdgeSubmergeYards
            + ((CanonicalWaterHalfBandYards - ShoreEdgeSubmergeYards) * SmoothStep(0f, 2.0f, d))
            + ((MaxChannelCenterDepthYards - CanonicalWaterHalfBandYards) * SmoothStep(2.0f, 6.0f, d));
        return surfaceZ - depth;
    }

    /// <summary>
    /// Computes the gentle canonical bank target elevation above <paramref name="surfaceZ"/>
    /// for a dry collar vertex on a WDL-less tile at distance <paramref name="outsideDistCells"/> from the shoreline.
    /// </summary>
    public static float ComputeTargetBankZ(float surfaceZ, float outsideDistCells)
    {
        float d = MathF.Max(0f, outsideDistCells);
        return surfaceZ + (CanonicalWaterHalfBandYards * SmoothStep(0f, WdlLessBankCollarWidthCells, d));
    }

    /// <summary>
    /// Fast 2-pass Chamfer Euclidean signed distance transform on a 129x129 outer liquid coverage mask.
    /// Returns positive distance (<c>&gt; 0</c>, clamped to <c>+16</c> outer cells) inside <paramref name="covered129"/>
    /// and negative distance (<c>&lt; 0</c>, clamped to <c>-16</c> outer cells) outside <paramref name="covered129"/>.
    /// </summary>
    public static float[,] ComputeSignedShoreDistance129(bool[,] covered129)
    {
        ArgumentNullException.ThrowIfNull(covered129);
        if (covered129.GetLength(0) != OuterGridSize || covered129.GetLength(1) != OuterGridSize)
            throw new ArgumentException($"Expected {OuterGridSize}x{OuterGridSize} coverage mask, got {covered129.GetLength(0)}x{covered129.GetLength(1)}.", nameof(covered129));

        ComputeSignedShoreDistanceCore(covered129, surfaceZ129: null, meanSurfaceZ: 0f, out float[,] signedDist, out _);
        return signedDist;
    }

    /// <summary>
    /// Computes both the 129x129 signed shoreline distance field and the nearest wet vertex's <c>surfaceZ</c>
    /// in a single 2-pass Chamfer transform so dry collar vertices on sloped rivers resolve their exact local waterline.
    /// </summary>
    internal static void ComputeSignedShoreDistanceAndNearestSurface129(
        bool[,] covered129,
        float[,] surfaceZ129,
        float meanSurfaceZ,
        out float[,] signedDist129,
        out float[,] nearestSurfaceZ129)
    {
        ComputeSignedShoreDistanceCore(covered129, surfaceZ129, meanSurfaceZ, out signedDist129, out float[,]? nearest);
        nearestSurfaceZ129 = nearest!;
    }

    /// <summary>
    /// Applies distance-graded <c>WL*</c> bed anchors (and gentle dry shoreline bank-collar anchors on narrow
    /// WDL-less waterways) at multigrid level <paramref name="n"/>.
    /// </summary>
    internal static void ApplyWlAnchorsAtLevel(
        GuidedTerrainFusionService.WlGuideData wl,
        float levelWlWeight,
        int n,
        int stride,
        float[] w,
        float[] wz,
        GuidedDonorTile? anchoredDonor,
        int denseStep)
    {
        int wlStep = OuterCells / n;
        bool applyBankCollar = wl.CoveredFraction < WdlLessBankCollarMaxCoverage;
        float bankW = WdlLessBankCollarWeightScale * levelWlWeight;
        int wetHits = 0;

        for (int r = 0; r <= n; r++)
        {
            int wr = r * wlStep;
            int dy = r * denseStep;
            for (int c = 0; c <= n; c++)
            {
                if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, dy, c * denseStep))
                    continue;

                int wc = c * wlStep;
                float signedDist = wl.SignedShoreDist129[wr, wc];
                if (wl.Covered129[wr, wc])
                {
                    float targetBedZ = ComputeTargetBedZ(wl.SurfaceZ129[wr, wc], signedDist);
                    GuidedTerrainFusionService.AddAnchor(w, wz, (r * stride) + c, levelWlWeight, targetBedZ);
                    wetHits++;
                }
                else if (applyBankCollar && signedDist < 0f && signedDist >= -WdlLessBankCollarWidthCells)
                {
                    float targetBankZ = ComputeTargetBankZ(wl.NearestSurfaceZ129[wr, wc], -signedDist);
                    GuidedTerrainFusionService.AddAnchor(w, wz, (r * stride) + c, bankW, targetBankZ);
                }
            }
        }

        if (wetHits == 0)
        {
            int cr = Math.Clamp((int)MathF.Round(wl.CentroidY129 / wlStep), 0, n);
            int cc = Math.Clamp((int)MathF.Round(wl.CentroidX129 / wlStep), 0, n);
            if (anchoredDonor is null || !GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, cr * denseStep, cc * denseStep))
                GuidedTerrainFusionService.AddAnchor(w, wz, (cr * stride) + cc, levelWlWeight, ComputeTargetBedZ(wl.MeanSurfaceZ, 2.0f));
        }
    }

    /// <summary>
    /// Applies downward-only smooth shallow-channel carving to submerged MCVT vertices inside
    /// <paramref name="wl"/> on non-<see cref="GuidedTileTier.RealAdt"/> tiles.
    /// When <paramref name="hasWdl"/> is <see langword="true"/>, carving is gated smoothly to zero across
    /// <c>[surfaceZ, surfaceZ + WdlBuriedPlaneCeilingYards]</c> so underground <c>WL*</c> planes never carve dry WDL hills.
    /// Verbatim donor vertices and dry vertices outside <paramref name="wl"/> remain 100% untouched.
    /// </summary>
    internal static void ApplyPostSolveWaterwayCarving(
        float[,] dense,
        GuidedTerrainFusionService.WlGuideData wl,
        bool hasWdl,
        bool hasDonor,
        GuidedDonorTile? donorTile)
    {
        for (int y = 0; y < DenseGridSize; y++)
        {
            for (int x = 0; x < DenseGridSize; x++)
            {
                if (((y + x) & 1) != 0) continue;
                if (hasDonor && donorTile is not null && GuidedDonorGeometryBuilder.IsDenseVertexInVerbatimDonor(donorTile, y, x)) continue;
                if (!TrySampleWlSurfaceAndDist(wl, y, x, out float surfZ, out float insideDist)) continue;

                float curZ = dense[y, x];
                float targetBedZ = ComputeTargetBedZ(surfZ, insideDist);
                if (curZ <= targetBedZ) continue;

                float blend = PostCarveShoreBlend
                    + ((PostCarveChannelBlend - PostCarveShoreBlend) * SmoothStep(0f, PostCarveBlendRampCells, insideDist));

                if (hasWdl)
                {
                    float ceilingZ = surfZ + WdlBuriedPlaneCeilingYards;
                    if (curZ >= ceilingZ) continue;
                    float waterlineGate = 1f - SmoothStep(surfZ, ceilingZ, curZ);
                    if (waterlineGate <= 0f) continue;
                    blend *= waterlineGate;
                }

                dense[y, x] = curZ + (blend * (targetBedZ - curZ));
            }
        }
    }

    internal static bool TrySampleWlSurfaceAndDist(
        GuidedTerrainFusionService.WlGuideData wl,
        int denseY,
        int denseX,
        out float surfaceZ,
        out float insideDist)
    {
        if ((denseY & 1) == 0 && (denseX & 1) == 0)
        {
            int wy = denseY >> 1, wx = denseX >> 1;
            if (wl.Covered129[wy, wx])
            {
                surfaceZ = wl.SurfaceZ129[wy, wx];
                insideDist = MathF.Max(0f, wl.SignedShoreDist129[wy, wx]);
                return true;
            }
            surfaceZ = 0f;
            insideDist = -1f;
            return false;
        }

        int r = denseY >> 1, c = denseX >> 1;
        int wetCnt = 0, distCnt = 0;
        float sumZ = 0f, sumDist = 0f;

        if ((uint)r < OuterGridSize && (uint)c < OuterGridSize)
        {
            sumDist += wl.SignedShoreDist129[r, c]; distCnt++;
            if (wl.Covered129[r, c]) { sumZ += wl.SurfaceZ129[r, c]; wetCnt++; }
        }
        if ((uint)r < OuterGridSize && (uint)(c + 1) < OuterGridSize)
        {
            sumDist += wl.SignedShoreDist129[r, c + 1]; distCnt++;
            if (wl.Covered129[r, c + 1]) { sumZ += wl.SurfaceZ129[r, c + 1]; wetCnt++; }
        }
        if ((uint)(r + 1) < OuterGridSize && (uint)c < OuterGridSize)
        {
            sumDist += wl.SignedShoreDist129[r + 1, c]; distCnt++;
            if (wl.Covered129[r + 1, c]) { sumZ += wl.SurfaceZ129[r + 1, c]; wetCnt++; }
        }
        if ((uint)(r + 1) < OuterGridSize && (uint)(c + 1) < OuterGridSize)
        {
            sumDist += wl.SignedShoreDist129[r + 1, c + 1]; distCnt++;
            if (wl.Covered129[r + 1, c + 1]) { sumZ += wl.SurfaceZ129[r + 1, c + 1]; wetCnt++; }
        }

        if (wetCnt >= 3 && distCnt > 0)
        {
            surfaceZ = sumZ / wetCnt;
            insideDist = MathF.Max(0f, sumDist / distCnt);
            return true;
        }

        surfaceZ = 0f;
        insideDist = -1f;
        return false;
    }

    private static void ComputeSignedShoreDistanceCore(
        bool[,] covered129,
        float[,]? surfaceZ129,
        float meanSurfaceZ,
        out float[,] signedDist129,
        out float[,]? nearestSurfaceZ129)
    {
        float[,] distToDry = new float[OuterGridSize, OuterGridSize];
        float[,] distToWet = new float[OuterGridSize, OuterGridSize];
        nearestSurfaceZ129 = surfaceZ129 is not null ? new float[OuterGridSize, OuterGridSize] : null;

        for (int r = 0; r < OuterGridSize; r++)
        {
            for (int c = 0; c < OuterGridSize; c++)
            {
                if (covered129[r, c])
                {
                    distToDry[r, c] = MaxSignedDistanceCells;
                    distToWet[r, c] = 0f;
                    if (nearestSurfaceZ129 is not null)
                        nearestSurfaceZ129[r, c] = surfaceZ129![r, c];
                }
                else
                {
                    distToDry[r, c] = 0f;
                    distToWet[r, c] = MaxSignedDistanceCells;
                    if (nearestSurfaceZ129 is not null)
                        nearestSurfaceZ129[r, c] = meanSurfaceZ;
                }
            }
        }

        // Forward pass: top-left to bottom-right
        for (int r = 0; r < OuterGridSize; r++)
        {
            for (int c = 0; c < OuterGridSize; c++)
            {
                float dDry = distToDry[r, c];
                if (dDry > 0f)
                {
                    if (r > 0)
                    {
                        float cand = distToDry[r - 1, c] + OrthoStep;
                        if (cand < dDry) dDry = cand;
                        if (c > 0) { cand = distToDry[r - 1, c - 1] + DiagStep; if (cand < dDry) dDry = cand; }
                        if (c + 1 < OuterGridSize) { cand = distToDry[r - 1, c + 1] + DiagStep; if (cand < dDry) dDry = cand; }
                    }
                    if (c > 0) { float cand = distToDry[r, c - 1] + OrthoStep; if (cand < dDry) dDry = cand; }
                    distToDry[r, c] = dDry;
                }

                float dWet = distToWet[r, c];
                if (dWet > 0f)
                {
                    float nz = nearestSurfaceZ129 is not null ? nearestSurfaceZ129[r, c] : 0f;
                    if (r > 0)
                    {
                        float cand = distToWet[r - 1, c] + OrthoStep;
                        if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r - 1, c]; }
                        if (c > 0)
                        {
                            cand = distToWet[r - 1, c - 1] + DiagStep;
                            if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r - 1, c - 1]; }
                        }
                        if (c + 1 < OuterGridSize)
                        {
                            cand = distToWet[r - 1, c + 1] + DiagStep;
                            if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r - 1, c + 1]; }
                        }
                    }
                    if (c > 0)
                    {
                        float cand = distToWet[r, c - 1] + OrthoStep;
                        if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r, c - 1]; }
                    }
                    distToWet[r, c] = dWet;
                    if (nearestSurfaceZ129 is not null) nearestSurfaceZ129[r, c] = nz;
                }
            }
        }

        // Backward pass: bottom-right to top-left
        for (int r = OuterGridSize - 1; r >= 0; r--)
        {
            for (int c = OuterGridSize - 1; c >= 0; c--)
            {
                float dDry = distToDry[r, c];
                if (dDry > 0f)
                {
                    if (r + 1 < OuterGridSize)
                    {
                        float cand = distToDry[r + 1, c] + OrthoStep;
                        if (cand < dDry) dDry = cand;
                        if (c + 1 < OuterGridSize) { cand = distToDry[r + 1, c + 1] + DiagStep; if (cand < dDry) dDry = cand; }
                        if (c > 0) { cand = distToDry[r + 1, c - 1] + DiagStep; if (cand < dDry) dDry = cand; }
                    }
                    if (c + 1 < OuterGridSize) { float cand = distToDry[r, c + 1] + OrthoStep; if (cand < dDry) dDry = cand; }
                    distToDry[r, c] = dDry;
                }

                float dWet = distToWet[r, c];
                if (dWet > 0f)
                {
                    float nz = nearestSurfaceZ129 is not null ? nearestSurfaceZ129[r, c] : 0f;
                    if (r + 1 < OuterGridSize)
                    {
                        float cand = distToWet[r + 1, c] + OrthoStep;
                        if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r + 1, c]; }
                        if (c + 1 < OuterGridSize)
                        {
                            cand = distToWet[r + 1, c + 1] + DiagStep;
                            if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r + 1, c + 1]; }
                        }
                        if (c > 0)
                        {
                            cand = distToWet[r + 1, c - 1] + DiagStep;
                            if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r + 1, c - 1]; }
                        }
                    }
                    if (c + 1 < OuterGridSize)
                    {
                        float cand = distToWet[r, c + 1] + OrthoStep;
                        if (cand < dWet) { dWet = cand; if (nearestSurfaceZ129 is not null) nz = nearestSurfaceZ129[r, c + 1]; }
                    }
                    distToWet[r, c] = dWet;
                    if (nearestSurfaceZ129 is not null) nearestSurfaceZ129[r, c] = nz;
                }
            }
        }

        signedDist129 = new float[OuterGridSize, OuterGridSize];
        for (int r = 0; r < OuterGridSize; r++)
        {
            for (int c = 0; c < OuterGridSize; c++)
            {
                signedDist129[r, c] = covered129[r, c]
                    ? MathF.Min(distToDry[r, c], MaxSignedDistanceCells)
                    : -MathF.Min(distToWet[r, c], MaxSignedDistanceCells);
            }
        }
    }
}
