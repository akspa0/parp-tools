using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

internal readonly record struct WdlAdherenceMetrics(
    int EvaluatedTileCount,
    float MeanAbsErrorYards,
    float P95AbsErrorYards,
    float MaxAbsErrorYards);

/// <summary>
/// Provides crisp WDL macro-elevation priors, frequency-split WDL gradient locking,
/// and WDL vertex adherence diagnostics for <see cref="GuidedTerrainFusionService"/>.
/// </summary>
internal static class GuidedWdlFidelityService
{
    private const int DenseGridSize = GuidedTerrainFusionService.DenseGridSize;
    private const int OuterCells = GuidedTerrainFusionService.OuterCells;
    private const int OuterGridSize = GuidedTerrainFusionService.OuterGridSize;

    // 3 separable [1, 2, 1]/4 binomial passes (sigma = sqrt(1.5) ≈ 1.22 outer cells ≈ 5.1 yd):
    // eliminates Laplacian pin dimpling (dimpleRatio <= 1.35) and chunk creases (< 1.3) while
    // keeping peaks, ridges, and cliff edges crisp (down from 10 passes / 9.3 yd).
    internal const int WdlPriorSmoothPasses = 3;

    // 12 separable [1, 2, 1]/4 binomial passes (sigma = sqrt(6) ≈ 2.45 outer cells ≈ 10.2 yd):
    // strips contradicting macro-scale slopes from Stage 3C / Z-floating donors while preserving
    // 85-99.9% of sub-chunk high-frequency detail (ridges, gullies, sharp cliffs, micro-relief).
    internal const int GradientLowPassPasses = 12;

    /// <summary>
    /// Precomputes a continent-wide crisp WDL macro prior across all 5 multigrid levels (n = 8..128)
    /// from the exact 4-triangle WDL diamond mesh (<see cref="OriginalWdlTerrain.Expand"/>) followed by
    /// light cross-tile separable binomial smoothing (<see cref="WdlPriorSmoothPasses"/> passes).
    /// Real ADT neighbors dominate shared borders so elevation-cliff transitions stay confined to the seam.
    /// </summary>
    public static float[][][] BuildWdlPriorPyramid(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        GuidedTerrainFusionService.SharedCorner[] sharedCorners,
        int[] levelCells)
    {
        int tileCount = tiles.Length;
        int levels = levelCells.Length;
        float[][][] pyramid = new float[levels][][];
        bool[] hasMacroGuide = new bool[tileCount];
        for (int i = 0; i < tileCount; i++)
            hasMacroGuide[i] = tiles[i].WdlTile is not null || tiles[i].RealAdtHeight is not null;

        float[][] fine = new float[tileCount][];
        Parallel.For(0, tileCount, i =>
        {
            if (!hasMacroGuide[i]) { fine[i] = []; return; }
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            float[] g = new float[OuterGridSize * OuterGridSize];
            if (t.WdlTile is not null && t.Tier != GuidedTileTier.RealAdt)
            {
                if (t.IsFlatOcean)
                {
                    Array.Fill(g, t.WdlMean);
                }
                else
                {
                    float[] expanded257 = OriginalWdlTerrain.Expand(t.WdlTile);
                    for (int r = 0; r <= OuterCells; r++)
                        for (int c = 0; c <= OuterCells; c++)
                            g[(r * OuterGridSize) + c] = expanded257[((r * 2) * DenseGridSize) + (c * 2)];
                }
            }
            else if (t.RealAdtHeight is not null)
            {
                for (int r = 0; r <= OuterCells; r++)
                    for (int c = 0; c <= OuterCells; c++)
                        g[(r * OuterGridSize) + c] = t.RealAdtHeight[r * 2, c * 2];
            }
            fine[i] = g;
        });

        SyncWdlPriorBorders(tiles, sharedCorners, fine, hasMacroGuide, OuterCells);

        float[][] scratch = new float[tileCount][];
        for (int i = 0; i < tileCount; i++)
            scratch[i] = hasMacroGuide[i] ? new float[OuterGridSize * OuterGridSize] : [];

        for (int pass = 0; pass < WdlPriorSmoothPasses; pass++)
        {
            // Horizontal cross-tile pass
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i] || tiles[i].IsFlatOcean || tiles[i].Tier == GuidedTileTier.RealAdt)
                {
                    if (hasMacroGuide[i]) Array.Copy(fine[i], scratch[i], fine[i].Length);
                    return;
                }
                GuidedTerrainFusionService.TileSolverData t = tiles[i];
                float[] src = fine[i], dst = scratch[i];
                float[]? srcL = (t.Left >= 0 && hasMacroGuide[t.Left]) ? fine[t.Left] : null;
                float[]? srcR = (t.Right >= 0 && hasMacroGuide[t.Right]) ? fine[t.Right] : null;
                for (int r = 0; r <= OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    for (int c = 0; c <= OuterCells; c++)
                    {
                        float center = src[rowOff + c];
                        if ((c == 0 && srcL is null) || (c == OuterCells && srcR is null))
                        {
                            // Linear extrapolation (zero 2nd derivative) preserves true slope at free WDL borders.
                            dst[rowOff + c] = center;
                            continue;
                        }
                        float left = c > 0 ? src[rowOff + c - 1] : srcL![rowOff + OuterCells - 1];
                        float right = c < OuterCells ? src[rowOff + c + 1] : srcR![rowOff + 1];
                        dst[rowOff + c] = (0.25f * left) + (0.50f * center) + (0.25f * right);
                    }
                }
            });
            SyncWdlPriorBorders(tiles, sharedCorners, scratch, hasMacroGuide, OuterCells);

            // Vertical cross-tile pass
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i] || tiles[i].IsFlatOcean || tiles[i].Tier == GuidedTileTier.RealAdt)
                {
                    if (hasMacroGuide[i]) Array.Copy(scratch[i], fine[i], scratch[i].Length);
                    return;
                }
                GuidedTerrainFusionService.TileSolverData t = tiles[i];
                float[] src = scratch[i], dst = fine[i];
                float[]? srcT = (t.Top >= 0 && hasMacroGuide[t.Top]) ? scratch[t.Top] : null;
                float[]? srcB = (t.Bottom >= 0 && hasMacroGuide[t.Bottom]) ? scratch[t.Bottom] : null;
                for (int r = 0; r <= OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    for (int c = 0; c <= OuterCells; c++)
                    {
                        float center = src[rowOff + c];
                        if ((r == 0 && srcT is null) || (r == OuterCells && srcB is null))
                        {
                            // Linear extrapolation (zero 2nd derivative) preserves true slope at free WDL borders.
                            dst[rowOff + c] = center;
                            continue;
                        }
                        float up = r > 0 ? src[((r - 1) * OuterGridSize) + c] : srcT![((OuterCells - 1) * OuterGridSize) + c];
                        float down = r < OuterCells ? src[((r + 1) * OuterGridSize) + c] : srcB![OuterGridSize + c];
                        dst[rowOff + c] = (0.25f * up) + (0.50f * center) + (0.25f * down);
                    }
                }
            });
            SyncWdlPriorBorders(tiles, sharedCorners, fine, hasMacroGuide, OuterCells);
        }

        pyramid[levels - 1] = fine;

        // Restrict fine WDL prior down to coarser levels (n = 64, 32, 16, 8) by exact subsampling.
        for (int lvl = levels - 2; lvl >= 0; lvl--)
        {
            int nCur = levelCells[lvl], stride = nCur + 1, step = OuterCells / nCur;
            pyramid[lvl] = new float[tileCount][];
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i]) { pyramid[lvl][i] = []; return; }
                float[] g = new float[stride * stride], src = fine[i];
                for (int r = 0; r <= nCur; r++)
                    for (int c = 0; c <= nCur; c++)
                        g[(r * stride) + c] = src[((r * step) * OuterGridSize) + (c * step)];
                pyramid[lvl][i] = g;
            });
        }

        return pyramid;
    }

    /// <summary>
    /// Frequency-split WDL gradient fusion: replaces the low-frequency (chunk-scale) gradient component
    /// on WDL-backed non-RealAdt, non-FlatOcean, non-anchored-donor tiles with the exact WDL prior gradient
    /// while preserving high-frequency sub-chunk detail (<c>gFused = gRaw + alpha * (gWdl - gLow)</c>).
    /// Re-synchronizes shared tile-border fine edges right after fusion so seams stay watertight.
    /// </summary>
    public static void FuseWdlMacroWithHighFreqGradients(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        GuidedTerrainFusionService.SharedCorner[] sharedCorners,
        float[][][] wdlPriors,
        int[] levelCells,
        float wdlTrust)
    {
        float lockAlpha = Math.Clamp(wdlTrust, 0f, 1f);
        if (lockAlpha <= 0f || tiles.Length == 0)
            return;

        float[][] wdlFineAll = wdlPriors[levelCells.Length - 1];
        int tileCount = tiles.Length;
        bool[] lockTarget = new bool[tileCount];
        bool[] hasPredictedDetail = new bool[tileCount];
        bool anyLockTarget = false;

        for (int i = 0; i < tileCount; i++)
        {
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            // Tiles carrying Stage 3C or donor fine gradients participate in the cross-tile
            // low-pass so macro slope extraction is C1-smooth across tile borders.
            // RealAdt, FlatOcean, and pure GuideOnly (zero fine gradient) tiles are excluded
            // so their gradients never bleed inverted artifacts across boundaries, and pure
            // GuideOnly tiles stay C2-smooth under their strong dense LevelGuideOnlyWdlWeight screen.
            bool detailActive = t.Tier != GuidedTileTier.RealAdt
                && !t.IsFlatOcean
                && !(t.Tier == GuidedTileTier.GuideOnly && !t.HasDetailDonor)
                && t.GxEdgeFine is not null
                && t.GyEdgeFine is not null;
            hasPredictedDetail[i] = detailActive;

            bool eligible = detailActive
                && t.WdlTile is not null
                && !t.DonorHasAnyAnchored
                && wdlFineAll[i].Length == OuterGridSize * OuterGridSize;
            lockTarget[i] = eligible;
            if (eligible) anyLockTarget = true;
        }

        if (!anyLockTarget)
            return;

        // For Z-floating verbatim DonorAdt tiles whose macro relief agrees closely with target WDL
        // (gentle multi-chunk Blizzard hills within ~3 yd), preserve that bounded relief in the WDL
        // prior; contradicting donor macro ramps (15-100+ yd) decay to zero trust and snap to WDL.
        PreserveBoundedConsistentDonorMacroRelief(tiles, sharedCorners, wdlPriors, levelCells, lockTarget);

        ComputeCrossTileLowPassGradients(tiles, hasPredictedDetail, out float[][] gxLowAll, out float[][] gyLowAll);

        Parallel.For(0, tileCount, i =>
        {
            if (!lockTarget[i]) return;
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            float[] wdl = wdlFineAll[i];
            float[] gx = t.GxEdgeFine!;
            float[] gy = t.GyEdgeFine!;
            float[] gxLow = gxLowAll[i];
            float[] gyLow = gyLowAll[i];

            for (int r = 0; r < OuterGridSize; r++)
            {
                int wRow = r * OuterGridSize;
                int eRow = r * OuterCells;
                for (int c = 0; c < OuterCells; c++)
                {
                    float gxWdl = wdl[wRow + c + 1] - wdl[wRow + c];
                    int idx = eRow + c;
                    gx[idx] = gx[idx] + (lockAlpha * (gxWdl - gxLow[idx]));
                }
            }
            for (int r = 0; r < OuterCells; r++)
            {
                int wRow0 = r * OuterGridSize;
                int wRow1 = (r + 1) * OuterGridSize;
                for (int c = 0; c < OuterGridSize; c++)
                {
                    float gyWdl = wdl[wRow1 + c] - wdl[wRow0 + c];
                    int idx = wRow0 + c;
                    gy[idx] = gy[idx] + (lockAlpha * (gyWdl - gyLow[idx]));
                }
            }
        });

        SyncSharedBorderFineEdges(tiles);
    }

    /// <summary>
    /// Measures WDL vertex adherence (outer 17x17 + inner 16x16 = 545 vertices per tile)
    /// across all non-<see cref="GuidedTileTier.RealAdt"/> tiles that carry a target WDL tile.
    /// </summary>
    public static WdlAdherenceMetrics MeasureWdlAdherence(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> finalTiles)
    {
        int evalTiles = 0;
        for (int i = 0; i < tiles.Length; i++)
            if (tiles[i].Tier != GuidedTileTier.RealAdt && tiles[i].WdlTile is not null && finalTiles.ContainsKey((tiles[i].TileX, tiles[i].TileY)))
                evalTiles++;

        if (evalTiles == 0)
            return new WdlAdherenceMetrics(0, 0f, 0f, 0f);

        const int vertsPerTile = (17 * 17) + (16 * 16);
        float[] errors = new float[evalTiles * vertsPerTile];
        double sumErr = 0.0;
        float maxErr = 0f;
        int cursor = 0;

        for (int i = 0; i < tiles.Length; i++)
        {
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            if (t.Tier == GuidedTileTier.RealAdt || t.WdlTile is null) continue;
            if (!finalTiles.TryGetValue((t.TileX, t.TileY), out GuidedTileHeight? fused)) continue;

            WdlTileSummary wdl = t.WdlTile;
            float[,] h = fused.Height257;

            for (int r = 0; r < 17; r++)
            {
                int dy = r * 16;
                for (int c = 0; c < 17; c++)
                {
                    float err = MathF.Abs(h[dy, c * 16] - wdl.GetOuterHeight(c, r));
                    errors[cursor++] = err;
                    sumErr += err;
                    if (err > maxErr) maxErr = err;
                }
            }

            for (int r = 0; r < 16; r++)
            {
                int dy = (r * 16) + 8;
                for (int c = 0; c < 16; c++)
                {
                    float err = MathF.Abs(h[dy, (c * 16) + 8] - wdl.GetInnerHeight(c, r));
                    errors[cursor++] = err;
                    sumErr += err;
                    if (err > maxErr) maxErr = err;
                }
            }
        }

        Array.Sort(errors, 0, cursor);
        float meanErr = (float)(sumErr / cursor);
        float p95Err = errors[Math.Clamp((int)MathF.Floor(0.95f * (cursor - 1)), 0, cursor - 1)];
        return new WdlAdherenceMetrics(evalTiles, meanErr, p95Err, maxErr);
    }

    private static void PreserveBoundedConsistentDonorMacroRelief(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        GuidedTerrainFusionService.SharedCorner[] sharedCorners,
        float[][][] wdlPriors,
        int[] levelCells,
        bool[] lockTarget)
    {
        const int nCoarse = 16;
        const int stride = nCoarse + 1;
        const int step = OuterCells / nCoarse; // 8 outer cells per chunk
        const float trustRangeScaleYd = 6.0f;
        const float maxAllowedReliefYd = 3.0f;

        int levels = levelCells.Length;
        float[][] fineAll = wdlPriors[levels - 1];
        bool[] updated = new bool[tiles.Length];
        bool anyUpdated = false;

        for (int i = 0; i < tiles.Length; i++)
        {
            if (!lockTarget[i]) continue;
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            if (t.Tier != GuidedTileTier.DonorAdt || !t.HasVerbatimDonor) continue;

            float[] wdl = fineAll[i];
            float[] gx = t.GxEdgeFine!;
            float[] gy = t.GyEdgeFine!;

            // Coarsen (gDonor - gWdl) to chunk resolution (n = 16) and solve a tiny 17x17 Neumann Poisson
            // problem to measure the macro elevation discrepancy between the Z-floating donor and WDL.
            float[] gxDiff = new float[stride * nCoarse];
            float[] gyDiff = new float[nCoarse * stride];
            for (int r = 0; r <= nCoarse; r++)
            {
                int fr = r * step;
                int wRow = fr * OuterGridSize;
                int eRow = fr * OuterCells;
                for (int c = 0; c < nCoarse; c++)
                {
                    int fc0 = c * step;
                    float donorSum = 0f;
                    for (int k = 0; k < step; k++) donorSum += gx[eRow + fc0 + k];
                    float wdlStep = wdl[wRow + fc0 + step] - wdl[wRow + fc0];
                    gxDiff[(r * nCoarse) + c] = donorSum - wdlStep;
                }
            }
            for (int r = 0; r < nCoarse; r++)
            {
                int fr0 = r * step;
                for (int c = 0; c <= nCoarse; c++)
                {
                    int fc = c * step;
                    float donorSum = 0f;
                    for (int k = 0; k < step; k++) donorSum += gy[((fr0 + k) * OuterGridSize) + fc];
                    float wdlStep = wdl[((fr0 + step) * OuterGridSize) + fc] - wdl[(fr0 * OuterGridSize) + fc];
                    gyDiff[(r * stride) + c] = donorSum - wdlStep;
                }
            }

            float[] phi = new float[stride * stride];
            float[] rhs = new float[stride * stride];
            float[] invDeg = new float[stride * stride];
            for (int r = 0; r <= nCoarse; r++)
            {
                for (int c = 0; c <= nCoarse; c++)
                {
                    int idx = (r * stride) + c;
                    float div = 0f;
                    int deg = 0;
                    if (c > 0) { div += gxDiff[(r * nCoarse) + c - 1]; deg++; }
                    if (c < nCoarse) { div -= gxDiff[(r * nCoarse) + c]; deg++; }
                    if (r > 0) { div += gyDiff[((r - 1) * stride) + c]; deg++; }
                    if (r < nCoarse) { div -= gyDiff[(r * stride) + c]; deg++; }
                    rhs[idx] = div;
                    invDeg[idx] = 1f / deg;
                }
            }

            const float omega = 1.6f;
            for (int iter = 0; iter < 80; iter++)
            {
                for (int r = 0; r <= nCoarse; r++)
                {
                    int rowOff = r * stride;
                    for (int c = 0; c <= nCoarse; c++)
                    {
                        int idx = rowOff + c;
                        float sum = rhs[idx];
                        if (c > 0) sum += phi[idx - 1];
                        if (c < nCoarse) sum += phi[idx + 1];
                        if (r > 0) sum += phi[idx - stride];
                        if (r < nCoarse) sum += phi[idx + stride];
                        phi[idx] += omega * ((sum * invDeg[idx]) - phi[idx]);
                    }
                }
            }

            double sumPhi = 0.0;
            for (int k = 0; k < phi.Length; k++) sumPhi += phi[k];
            float meanPhi = (float)(sumPhi / phi.Length);
            float minPhi = float.PositiveInfinity, maxPhi = float.NegativeInfinity;
            for (int k = 0; k < phi.Length; k++)
            {
                phi[k] -= meanPhi;
                if (phi[k] < minPhi) minPhi = phi[k];
                if (phi[k] > maxPhi) maxPhi = phi[k];
            }

            float rangePhi = maxPhi - minPhi;
            if (rangePhi < 0.1f) continue;

            // Redescending trust weight: authentic Blizzard multi-chunk hills (<= ~3 yd) pass through
            // cleanly; contradicting donor macro slopes (15-100+ yd) drop exponentially to zero.
            float ratio = rangePhi / trustRangeScaleYd;
            float trust = MathF.Exp(-0.5f * ratio * ratio);
            if (trust < 0.02f) continue;

            for (int k = 0; k < phi.Length; k++)
                phi[k] = Math.Clamp(phi[k] * trust, -maxAllowedReliefYd, maxAllowedReliefYd);

            // Bilinearly upsample bounded phi onto wdlFine (re-synced across tile borders below).
            for (int r = 0; r <= OuterCells; r++)
            {
                int cr = Math.Min(r / step, nCoarse - 1);
                float fy = (r - (cr * step)) / (float)step;
                int wRow = r * OuterGridSize;
                for (int c = 0; c <= OuterCells; c++)
                {
                    int cc = Math.Min(c / step, nCoarse - 1);
                    float fx = (c - (cc * step)) / (float)step;
                    float p00 = phi[(cr * stride) + cc];
                    float p10 = phi[(cr * stride) + cc + 1];
                    float p01 = phi[((cr + 1) * stride) + cc];
                    float p11 = phi[((cr + 1) * stride) + cc + 1];
                    float delta = ((1f - fx) * (1f - fy) * p00) + (fx * (1f - fy) * p10)
                        + ((1f - fx) * fy * p01) + (fx * fy * p11);
                    wdl[wRow + c] += delta;
                }
            }

            updated[i] = true;
            anyUpdated = true;
        }

        if (!anyUpdated) return;

        bool[] hasGuide = new bool[tiles.Length];
        for (int i = 0; i < tiles.Length; i++)
            hasGuide[i] = fineAll[i].Length == OuterGridSize * OuterGridSize;

        SyncWdlPriorBorders(tiles, sharedCorners, fineAll, hasGuide, OuterCells);

        // Re-restrict updated tiles down to coarser pyramid levels so all levels agree.
        for (int lvl = levels - 2; lvl >= 0; lvl--)
        {
            int nCur = levelCells[lvl], curStride = nCur + 1, curStep = OuterCells / nCur;
            for (int i = 0; i < tiles.Length; i++)
            {
                if (!hasGuide[i]) continue;
                GuidedTerrainFusionService.TileSolverData t = tiles[i];
                bool touchUpdated = updated[i]
                    || (t.Left >= 0 && updated[t.Left]) || (t.Right >= 0 && updated[t.Right])
                    || (t.Top >= 0 && updated[t.Top]) || (t.Bottom >= 0 && updated[t.Bottom]);
                if (!touchUpdated) continue;

                float[] g = wdlPriors[lvl][i], src = fineAll[i];
                for (int r = 0; r <= nCur; r++)
                    for (int c = 0; c <= nCur; c++)
                        g[(r * curStride) + c] = src[((r * curStep) * OuterGridSize) + (c * curStep)];
            }
        }
    }

    private static void ComputeCrossTileLowPassGradients(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        bool[] active,
        out float[][] gxLowAll,
        out float[][] gyLowAll)
    {
        int tileCount = tiles.Length;
        int gxLen = OuterGridSize * OuterCells;
        int gyLen = OuterCells * OuterGridSize;

        gxLowAll = new float[tileCount][];
        gyLowAll = new float[tileCount][];
        float[][] gxScratch = new float[tileCount][];
        float[][] gyScratch = new float[tileCount][];

        for (int i = 0; i < tileCount; i++)
        {
            if (!active[i])
            {
                gxLowAll[i] = []; gyLowAll[i] = [];
                gxScratch[i] = []; gyScratch[i] = [];
                continue;
            }
            gxLowAll[i] = new float[gxLen];
            gyLowAll[i] = new float[gyLen];
            Array.Copy(tiles[i].GxEdgeFine!, gxLowAll[i], gxLen);
            Array.Copy(tiles[i].GyEdgeFine!, gyLowAll[i], gyLen);
            gxScratch[i] = new float[gxLen];
            gyScratch[i] = new float[gyLen];
        }

        float[][] gxCur = gxLowAll;
        float[][] gyCur = gyLowAll;

        for (int pass = 0; pass < GradientLowPassPasses; pass++)
        {
            // Horizontal [1, 2, 1]/4 pass on gxCur -> gxScratch and gyCur -> gyScratch
            Parallel.For(0, tileCount, i =>
            {
                if (!active[i]) return;
                GuidedTerrainFusionService.TileSolverData t = tiles[i];

                // Gx horizontal: rows [0..128], cols [0..127]
                float[] gxSrc = gxCur[i], gxDst = gxScratch[i];
                float[]? gxL = (t.Left >= 0 && active[t.Left]) ? gxCur[t.Left] : null;
                float[]? gxR = (t.Right >= 0 && active[t.Right]) ? gxCur[t.Right] : null;
                for (int r = 0; r < OuterGridSize; r++)
                {
                    int rowOff = r * OuterCells;
                    for (int c = 0; c < OuterCells; c++)
                    {
                        float center = gxSrc[rowOff + c];
                        float left = c > 0 ? gxSrc[rowOff + c - 1] : (gxL is not null ? gxL[rowOff + OuterCells - 1] : center);
                        float right = c < OuterCells - 1 ? gxSrc[rowOff + c + 1] : (gxR is not null ? gxR[rowOff] : center);
                        gxDst[rowOff + c] = (0.25f * left) + (0.50f * center) + (0.25f * right);
                    }
                }

                // Gy horizontal: rows [0..127], cols [0..128] (col 0 == Left col 128, col 128 == Right col 0)
                float[] gySrc = gyCur[i], gyDst = gyScratch[i];
                float[]? gyL = (t.Left >= 0 && active[t.Left]) ? gyCur[t.Left] : null;
                float[]? gyR = (t.Right >= 0 && active[t.Right]) ? gyCur[t.Right] : null;
                for (int r = 0; r < OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    for (int c = 0; c < OuterGridSize; c++)
                    {
                        float center = gySrc[rowOff + c];
                        float left = c > 0 ? gySrc[rowOff + c - 1] : (gyL is not null ? gyL[rowOff + OuterCells - 1] : center);
                        float right = c < OuterCells ? gySrc[rowOff + c + 1] : (gyR is not null ? gyR[rowOff + 1] : center);
                        gyDst[rowOff + c] = (0.25f * left) + (0.50f * center) + (0.25f * right);
                    }
                }
            });
            SyncLowPassSharedEdges(tiles, active, gxScratch, gyScratch);

            // Vertical [1, 2, 1]/4 pass on gxScratch -> gxCur and gyScratch -> gyCur
            Parallel.For(0, tileCount, i =>
            {
                if (!active[i]) return;
                GuidedTerrainFusionService.TileSolverData t = tiles[i];

                // Gx vertical: rows [0..128], cols [0..127] (row 0 == Top row 128, row 128 == Bottom row 0)
                float[] gxSrc = gxScratch[i], gxDst = gxCur[i];
                float[]? gxT = (t.Top >= 0 && active[t.Top]) ? gxScratch[t.Top] : null;
                float[]? gxB = (t.Bottom >= 0 && active[t.Bottom]) ? gxScratch[t.Bottom] : null;
                for (int r = 0; r < OuterGridSize; r++)
                {
                    int rowOff = r * OuterCells;
                    int upOff = (r - 1) * OuterCells;
                    int downOff = (r + 1) * OuterCells;
                    for (int c = 0; c < OuterCells; c++)
                    {
                        float center = gxSrc[rowOff + c];
                        float up = r > 0 ? gxSrc[upOff + c] : (gxT is not null ? gxT[((OuterCells - 1) * OuterCells) + c] : center);
                        float down = r < OuterCells ? gxSrc[downOff + c] : (gxB is not null ? gxB[OuterCells + c] : center);
                        gxDst[rowOff + c] = (0.25f * up) + (0.50f * center) + (0.25f * down);
                    }
                }

                // Gy vertical: rows [0..127], cols [0..128]
                float[] gySrc = gyScratch[i], gyDst = gyCur[i];
                float[]? gyT = (t.Top >= 0 && active[t.Top]) ? gyScratch[t.Top] : null;
                float[]? gyB = (t.Bottom >= 0 && active[t.Bottom]) ? gyScratch[t.Bottom] : null;
                for (int r = 0; r < OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    int upOff = (r - 1) * OuterGridSize;
                    int downOff = (r + 1) * OuterGridSize;
                    for (int c = 0; c < OuterGridSize; c++)
                    {
                        float center = gySrc[rowOff + c];
                        float up = r > 0 ? gySrc[upOff + c] : (gyT is not null ? gyT[((OuterCells - 1) * OuterGridSize) + c] : center);
                        float down = r < OuterCells - 1 ? gySrc[downOff + c] : (gyB is not null ? gyB[c] : center);
                        gyDst[rowOff + c] = (0.25f * up) + (0.50f * center) + (0.25f * down);
                    }
                }
            });
            SyncLowPassSharedEdges(tiles, active, gxCur, gyCur);
        }
    }

    private static void SyncLowPassSharedEdges(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        bool[] active,
        float[][] gxAll,
        float[][] gyAll)
    {
        for (int i = 0; i < tiles.Length; i++)
        {
            if (!active[i]) continue;
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            if (t.Right >= 0 && active[t.Right])
            {
                float[] ga = gyAll[i], gb = gyAll[t.Right];
                for (int r = 0; r < OuterCells; r++)
                {
                    int a = (r * OuterGridSize) + OuterCells, b = r * OuterGridSize;
                    ga[a] = gb[b] = 0.5f * (ga[a] + gb[b]);
                }
            }
            if (t.Bottom >= 0 && active[t.Bottom])
            {
                float[] ga = gxAll[i], gb = gxAll[t.Bottom];
                for (int c = 0; c < OuterCells; c++)
                {
                    int a = (OuterCells * OuterCells) + c, b = c;
                    ga[a] = gb[b] = 0.5f * (ga[a] + gb[b]);
                }
            }
        }
    }

    private static void SyncSharedBorderFineEdges(GuidedTerrainFusionService.TileSolverData[] tiles)
    {
        for (int i = 0; i < tiles.Length; i++)
        {
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            if (t.Right >= 0)
            {
                GuidedTerrainFusionService.TileSolverData rt = tiles[t.Right];
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = rt.Tier == GuidedTileTier.RealAdt;
                float[] ga = t.GyEdgeFine!, gb = rt.GyEdgeFine!;
                for (int r = 0; r < OuterCells; r++)
                {
                    int a = (r * OuterGridSize) + OuterCells, b = r * OuterGridSize;
                    ga[a] = gb[b] = aR != bR ? (aR ? ga[a] : gb[b]) : 0.5f * (ga[a] + gb[b]);
                }
            }
            if (t.Bottom >= 0)
            {
                GuidedTerrainFusionService.TileSolverData bt = tiles[t.Bottom];
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = bt.Tier == GuidedTileTier.RealAdt;
                float[] ga = t.GxEdgeFine!, gb = bt.GxEdgeFine!;
                for (int c = 0; c < OuterCells; c++)
                {
                    int a = (OuterCells * OuterCells) + c, b = c;
                    ga[a] = gb[b] = aR != bR ? (aR ? ga[a] : gb[b]) : 0.5f * (ga[a] + gb[b]);
                }
            }
        }
    }

    private static void SyncWdlPriorBorders(
        GuidedTerrainFusionService.TileSolverData[] tiles,
        GuidedTerrainFusionService.SharedCorner[] sharedCorners,
        float[][] priorAll,
        bool[] hasGuide,
        int n)
    {
        int stride = n + 1;
        for (int i = 0; i < tiles.Length; i++)
        {
            if (!hasGuide[i]) continue;
            GuidedTerrainFusionService.TileSolverData t = tiles[i];
            if (t.Right >= 0 && hasGuide[t.Right])
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Right].Tier == GuidedTileTier.RealAdt;
                float[] ha = priorAll[i], hb = priorAll[t.Right];
                for (int r = 1; r < n; r++)
                {
                    int ia = (r * stride) + n, ib = r * stride;
                    ha[ia] = hb[ib] = aR != bR ? (aR ? ha[ia] : hb[ib]) : 0.5f * (ha[ia] + hb[ib]);
                }
            }
            if (t.Bottom >= 0 && hasGuide[t.Bottom])
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Bottom].Tier == GuidedTileTier.RealAdt;
                float[] ha = priorAll[i], hb = priorAll[t.Bottom];
                for (int c = 1; c < n; c++)
                {
                    int ia = (n * stride) + c, ib = c;
                    ha[ia] = hb[ib] = aR != bR ? (aR ? ha[ia] : hb[ib]) : 0.5f * (ha[ia] + hb[ib]);
                }
            }
        }
        foreach (GuidedTerrainFusionService.SharedCorner corner in sharedCorners)
        {
            float realSum = 0f, allSum = 0f;
            int realCnt = 0, allCnt = 0;
            foreach ((int ti, int slot) in corner.Entries)
            {
                if (!hasGuide[ti]) continue;
                float v = priorAll[ti][GuidedTerrainFusionService.ResolveCornerIndex(slot, n, stride)];
                allSum += v; allCnt++;
                if (tiles[ti].Tier == GuidedTileTier.RealAdt) { realSum += v; realCnt++; }
            }
            if (allCnt < 2) continue;
            float val = realCnt > 0 ? (realSum / realCnt) : (allSum / allCnt);
            foreach ((int ti, int slot) in corner.Entries)
                if (hasGuide[ti]) priorAll[ti][GuidedTerrainFusionService.ResolveCornerIndex(slot, n, stride)] = val;
        }
    }
}
