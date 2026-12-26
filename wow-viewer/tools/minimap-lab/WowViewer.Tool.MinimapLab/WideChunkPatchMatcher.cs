using System.Diagnostics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// All-or-nothing 8x2-chunk (wide) donor patch matcher. Each accepted patch requires every one
/// of its 16 constituent 1x1 chunks to carry non-flat signal and positively correlate with the
/// same donor transform; a single disagreeing chunk rejects the entire patch.
/// </summary>
public static class WideChunkPatchMatcher
{
    private const int WidthChunks = DonorMatcherCommand.WidePatchWidth;
    private const int HeightChunks = DonorMatcherCommand.WidePatchHeight;
    private const int OuterRows = HeightChunks + 1;
    private const int OuterCols = WidthChunks + 1;
    private const int OuterDim = OuterRows * OuterCols;
    private const int ThumbWidth = WidthChunks * (DonorClientIndex.ThumbSize / TerrainVertexLattice.ChunksPerAxis);
    private const int ThumbHeight = HeightChunks * (DonorClientIndex.ThumbSize / TerrainVertexLattice.ChunksPerAxis);
    private const int VisualDim = ThumbWidth * ThumbHeight * 3;

    private sealed record StagedWideDonor(
        int DonorIndex,
        int ChunkX,
        int ChunkY,
        float[] HeightUnit,
        float HeightMean,
        float HeightStd,
        float[]? VisualUnit);

    public static IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> MatchWidePatches(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        DonorDihedralTransform[] transforms,
        int topK,
        float minCombinedScore,
        int chunkStride,
        IReadOnlyDictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>>? coveredChunksByTile = null,
        TextWriter? logOut = null)
    {
        Dictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> result = new();
        if (donorPool.Count == 0 || targets.Count == 0)
            return result;

        DonorDihedralTransform[] allowed = transforms.Where(ChunkPatchGeometry.IsAxisPreserving).ToArray();
        if (allowed.Length == 0)
            return result;

        Stopwatch prepSw = Stopwatch.StartNew();
        List<StagedWideDonor>[] perDonor = new List<StagedWideDonor>[donorPool.Count];
        int donorStrideX = Math.Min(chunkStride, WidthChunks);
        int donorStrideY = Math.Min(chunkStride, HeightChunks);
        int maxStartX = TerrainVertexLattice.ChunksPerAxis - WidthChunks;
        int maxStartY = TerrainVertexLattice.ChunksPerAxis - HeightChunks;

        Parallel.For(0, donorPool.Count, di =>
        {
            DonorTileDescriptor d = donorPool[di];
            if (d.Outer17 is not { Length: DonorClientIndex.OuterHeightCount })
                return;
            byte[]? thumb32 = DonorClientIndex.ResolveThumb32Rgb(d);

            List<StagedWideDonor> staged = [];
            for (int dcy = 0; dcy <= maxStartY; dcy += donorStrideY)
            {
                for (int dcx = 0; dcx <= maxStartX; dcx += donorStrideX)
                {
                    float[] hRect = ChunkPatchGeometry.ExtractOuterRect(d.Outer17, dcx, dcy, WidthChunks, HeightChunks);
                    DonorClientIndex.ComputeHeightStats(hRect, out float hMean, out float hStd);
                    byte[]? vRect = thumb32 is not null
                        ? ChunkPatchGeometry.ExtractThumbRect(thumb32, DonorClientIndex.ThumbSize, dcx, dcy, WidthChunks, HeightChunks)
                        : null;
                    float vStd = vRect is not null ? DonorClientIndex.ComputeThumbLumaStd(vRect) : 0f;

                    if (hStd < DonorChunkMatcherKernel.FlatChunkHeightStd && vStd < DonorChunkMatcherKernel.FlatChunkVisualStd)
                        continue;

                    float[]? hUnit = DonorChunkMatcherKernel.BuildUnitCenteredVector(hRect, out hMean, out hStd);
                    float[]? vUnit = vRect is not null ? DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(vRect) : null;
                    if (hUnit is null && vUnit is null)
                        continue;

                    staged.Add(new StagedWideDonor(di, dcx, dcy, hUnit!, hMean, hStd, vUnit));
                }
            }
            if (staged.Count > 0)
                perDonor[di] = staged;
        });

        List<StagedWideDonor> donors = [];
        for (int i = 0; i < perDonor.Length; i++)
            if (perDonor[i] is { } list) donors.AddRange(list);
        prepSw.Stop();

        if (donors.Count == 0)
            return result;

        logOut?.WriteLine(
            $"  [chunk8x2] Prepared {donors.Count:N0} donor patches from {donorPool.Count:N0} tiles in {prepSw.Elapsed.TotalSeconds:F1}s.");

        float acceptanceFloor = MathF.Min(minCombinedScore, 0.82f);
        int targetStrideX = WidthChunks;
        int targetStrideY = HeightChunks;

        foreach (TargetTileSignals target in targets.OrderBy(static t => t.TileY).ThenBy(static t => t.TileX))
        {
            float[]? targetOuter17 = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount }
                ? target.TargetWdl17
                : (target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount } ? target.TargetPredHeight17 : null);
            bool hasTargetWdl = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount };
            byte[]? targetMm32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb);
            byte[]? targetAlb32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetAlbedo32Rgb);
            if (targetOuter17 is null && targetMm32 is null && targetAlb32 is null)
                continue;

            HashSet<(int ChunkX, int ChunkY)>? covered = null;
            if (coveredChunksByTile is not null)
                coveredChunksByTile.TryGetValue((target.TileX, target.TileY), out covered);
            List<TargetChunkPatchMatchRow> accepted = [];

            for (int tcy = 0; tcy <= maxStartY; tcy += targetStrideY)
            {
                for (int tcx = 0; tcx <= maxStartX; tcx += targetStrideX)
                {
                    if (covered is not null && IsCovered(covered, tcx, tcy, WidthChunks, HeightChunks))
                        continue;

                    float[]? tH = targetOuter17 is not null
                        ? ChunkPatchGeometry.ExtractOuterRect(targetOuter17, tcx, tcy, WidthChunks, HeightChunks)
                        : null;
                    DonorClientIndex.ComputeHeightStats(tH ?? [], out float tHMean, out float tHStd);
                    byte[]? tMm = targetMm32 is not null
                        ? ChunkPatchGeometry.ExtractThumbRect(targetMm32, DonorClientIndex.ThumbSize, tcx, tcy, WidthChunks, HeightChunks)
                        : null;
                    byte[]? tAlb = targetAlb32 is not null
                        ? ChunkPatchGeometry.ExtractThumbRect(targetAlb32, DonorClientIndex.ThumbSize, tcx, tcy, WidthChunks, HeightChunks)
                        : null;
                    float tMmStd = tMm is not null ? DonorClientIndex.ComputeThumbLumaStd(tMm) : 0f;
                    float tAlbStd = tAlb is not null ? DonorClientIndex.ComputeThumbLumaStd(tAlb) : 0f;
                    float tVisStd = MathF.Max(tMmStd, tAlbStd);

                    if (tHStd < DonorChunkMatcherKernel.FlatChunkHeightStd && tVisStd < DonorChunkMatcherKernel.FlatChunkVisualStd)
                        continue;

                    float[]? tHUnit = DonorChunkMatcherKernel.BuildUnitCenteredVector(tH ?? [], out _, out _);
                    float[]? tMmUnit = tMm is not null ? DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(tMm) : null;
                    float[]? tAlbUnit = tAlb is not null ? DonorChunkMatcherKernel.BuildUnitCenteredRgbVector(tAlb) : null;
                    bool targetHasVisual = tMmUnit is not null || tAlbUnit is not null;
                    if (tHUnit is null && !targetHasVisual)
                        continue;

                    List<DonorChunkCandidateMatch> bestCandidates = new(topK + 1);
                    float varT = tHStd * tHStd;

                    foreach (StagedWideDonor donor in donors)
                    {
                        DonorTileDescriptor descriptor = donorPool[donor.DonorIndex];
                        bool canCompareHeight = tHUnit is not null && donor.HeightUnit is not null;
                        bool canCompareMm = tMmUnit is not null && donor.VisualUnit is not null;
                        bool canCompareAlb = tAlbUnit is not null && donor.VisualUnit is not null;
                        bool canCompareVis = canCompareMm || canCompareAlb;
                        if (!canCompareHeight && !canCompareVis)
                            continue;
                        // Wide patches require positive height agreement; visual-only is not acceptable.
                        if (!canCompareHeight)
                            continue;

                        foreach (DonorDihedralTransform transform in allowed)
                        {
                            float[] dH = ChunkPatchGeometry.TransformFlatRect(donor.HeightUnit!, OuterCols, OuterRows, transform);
                            float heightCorr = Math.Clamp(DonorChunkMatcherKernel.DotProduct(tHUnit!, dH), -1f, 1f);
                            if (heightCorr <= 0f)
                                continue;

                            float rawScale = donor.HeightStd > DonorChunkMatcherKernel.MinVectorNorm
                                ? heightCorr * (tHStd / donor.HeightStd)
                                : 1f;
                            float zScale = Math.Clamp(rawScale, DonorChunkMatcherKernel.MinZScale, DonorChunkMatcherKernel.MaxZScale);
                            float zOffset = tHMean - (zScale * donor.HeightMean);
                            float cross = 2f * heightCorr * tHStd * donor.HeightStd;
                            float fitMse = varT + (zScale * zScale * donor.HeightStd * donor.HeightStd) - (zScale * cross);
                            float heightRmseYd = fitMse > 0f ? MathF.Sqrt(fitMse) : 0f;
                            float shiftMse = varT + (donor.HeightStd * donor.HeightStd) - cross;
                            float shiftRmseYd = shiftMse > 0f ? MathF.Sqrt(shiftMse) : 0f;

                            float minimapCorr = 0f;
                            float albedoCorr = 0f;
                            if (canCompareVis)
                            {
                                float[] dV = ChunkPatchGeometry.TransformFloatRgbRect(donor.VisualUnit!, ThumbWidth, ThumbHeight, transform);
                                if (canCompareMm)
                                    minimapCorr = Math.Clamp(DonorChunkMatcherKernel.DotProduct(tMmUnit!, dV), -1f, 1f);
                                if (canCompareAlb)
                                    albedoCorr = Math.Clamp(DonorChunkMatcherKernel.DotProduct(tAlbUnit!, dV), -1f, 1f);
                            }
                            float visualCorr = (canCompareMm && canCompareAlb)
                                ? MathF.Max(minimapCorr, albedoCorr)
                                : (canCompareMm ? minimapCorr : albedoCorr);

                            float combinedScore = DonorChunkMatcherKernel.ComputeChunkCombinedScore(
                                hasTargetWdl, targetHasVisual, canCompareHeight, canCompareVis,
                                heightCorr, shiftRmseYd, visualCorr, tHStd, donor.HeightStd,
                                DonorMatcherCommand.ChunkPatchSizeChunks);
                            if (combinedScore < acceptanceFloor)
                                continue;

                            string confidence = DonorChunkMatcherKernel.ClassifyChunkConfidence(
                                hasTargetWdl, canCompareHeight, canCompareVis,
                                heightCorr, shiftRmseYd, combinedScore, minCombinedScore,
                                tHStd, donor.HeightStd, DonorMatcherCommand.ChunkPatchSizeChunks);
                            if (confidence == "None")
                                continue;

                            // All-or-nothing gate: reject the entire 8x2 patch if any of its 16 chunks disagrees.
                            if (!ChunkPatchGeometry.VerifyAllChunksAgree(
                                    targetOuter17, descriptor.Outer17, targetMm32,
                                    DonorClientIndex.ResolveThumb32Rgb(descriptor),
                                    tcx, tcy, donor.ChunkX, donor.ChunkY, WidthChunks, HeightChunks, transform))
                                continue;

                            DonorChunkCandidateMatch candidate = new(
                                ClientRoot: descriptor.ClientRoot,
                                ClientTag: descriptor.ClientTag,
                                DonorMap: descriptor.MapName,
                                DonorFormat: descriptor.Format,
                                DonorTileX: descriptor.TileX,
                                DonorTileY: descriptor.TileY,
                                DonorChunkX: donor.ChunkX,
                                DonorChunkY: donor.ChunkY,
                                SizeChunks: WidthChunks,
                                HeightChunks: HeightChunks,
                                Transform: transform.ToString(),
                                HeightCorr: heightCorr,
                                HeightRmseYd: heightRmseYd,
                                ZScale: zScale,
                                ZOffset: zOffset,
                                MinimapCorr: minimapCorr,
                                AlbedoCorr: albedoCorr,
                                CombinedScore: combinedScore,
                                Confidence: confidence);

                            DonorChunkMatcherKernel.InsertTopKChunk(bestCandidates, candidate, topK);
                        }
                    }

                    if (bestCandidates.Count > 0 && bestCandidates[0].Confidence != "None")
                    {
                        accepted.Add(new TargetChunkPatchMatchRow(
                            TargetChunkX: tcx,
                            TargetChunkY: tcy,
                            SizeChunks: WidthChunks,
                            HeightChunks: HeightChunks,
                            HasTargetWdl: hasTargetWdl,
                            Best: bestCandidates[0],
                            TopCandidates: bestCandidates));
                    }
                }
            }

            if (accepted.Count > 0)
                result[(target.TileX, target.TileY)] = accepted;
        }

        return result;
    }

    private static bool IsCovered(
        HashSet<(int ChunkX, int ChunkY)> covered, int chunkX, int chunkY, int widthChunks, int heightChunks)
    {
        for (int sy = 0; sy < heightChunks; sy++)
            for (int sx = 0; sx < widthChunks; sx++)
                if (covered.Contains((chunkX + sx, chunkY + sy)))
                    return true;
        return false;
    }
}
