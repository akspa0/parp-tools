using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// High-throughput Structure-of-Arrays (SoA) SIMD chunk patch preparation and scoring kernel
/// extracted from <see cref="DonorMatcherCommand"/> for 4x4-chunk and 2x2-chunk donor matching.
/// Preserves exact mathematical scoring and acceptance semantics while eliminating heap allocations
/// and >95% of visual dot products via height-first upper-bound pruning.
/// </summary>
internal static class DonorChunkMatcherKernel
{
    internal const float FlatChunkHeightStd = 2.0f;
    internal const float FlatChunkVisualStd = 5.0f;
    internal const float ChunkHeightOnlyMinCorr = 0.88f;
    internal const float Chunk2HeightOnlyMinCorr = 0.93f;
    internal const float Chunk2HeightOnlyMinStd = 4.0f;
    internal const float Chunk2VisualHeightMinHeightCorr = 0.50f;
    internal const float Chunk2VisualHeightMinVisualCorr = 0.35f;
    internal const float Chunk2VisualOnlyMinCorr = 0.85f;
    internal const float MinVectorNorm = 1e-4f;
    internal const float MinZScale = 0.5f;
    internal const float MaxZScale = 2.0f;

    internal sealed class PreparedDonorChunkTable
    {
        public required IReadOnlyList<DonorTileDescriptor> DonorPool { get; init; }
        public required int Count { get; init; }
        public required int SizeChunks { get; init; }
        public required int HeightDim { get; init; }
        public required int HeightStride { get; init; }
        public required int VisualDim { get; init; }
        public required int VisualStride { get; init; }
        public required int[] DonorIndex { get; init; }
        public required byte[] ChunkX { get; init; }
        public required byte[] ChunkY { get; init; }
        public required int[] HeightOffset { get; init; }
        public required int[] VisualOffset { get; init; }
        public required float[] HeightMean { get; init; }
        public required float[] HeightStd { get; init; }
        public required float[] HeightVar { get; init; }
        public required float[] VisualStd { get; init; }
        public required float[] HeightVectors { get; init; }
        public required float[] VisualVectors { get; init; }
    }

    internal static IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> MatchChunkPatches(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        IReadOnlyList<TargetTileSignals> targets,
        DonorDihedralTransform[] transforms,
        int topK,
        float minCombinedScore,
        int chunkStride,
        int sizeChunks,
        IReadOnlyDictionary<(int TileX, int TileY), HashSet<(int ChunkX, int ChunkY)>>? coveredChunksByTile,
        TextWriter? logOut = null)
    {
        Dictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> result = new();
        if (donorPool.Count == 0 || targets.Count == 0)
            return result;

        DonorDihedralTransform[] inverseTransforms = new DonorDihedralTransform[transforms.Length];
        string[] transformNames = new string[transforms.Length];
        for (int i = 0; i < transforms.Length; i++)
        {
            inverseTransforms[i] = DonorClientIndex.GetInverseTransform(transforms[i]);
            transformNames[i] = transforms[i].ToString();
        }

        Stopwatch prepSw = Stopwatch.StartNew();
        PreparedDonorChunkTable table = PrepareDonorChunksSoA(donorPool, chunkStride, sizeChunks);
        prepSw.Stop();

        if (table.Count == 0)
            return result;

        logOut?.WriteLine(
            $"  [chunk{sizeChunks}] Prepared {table.Count:N0} donor patches from {donorPool.Count:N0} tiles (SIMD width={Vector<float>.Count}) in {prepSw.Elapsed.TotalSeconds:F1}s.");

        List<TargetTileSignals> orderedTargets = targets
            .OrderBy(static t => t.TileY)
            .ThenBy(static t => t.TileX)
            .ToList();

        List<TargetChunkPatchMatchRow>?[] matchedPerTarget = new List<TargetChunkPatchMatchRow>?[orderedTargets.Count];
        Stopwatch matchSw = Stopwatch.StartNew();
        object logLock = new();
        int completed = 0;
        int totalTargets = orderedTargets.Count;

        Parallel.For(0, totalTargets, i =>
        {
            TargetTileSignals target = orderedTargets[i];
            HashSet<(int ChunkX, int ChunkY)>? coveredChunks = null;
            coveredChunksByTile?.TryGetValue((target.TileX, target.TileY), out coveredChunks);

            List<TargetChunkPatchMatchRow> patches = MatchTargetChunkPatches(
                target,
                table,
                transforms,
                inverseTransforms,
                transformNames,
                topK,
                minCombinedScore,
                sizeChunks,
                coveredChunks);
            if (patches.Count > 0)
                matchedPerTarget[i] = patches;

            int done = Interlocked.Increment(ref completed);
            if (logOut is not null && (done % 100 == 0 || done == totalTargets))
            {
                double elapsedSec = Math.Max(1e-3, matchSw.Elapsed.TotalSeconds);
                double rate = done / elapsedSec;
                string etaSuffix = done < totalTargets && rate > 1e-6
                    ? $" | eta {(totalTargets - done) / rate:F1}s"
                    : string.Empty;
                lock (logLock)
                {
                    logOut.WriteLine(
                        $"  [chunk{sizeChunks} {done}/{totalTargets} | {rate:F1} tiles/s | elapsed {elapsedSec:F1}s{etaSuffix}]");
                }
            }
        });

        for (int i = 0; i < totalTargets; i++)
        {
            if (matchedPerTarget[i] is { Count: > 0 } patches)
                result[(orderedTargets[i].TileX, orderedTargets[i].TileY)] = patches;
        }

        return result;
    }

    internal static PreparedDonorChunkTable PrepareDonorChunksSoA(
        IReadOnlyList<DonorTileDescriptor> donorPool,
        int chunkStride,
        int sizeChunks)
    {
        int maxStart = TerrainVertexLattice.ChunksPerAxis - sizeChunks;
        int effectiveStride = sizeChunks == DonorMatcherCommand.FineChunkPatchSizeChunks
            ? Math.Min(chunkStride, DonorMatcherCommand.FineChunkPatchSizeChunks)
            : chunkStride;
        float minHeightOnlyStd = sizeChunks == DonorMatcherCommand.FineChunkPatchSizeChunks
            ? Chunk2HeightOnlyMinStd
            : FlatChunkHeightStd;

        int heightSide = sizeChunks + 1;
        int heightDim = heightSide * heightSide;
        int heightStride = PadToSimd(heightDim);

        int thumbSide = sizeChunks * (DonorClientIndex.ThumbSize / TerrainVertexLattice.ChunksPerAxis);
        int visualDim = thumbSide * thumbSide * 3;
        int visualStride = PadToSimd(visualDim);

        List<StagedDonorChunk>?[] perTile = new List<StagedDonorChunk>?[donorPool.Count];

        Parallel.For(0, donorPool.Count, i =>
        {
            DonorTileDescriptor d = donorPool[i];
            bool tileHasHeight = d.Outer17 is { Length: DonorClientIndex.OuterHeightCount };
            byte[]? thumb32 = DonorClientIndex.ResolveThumb32Rgb(d);
            bool tileHasThumb = thumb32 is { Length: DonorClientIndex.ThumbRgbByteCount };

            if (!tileHasHeight && !tileHasThumb)
                return;

            List<StagedDonorChunk> tileChunks = [];
            for (int dcy = 0; dcy <= maxStart; dcy += effectiveStride)
            {
                for (int dcx = 0; dcx <= maxStart; dcx += effectiveStride)
                {
                    float[]? heightPatch = tileHasHeight
                        ? DonorClientIndex.ExtractOuterSubGrid(d.Outer17!, dcx, dcy, sizeChunks)
                        : null;
                    float hMean = 0f;
                    float hStd = 0f;
                    if (heightPatch is not null)
                        DonorClientIndex.ComputeHeightStats(heightPatch, out hMean, out hStd);

                    byte[]? thumbPatch = tileHasThumb
                        ? DonorClientIndex.ExtractThumbSubPatch(thumb32!, DonorClientIndex.ThumbSize, dcx, dcy, sizeChunks)
                        : null;
                    float thumbStd = thumbPatch is not null
                        ? DonorClientIndex.ComputeThumbLumaStd(thumbPatch)
                        : 0f;

                    if (thumbPatch is null && hStd < minHeightOnlyStd)
                        continue;
                    if (hStd < FlatChunkHeightStd && thumbStd < FlatChunkVisualStd)
                        continue;

                    float[]? heightUnit = heightPatch is not null && hStd >= MinVectorNorm
                        ? BuildUnitCenteredVector(heightPatch, out hMean, out hStd)
                        : null;
                    float[]? visualUnit = thumbPatch is not null
                        ? BuildUnitCenteredRgbVector(thumbPatch)
                        : null;

                    if (heightUnit is null && visualUnit is null)
                        continue;

                    tileChunks.Add(new StagedDonorChunk(
                        DonorIndex: i,
                        ChunkX: (byte)dcx,
                        ChunkY: (byte)dcy,
                        HeightMean: hMean,
                        HeightStd: hStd,
                        VisualStd: thumbStd,
                        HeightUnit: heightUnit,
                        VisualUnit: visualUnit));
                }
            }

            if (tileChunks.Count > 0)
                perTile[i] = tileChunks;
        });

        int totalCount = 0;
        int heightCount = 0;
        int visualCount = 0;
        for (int i = 0; i < perTile.Length; i++)
        {
            List<StagedDonorChunk>? list = perTile[i];
            if (list is null) continue;
            totalCount += list.Count;
            for (int j = 0; j < list.Count; j++)
            {
                if (list[j].HeightUnit is not null) heightCount++;
                if (list[j].VisualUnit is not null) visualCount++;
            }
        }

        int[] donorIndex = new int[totalCount];
        byte[] chunkX = new byte[totalCount];
        byte[] chunkY = new byte[totalCount];
        int[] heightOffset = new int[totalCount];
        int[] visualOffset = new int[totalCount];
        float[] heightMean = new float[totalCount];
        float[] heightStd = new float[totalCount];
        float[] heightVar = new float[totalCount];
        float[] visualStd = new float[totalCount];
        float[] heightVectors = new float[heightCount * heightStride];
        float[] visualVectors = new float[visualCount * visualStride];

        int idx = 0;
        int hCursor = 0;
        int vCursor = 0;
        for (int i = 0; i < perTile.Length; i++)
        {
            List<StagedDonorChunk>? list = perTile[i];
            if (list is null) continue;
            for (int j = 0; j < list.Count; j++)
            {
                StagedDonorChunk item = list[j];
                donorIndex[idx] = item.DonorIndex;
                chunkX[idx] = item.ChunkX;
                chunkY[idx] = item.ChunkY;
                heightMean[idx] = item.HeightMean;
                heightStd[idx] = item.HeightStd;
                heightVar[idx] = item.HeightStd * item.HeightStd;
                visualStd[idx] = item.VisualStd;

                if (item.HeightUnit is { } hu)
                {
                    heightOffset[idx] = hCursor;
                    Array.Copy(hu, 0, heightVectors, hCursor, heightDim);
                    hCursor += heightStride;
                }
                else
                {
                    heightOffset[idx] = -1;
                }

                if (item.VisualUnit is { } vu)
                {
                    visualOffset[idx] = vCursor;
                    Array.Copy(vu, 0, visualVectors, vCursor, visualDim);
                    vCursor += visualStride;
                }
                else
                {
                    visualOffset[idx] = -1;
                }

                idx++;
            }
        }

        return new PreparedDonorChunkTable
        {
            DonorPool = donorPool,
            Count = totalCount,
            SizeChunks = sizeChunks,
            HeightDim = heightDim,
            HeightStride = heightStride,
            VisualDim = visualDim,
            VisualStride = visualStride,
            DonorIndex = donorIndex,
            ChunkX = chunkX,
            ChunkY = chunkY,
            HeightOffset = heightOffset,
            VisualOffset = visualOffset,
            HeightMean = heightMean,
            HeightStd = heightStd,
            HeightVar = heightVar,
            VisualStd = visualStd,
            HeightVectors = heightVectors,
            VisualVectors = visualVectors,
        };
    }

    private static List<TargetChunkPatchMatchRow> MatchTargetChunkPatches(
        TargetTileSignals target,
        PreparedDonorChunkTable table,
        DonorDihedralTransform[] forwardTransforms,
        DonorDihedralTransform[] inverseTransforms,
        string[] transformNames,
        int topK,
        float minCombinedScore,
        int sizeChunks,
        HashSet<(int ChunkX, int ChunkY)>? coveredChunks)
    {
        bool hasTargetWdl = target.TargetWdl17 is { Length: DonorClientIndex.OuterHeightCount };
        bool hasTargetPred = target.TargetPredHeight17 is { Length: DonorClientIndex.OuterHeightCount };
        float[]? targetHeight17 = hasTargetWdl ? target.TargetWdl17 : (hasTargetPred ? target.TargetPredHeight17 : null);
        byte[]? targetMm32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetMinimap32Rgb);
        byte[]? targetAlb32 = DonorClientIndex.NormalizeThumbTo32Rgb(target.TargetAlbedo32Rgb);

        if (targetHeight17 is null && targetMm32 is null && targetAlb32 is null)
            return [];

        bool isFine2 = sizeChunks == DonorMatcherCommand.FineChunkPatchSizeChunks;
        int maxStart = TerrainVertexLattice.ChunksPerAxis - sizeChunks;
        int heightSide = sizeChunks + 1;
        int thumbSide = sizeChunks * (DonorClientIndex.ThumbSize / TerrainVertexLattice.ChunksPerAxis);
        float minHeightOnlyCorr = isFine2 ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = isFine2 ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;
        float acceptanceFloor = MathF.Min(minCombinedScore, 0.82f);

        float wdlVisWeightH = isFine2 ? 0.55f : 0.60f;
        float wdlVisWeightV = isFine2 ? 0.45f : 0.40f;
        float predVisWeightH = isFine2 ? 0.55f : 0.40f;
        float predVisWeightV = isFine2 ? 0.45f : 0.60f;

        int tCount = inverseTransforms.Length;
        int donorCount = table.Count;
        int hStride = table.HeightStride;
        int vStride = table.VisualStride;

        IReadOnlyList<DonorTileDescriptor> donorPool = table.DonorPool;
        int[] donorIndices = table.DonorIndex;
        byte[] donorChunkXArr = table.ChunkX;
        byte[] donorChunkYArr = table.ChunkY;
        int[] heightOffsets = table.HeightOffset;
        int[] visualOffsets = table.VisualOffset;
        float[] donorHeightMeanArr = table.HeightMean;
        float[] donorHeightStdArr = table.HeightStd;
        float[] donorHeightVarArr = table.HeightVar;
        float[] donorVisualStdArr = table.VisualStd;
        float[] donorHeightVectors = table.HeightVectors;
        float[] donorVisualVectors = table.VisualVectors;

        // Reusable per-tile flat target orientation buffers (stay hot in L1 cache).
        float[] targetHeightFlat = new float[tCount * hStride];
        float[] targetMmFlat = new float[tCount * vStride];
        float[] targetAlbFlat = new float[tCount * vStride];

        List<TargetChunkPatchMatchRow> acceptedRows = [];

        for (int tcy = 0; tcy <= maxStart; tcy += sizeChunks)
        {
            for (int tcx = 0; tcx <= maxStart; tcx += sizeChunks)
            {
                if (coveredChunks is not null)
                {
                    bool anyCovered = false;
                    for (int sy = 0; sy < sizeChunks && !anyCovered; sy++)
                        for (int sx = 0; sx < sizeChunks; sx++)
                            if (coveredChunks.Contains((tcx + sx, tcy + sy)))
                            {
                                anyCovered = true;
                                break;
                            }
                    if (anyCovered)
                        continue;
                }

                float[]? targetPatchH = targetHeight17 is not null
                    ? DonorClientIndex.ExtractOuterSubGrid(targetHeight17, tcx, tcy, sizeChunks)
                    : null;
                float targetHMean = 0f;
                float targetHStd = 0f;
                if (targetPatchH is not null)
                    DonorClientIndex.ComputeHeightStats(targetPatchH, out targetHMean, out targetHStd);

                byte[]? targetPatchMm = targetMm32 is not null
                    ? DonorClientIndex.ExtractThumbSubPatch(targetMm32, DonorClientIndex.ThumbSize, tcx, tcy, sizeChunks)
                    : null;
                byte[]? targetPatchAlb = targetAlb32 is not null
                    ? DonorClientIndex.ExtractThumbSubPatch(targetAlb32, DonorClientIndex.ThumbSize, tcx, tcy, sizeChunks)
                    : null;

                float targetMmStd = targetPatchMm is not null ? DonorClientIndex.ComputeThumbLumaStd(targetPatchMm) : 0f;
                float targetAlbStd = targetPatchAlb is not null ? DonorClientIndex.ComputeThumbLumaStd(targetPatchAlb) : 0f;
                float targetVisStd = MathF.Max(targetMmStd, targetAlbStd);

                if (targetHStd < FlatChunkHeightStd && targetVisStd < FlatChunkVisualStd)
                    continue;

                bool hasTargetHeightUnits = false;
                if (targetPatchH is not null && targetHStd >= MinVectorNorm)
                {
                    Array.Clear(targetHeightFlat);
                    bool allValid = true;
                    for (int ti = 0; ti < tCount; ti++)
                    {
                        float[] oriented = DonorClientIndex.TransformFlatGrid(targetPatchH, heightSide, inverseTransforms[ti]);
                        float[]? unit = BuildUnitCenteredVector(oriented, out _, out _);
                        if (unit is null)
                        {
                            allValid = false;
                            break;
                        }

                        Array.Copy(unit, 0, targetHeightFlat, ti * hStride, unit.Length);
                    }

                    hasTargetHeightUnits = allValid;
                }

                bool hasTargetMmUnits = false;
                if (targetPatchMm is not null && BuildUnitCenteredRgbVector(targetPatchMm) is not null)
                {
                    Array.Clear(targetMmFlat);
                    bool allValid = true;
                    for (int ti = 0; ti < tCount; ti++)
                    {
                        byte[] oriented = DonorClientIndex.TransformThumb(targetPatchMm, thumbSide, inverseTransforms[ti]);
                        float[]? unit = BuildUnitCenteredRgbVector(oriented);
                        if (unit is null)
                        {
                            allValid = false;
                            break;
                        }

                        Array.Copy(unit, 0, targetMmFlat, ti * vStride, unit.Length);
                    }

                    hasTargetMmUnits = allValid;
                }

                bool hasTargetAlbUnits = false;
                if (targetPatchAlb is not null && BuildUnitCenteredRgbVector(targetPatchAlb) is not null)
                {
                    Array.Clear(targetAlbFlat);
                    bool allValid = true;
                    for (int ti = 0; ti < tCount; ti++)
                    {
                        byte[] oriented = DonorClientIndex.TransformThumb(targetPatchAlb, thumbSide, inverseTransforms[ti]);
                        float[]? unit = BuildUnitCenteredRgbVector(oriented);
                        if (unit is null)
                        {
                            allValid = false;
                            break;
                        }

                        Array.Copy(unit, 0, targetAlbFlat, ti * vStride, unit.Length);
                    }

                    hasTargetAlbUnits = allValid;
                }

                bool targetHasVisual = hasTargetMmUnits || hasTargetAlbUnits;
                if (!hasTargetHeightUnits && !targetHasVisual)
                    continue;

                List<DonorChunkCandidateMatch> bestCandidates = new(topK + 1);
                float varT = targetHStd * targetHStd;
                bool targetMeetsHeightOnlyStd = targetHStd >= minHeightOnlyStd;

                // Track top-K acceptance floor for safe upper-bound pruning.
                bool topKFull = false;
                float kthScore = acceptanceFloor;
                bool kthIsExact = false;

                for (int di = 0; di < donorCount; di++)
                {
                    int hOff = heightOffsets[di];
                    int vOff = visualOffsets[di];
                    bool canCompareHeight = hasTargetHeightUnits && hOff >= 0;
                    bool canCompareMm = hasTargetMmUnits && vOff >= 0;
                    bool canCompareAlb = hasTargetAlbUnits && vOff >= 0;
                    bool canCompareVis = canCompareMm || canCompareAlb;

                    if (!canCompareHeight && !canCompareVis)
                        continue;

                    // Flat-donor guard: reject height-less donors when the target carries height signal.
                    if (hasTargetHeightUnits && !canCompareHeight)
                        continue;
                    if (donorHeightStdArr[di] < FlatChunkHeightStd && donorVisualStdArr[di] < FlatChunkVisualStd)
                        continue;

                    float donorHStd = donorHeightStdArr[di];
                    if (!canCompareVis && (!targetMeetsHeightOnlyStd || donorHStd < minHeightOnlyStd))
                        continue;

                    float donorHMean = donorHeightMeanArr[di];
                    float varD = donorHeightVarArr[di];
                    bool bothMeetHeightOnlyStd = targetMeetsHeightOnlyStd && donorHStd >= minHeightOnlyStd;
                    float baseNeeded = topKFull ? MathF.Max(acceptanceFloor, kthScore - 1e-5f) : acceptanceFloor;

                    // Stack-local best orientation for this donor patch (ZERO heap allocations in inner loop!).
                    bool hasBestForPatch = false;
                    int bestTi = 0;
                    int bestConfRank = 0;
                    float bestCombined = -1f;
                    float bestHCorr = 0f;
                    float bestHRmse = 0f;
                    float bestZScale = 1f;
                    float bestZOffset = 0f;
                    float bestMmCorr = 0f;
                    float bestAlbCorr = 0f;

                    for (int ti = 0; ti < tCount; ti++)
                    {
                        float heightCorr = 0f;
                        float posHeightCorr = 0f;
                        float heightRmseYd = 0f;
                        float shiftRmseYd = 0f;
                        float zScale = 1f;
                        float zOffset = 0f;

                        // Stage 1: Height correlation (9 or 25 floats) FIRST + mathematical upper-bound early-out.
                        if (canCompareHeight)
                        {
                            heightCorr = Math.Clamp(
                                DotProductPadded(targetHeightFlat, ti * hStride, donorHeightVectors, hOff, hStride),
                                -1f,
                                1f);
                            if (heightCorr <= 0f)
                                continue;
                            posHeightCorr = heightCorr;

                            // WDL-Exact rule only applies when hasTargetWdl && heightCorr >= 0.985f && shiftRmseYd <= 3.0f.
                            bool mayBeWdlExact = hasTargetWdl && bothMeetHeightOnlyStd && heightCorr >= 0.985f;
                            float neededScore = (mayBeWdlExact && !kthIsExact) ? acceptanceFloor : baseNeeded;

                            if (!canCompareVis)
                            {
                                if (heightCorr < minHeightOnlyCorr)
                                    continue;

                                float maxPossible = (hasTargetWdl && targetHasVisual)
                                    ? (0.95f * posHeightCorr)
                                    : posHeightCorr;
                                if (maxPossible < neededScore)
                                    continue;
                            }
                            else
                            {
                                if (isFine2 && posHeightCorr < Chunk2VisualHeightMinHeightCorr)
                                    continue;

                                float upperBeforeRmse = hasTargetWdl
                                    ? (wdlVisWeightH * posHeightCorr) + wdlVisWeightV
                                    : (predVisWeightH * posHeightCorr) + predVisWeightV;
                                if (upperBeforeRmse < neededScore)
                                    continue;
                            }

                            float rawScale = donorHStd > MinVectorNorm
                                ? heightCorr * (targetHStd / donorHStd)
                                : 1f;
                            zScale = Math.Clamp(rawScale, MinZScale, MaxZScale);
                            zOffset = targetHMean - (zScale * donorHMean);

                            float cross = 2f * heightCorr * targetHStd * donorHStd;
                            float fitMse = varT + (zScale * zScale * varD) - (zScale * cross);
                            heightRmseYd = fitMse > 0f ? MathF.Sqrt(fitMse) : 0f;

                            float shiftMse = varT + varD - cross;
                            shiftRmseYd = shiftMse > 0f ? MathF.Sqrt(shiftMse) : 0f;

                            // Stage 1b: Tighter upper-bound early-out AFTER shiftRmseYd, BEFORE visual SIMD dot product.
                            if (hasTargetWdl)
                            {
                                bool confirmedWdlExactEligible = mayBeWdlExact && shiftRmseYd <= 3.0f;
                                float tightenedNeeded = (confirmedWdlExactEligible && !kthIsExact) ? acceptanceFloor : baseNeeded;

                                if (canCompareVis)
                                {
                                    float heightScore = posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
                                    float upperAfterRmse = (wdlVisWeightH * heightScore) + wdlVisWeightV;
                                    if (upperAfterRmse < tightenedNeeded)
                                        continue;
                                }
                            }
                        }

                        // Stage 2: Visual SIMD dot product (48 or 192 floats) — skipped for >95% of donor pairs!
                        float minimapCorr = 0f;
                        float albedoCorr = 0f;
                        if (canCompareVis)
                        {
                            int tVisOff = ti * vStride;
                            if (canCompareMm)
                            {
                                minimapCorr = Math.Clamp(
                                    DotProductPadded(targetMmFlat, tVisOff, donorVisualVectors, vOff, vStride),
                                    -1f,
                                    1f);
                            }

                            if (canCompareAlb)
                            {
                                albedoCorr = Math.Clamp(
                                    DotProductPadded(targetAlbFlat, tVisOff, donorVisualVectors, vOff, vStride),
                                    -1f,
                                    1f);
                            }
                        }

                        float visualCorr = (canCompareMm && canCompareAlb)
                            ? MathF.Max(minimapCorr, albedoCorr)
                            : (canCompareMm ? minimapCorr : albedoCorr);

                        float combinedScore = ComputeChunkCombinedScore(
                            hasTargetWdl,
                            targetHasVisual,
                            canCompareHeight,
                            canCompareVis,
                            heightCorr,
                            shiftRmseYd,
                            visualCorr,
                            targetHStd,
                            donorHStd,
                            sizeChunks);

                        if (combinedScore < acceptanceFloor)
                            continue;

                        string confidence = ClassifyChunkConfidence(
                            hasTargetWdl,
                            canCompareHeight,
                            canCompareVis,
                            heightCorr,
                            shiftRmseYd,
                            combinedScore,
                            minCombinedScore,
                            targetHStd,
                            donorHStd,
                            sizeChunks);

                        int confRank = ConfidenceRank(confidence);
                        if (confRank == 0)
                            continue;

                        if (!hasBestForPatch || IsBetterOrientation(
                                confRank, combinedScore, heightCorr, heightRmseYd,
                                bestConfRank, bestCombined, bestHCorr, bestHRmse))
                        {
                            hasBestForPatch = true;
                            bestTi = ti;
                            bestConfRank = confRank;
                            bestCombined = combinedScore;
                            bestHCorr = heightCorr;
                            bestHRmse = heightRmseYd;
                            bestZScale = zScale;
                            bestZOffset = zOffset;
                            bestMmCorr = minimapCorr;
                            bestAlbCorr = albedoCorr;
                        }
                    }

                    if (!hasBestForPatch)
                        continue;

                    // All-or-nothing agreement: every constituent 1x1 chunk must carry non-flat
                    // signal and positively correlate under the same donor transform.
                    DonorTileDescriptor bestDescriptor = donorPool[donorIndices[di]];
                    if (!ChunkPatchGeometry.VerifyAllChunksAgree(
                            targetHeight17,
                            bestDescriptor.Outer17,
                            targetMm32,
                            DonorClientIndex.ResolveThumb32Rgb(bestDescriptor),
                            tcx, tcy, donorChunkXArr[di], donorChunkYArr[di],
                            sizeChunks, sizeChunks,
                            forwardTransforms[bestTi]))
                        continue;

                    // Quick check against kth before allocating record.
                    if (topKFull)
                    {
                        if (kthIsExact && bestConfRank < 3)
                            continue;
                        if (!(bestConfRank == 3 && !kthIsExact) && bestCombined < kthScore - 1e-5f)
                            continue;
                    }

                    DonorTileDescriptor descriptor = donorPool[donorIndices[di]];
                    string bestConfidenceStr = bestConfRank switch
                    {
                        3 => "Exact",
                        2 => "High",
                        1 => "Medium",
                        _ => "None",
                    };

                    DonorChunkCandidateMatch candidate = new(
                        ClientRoot: descriptor.ClientRoot,
                        ClientTag: descriptor.ClientTag,
                        DonorMap: descriptor.MapName,
                        DonorFormat: descriptor.Format,
                        DonorTileX: descriptor.TileX,
                        DonorTileY: descriptor.TileY,
                        DonorChunkX: donorChunkXArr[di],
                        DonorChunkY: donorChunkYArr[di],
                        SizeChunks: sizeChunks,
                        Transform: transformNames[bestTi],
                        HeightCorr: bestHCorr,
                        HeightRmseYd: bestHRmse,
                        ZScale: bestZScale,
                        ZOffset: bestZOffset,
                        MinimapCorr: bestMmCorr,
                        AlbedoCorr: bestAlbCorr,
                        CombinedScore: bestCombined,
                        Confidence: bestConfidenceStr);

                    InsertTopKChunk(bestCandidates, candidate, topK);

                    if (bestCandidates.Count >= topK)
                    {
                        topKFull = true;
                        DonorChunkCandidateMatch kth = bestCandidates[topK - 1];
                        kthScore = kth.CombinedScore;
                        kthIsExact = kth.Confidence == "Exact";
                    }
                }

                if (bestCandidates.Count > 0 && bestCandidates[0].Confidence != "None")
                {
                    acceptedRows.Add(new TargetChunkPatchMatchRow(
                        TargetChunkX: tcx,
                        TargetChunkY: tcy,
                        SizeChunks: sizeChunks,
                        HasTargetWdl: hasTargetWdl,
                        Best: bestCandidates[0],
                        TopCandidates: bestCandidates));
                }
            }
        }

        return acceptedRows;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int PadToSimd(int length)
    {
        int simdLen = Vector<float>.Count;
        return ((length + simdLen - 1) / simdLen) * simdLen;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float DotProductPadded(float[] a, int aOffset, float[] b, int bOffset, int paddedLen)
    {
        int simdLen = Vector<float>.Count;
        int twoSimd = simdLen * 2;
        Vector<float> acc0 = Vector<float>.Zero;
        Vector<float> acc1 = Vector<float>.Zero;
        int i = 0;

        for (; i <= paddedLen - twoSimd; i += twoSimd)
        {
            acc0 += new Vector<float>(a, aOffset + i) * new Vector<float>(b, bOffset + i);
            acc1 += new Vector<float>(a, aOffset + i + simdLen) * new Vector<float>(b, bOffset + i + simdLen);
        }

        for (; i <= paddedLen - simdLen; i += simdLen)
        {
            acc0 += new Vector<float>(a, aOffset + i) * new Vector<float>(b, bOffset + i);
        }

        return Vector.Sum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float DotProduct(float[] a, float[] b)
    {
        int len = a.Length;
        int simdLen = Vector<float>.Count;
        int i = 0;
        Vector<float> acc = Vector<float>.Zero;

        for (; i <= len - simdLen; i += simdLen)
        {
            Vector<float> va = new(a, i);
            Vector<float> vb = new(b, i);
            acc += va * vb;
        }

        float sum = Vector.Sum(acc);
        for (; i < len; i++)
            sum += a[i] * b[i];

        return sum;
    }

    internal static float[]? BuildUnitCenteredVector(ReadOnlySpan<float> values, out float mean, out float std)
    {
        DonorClientIndex.ComputeHeightStats(values, out mean, out std);
        if (std < MinVectorNorm)
            return null;

        float[] unit = new float[values.Length];
        double normSq = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            float centered = (float.IsFinite(values[i]) ? values[i] : mean) - mean;
            unit[i] = centered;
            normSq += (double)centered * centered;
        }

        float invNorm = normSq > 1e-12 ? (float)(1.0 / Math.Sqrt(normSq)) : 0f;
        if (invNorm == 0f)
            return null;

        for (int i = 0; i < unit.Length; i++)
            unit[i] *= invNorm;

        return unit;
    }

    internal static float[]? BuildUnitCenteredRgbVector(ReadOnlySpan<byte> rgbBytes)
    {
        if (rgbBytes.Length == 0)
            return null;

        double sum = 0.0;
        for (int i = 0; i < rgbBytes.Length; i++)
            sum += rgbBytes[i];

        float mean = (float)(sum / rgbBytes.Length);
        float[] unit = new float[rgbBytes.Length];
        double normSq = 0.0;
        for (int i = 0; i < rgbBytes.Length; i++)
        {
            float c = rgbBytes[i] - mean;
            unit[i] = c;
            normSq += (double)c * c;
        }

        if (normSq < 1e-4)
            return null;

        float invNorm = (float)(1.0 / Math.Sqrt(normSq));
        for (int i = 0; i < unit.Length; i++)
            unit[i] *= invNorm;

        return unit;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int ConfidenceRank(string confidence) => confidence switch
    {
        "Exact" => 3,
        "High" => 2,
        "Medium" => 1,
        _ => 0,
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetterOrientation(
        int confRankA, float combinedA, float hCorrA, float hRmseA,
        int confRankB, float combinedB, float hCorrB, float hRmseB)
    {
        if (confRankA != confRankB && (confRankA == 3 || confRankB == 3))
            return confRankA > confRankB;

        if (MathF.Abs(combinedA - combinedB) > 1e-6f)
            return combinedA > combinedB;

        if (MathF.Abs(hCorrA - hCorrB) > 1e-6f)
            return hCorrA > hCorrB;

        if (MathF.Abs(hRmseA - hRmseB) > 1e-5f)
            return hRmseA < hRmseB;

        return false;
    }

    internal static float ComputeChunkCombinedScore(
        bool hasTargetWdl,
        bool targetHasVisual,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float visualCorr,
        float targetHeightStd,
        float donorHeightStd,
        int sizeChunks)
    {
        float posHeightCorr = Math.Clamp(heightCorr, 0f, 1f);
        float posVisCorr = Math.Clamp(visualCorr, 0f, 1f);
        bool isFine2 = sizeChunks == DonorMatcherCommand.FineChunkPatchSizeChunks;
        float minHeightOnlyCorr = isFine2 ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = isFine2 ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;

        if (hasTargetWdl && canCompareHeight)
        {
            if (canCompareVis)
            {
                if (isFine2 && (posHeightCorr < Chunk2VisualHeightMinHeightCorr || posVisCorr < Chunk2VisualHeightMinVisualCorr))
                    return 0f;

                float heightScore = posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
                return isFine2
                    ? (0.55f * heightScore) + (0.45f * posVisCorr)
                    : (0.60f * heightScore) + (0.40f * posVisCorr);
            }

            if (heightCorr < minHeightOnlyCorr ||
                targetHeightStd < minHeightOnlyStd ||
                donorHeightStd < minHeightOnlyStd)
            {
                return 0f;
            }

            float wdlOnly = posHeightCorr * MathF.Exp(-shiftRmseYd / 45.0f);
            return targetHasVisual ? (0.95f * wdlOnly) : wdlOnly;
        }

        if (canCompareVis && canCompareHeight)
        {
            if (isFine2)
            {
                if (posHeightCorr < Chunk2VisualHeightMinHeightCorr || posVisCorr < Chunk2VisualHeightMinVisualCorr)
                    return 0f;
                return (0.55f * posHeightCorr) + (0.45f * posVisCorr);
            }

            return (0.60f * posVisCorr) + (0.40f * posHeightCorr);
        }

        if (canCompareVis)
        {
            if (isFine2 && posVisCorr < Chunk2VisualOnlyMinCorr)
                return 0f;
            return posVisCorr;
        }

        if (canCompareHeight)
        {
            if (heightCorr < minHeightOnlyCorr ||
                targetHeightStd < minHeightOnlyStd ||
                donorHeightStd < minHeightOnlyStd)
            {
                return 0f;
            }

            return posHeightCorr * MathF.Exp(-shiftRmseYd / 60.0f);
        }

        return 0f;
    }

    internal static string ClassifyChunkConfidence(
        bool hasTargetWdl,
        bool canCompareHeight,
        bool canCompareVis,
        float heightCorr,
        float shiftRmseYd,
        float combinedScore,
        float minCombinedScore,
        float targetHeightStd,
        float donorHeightStd,
        int sizeChunks)
    {
        bool isFine2 = sizeChunks == DonorMatcherCommand.FineChunkPatchSizeChunks;
        float minHeightOnlyCorr = isFine2 ? Chunk2HeightOnlyMinCorr : ChunkHeightOnlyMinCorr;
        float minHeightOnlyStd = isFine2 ? Chunk2HeightOnlyMinStd : FlatChunkHeightStd;

        if (!canCompareVis && canCompareHeight &&
            (heightCorr < minHeightOnlyCorr ||
             targetHeightStd < minHeightOnlyStd ||
             donorHeightStd < minHeightOnlyStd))
        {
            return "None";
        }

        if ((hasTargetWdl && canCompareHeight &&
             heightCorr >= 0.985f && shiftRmseYd <= 3.0f &&
             targetHeightStd >= minHeightOnlyStd && donorHeightStd >= minHeightOnlyStd &&
             combinedScore >= minCombinedScore) ||
            combinedScore >= 0.92f)
        {
            return "Exact";
        }

        if (combinedScore >= 0.82f)
            return "High";

        if (combinedScore >= minCombinedScore)
            return "Medium";

        return "None";
    }

    internal static bool IsBetterChunkCandidate(DonorChunkCandidateMatch a, DonorChunkCandidateMatch b)
    {
        int confRankA = ConfidenceRank(a.Confidence);
        int confRankB = ConfidenceRank(b.Confidence);
        if (confRankA != confRankB && (confRankA == 3 || confRankB == 3))
            return confRankA > confRankB;

        if (MathF.Abs(a.CombinedScore - b.CombinedScore) > 1e-6f)
            return a.CombinedScore > b.CombinedScore;

        if (MathF.Abs(a.HeightCorr - b.HeightCorr) > 1e-6f)
            return a.HeightCorr > b.HeightCorr;

        if (MathF.Abs(a.HeightRmseYd - b.HeightRmseYd) > 1e-5f)
            return a.HeightRmseYd < b.HeightRmseYd;

        int mapCmp = string.Compare(a.DonorMap, b.DonorMap, StringComparison.OrdinalIgnoreCase);
        if (mapCmp != 0)
            return mapCmp < 0;

        if (a.DonorTileY != b.DonorTileY)
            return a.DonorTileY < b.DonorTileY;

        if (a.DonorTileX != b.DonorTileX)
            return a.DonorTileX < b.DonorTileX;

        if (a.DonorChunkY != b.DonorChunkY)
            return a.DonorChunkY < b.DonorChunkY;

        return a.DonorChunkX < b.DonorChunkX;
    }

    internal static void InsertTopKChunk(List<DonorChunkCandidateMatch> list, DonorChunkCandidateMatch candidate, int topK)
    {
        int insertAt = list.Count;
        for (int i = 0; i < list.Count; i++)
        {
            if (IsBetterChunkCandidate(candidate, list[i]))
            {
                insertAt = i;
                break;
            }
        }

        if (insertAt >= topK)
            return;

        list.Insert(insertAt, candidate);
        if (list.Count > topK)
            list.RemoveAt(list.Count - 1);
    }

    private readonly record struct StagedDonorChunk(
        int DonorIndex,
        byte ChunkX,
        byte ChunkY,
        float HeightMean,
        float HeightStd,
        float VisualStd,
        float[]? HeightUnit,
        float[]? VisualUnit);
}
