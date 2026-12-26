using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Loads accepted whole-tile donors plus all-or-nothing 4x4, 8x2, and 2x2 chunk patches
/// (and optional micro-relief detail grafting) from a donor match manifest for guided fusion.
/// </summary>
public static class DonorPatchGraftingService
{
    private const int ChunksPerAxis = TerrainVertexLattice.ChunksPerAxis;

    public static Dictionary<(int TileX, int TileY), GuidedDonorTile> LoadDonorTiles(
        DonorMatchManifest manifest,
        string fullPath,
        float minScore,
        float detailMinScore,
        float detailStrength,
        TextWriter logOut,
        TextWriter logErr,
        WdlSummary? targetWdl = null,
        float alpha053MinScore = WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        logOut ??= TextWriter.Null;
        logErr ??= TextWriter.Null;

        Dictionary<(int TileX, int TileY), float[,]?> targetWdl257Cache = new();
        float[,]? GetTargetWdl257((int TileX, int TileY) coord)
        {
            if (targetWdl is null) return null;
            if (targetWdl257Cache.TryGetValue(coord, out float[,]? cached)) return cached;
            float[,]? expanded = targetWdl.TryGetTile(coord.TileX, coord.TileY, out WdlTileSummary? tileSummary) && tileSummary is not null
                ? GuidedTerrainFusionService.ExpandWdlSummary(tileSummary)
                : null;
            targetWdl257Cache[coord] = expanded;
            return expanded;
        }

        bool enableDetailGrafting = detailStrength > 0f && detailMinScore < minScore;
        float detailBandSpan = MathF.Max(0.05f, minScore - detailMinScore);

        List<(TargetDonorMatchRow Row, DonorCandidateMatch Best)> wholeAccepted = manifest.Tiles
            .Select(row => (Row: row, Best: WholeTileDonorCopyPolicy.SelectWholeTileBest(row, minScore, alpha053MinScore)))
            .Where(x => x.Best is not null)
            .ToList()!;

        HashSet<(int TileX, int TileY)> wholeTileSet = wholeAccepted
            .Select(static x => (x.Row.TileX, x.Row.TileY))
            .ToHashSet();

        List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> patchAccepted = [];
        List<TargetDonorMatchRow> wholeDetailAccepted = [];
        List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> patchDetailAccepted = [];

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            if (wholeTileSet.Contains((row.TileX, row.TileY)))
                continue;

            if (enableDetailGrafting &&
                row.Best is not null &&
                row.Best.CombinedScore >= detailMinScore &&
                row.Best.CombinedScore < minScore)
            {
                wholeDetailAccepted.Add(row);
            }

            if (row.ChunkPatches is not { Count: > 0 })
                continue;

            foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
            {
                if (patch.Best is null || !IsSupportedPatch(patch))
                    continue;

                if (patch.Best.CombinedScore >= minScore)
                    patchAccepted.Add((row, patch));
                else if (enableDetailGrafting && patch.Best.CombinedScore >= detailMinScore)
                    patchDetailAccepted.Add((row, patch));
            }
        }

        Dictionary<(int TileX, int TileY), GuidedDonorTile> result = new(
            wholeAccepted.Count + patchAccepted.Count + wholeDetailAccepted.Count + patchDetailAccepted.Count);
        if (wholeAccepted.Count == 0 && patchAccepted.Count == 0 &&
            wholeDetailAccepted.Count == 0 && patchDetailAccepted.Count == 0)
        {
            logOut.WriteLine(
                $"Donor manifest '{fullPath}': 0 verbatim tile(s)/patch(es) (>= {minScore:F2}) and 0 micro-relief patch(es) ([{detailMinScore:F2}, {minScore:F2})).");
            return result;
        }

        HashSet<string> clientRoots = new(StringComparer.OrdinalIgnoreCase);
        foreach ((_, DonorCandidateMatch best) in wholeAccepted) clientRoots.Add(best.ClientRoot);
        foreach ((_, TargetChunkPatchMatchRow patch) in patchAccepted) clientRoots.Add(patch.Best!.ClientRoot);
        foreach (TargetDonorMatchRow row in wholeDetailAccepted) clientRoots.Add(row.Best!.ClientRoot);
        foreach ((_, TargetChunkPatchMatchRow patch) in patchDetailAccepted) clientRoots.Add(patch.Best!.ClientRoot);

        Dictionary<(int TileX, int TileY), GuidedDonorTileAccumulator> accumulators = new();
        HashSet<(int TileX, int TileY)> partialTileKeys = [];
        HashSet<(int TileX, int TileY)> detailTileKeys = [];
        GuidedDonorTileAccumulator GetOrCreateAccumulator((int TileX, int TileY) key)
        {
            if (!accumulators.TryGetValue(key, out GuidedDonorTileAccumulator? acc))
            {
                acc = new GuidedDonorTileAccumulator();
                accumulators[key] = acc;
            }
            return acc;
        }

        int wholeLoaded = 0, patchLoaded = 0, wholeDetailLoaded = 0, patchDetailLoaded = 0, failed = 0;
        int totalDonorItems = wholeAccepted.Count + patchAccepted.Count + wholeDetailAccepted.Count + patchDetailAccepted.Count;
        logOut.WriteLine(
            $"Loading {totalDonorItems} donor item(s) across {clientRoots.Count} client root(s) (whole={wholeAccepted.Count}, patch={patchAccepted.Count}, wholeDetail={wholeDetailAccepted.Count}, patchDetail={patchDetailAccepted.Count})...");

        foreach (string clientRoot in clientRoots.OrderBy(static c => c, StringComparer.OrdinalIgnoreCase))
        {
            List<(TargetDonorMatchRow Row, DonorCandidateMatch Best)> clientWhole = wholeAccepted
                .Where(x => string.Equals(x.Best.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase))
                .ToList();
            List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> clientPatches = patchAccepted
                .Where(x => string.Equals(x.Patch.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase))
                .ToList();
            List<TargetDonorMatchRow> clientWholeDetail = wholeDetailAccepted
                .Where(r => string.Equals(r.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase))
                .ToList();
            List<(TargetDonorMatchRow Row, TargetChunkPatchMatchRow Patch)> clientPatchDetail = patchDetailAccepted
                .Where(x => string.Equals(x.Patch.Best!.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase))
                .ToList();
            logOut.WriteLine(
                $"  Donor client '{Path.GetFileName(clientRoot.TrimEnd('\\', '/'))}': {clientWhole.Count + clientPatches.Count + clientWholeDetail.Count + clientPatchDetail.Count} item(s)...");

            if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            {
                int skipCount = clientWhole.Count + clientPatches.Count + clientWholeDetail.Count + clientPatchDetail.Count;
                logErr.WriteLine($"Warning: donor client root '{clientRoot}' does not exist; skipping {skipCount} donor item(s).");
                failed += skipCount;
                continue;
            }

            using ViewerClientSession session = new(clientRoot);

            foreach ((TargetDonorMatchRow row, DonorCandidateMatch best) in clientWhole)
            {
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? h257 = DonorClientIndex.LoadDonorHeight257(
                    session, best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY, transform);
                if (h257 is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor mesh {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY} from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                float zScale = row.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float patchWeight = float.IsFinite(best.CombinedScore) && best.CombinedScore > 0f ? best.CombinedScore : 1.0f;
                (int TileX, int TileY) wholeKey = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(wholeKey).AddVerbatimPatch(
                    h257, dstChunkX: 0, dstChunkY: 0, sizeChunks: ChunksPerAxis,
                    zScale: zScale, weight: patchWeight, targetWdl257: GetTargetWdl257(wholeKey)))
                {
                    wholeLoaded++;
                }
                else
                {
                    failed++;
                }
            }

            foreach ((TargetDonorMatchRow row, TargetChunkPatchMatchRow patch) in clientPatches)
            {
                DonorChunkCandidateMatch best = patch.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? sub = LoadPatch(session, best, transform);
                if (sub is null)
                {
                    failed++;
                    logErr.WriteLine(
                        $"Warning: failed to load donor chunk patch {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY}[{best.DonorChunkX},{best.DonorChunkY}] from '{clientRoot}' for target {row.TileX}_{row.TileY}.");
                    continue;
                }

                float zScale = patch.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float patchWeight = float.IsFinite(best.CombinedScore) && best.CombinedScore > 0f ? best.CombinedScore : 1.0f;
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                if (StampPatch(GetOrCreateAccumulator(key), sub, patch, zScale, patchWeight, GetTargetWdl257(key)))
                {
                    partialTileKeys.Add(key);
                    patchLoaded++;
                }
                else
                {
                    failed++;
                }
            }

            foreach (TargetDonorMatchRow row in clientWholeDetail)
            {
                DonorCandidateMatch best = row.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? h257 = DonorClientIndex.LoadDonorHeight257(
                    session, best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY, transform);
                if (h257 is null)
                {
                    failed++;
                    continue;
                }

                float zScale = row.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float confidenceWeight = GuidedDonorGeometryBuilder.ComputeDonorDetailConfidenceWeight(
                    best.CombinedScore, detailMinScore, detailBandSpan, detailStrength);
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                if (GetOrCreateAccumulator(key).AddDetailPatch(
                    h257, dstX0: 0, dstY0: 0, zScale: zScale, confidenceWeight: confidenceWeight, targetWdl257: GetTargetWdl257(key)))
                {
                    detailTileKeys.Add(key);
                    wholeDetailLoaded++;
                }
                else
                {
                    failed++;
                }
            }

            foreach ((TargetDonorMatchRow row, TargetChunkPatchMatchRow patch) in clientPatchDetail)
            {
                DonorChunkCandidateMatch best = patch.Best!;
                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                float[,]? sub = LoadPatch(session, best, transform);
                if (sub is null)
                {
                    failed++;
                    continue;
                }

                float zScale = patch.HasTargetWdl && float.IsFinite(best.ZScale) && best.ZScale is >= 0.5f and <= 2.0f ? best.ZScale : 1.0f;
                float confidenceWeight = GuidedDonorGeometryBuilder.ComputeDonorDetailConfidenceWeight(
                    best.CombinedScore, detailMinScore, detailBandSpan, detailStrength);
                (int TileX, int TileY) key = (row.TileX, row.TileY);
                int dstX0 = patch.TargetChunkX * 16;
                int dstY0 = patch.TargetChunkY * 16;
                if (StampDetailPatch(GetOrCreateAccumulator(key), sub, patch, dstX0, dstY0, zScale, confidenceWeight, GetTargetWdl257(key)))
                {
                    detailTileKeys.Add(key);
                    patchDetailLoaded++;
                }
                else
                {
                    failed++;
                }
            }
        }

        foreach (((int TileX, int TileY) key, GuidedDonorTileAccumulator acc) in accumulators)
        {
            if (acc.HasAnyData)
                result[key] = acc.Build();
        }

        logOut.WriteLine(
            $"Donor manifest '{fullPath}': verbatim={wholeLoaded}/{wholeAccepted.Count} whole + {patchLoaded}/{patchAccepted.Count} chunk patch(es) ({partialTileKeys.Count} partial tile(s), >= {minScore:F2}) | micro-relief={wholeDetailLoaded}/{wholeDetailAccepted.Count} whole + {patchDetailLoaded}/{patchDetailAccepted.Count} chunk patch(es) ({detailTileKeys.Count} tile(s), [{detailMinScore:F2}, {minScore:F2}), strength={detailStrength:F2}) | failed={failed}.");
        return result;
    }

    private static bool IsSupportedPatch(TargetChunkPatchMatchRow patch)
    {
        int width = patch.SizeChunks;
        int height = patch.HeightChunks > 0 ? patch.HeightChunks : patch.SizeChunks;
        if (patch.TargetChunkX < 0 || patch.TargetChunkY < 0 ||
            patch.TargetChunkX + width > ChunksPerAxis || patch.TargetChunkY + height > ChunksPerAxis)
            return false;
        if (width == DonorMatcherCommand.WidePatchWidth && height == DonorMatcherCommand.WidePatchHeight)
            return true;
        return width == height && width is DonorMatcherCommand.ChunkPatchSizeChunks or DonorMatcherCommand.FineChunkPatchSizeChunks;
    }

    private static float[,]? LoadPatch(
        ViewerClientSession session, DonorChunkCandidateMatch best, DonorDihedralTransform transform)
    {
        int width = best.SizeChunks;
        int height = best.HeightChunks > 0 ? best.HeightChunks : best.SizeChunks;
        if (width == DonorMatcherCommand.WidePatchWidth && height == DonorMatcherCommand.WidePatchHeight)
        {
            return ChunkPatchGeometry.LoadDonorChunkRect(
                session, best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY,
                best.DonorChunkX, best.DonorChunkY, width, height, transform);
        }

        float[,]? sub = DonorClientIndex.LoadDonorChunkPatch(
            session, best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY,
            best.DonorChunkX, best.DonorChunkY, width, transform);
        int expectedDim = (width * 16) + 1;
        return sub is not null && sub.GetLength(0) == expectedDim && sub.GetLength(1) == expectedDim ? sub : null;
    }

    private static bool StampPatch(
        GuidedDonorTileAccumulator acc,
        float[,] sub,
        TargetChunkPatchMatchRow patch,
        float zScale,
        float weight,
        float[,]? targetWdl257)
    {
        int width = patch.SizeChunks;
        int height = patch.HeightChunks > 0 ? patch.HeightChunks : patch.SizeChunks;
        if (width == height)
            return acc.AddVerbatimPatch(
                sub, patch.TargetChunkX, patch.TargetChunkY, width,
                zScale: zScale, weight: weight, targetWdl257: targetWdl257);

        // Rectangular 8x2 patches are stamped as 16 constituent 1x1 chunk patches.
        bool any = false;
        for (int sy = 0; sy < height; sy++)
        {
            for (int sx = 0; sx < width; sx++)
            {
                float[,] chunk = ExtractDenseChunk(sub, sx * 16, sy * 16);
                any |= acc.AddVerbatimPatch(
                    chunk, patch.TargetChunkX + sx, patch.TargetChunkY + sy, sizeChunks: 1,
                    zScale: zScale, weight: weight, targetWdl257: targetWdl257);
            }
        }
        return any;
    }

    private static bool StampDetailPatch(
        GuidedDonorTileAccumulator acc,
        float[,] sub,
        TargetChunkPatchMatchRow patch,
        int dstX0,
        int dstY0,
        float zScale,
        float confidenceWeight,
        float[,]? targetWdl257)
    {
        int width = patch.SizeChunks;
        int height = patch.HeightChunks > 0 ? patch.HeightChunks : patch.SizeChunks;
        if (width == height)
            return acc.AddDetailPatch(
                sub, dstX0, dstY0, zScale: zScale, confidenceWeight: confidenceWeight, targetWdl257: targetWdl257);

        bool any = false;
        for (int sy = 0; sy < height; sy++)
        {
            for (int sx = 0; sx < width; sx++)
            {
                float[,] chunk = ExtractDenseChunk(sub, sx * 16, sy * 16);
                any |= acc.AddDetailPatch(
                    chunk, dstX0 + (sx * 16), dstY0 + (sy * 16),
                    zScale: zScale, confidenceWeight: confidenceWeight, targetWdl257: targetWdl257);
            }
        }
        return any;
    }

    private static float[,] ExtractDenseChunk(float[,] src, int startX, int startY)
    {
        float[,] dst = new float[17, 17];
        for (int r = 0; r < 17; r++)
            for (int c = 0; c < 17; c++)
                dst[r, c] = src[startY + r, startX + c];
        return dst;
    }
}
