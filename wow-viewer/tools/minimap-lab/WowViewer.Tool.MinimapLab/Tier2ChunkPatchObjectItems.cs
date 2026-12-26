using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Builds the Tier 2 donor object transfer item list from both accepted whole-tile matches and
/// accepted chunk patches (4x4, 8x2, 2x2). Each target chunk is claimed by at most one item,
/// ordered by whole-tile priority and then descending patch <c>CombinedScore</c>, so overlapping
/// patches never duplicate donor placements.
/// </summary>
public static partial class MapObjectTransferService
{
    private static (List<Tier2TransferItem> Items, int PatchItemCount, int SkippedMirrored)
        BuildTier2TransferItems(
            DonorMatchManifest manifest,
            IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
            IReadOnlySet<(int TileX, int TileY)> ownTier1Coords,
            float donorObjectMinScore,
            float alpha053MinScore,
            bool preserveRealAdts)
    {
        List<Tier2TransferItem> items = [];
        HashSet<(int TileX, int TileY, int ChunkX, int ChunkY)> coveredChunks = [];
        int skippedMirrored = 0;
        int patchItemCount = 0;

        // Whole-tile matches take precedence and claim all 16 target chunks.
        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            (int TileX, int TileY) coord = (row.TileX, row.TileY);
            if (!fusedTiles.TryGetValue(coord, out GuidedTileHeight? targetTile))
                continue;

            DonorCandidateMatch? best = WholeTileDonorCopyPolicy.SelectWholeTileBest(row, donorObjectMinScore, alpha053MinScore);
            if (best is null) continue;
            bool isVerbatimCopy = WholeTileDonorCopyPolicy.IsVerbatimCopy(best);
            if (!isVerbatimCopy && (ownTier1Coords.Contains(coord) ||
                (preserveRealAdts && targetTile.Tier == GuidedTileTier.RealAdt)))
                continue;

            if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                transform = DonorDihedralTransform.Identity;

            if (!IsProperRigidRotation(transform))
            {
                skippedMirrored++;
                continue;
            }

            items.Add(new Tier2TransferItem(
                TargetTileX: row.TileX,
                TargetTileY: row.TileY,
                TargetChunkX: 0,
                TargetChunkY: 0,
                SizeChunks: ChunksPerAxis,
                HeightChunks: ChunksPerAxis,
                ClientRoot: best.ClientRoot,
                DonorMap: best.DonorMap,
                DonorFormat: best.DonorFormat,
                DonorTileX: best.DonorTileX,
                DonorTileY: best.DonorTileY,
                DonorChunkX: 0,
                DonorChunkY: 0,
                Transform: transform,
                VisualCorr: MathF.Max(best.MinimapCorr, best.AlbedoCorr),
                IsVerbatimCopy: isVerbatimCopy));

            for (int cy = 0; cy < ChunksPerAxis; cy++)
                for (int cx = 0; cx < ChunksPerAxis; cx++)
                    coveredChunks.Add((row.TileX, row.TileY, cx, cy));
        }

        // Accepted chunk patches supply objects for target tiles/chunks without a whole-tile match.
        List<(Tier2TransferItem Item, int Width, int Height, float CombinedScore)> patchCandidates = [];
        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            if (row.ChunkPatches is not { Count: > 0 })
                continue;

            (int TileX, int TileY) coord = (row.TileX, row.TileY);
            if (!fusedTiles.TryGetValue(coord, out GuidedTileHeight? targetTile))
                continue;
            if (ownTier1Coords.Contains(coord) ||
                (preserveRealAdts && targetTile.Tier == GuidedTileTier.RealAdt))
                continue;

            foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
            {
                DonorChunkCandidateMatch? best = patch.Best;
                if (best is null || best.CombinedScore < donorObjectMinScore)
                    continue;

                int width = patch.SizeChunks;
                int height = patch.HeightChunks > 0 ? patch.HeightChunks : patch.SizeChunks;
                if (!IsSupportedObjectPatch(width, height))
                    continue;
                int donorWidth = best.SizeChunks;
                int donorHeight = best.HeightChunks > 0 ? best.HeightChunks : best.SizeChunks;
                if (donorWidth != width || donorHeight != height)
                    continue;
                if (patch.TargetChunkX < 0 || patch.TargetChunkY < 0 ||
                    patch.TargetChunkX + width > ChunksPerAxis || patch.TargetChunkY + height > ChunksPerAxis)
                    continue;
                if (best.DonorChunkX < 0 || best.DonorChunkY < 0 ||
                    best.DonorChunkX + width > ChunksPerAxis || best.DonorChunkY + height > ChunksPerAxis)
                    continue;

                if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                if (!IsProperRigidRotation(transform))
                {
                    skippedMirrored++;
                    continue;
                }

                if (width != height && !ChunkPatchGeometry.IsAxisPreserving(transform))
                    continue;

                patchCandidates.Add((
                    new Tier2TransferItem(
                        TargetTileX: row.TileX,
                        TargetTileY: row.TileY,
                        TargetChunkX: patch.TargetChunkX,
                        TargetChunkY: patch.TargetChunkY,
                        SizeChunks: width,
                        HeightChunks: height,
                        ClientRoot: best.ClientRoot,
                        DonorMap: best.DonorMap,
                        DonorFormat: best.DonorFormat,
                        DonorTileX: best.DonorTileX,
                        DonorTileY: best.DonorTileY,
                        DonorChunkX: best.DonorChunkX,
                        DonorChunkY: best.DonorChunkY,
                        Transform: transform,
                        VisualCorr: MathF.Max(best.MinimapCorr, best.AlbedoCorr),
                        IsVerbatimCopy: false),
                    width,
                    height,
                    best.CombinedScore));
            }
        }

        foreach ((Tier2TransferItem item, int width, int height, float combinedScore) in patchCandidates
            .OrderByDescending(static c => c.CombinedScore)
            .ThenBy(static c => c.Item.TargetTileY)
            .ThenBy(static c => c.Item.TargetTileX)
            .ThenBy(static c => c.Item.TargetChunkY)
            .ThenBy(static c => c.Item.TargetChunkX)
            .ThenBy(static c => c.Item.DonorMap, StringComparer.OrdinalIgnoreCase)
            .ThenBy(static c => c.Item.DonorTileY)
            .ThenBy(static c => c.Item.DonorTileX)
            .ThenBy(static c => c.Item.Transform.ToString(), StringComparer.OrdinalIgnoreCase))
        {
            bool overlaps = false;
            for (int cy = 0; cy < height && !overlaps; cy++)
            {
                for (int cx = 0; cx < width; cx++)
                {
                    if (coveredChunks.Contains((item.TargetTileX, item.TargetTileY,
                            item.TargetChunkX + cx, item.TargetChunkY + cy)))
                    {
                        overlaps = true;
                        break;
                    }
                }
            }
            if (overlaps) continue;

            for (int cy = 0; cy < height; cy++)
                for (int cx = 0; cx < width; cx++)
                    coveredChunks.Add((item.TargetTileX, item.TargetTileY,
                        item.TargetChunkX + cx, item.TargetChunkY + cy));

            items.Add(item);
            patchItemCount++;
        }

        return (items, patchItemCount, skippedMirrored);
    }

    private static bool IsSupportedObjectPatch(int width, int height)
    {
        if (width == DonorMatcherCommand.WidePatchWidth && height == DonorMatcherCommand.WidePatchHeight)
            return true;
        return width == height && width is DonorMatcherCommand.ChunkPatchSizeChunks or DonorMatcherCommand.FineChunkPatchSizeChunks;
    }
}
