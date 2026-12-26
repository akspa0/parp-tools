using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Resolves accepted Alpha 0.5.3 whole-tile donor matches and overwrites fused tile heights
/// with verbatim donor 257x257 grids, shifting only the Z datum to the target WDL.
/// </summary>
public static class WholeTileDonorCopyService
{
    public static Dictionary<(int TileX, int TileY), DonorCandidateMatch> ResolveAcceptedCopies(
        DonorMatchManifest manifest,
        float alpha053MinScore = WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        Dictionary<(int TileX, int TileY), DonorCandidateMatch> copies = [];
        foreach (TargetDonorMatchRow row in manifest.Tiles
            .OrderBy(static r => r.TileY)
            .ThenBy(static r => r.TileX))
        {
            DonorCandidateMatch? best = WholeTileDonorCopyPolicy.ResolveWholeTileCandidate(row, alpha053MinScore);
            if (best is not null)
                copies[(row.TileX, row.TileY)] = best;
        }
        return copies;
    }

    public static Dictionary<(int TileX, int TileY), DonorCandidateMatch> ResolveAcceptedCopies(
        string manifestPath,
        float alpha053MinScore = WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore)
    {
        string fullPath = Path.GetFullPath(manifestPath);
        DonorMatchManifest manifest = JsonSerializer.Deserialize<DonorMatchManifest>(
            File.ReadAllText(fullPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidDataException($"Failed to parse donor manifest '{fullPath}'.");
        return ResolveAcceptedCopies(manifest, alpha053MinScore);
    }

    /// <summary>
    /// Computes the median Z offset <c>median(wdlOuter[r,c] - donorOuter[r,c])</c> over the
    /// 17x17 outer lattice so verbatim donor relief is preserved while its datum matches the WDL.
    /// </summary>
    public static float? ComputeWdlZOffset(WdlTileSummary wdlTile, float[,] donorH257)
    {
        ArgumentNullException.ThrowIfNull(wdlTile);
        ArgumentNullException.ThrowIfNull(donorH257);
        if (donorH257.GetLength(0) != 257 || donorH257.GetLength(1) != 257)
            throw new ArgumentException("Expected a 257x257 donor height grid.", nameof(donorH257));

        List<float> diffs = new(WdlTileSummary.OuterHeightCount);
        for (int r = 0; r < WdlTileSummary.OuterGridSize; r++)
        {
            for (int c = 0; c < WdlTileSummary.OuterGridSize; c++)
            {
                float donor = donorH257[r * 16, c * 16];
                if (!float.IsFinite(donor))
                    continue;
                diffs.Add(wdlTile.GetOuterHeight(c, r) - donor);
            }
        }

        if (diffs.Count == 0)
            return null;

        diffs.Sort();
        int mid = diffs.Count / 2;
        return (diffs.Count % 2) == 1
            ? diffs[mid]
            : 0.5f * (diffs[mid - 1] + diffs[mid]);
    }

    public static int ApplyVerbatimHeights(
        Dictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        IReadOnlyDictionary<(int TileX, int TileY), DonorCandidateMatch> copies,
        TextWriter logOut,
        TextWriter logErr,
        WdlSummary? wdl = null)
    {
        ArgumentNullException.ThrowIfNull(fusedTiles);
        ArgumentNullException.ThrowIfNull(copies);
        logOut ??= TextWriter.Null;
        logErr ??= TextWriter.Null;

        List<float> appliedDz = [];
        int replaced = 0;
        int failed = 0;
        foreach (IGrouping<string, KeyValuePair<(int TileX, int TileY), DonorCandidateMatch>> group in copies
            .GroupBy(static kv => kv.Value.ClientRoot, StringComparer.OrdinalIgnoreCase)
            .OrderBy(static g => g.Key, StringComparer.OrdinalIgnoreCase))
        {
            string clientRoot = group.Key;
            if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            {
                logErr.WriteLine($"Warning: donor client root '{clientRoot}' does not exist; skipping {group.Count()} verbatim whole-tile height copy(ies).");
                failed += group.Count();
                continue;
            }

            ViewerClientSession? session = null;
            try
            {
                session = new ViewerClientSession(clientRoot);
            }
            catch (Exception ex)
            {
                logErr.WriteLine($"Warning: failed to open donor client root '{clientRoot}': {ex.Message}");
                failed += group.Count();
                continue;
            }

            using (session)
            {
                foreach (KeyValuePair<(int TileX, int TileY), DonorCandidateMatch> entry in group
                    .OrderBy(static kv => kv.Key.TileY)
                    .ThenBy(static kv => kv.Key.TileX))
                {
                    (int TileX, int TileY) key = entry.Key;
                    if (!fusedTiles.ContainsKey(key))
                        continue;

                    DonorCandidateMatch best = entry.Value;
                    if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                        transform = DonorDihedralTransform.Identity;

                    float[,]? h257 = null;
                    try
                    {
                        h257 = DonorClientIndex.LoadDonorHeight257(
                            session, best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY, transform);
                    }
                    catch (Exception ex)
                    {
                        logErr.WriteLine($"Warning: failed to load donor height {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY} for target {key.TileX}_{key.TileY}: {ex.Message}");
                    }

                    if (h257 is null || h257.GetLength(0) != 257 || h257.GetLength(1) != 257)
                    {
                        failed++;
                        logErr.WriteLine($"Warning: failed to load donor height {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY} from '{clientRoot}' for target {key.TileX}_{key.TileY}.");
                        continue;
                    }

                    if (wdl is not null &&
                        wdl.TryGetTile(key.TileX, key.TileY, out WdlTileSummary? wdlTile) &&
                        wdlTile is not null &&
                        ComputeWdlZOffset(wdlTile, h257) is { } dz)
                    {
                        for (int y = 0; y < 257; y++)
                        {
                            for (int x = 0; x < 257; x++)
                            {
                                if (float.IsFinite(h257[y, x]))
                                    h257[y, x] += dz;
                            }
                        }

                        appliedDz.Add(dz);
                        logOut.WriteLine(
                            $"  Verbatim donor {key.TileX}_{key.TileY} <- {best.DonorMap}_{best.DonorTileX}_{best.DonorTileY}: WDL Z-align dz={dz:+0.000;-0.000;0.000} yd.");
                    }

                    fusedTiles[key] = fusedTiles[key] with
                    {
                        Height257 = h257,
                        Tier = GuidedTileTier.DonorAdt,
                        Anchored = true,
                    };
                    replaced++;
                }
            }
        }

        logOut.WriteLine($"Verbatim Alpha053 whole-tile donor height copies: replaced={replaced}/{copies.Count}, failed={failed}.");
        if (appliedDz.Count > 0)
        {
            float meanAbsDz = 0f;
            float maxAbsDz = 0f;
            foreach (float dz in appliedDz)
            {
                float absDz = MathF.Abs(dz);
                meanAbsDz += absDz;
                maxAbsDz = MathF.Max(maxAbsDz, absDz);
            }
            logOut.WriteLine(
                $"Verbatim WDL Z-alignment: tiles={appliedDz.Count}, mean|dz|={meanAbsDz / appliedDz.Count:F3} yd, max|dz|={maxAbsDz:F3} yd.");
        }
        return replaced;
    }

    /// <summary>
    /// Post-verbatim cross-tile height seam harmonization using the same shared-corner averaging,
    /// averaged seam profiles, and cosine-ramp border feathering as
    /// <see cref="MapBuilderCommand.HarmonizeCrossTileMccv"/>. Pins shared borders/corners to exact
    /// averaged values so adjacent tiles form one continuous terrain mesh, and returns the resulting
    /// max post-stitch seam error in yards.
    /// </summary>
    public static float HarmonizeCrossTileHeights(
        Dictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        int blendWidth = 4)
    {
        ArgumentNullException.ThrowIfNull(fusedTiles);
        if (fusedTiles.Count < 2)
            return MeasureMaxSeamError(fusedTiles);

        const int last = 256;
        int effectiveBlend = Math.Clamp(blendWidth, 1, 32);
        float[] ramp = new float[last + 1];
        for (int d = 0; d < effectiveBlend; d++)
            ramp[d] = 0.5f * (1f + MathF.Cos(MathF.PI * d / effectiveBlend));

        // 1. Resolve exact averaged shared corners across all touching tiles.
        Dictionary<(int Gx, int Gy), float> sharedCorners = new();
        HashSet<(int Gx, int Gy)> candidateCorners = [];
        foreach ((int tx, int ty) in fusedTiles.Keys)
        {
            candidateCorners.Add((tx, ty));
            candidateCorners.Add((tx + 1, ty));
            candidateCorners.Add((tx, ty + 1));
            candidateCorners.Add((tx + 1, ty + 1));
        }

        foreach ((int gx, int gy) in candidateCorners)
        {
            float sum = 0f;
            int cnt = 0;
            AccumCorner(fusedTiles, gx - 1, gy - 1, last, last, ref sum, ref cnt);
            AccumCorner(fusedTiles, gx, gy - 1, last, 0, ref sum, ref cnt);
            AccumCorner(fusedTiles, gx - 1, gy, 0, last, ref sum, ref cnt);
            AccumCorner(fusedTiles, gx, gy, 0, 0, ref sum, ref cnt);
            if (cnt >= 2)
                sharedCorners[(gx, gy)] = sum / cnt;
        }

        // 2. Build averaged vertical & horizontal seam target profiles.
        Dictionary<(int TileX, int TileY), float[]> verticalSeams = new();
        Dictionary<(int TileX, int TileY), float[]> horizontalSeams = new();
        foreach (((int tx, int ty), GuidedTileHeight tile) in fusedTiles)
        {
            float[,] h = tile.Height257;
            if (fusedTiles.TryGetValue((tx + 1, ty), out GuidedTileHeight? right))
            {
                float[] seam = new float[last + 1];
                seam[0] = sharedCorners[(tx + 1, ty)];
                seam[last] = sharedCorners[(tx + 1, ty + 1)];
                for (int y = 1; y < last; y++)
                    seam[y] = 0.5f * (h[y, last] + right.Height257[y, 0]);
                verticalSeams[(tx, ty)] = seam;
            }

            if (fusedTiles.TryGetValue((tx, ty + 1), out GuidedTileHeight? bottom))
            {
                float[] seam = new float[last + 1];
                seam[0] = sharedCorners[(tx, ty + 1)];
                seam[last] = sharedCorners[(tx + 1, ty + 1)];
                for (int x = 1; x < last; x++)
                    seam[x] = 0.5f * (h[last, x] + bottom.Height257[0, x]);
                horizontalSeams[(tx, ty)] = seam;
            }
        }

        // 3. Feather smoothly into each tile over blendWidth dense vertices & pin exact shared borders/corners.
        foreach (((int tx, int ty), GuidedTileHeight tile) in fusedTiles)
        {
            float[,] h = tile.Height257;
            bool hasL = verticalSeams.TryGetValue((tx - 1, ty), out float[]? lSeam);
            bool hasR = verticalSeams.TryGetValue((tx, ty), out float[]? rSeam);
            bool hasT = horizontalSeams.TryGetValue((tx, ty - 1), out float[]? tSeam);
            bool hasB = horizontalSeams.TryGetValue((tx, ty), out float[]? bSeam);
            if (!hasL && !hasR && !hasT && !hasB)
                continue;

            float[] dL = new float[last + 1], dR = new float[last + 1];
            float[] dT = new float[last + 1], dB = new float[last + 1];
            if (hasL) for (int y = 0; y <= last; y++) dL[y] = lSeam![y] - h[y, 0];
            if (hasR) for (int y = 0; y <= last; y++) dR[y] = rSeam![y] - h[y, last];
            if (hasT) for (int x = 0; x <= last; x++) dT[x] = tSeam![x] - h[0, x];
            if (hasB) for (int x = 0; x <= last; x++) dB[x] = bSeam![x] - h[last, x];

            for (int y = 0; y <= last; y++)
            {
                float wT = ramp[y], wB = ramp[last - y];
                for (int x = 0; x <= last; x++)
                {
                    float wL = ramp[x], wR = ramp[last - x];
                    if (wL == 0f && wR == 0f && wT == 0f && wB == 0f)
                        continue;
                    h[y, x] += (hasL ? wL * dL[y] : 0f)
                        + (hasR ? wR * dR[y] : 0f)
                        + (hasT ? wT * dT[x] : 0f)
                        + (hasB ? wB * dB[x] : 0f);
                }
            }

            if (hasL) for (int y = 0; y <= last; y++) h[y, 0] = lSeam![y];
            if (hasR) for (int y = 0; y <= last; y++) h[y, last] = rSeam![y];
            if (hasT) for (int x = 0; x <= last; x++) h[0, x] = tSeam![x];
            if (hasB) for (int x = 0; x <= last; x++) h[last, x] = bSeam![x];
            if (sharedCorners.TryGetValue((tx, ty), out float c00)) h[0, 0] = c00;
            if (sharedCorners.TryGetValue((tx + 1, ty), out float c10)) h[0, last] = c10;
            if (sharedCorners.TryGetValue((tx, ty + 1), out float c01)) h[last, 0] = c01;
            if (sharedCorners.TryGetValue((tx + 1, ty + 1), out float c11)) h[last, last] = c11;
        }

        return MeasureMaxSeamError(fusedTiles);
    }

    /// <summary>Maximum absolute height difference (yards) across all shared tile borders.</summary>
    public static float MeasureMaxSeamError(IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles)
    {
        ArgumentNullException.ThrowIfNull(fusedTiles);
        float maxErr = 0f;
        foreach (((int tx, int ty), GuidedTileHeight tile) in fusedTiles)
        {
            float[,] h = tile.Height257;
            if (fusedTiles.TryGetValue((tx + 1, ty), out GuidedTileHeight? right))
            {
                float[,] hr = right.Height257;
                for (int y = 0; y <= 256; y++)
                    maxErr = MathF.Max(maxErr, MathF.Abs(h[y, 256] - hr[y, 0]));
            }
            if (fusedTiles.TryGetValue((tx, ty + 1), out GuidedTileHeight? bottom))
            {
                float[,] hb = bottom.Height257;
                for (int x = 0; x <= 256; x++)
                    maxErr = MathF.Max(maxErr, MathF.Abs(h[256, x] - hb[0, x]));
            }
        }
        return maxErr;
    }

    private static void AccumCorner(
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> tiles,
        int tx, int ty, int localX, int localY, ref float sum, ref int count)
    {
        if (!tiles.TryGetValue((tx, ty), out GuidedTileHeight? tile)) return;
        float z = tile.Height257[localY, localX];
        if (!float.IsFinite(z)) return;
        sum += z;
        count++;
    }
}
