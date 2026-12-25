using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

namespace WowViewer.Tool.MinimapLab;

public sealed record CoreSetCurationOptions(
    IReadOnlyList<string> Roots,
    string OutputManifestPath,
    int BrushClusters = 144,
    int ObjectQuota = 144,
    int BiomeQuota = 144,
    float ValFraction = 0.12f,
    int BlockSize = 4,
    int Seed = 42,
    TileCurationOptions? Curation = null);

public sealed record CoreSetManifest(
    [property: JsonPropertyName("version")] int Version,
    [property: JsonPropertyName("seed")] int Seed,
    [property: JsonPropertyName("block_size")] int BlockSize,
    [property: JsonPropertyName("val_fraction")] float ValFraction,
    [property: JsonPropertyName("roots")] IReadOnlyList<string> Roots,
    [property: JsonPropertyName("stats")] CoreSetManifestStats Stats,
    [property: JsonPropertyName("train")] IReadOnlyList<CoreSetTileEntry> Train,
    [property: JsonPropertyName("val")] IReadOnlyList<CoreSetTileEntry> Val);

public sealed record CoreSetManifestStats(
    [property: JsonPropertyName("scanned_tiles")] int ScannedTiles,
    [property: JsonPropertyName("rejected_step_cliff")] int RejectedStepCliff,
    [property: JsonPropertyName("rejected_visual_or_flat")] int RejectedVisualOrFlat,
    [property: JsonPropertyName("rescued_compressed_rich")] int RescuedCompressedRich,
    [property: JsonPropertyName("deduplicated_cross_build")] int DeduplicatedCrossBuild,
    [property: JsonPropertyName("eligible_tiles")] int EligibleTiles,
    [property: JsonPropertyName("selected_total")] int SelectedTotal,
    [property: JsonPropertyName("selected_terrain_medoids")] int SelectedTerrainMedoids,
    [property: JsonPropertyName("selected_object_rich")] int SelectedObjectRich,
    [property: JsonPropertyName("selected_biome_edge")] int SelectedBiomeEdge,
    [property: JsonPropertyName("train_count")] int TrainCount,
    [property: JsonPropertyName("val_count")] int ValCount,
    [property: JsonPropertyName("brush_cluster_count")] int BrushClusterCount,
    [property: JsonPropertyName("brush_explained_variance_r2")] double BrushExplainedVarianceR2,
    [property: JsonPropertyName("tight_paste_cluster_count")] int TightPasteClusterCount);

public sealed record CoreSetTileEntry(
    [property: JsonPropertyName("tile_dir")] string TileDir,
    [property: JsonPropertyName("tile_id")] string TileId,
    [property: JsonPropertyName("map")] string Map,
    [property: JsonPropertyName("tile_x")] int TileX,
    [property: JsonPropertyName("tile_y")] int TileY,
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("brush_cluster_id")] int BrushClusterId,
    [property: JsonPropertyName("paste_group_id")] string PasteGroupId,
    [property: JsonPropertyName("spatial_block_id")] string SpatialBlockId,
    [property: JsonPropertyName("distinct_height_levels")] int DistinctHeightLevels,
    [property: JsonPropertyName("is_compressed_rich")] bool IsCompressedRich,
    [property: JsonPropertyName("object_fraction")] float ObjectFraction,
    [property: JsonPropertyName("water_fraction")] float WaterFraction,
    [property: JsonPropertyName("height_range")] float HeightRange);

/// <summary>
/// Deterministic multi-era factor-pack core-set curator: quality-gates tiles (step-cliff rejection,
/// compressed-rich rescue, visual ocean/void checks), deduplicates identical cross-build (map, x, y)
/// copies, clusters D4-invariant terrain brush archetypes (k-means++ medoids), selects stratified
/// object-rich and biome-edge prototypes, and writes a leak-free coreset-manifest.json.
/// </summary>
public static class CoreSetCuratorService
{
    public const int BrushDescriptorDimensions = 32;
    private const int DedupThumbSize = 16;
    private const int PasteThumbSize = 8;
    private const float CrossBuildHeightCorrThreshold = 0.96f;
    private const float CrossBuildRgbL1Threshold = 0.08f;
    private const float TightPasteMaxMeanDistance = 0.35f;
    private const float ObjectRichPrimaryMinFraction = 0.03f;
    private const int MaxLloydIterations = 25;

    private static readonly JsonSerializerOptions ManifestJsonOptions = new() { WriteIndented = true };

    private enum ScanOutcome { Accepted, RejectedStepCliff, RejectedVisualOrFlat }
    private sealed record CandidatePath(int RootIndex, string TileDir, string MetaPath);
    private sealed record ScanSlot(ScanOutcome Outcome, EvaluatedTile? Tile);

    private sealed class EvaluatedTile
    {
        public int RootIndex; public string TileDir = ""; public string Map = ""; public int TileX, TileY;
        public float HeightRange, ObjectFraction, ObjectComponentDensity, ObjectSpatialSpread;
        public float WaterFraction, WaterEdgeDensity, SteepSlopeP95;
        public float RMean, GMean, BMean, RStd, GStd, BStd;
        public int DistinctHeightLevels, BrushClusterId; public bool IsCompressedRich;
        public float[] BrushDescriptor = [], NormHeightThumb16 = [], RgbThumb16 = [];
        public string PasteGroupId = "";
    }

    public static CoreSetManifest Curate(CoreSetCurationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Roots is null || options.Roots.Count == 0)
            throw new ArgumentException("At least one factor-pack root directory is required.", nameof(options));
        if (string.IsNullOrWhiteSpace(options.OutputManifestPath))
            throw new ArgumentException("OutputManifestPath is required.", nameof(options));
        if (options.BrushClusters < 0 || options.ObjectQuota < 0 || options.BiomeQuota < 0 || options.BlockSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "Quotas must be >= 0 and BlockSize >= 1.");
        if (!float.IsFinite(options.ValFraction) || options.ValFraction < 0f || options.ValFraction > 0.5f)
            throw new ArgumentOutOfRangeException(nameof(options), "ValFraction must be in [0.0, 0.5].");

        TileCurationOptions curationOptions = options.Curation ?? TileCurationOptions.Default;
        string[] normalizedRoots = options.Roots.Select(Path.GetFullPath).ToArray();
        List<CandidatePath> candidates = DiscoverCandidates(normalizedRoots);
        int scannedTiles = candidates.Count;

        ScanSlot[] slots = new ScanSlot[scannedTiles];
        Parallel.For(0, scannedTiles, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
            i => slots[i] = EvaluateCandidateTile(candidates[i], curationOptions));

        int rejectedStepCliff = 0, rejectedVisualOrFlat = 0, rescuedCompressedRich = 0;
        List<EvaluatedTile> qualityPassed = new(scannedTiles);
        foreach (ScanSlot slot in slots)
        {
            if (slot.Outcome == ScanOutcome.Accepted && slot.Tile is not null)
            {
                qualityPassed.Add(slot.Tile);
                if (slot.Tile.IsCompressedRich) rescuedCompressedRich++;
            }
            else if (slot.Outcome == ScanOutcome.RejectedStepCliff) rejectedStepCliff++;
            else rejectedVisualOrFlat++;
        }

        List<EvaluatedTile> eligible = DeduplicateCrossBuild(qualityPassed, out int deduplicatedCrossBuild);

        bool[] selectedMask = new bool[eligible.Count];
        List<(int Idx, string Role)> selected = [];
        int brushClusterCount = 0, tightPasteClusterCount = 0;
        int selectedTerrainMedoids = 0, selectedObjectRich = 0, selectedBiomeEdge = 0;
        double brushR2 = 0.0;

        void AddBucket(IEnumerable<int> indices, string role, ref int counter)
        {
            foreach (int idx in indices)
                if (!selectedMask[idx]) { selectedMask[idx] = true; selected.Add((idx, role)); counter++; }
        }

        if (eligible.Count > 0)
        {
            float[][] stdBrush = StandardizeVectors(eligible.Select(static t => t.BrushDescriptor).ToArray());
            int k = Math.Min(options.BrushClusters, eligible.Count);
            if (k > 0)
                AddBucket(ClusterAndSelectBrushMedoids(eligible, stdBrush, k, options.Seed,
                    out brushClusterCount, out brushR2, out tightPasteClusterCount), "terrain_medoid", ref selectedTerrainMedoids);
            if (options.ObjectQuota > 0)
                AddBucket(SelectObjectRichBucket(eligible, selectedMask, options.ObjectQuota), "object_rich", ref selectedObjectRich);
            if (options.BiomeQuota > 0)
                AddBucket(SelectBiomeEdgeBucket(eligible, selectedMask, options.BiomeQuota), "biome_edge", ref selectedBiomeEdge);
        }

        CoreSetTileEntry[] entries = new CoreSetTileEntry[selected.Count];
        for (int i = 0; i < selected.Count; i++)
        {
            EvaluatedTile t = eligible[selected[i].Idx];
            entries[i] = new CoreSetTileEntry(
                t.TileDir, $"{t.Map}/{t.TileX}_{t.TileY}", t.Map, t.TileX, t.TileY,
                selected[i].Role, t.BrushClusterId, t.PasteGroupId,
                ComputeSpatialBlockId(t.Map, t.TileX, t.TileY, options.BlockSize),
                t.DistinctHeightLevels, t.IsCompressedRich, t.ObjectFraction, t.WaterFraction, t.HeightRange);
        }

        PartitionLeakFree(entries, options.ValFraction, options.Seed, out List<CoreSetTileEntry> train, out List<CoreSetTileEntry> val);

        CoreSetManifest manifest = new(
            1, options.Seed, options.BlockSize, options.ValFraction, normalizedRoots,
            new CoreSetManifestStats(
                scannedTiles, rejectedStepCliff, rejectedVisualOrFlat, rescuedCompressedRich,
                deduplicatedCrossBuild, eligible.Count, entries.Length,
                selectedTerrainMedoids, selectedObjectRich, selectedBiomeEdge,
                train.Count, val.Count, brushClusterCount, brushR2, tightPasteClusterCount),
            train, val);

        WriteManifestAtomic(options.OutputManifestPath, manifest);
        return manifest;
    }

    /// <summary>
    /// Computes the strictly D4-invariant 32-dim terrain brush descriptor and canonical D4-minimal
    /// <c>paste_group_id</c> hash for a tile heightmap (normally 257x257).
    /// </summary>
    public static void ComputeTerrainBrushFeatures(
        float[,] heights,
        out float[] descriptor32,
        out string pasteGroupId,
        out float steepSlopeP95,
        out float[] normHeightThumb16)
    {
        ArgumentNullException.ThrowIfNull(heights);
        int h = heights.GetLength(0), w = heights.GetLength(1);
        if (h < 17 || w < 17)
            throw new ArgumentException($"Height grid must be at least 17x17, got {h}x{w}.", nameof(heights));

        bool isFull257 = h >= 257 && w >= 257;
        int outerN = isFull257 ? 129 : Math.Min(h, w), cellN = outerN - 1;
        float[,] outerRaw = new float[outerN, outerN];
        double sum = 0, sumSq = 0;
        for (int r = 0; r < outerN; r++)
            for (int c = 0; c < outerN; c++)
            {
                float v = heights[isFull257 ? r * 2 : r, isFull257 ? c * 2 : c];
                if (!float.IsFinite(v)) v = 0f;
                outerRaw[r, c] = v; sum += v;
            }

        double mean = sum / (outerN * (double)outerN);
        for (int r = 0; r < outerN; r++)
            for (int c = 0; c < outerN; c++) { double d = outerRaw[r, c] - mean; sumSq += d * d; }

        float invNormScale = 1f / MathF.Max((float)Math.Sqrt(sumSq / (outerN * (double)outerN)), 0.25f);
        float[,] outerNorm = new float[outerN, outerN];
        double center = (outerN - 1) * 0.5, sumUZ = 0, sumVZ = 0, sumU2 = 0, sumV2 = 0, sumZ = 0;
        for (int r = 0; r < outerN; r++)
        {
            double v = r - center;
            for (int c = 0; c < outerN; c++)
            {
                double u = c - center;
                float z = (float)((outerRaw[r, c] - mean) * invNormScale);
                outerNorm[r, c] = z; sumZ += z; sumUZ += u * z; sumVZ += v * z; sumU2 += u * u; sumV2 += v * v;
            }
        }

        double planeC = sumZ / (outerN * (double)outerN);
        double planeA = sumU2 > 1e-12 ? sumUZ / sumU2 : 0.0, planeB = sumV2 > 1e-12 ? sumVZ / sumV2 : 0.0;
        float tiltMag = MathF.Log(1f + (64f * (float)Math.Sqrt((planeA * planeA) + (planeB * planeB))));

        float[,] zDet = new float[outerN, outerN];
        float[] zFlat = new float[outerN * outerN];
        int fi = 0;
        for (int r = 0; r < outerN; r++)
            for (int c = 0; c < outerN; c++)
                zFlat[fi++] = zDet[r, c] = (float)(outerNorm[r, c] - (planeA * (c - center) + planeB * (r - center) + planeC));

        float heightSkew = ComputeSkewness(zFlat);
        Array.Sort(zFlat);

        float[] g1 = ComputeSymmetricGradientMagnitudes(zDet, 1, out float g1Mean);
        Array.Sort(g1);
        float highReliefThresh = MathF.Max(0.10f, 2.0f * g1Mean);
        int highReliefCount = 0;
        for (int i = 0; i < g1.Length; i++) if (g1[i] > highReliefThresh) highReliefCount++;
        float highReliefFrac = g1.Length > 0 ? highReliefCount / (float)g1.Length : 0f;

        float[] rawG1 = ComputeSymmetricGradientMagnitudes(outerRaw, 1, out _);
        Array.Sort(rawG1);
        steepSlopeP95 = QuantileSorted(rawG1, 0.95f);

        (float g2P50, float g2P90) = ComputeGradientP50P90(zDet, 2);
        (float g4P50, float g4P90) = ComputeGradientP50P90(zDet, 4);
        (float g8P50, float g8P90) = ComputeGradientP50P90(zDet, 8);

        int lapSide = Math.Max(0, outerN - 2);
        float[] lapSigned = new float[lapSide * lapSide], lapAbs = new float[lapSide * lapSide];
        int li = 0;
        for (int r = 1; r < outerN - 1; r++)
            for (int c = 1; c < outerN - 1; c++)
            {
                float lap = (zDet[r - 1, c] + zDet[r + 1, c] + zDet[r, c - 1] + zDet[r, c + 1]) - (4f * zDet[r, c]);
                lapSigned[li] = lap; lapAbs[li++] = MathF.Abs(lap);
            }
        float lapSkew = ComputeSkewness(lapSigned);
        Array.Sort(lapSigned); Array.Sort(lapAbs);

        float innerMean = 0f, innerP90 = 0f, innerRms = 0f;
        if (isFull257)
        {
            float[] dev = new float[128 * 128]; double dSum = 0, dSq = 0; int di = 0;
            for (int r = 0; r < 128; r++)
                for (int c = 0; c < 128; c++)
                {
                    float hi = heights[(r * 2) + 1, (c * 2) + 1];
                    if (!float.IsFinite(hi)) hi = (float)mean;
                    float avg4 = 0.25f * (outerNorm[r, c] + outerNorm[r, c + 1] + outerNorm[r + 1, c] + outerNorm[r + 1, c + 1]);
                    float d = MathF.Abs((float)((hi - mean) * invNormScale) - avg4);
                    dev[di++] = d; dSum += d; dSq += (double)d * d;
                }
            Array.Sort(dev);
            innerMean = (float)(dSum / dev.Length); innerP90 = QuantileSorted(dev, 0.90f); innerRms = (float)Math.Sqrt(dSq / dev.Length);
        }

        float[,] cellDet = BuildCellCentered128(zDet, cellN);
        float[,] b2 = Downsample2x2(cellDet), b4 = Downsample2x2(b2), b8 = Downsample2x2(b4), b16 = Downsample2x2(b8);

        descriptor32 =
        [
            Sanitize(QuantileSorted(g1, 0.25f)), Sanitize(QuantileSorted(g1, 0.50f)),
            Sanitize(QuantileSorted(g1, 0.75f)), Sanitize(QuantileSorted(g1, 0.90f)), Sanitize(QuantileSorted(g1, 0.95f)),
            Sanitize(g2P50), Sanitize(g2P90), Sanitize(g4P50), Sanitize(g4P90), Sanitize(g8P50), Sanitize(g8P90),
            Sanitize(QuantileSorted(lapAbs, 0.50f)), Sanitize(QuantileSorted(lapAbs, 0.90f)),
            Sanitize(QuantileSorted(lapSigned, 0.10f)), Sanitize(QuantileSorted(lapSigned, 0.90f)), Sanitize(lapSkew),
            Sanitize(innerMean), Sanitize(innerP90), Sanitize(innerRms),
            Sanitize(ComputeBandpassRms(cellDet, b2)), Sanitize(ComputeBandpassRms(b2, b4)),
            Sanitize(ComputeBandpassRms(b4, b8)), Sanitize(ComputeBandpassRms(b8, b16)), Sanitize(ComputeGridRms(b16)),
            Sanitize(QuantileSorted(zFlat, 0.10f)), Sanitize(QuantileSorted(zFlat, 0.25f)),
            Sanitize(QuantileSorted(zFlat, 0.50f)), Sanitize(QuantileSorted(zFlat, 0.75f)), Sanitize(QuantileSorted(zFlat, 0.90f)),
            Sanitize(highReliefFrac), Sanitize(heightSkew), Sanitize(tiltMag),
        ];

        float[,] raw16 = Downsample2x2(Downsample2x2(Downsample2x2(BuildCellCentered128(outerRaw, cellN))));
        normHeightThumb16 = NormalizeFlatUnitVector(raw16);
        pasteGroupId = ComputeCanonicalD4PasteGroupId(Downsample2x2(raw16));
    }

    public static float ComputeMaxD4Correlation(float[] unitThumbA, float[] unitThumbB, int side)
    {
        if (unitThumbA.Length != side * side || unitThumbB.Length != side * side) return 0f;
        float best = -1f;
        for (int t = 0; t < 8; t++)
        {
            double dot = 0;
            for (int r = 0; r < side; r++)
                for (int c = 0; c < side; c++)
                {
                    (int tr, int tc) = ApplyD4(r, c, side, t);
                    dot += (double)unitThumbA[(tr * side) + tc] * unitThumbB[(r * side) + c];
                }
            if ((float)dot > best) best = (float)dot;
        }
        return best;
    }

    public static string ComputeSpatialBlockId(string map, int tileX, int tileY, int blockSize) =>
        $"{map.Trim().ToLowerInvariant()}:{FloorDiv(tileX, blockSize)}_{FloorDiv(tileY, blockSize)}";

    private static List<CandidatePath> DiscoverCandidates(string[] normalizedRoots)
    {
        List<CandidatePath> candidates = [];
        for (int rootIdx = 0; rootIdx < normalizedRoots.Length; rootIdx++)
        {
            if (!Directory.Exists(normalizedRoots[rootIdx])) continue;
            foreach (string metaPath in Directory.EnumerateFiles(normalizedRoots[rootIdx], "meta.json", SearchOption.AllDirectories)
                .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
                if (Path.GetDirectoryName(metaPath) is { Length: > 0 } tileDir)
                    candidates.Add(new CandidatePath(rootIdx, Path.GetFullPath(tileDir), metaPath));
        }
        return candidates;
    }

    private static ScanSlot EvaluateCandidateTile(CandidatePath candidate, TileCurationOptions curationOptions)
    {
        string heightPath = Path.Combine(candidate.TileDir, "h_mcvt.npy");
        string realPath = Path.Combine(candidate.TileDir, "i_real.png");
        if (!File.Exists(heightPath) || !File.Exists(realPath))
            return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null);

        string map; int tileX; int tileY;
        float[,] heights;
        try
        {
            (map, tileX, tileY) = ReadTileIdentity(candidate.MetaPath, candidate.TileDir);
            heights = NpyReader.Read2DFloat32(heightPath);
        }
        catch { return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null); }

        if (heights.GetLength(0) < 17 || heights.GetLength(1) < 17)
            return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null);

        TileCurationEvaluator.AnalyzeHeightLevelsInternal(heights, curationOptions,
            out float heightRange, out _, out float flatChunkFraction, out int distinctLevels,
            out _, out bool isStepCliff, out bool isCompressedRich);

        if (isStepCliff)
            return new ScanSlot(ScanOutcome.RejectedStepCliff, null);
        if (heightRange < curationOptions.CompressedRichMinRange ||
            (heightRange < curationOptions.MinHeightRange && !isCompressedRich) ||
            flatChunkFraction >= curationOptions.MaxFlatChunkFraction)
            return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null);

        float rMean, gMean, bMean, rStd, gStd, bStd;
        float[] rgbThumb16;
        try
        {
            using Image<Rgba32> realImg = Image.Load<Rgba32>(realPath);
            if (!AnalyzeRealMinimap(realImg, out rMean, out gMean, out bMean, out rStd, out gStd, out bStd, out rgbThumb16))
                return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null);
        }
        catch { return new ScanSlot(ScanOutcome.RejectedVisualOrFlat, null); }

        float objFraction = 0f, objCcDensity = 0f, objSpread = 0f;
        string objPath = Path.Combine(candidate.TileDir, "m_obj.png");
        if (File.Exists(objPath))
        {
            try { using Image<Rgba32> objImg = Image.Load<Rgba32>(objPath); AnalyzeObjectMask(objImg, out objFraction, out objCcDensity, out objSpread); }
            catch { /* optional mask */ }
        }

        float waterFraction = 0f, waterEdgeDensity = 0f;
        string waterPath = Path.Combine(candidate.TileDir, "m_water.png");
        if (File.Exists(waterPath))
        {
            try { using Image<Rgba32> waterImg = Image.Load<Rgba32>(waterPath); AnalyzeWaterMask(waterImg, out waterFraction, out waterEdgeDensity); }
            catch { /* optional mask */ }
        }

        ComputeTerrainBrushFeatures(heights, out float[] brushDescriptor, out string pasteGroupId, out float steepSlopeP95, out float[] normHeightThumb16);

        return new ScanSlot(ScanOutcome.Accepted, new EvaluatedTile
        {
            RootIndex = candidate.RootIndex, TileDir = candidate.TileDir, Map = map, TileX = tileX, TileY = tileY,
            HeightRange = heightRange, DistinctHeightLevels = distinctLevels, IsCompressedRich = isCompressedRich,
            ObjectFraction = objFraction, ObjectComponentDensity = objCcDensity, ObjectSpatialSpread = objSpread,
            WaterFraction = waterFraction, WaterEdgeDensity = waterEdgeDensity, SteepSlopeP95 = steepSlopeP95,
            RMean = rMean, GMean = gMean, BMean = bMean, RStd = rStd, GStd = gStd, BStd = bStd,
            BrushDescriptor = brushDescriptor, PasteGroupId = pasteGroupId,
            NormHeightThumb16 = normHeightThumb16, RgbThumb16 = rgbThumb16,
        });
    }

    private static (string Map, int TileX, int TileY) ReadTileIdentity(string metaPath, string tileDir)
    {
        using FileStream fs = File.OpenRead(metaPath);
        using JsonDocument doc = JsonDocument.Parse(fs);
        JsonElement root = doc.RootElement;
        string? map = root.TryGetProperty("map", out JsonElement mapEl) && mapEl.ValueKind == JsonValueKind.String ? mapEl.GetString() : null;
        int tx = 0, ty = 0;
        bool hasCoords = root.TryGetProperty("tile_x", out JsonElement xEl) && xEl.TryGetInt32(out tx) &&
                         root.TryGetProperty("tile_y", out JsonElement yEl) && yEl.TryGetInt32(out ty);
        if (!hasCoords)
        {
            string[] parts = Path.GetFileName(tileDir).Split('_');
            if (parts.Length < 2 ||
                !int.TryParse(parts[^2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tx) ||
                !int.TryParse(parts[^1], NumberStyles.Integer, CultureInfo.InvariantCulture, out ty))
                throw new InvalidDataException($"Missing tile_x/tile_y in '{metaPath}'.");
        }
        return ((string.IsNullOrWhiteSpace(map) ? Directory.GetParent(tileDir)?.Name ?? "unknown" : map).Trim(), tx, ty);
    }

    private static bool AnalyzeRealMinimap(
        Image<Rgba32> img,
        out float rMean, out float gMean, out float bMean,
        out float rStd, out float gStd, out float bStd,
        out float[] rgbThumb16)
    {
        int w = img.Width, h = img.Height;
        rgbThumb16 = new float[DedupThumbSize * DedupThumbSize * 3];
        if (w <= 0 || h <= 0) { rMean = gMean = bMean = rStd = gStd = bStd = 0f; return false; }

        double sR = 0, sG = 0, sB = 0, qR = 0, qG = 0, qB = 0;
        int oceanBlue = 0, nearBlack = 0, nearWhite = 0, total = w * h;
        double[] binR = new double[DedupThumbSize * DedupThumbSize];
        double[] binG = new double[DedupThumbSize * DedupThumbSize];
        double[] binB = new double[DedupThumbSize * DedupThumbSize];
        int[] binN = new int[DedupThumbSize * DedupThumbSize];

        const float inv255 = 1f / 255f;
        for (int y = 0; y < h; y++)
        {
            int by = (y * DedupThumbSize) / h;
            for (int x = 0; x < w; x++)
            {
                Rgba32 px = img[x, y];
                float r = px.R * inv255, g = px.G * inv255, b = px.B * inv255;
                sR += r; sG += g; sB += b; qR += r * r; qG += g * g; qB += b * b;
                if (b > r + 0.06f && b > g + 0.02f && r < 0.22f) oceanBlue++;
                if (r < 0.04f && g < 0.04f && b < 0.04f) nearBlack++;
                if (r > 0.96f && g > 0.96f && b > 0.96f) nearWhite++;

                int bi = (by * DedupThumbSize) + ((x * DedupThumbSize) / w);
                binR[bi] += r; binG[bi] += g; binB[bi] += b; binN[bi]++;
            }
        }

        double mr = sR / total, mg = sG / total, mb = sB / total;
        double vr = Math.Max(0.0, (qR / total) - (mr * mr));
        double vg = Math.Max(0.0, (qG / total) - (mg * mg));
        double vb = Math.Max(0.0, (qB / total) - (mb * mb));
        rMean = (float)mr; gMean = (float)mg; bMean = (float)mb;
        rStd = (float)Math.Sqrt(vr); gStd = (float)Math.Sqrt(vg); bStd = (float)Math.Sqrt(vb);

        for (int i = 0; i < DedupThumbSize * DedupThumbSize; i++)
        {
            int c = Math.Max(1, binN[i]);
            rgbThumb16[(i * 3) + 0] = (float)(binR[i] / c);
            rgbThumb16[(i * 3) + 1] = (float)(binG[i] / c);
            rgbThumb16[(i * 3) + 2] = (float)(binB[i] / c);
        }

        double rgbStd = Math.Sqrt((vr + vg + vb) / 3.0);
        return rgbStd >= 0.015 &&
               (oceanBlue / (double)total) <= 0.95 &&
               (nearBlack / (double)total) <= 0.92 &&
               (nearWhite / (double)total) <= 0.92;
    }

    private static void AnalyzeObjectMask(Image<Rgba32> img, out float objectFraction, out float componentDensity, out float spatialSpread)
    {
        int w = img.Width, h = img.Height;
        if (w <= 0 || h <= 0) { objectFraction = componentDensity = spatialSpread = 0f; return; }

        const int gridN = 64;
        bool[] grid = new bool[gridN * gridN];
        int active = 0;
        double sx = 0, sy = 0, qx = 0, qy = 0;
        for (int y = 0; y < h; y++)
        {
            double ny = (y + 0.5) / h;
            int gy = (y * gridN) / h;
            for (int x = 0; x < w; x++)
            {
                if (img[x, y].R >= 64)
                {
                    active++;
                    double nx = (x + 0.5) / w;
                    sx += nx; sy += ny; qx += nx * nx; qy += ny * ny;
                    grid[(gy * gridN) + ((x * gridN) / w)] = true;
                }
            }
        }

        objectFraction = active / (float)(w * h);
        if (active == 0) { componentDensity = spatialSpread = 0f; return; }

        double mx = sx / active, my = sy / active;
        spatialSpread = (float)Math.Sqrt(Math.Max(0.0, (qx / active) - (mx * mx)) + Math.Max(0.0, (qy / active) - (my * my)));

        bool[] visited = new bool[gridN * gridN];
        Queue<int> q = new();
        int components = 0;
        for (int i = 0; i < grid.Length; i++)
        {
            if (!grid[i] || visited[i]) continue;
            components++;
            visited[i] = true;
            q.Enqueue(i);
            while (q.Count > 0)
            {
                int cur = q.Dequeue(), cy = cur / gridN, cx = cur - (cy * gridN);
                if (cx > 0 && grid[cur - 1] && !visited[cur - 1]) { visited[cur - 1] = true; q.Enqueue(cur - 1); }
                if (cx + 1 < gridN && grid[cur + 1] && !visited[cur + 1]) { visited[cur + 1] = true; q.Enqueue(cur + 1); }
                if (cy > 0 && grid[cur - gridN] && !visited[cur - gridN]) { visited[cur - gridN] = true; q.Enqueue(cur - gridN); }
                if (cy + 1 < gridN && grid[cur + gridN] && !visited[cur + gridN]) { visited[cur + gridN] = true; q.Enqueue(cur + gridN); }
            }
        }
        componentDensity = MathF.Log(1f + components);
    }

    private static void AnalyzeWaterMask(Image<Rgba32> img, out float waterFraction, out float waterEdgeDensity)
    {
        int w = img.Width, h = img.Height;
        if (w <= 0 || h <= 0) { waterFraction = waterEdgeDensity = 0f; return; }

        bool[] wet = new bool[w * h];
        int wetCount = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (img[x, y].R >= 64) { wet[(y * w) + x] = true; wetCount++; }

        waterFraction = wetCount / (float)(w * h);
        if (wetCount == 0 || wetCount == w * h) { waterEdgeDensity = 0f; return; }

        int edge = 0;
        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            for (int x = 0; x < w; x++)
            {
                bool cur = wet[row + x];
                if ((x + 1 < w && wet[row + x + 1] != cur) || (y + 1 < h && wet[row + w + x] != cur)) edge++;
            }
        }
        waterEdgeDensity = edge / (float)(w * h);
    }

    private static List<EvaluatedTile> DeduplicateCrossBuild(List<EvaluatedTile> qualityPassed, out int deduplicatedCount)
    {
        deduplicatedCount = 0;
        Dictionary<(string, int, int), List<EvaluatedTile>> groups = [];
        List<(string, int, int)> keyOrder = [];
        foreach (EvaluatedTile tile in qualityPassed)
        {
            var key = (tile.Map.ToLowerInvariant(), tile.TileX, tile.TileY);
            if (!groups.TryGetValue(key, out List<EvaluatedTile>? list))
            {
                list = [];
                groups[key] = list;
                keyOrder.Add(key);
            }
            list.Add(tile);
        }

        List<EvaluatedTile> eligible = new(qualityPassed.Count);
        foreach (var key in keyOrder)
        {
            List<EvaluatedTile> group = groups[key];
            group.Sort(static (a, b) =>
            {
                int cmp = a.RootIndex.CompareTo(b.RootIndex);
                return cmp != 0 ? cmp : StringComparer.OrdinalIgnoreCase.Compare(a.TileDir, b.TileDir);
            });

            List<EvaluatedTile> kept = new(group.Count) { group[0] };
            for (int i = 1; i < group.Count; i++)
            {
                EvaluatedTile cand = group[i];
                bool dup = false;
                for (int k = 0; k < kept.Count; k++)
                {
                    float corr = ComputeMaxD4Correlation(cand.NormHeightThumb16, kept[k].NormHeightThumb16, DedupThumbSize);
                    float rgbL1 = ComputeMeanAbsDiff(cand.RgbThumb16, kept[k].RgbThumb16);
                    if (corr >= CrossBuildHeightCorrThreshold && rgbL1 <= CrossBuildRgbL1Threshold) { dup = true; break; }
                }
                if (dup) deduplicatedCount++; else kept.Add(cand);
            }
            eligible.AddRange(kept);
        }
        return eligible;
    }

    private static IReadOnlyList<int> ClusterAndSelectBrushMedoids(
        List<EvaluatedTile> eligible,
        float[][] zVectors,
        int k,
        int seed,
        out int clusterCount,
        out double explainedVarianceR2,
        out int tightPasteClusterCount)
    {
        int n = eligible.Count, dim = zVectors[0].Length;
        k = Math.Clamp(k, 1, n);
        Random rng = new(seed);

        float[][] centroids = new float[k][];
        bool[] chosen = new bool[n];
        double[] minDistSq = new double[n];
        Array.Fill(minDistSq, double.PositiveInfinity);

        int firstIdx = rng.Next(n);
        chosen[firstIdx] = true;
        centroids[0] = (float[])zVectors[firstIdx].Clone();

        for (int c = 1; c < k; c++)
        {
            double totalWeight = 0;
            for (int i = 0; i < n; i++)
            {
                if (chosen[i]) { minDistSq[i] = 0; continue; }
                double d2 = SquaredEuclidean(zVectors[i], centroids[c - 1]);
                if (d2 < minDistSq[i]) minDistSq[i] = d2;
                totalWeight += minDistSq[i];
            }

            int nextIdx = -1;
            if (totalWeight > 1e-12)
            {
                double target = rng.NextDouble() * totalWeight, acc = 0;
                for (int i = 0; i < n; i++)
                {
                    if (chosen[i]) continue;
                    acc += minDistSq[i];
                    if (acc >= target) { nextIdx = i; break; }
                }
            }
            if (nextIdx < 0)
                for (int i = 0; i < n; i++) if (!chosen[i]) { nextIdx = i; break; }

            chosen[nextIdx] = true;
            centroids[c] = (float[])zVectors[nextIdx].Clone();
        }

        int[] assignments = new int[n];
        Array.Fill(assignments, -1);
        double[] assignedDistSq = new double[n];
        int[] counts = new int[k];
        double[][] sums = new double[k][];
        for (int c = 0; c < k; c++) sums[c] = new double[dim];

        for (int iter = 0; iter < MaxLloydIterations; iter++)
        {
            bool changed = false;
            Array.Clear(counts);
            for (int c = 0; c < k; c++) Array.Clear(sums[c]);

            for (int i = 0; i < n; i++)
            {
                int bestC = FindNearestCentroid(zVectors[i], centroids, out double bestD2);
                if (assignments[i] != bestC) { assignments[i] = bestC; changed = true; }
                assignedDistSq[i] = bestD2;
                counts[bestC]++;
                for (int d = 0; d < dim; d++) sums[bestC][d] += zVectors[i][d];
            }

            for (int c = 0; c < k; c++)
            {
                if (counts[c] > 0)
                {
                    double inv = 1.0 / counts[c];
                    for (int d = 0; d < dim; d++) centroids[c][d] = (float)(sums[c][d] * inv);
                }
                else
                {
                    int farthest = -1; double maxD2 = 1e-12;
                    for (int i = 0; i < n; i++)
                        if (assignedDistSq[i] > maxD2) { maxD2 = assignedDistSq[i]; farthest = i; }
                    if (farthest >= 0)
                    {
                        Array.Copy(zVectors[farthest], centroids[c], dim);
                        assignedDistSq[farthest] = 0;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }

        double[] globalMean = new double[dim];
        for (int i = 0; i < n; i++) for (int d = 0; d < dim; d++) globalMean[d] += zVectors[i][d];
        for (int d = 0; d < dim; d++) globalMean[d] /= n;

        double totalSS = 0, withinSS = 0;
        List<int>[] membersByCluster = Enumerable.Range(0, k).Select(static _ => new List<int>()).ToArray();
        double[] distSumByCluster = new double[k];

        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < dim; d++) { double diff = zVectors[i][d] - globalMean[d]; totalSS += diff * diff; }
            int bestC = FindNearestCentroid(zVectors[i], centroids, out double bestD2);
            eligible[i].BrushClusterId = bestC;
            assignedDistSq[i] = bestD2;
            withinSS += bestD2;
            membersByCluster[bestC].Add(i);
            distSumByCluster[bestC] += Math.Sqrt(bestD2);
        }

        explainedVarianceR2 = totalSS <= 1e-12 ? 1.0 : Math.Clamp(1.0 - (withinSS / totalSS), 0.0, 1.0);
        clusterCount = 0;
        tightPasteClusterCount = 0;
        List<int> medoids = new(k);

        for (int c = 0; c < k; c++)
        {
            List<int> members = membersByCluster[c];
            if (members.Count == 0) continue;
            clusterCount++;
            if (members.Count >= 2 && (distSumByCluster[c] / members.Count) <= TightPasteMaxMeanDistance)
                tightPasteClusterCount++;

            int bestMember = members[0];
            double bestScore = assignedDistSq[bestMember];
            for (int m = 1; m < members.Count; m++)
            {
                int idx = members[m];
                double d2 = assignedDistSq[idx];
                if (d2 < bestScore - 1e-6 ||
                    (Math.Abs(d2 - bestScore) <= 1e-6 &&
                     (eligible[idx].DistinctHeightLevels > eligible[bestMember].DistinctHeightLevels ||
                      (eligible[idx].DistinctHeightLevels == eligible[bestMember].DistinctHeightLevels &&
                       StringComparer.OrdinalIgnoreCase.Compare(eligible[idx].TileDir, eligible[bestMember].TileDir) < 0))))
                {
                    bestScore = d2;
                    bestMember = idx;
                }
            }
            medoids.Add(bestMember);
        }
        return medoids;
    }

    private static IReadOnlyList<int> SelectObjectRichBucket(List<EvaluatedTile> eligible, bool[] alreadySelected, int quota)
    {
        List<int> primary = [], secondary = [];
        for (int i = 0; i < eligible.Count; i++)
        {
            if (alreadySelected[i]) continue;
            if (eligible[i].ObjectFraction >= ObjectRichPrimaryMinFraction) primary.Add(i);
            else if (eligible[i].ObjectFraction > 0f) secondary.Add(i);
        }
        if (primary.Count == 0 && secondary.Count == 0) return [];

        float[][] std = StandardizeVectors(eligible.Select(static t => new[]
        {
            t.ObjectFraction, t.ObjectComponentDensity, t.ObjectSpatialSpread,
            t.RMean, t.GMean, t.BMean, t.RStd, t.GStd, t.BStd,
        }).ToArray());

        if (primary.Count >= quota)
            return GreedyFarthestPoint(primary, std, quota, [TopObjectSeed(primary)], includePivotsInResult: true);

        List<int> picked = new(primary);
        int rem = Math.Min(quota - picked.Count, secondary.Count);
        if (rem > 0)
            picked.AddRange(picked.Count > 0
                ? GreedyFarthestPoint(secondary, std, rem, picked, includePivotsInResult: false)
                : GreedyFarthestPoint(secondary, std, rem, [TopObjectSeed(secondary)], includePivotsInResult: true));
        return picked;

        int TopObjectSeed(List<int> pool) => pool.OrderByDescending(i => eligible[i].ObjectFraction)
            .ThenBy(i => eligible[i].TileDir, StringComparer.OrdinalIgnoreCase).First();
    }

    private static IReadOnlyList<int> SelectBiomeEdgeBucket(List<EvaluatedTile> eligible, bool[] alreadySelected, int quota)
    {
        List<int> candidates = [], existing = [];
        for (int i = 0; i < eligible.Count; i++)
            if (alreadySelected[i]) existing.Add(i); else candidates.Add(i);
        if (candidates.Count == 0) return [];

        int target = Math.Min(quota, candidates.Count);
        float[][] std = StandardizeVectors(eligible.Select(static t => new[]
        {
            t.RMean, t.GMean, t.BMean, t.RStd, t.GStd, t.BStd,
            t.WaterEdgeDensity, t.SteepSlopeP95, MathF.Log(1f + MathF.Max(0f, t.HeightRange)), t.ObjectFraction,
        }).ToArray());

        if (existing.Count > 0)
            return GreedyFarthestPoint(candidates, std, target, existing, includePivotsInResult: false);

        int seedIdx = candidates.OrderByDescending(i => SquaredNorm(std[i]))
            .ThenBy(i => eligible[i].TileDir, StringComparer.OrdinalIgnoreCase).First();
        return GreedyFarthestPoint(candidates, std, target, [seedIdx], includePivotsInResult: true);
    }

    private static IReadOnlyList<int> GreedyFarthestPoint(
        List<int> pool, float[][] features, int quota, IReadOnlyList<int> initialPivots, bool includePivotsInResult)
    {
        int target = Math.Min(quota, pool.Count);
        List<int> picked = new(target);
        bool[] inPicked = new bool[pool.Count];
        double[] minDistSq = new double[pool.Count];
        Array.Fill(minDistSq, double.PositiveInfinity);

        foreach (int pivotIdx in initialPivots)
        {
            if (includePivotsInResult)
            {
                int local = pool.IndexOf(pivotIdx);
                if (local >= 0 && !inPicked[local] && picked.Count < target) { inPicked[local] = true; picked.Add(pivotIdx); }
            }
            UpdateMin(features[pivotIdx]);
        }

        while (picked.Count < target)
        {
            int bestLocal = -1; double bestD2 = -1;
            for (int i = 0; i < pool.Count; i++)
                if (!inPicked[i] && minDistSq[i] > bestD2) { bestD2 = minDistSq[i]; bestLocal = i; }
            if (bestLocal < 0) break;
            inPicked[bestLocal] = true;
            int chosenIdx = pool[bestLocal];
            picked.Add(chosenIdx);
            UpdateMin(features[chosenIdx]);
        }
        return picked;

        void UpdateMin(float[] pivot)
        {
            for (int i = 0; i < pool.Count; i++)
            {
                if (inPicked[i]) continue;
                double d2 = SquaredEuclidean(features[pool[i]], pivot);
                if (d2 < minDistSq[i]) minDistSq[i] = d2;
            }
        }
    }

    private static void PartitionLeakFree(
        CoreSetTileEntry[] entries, float valFraction, int seed,
        out List<CoreSetTileEntry> train, out List<CoreSetTileEntry> val)
    {
        train = [];
        val = [];
        int m = entries.Length;
        if (m == 0) return;
        if (m == 1 || valFraction <= 0f) { train.AddRange(entries); SortEntries(train); return; }

        int[] parent = Enumerable.Range(0, m).ToArray();
        int Find(int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
        void Union(int a, int b) { int ra = Find(a), rb = Find(b); if (ra != rb) parent[rb] = ra; }

        Dictionary<string, int> byBlock = new(StringComparer.OrdinalIgnoreCase);
        Dictionary<string, int> byPaste = new(StringComparer.Ordinal);
        for (int i = 0; i < m; i++)
        {
            if (byBlock.TryGetValue(entries[i].SpatialBlockId, out int pb)) Union(i, pb); else byBlock[entries[i].SpatialBlockId] = i;
            if (byPaste.TryGetValue(entries[i].PasteGroupId, out int pp)) Union(i, pp); else byPaste[entries[i].PasteGroupId] = i;
        }

        Dictionary<int, List<CoreSetTileEntry>> compMap = [];
        for (int i = 0; i < m; i++)
        {
            int r = Find(i);
            if (!compMap.TryGetValue(r, out List<CoreSetTileEntry>? list)) { list = []; compMap[r] = list; }
            list.Add(entries[i]);
        }

        List<List<CoreSetTileEntry>> components = compMap.Values.ToList();
        foreach (List<CoreSetTileEntry> comp in components) SortEntries(comp);
        components.Sort(static (a, b) => StringComparer.OrdinalIgnoreCase.Compare(a[0].TileDir, b[0].TileDir));

        if (components.Count < 2) { train.AddRange(components[0]); SortEntries(train); return; }

        Random rng = new(seed ^ 0x5F3759DF);
        for (int i = components.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (components[i], components[j]) = (components[j], components[i]);
        }

        int targetVal = Math.Clamp((int)Math.Round(m * valFraction, MidpointRounding.AwayFromZero), 1, m - 1);
        int maxValSoft = Math.Max(targetVal + 2, (int)Math.Ceiling(targetVal * 1.5));
        foreach (List<CoreSetTileEntry> comp in components)
        {
            if (val.Count < targetVal && val.Count + comp.Count < m && (val.Count == 0 || val.Count + comp.Count <= maxValSoft))
                val.AddRange(comp);
            else
                train.AddRange(comp);
        }

        if (val.Count == 0)
        {
            List<CoreSetTileEntry> smallest = components.OrderBy(static c => c.Count).First();
            HashSet<string> smallestDirs = smallest.Select(static e => e.TileDir).ToHashSet(StringComparer.OrdinalIgnoreCase);
            val.AddRange(smallest);
            train.RemoveAll(e => smallestDirs.Contains(e.TileDir));
        }

        SortEntries(train);
        SortEntries(val);
    }

    private static void SortEntries(List<CoreSetTileEntry> list) =>
        list.Sort(static (a, b) =>
        {
            int cmp = StringComparer.OrdinalIgnoreCase.Compare(a.Map, b.Map);
            if (cmp != 0) return cmp;
            cmp = a.TileX.CompareTo(b.TileX);
            if (cmp != 0) return cmp;
            cmp = a.TileY.CompareTo(b.TileY);
            return cmp != 0 ? cmp : StringComparer.OrdinalIgnoreCase.Compare(a.TileDir, b.TileDir);
        });

    private static void WriteManifestAtomic(string outputPath, CoreSetManifest manifest)
    {
        string fullOutPath = Path.GetFullPath(outputPath);
        if (Path.GetDirectoryName(fullOutPath) is { Length: > 0 } dir) Directory.CreateDirectory(dir);
        string tempPath = $"{fullOutPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            File.WriteAllText(tempPath, JsonSerializer.Serialize(manifest, ManifestJsonOptions));
            File.Move(tempPath, fullOutPath, overwrite: true);
        }
        finally { if (File.Exists(tempPath)) { try { File.Delete(tempPath); } catch { } } }
    }

    private static int FindNearestCentroid(float[] z, float[][] centroids, out double bestD2)
    {
        int bestC = 0;
        bestD2 = SquaredEuclidean(z, centroids[0]);
        for (int c = 1; c < centroids.Length; c++)
        {
            double d2 = SquaredEuclidean(z, centroids[c]);
            if (d2 < bestD2) { bestD2 = d2; bestC = c; }
        }
        return bestC;
    }

    private static float[] ComputeSymmetricGradientMagnitudes(float[,] grid, int radius, out float mean)
    {
        int n = grid.GetLength(0), side = n - (2 * radius);
        if (side <= 0) { mean = 0f; return [0f]; }
        float[] mags = new float[side * side];
        float invSpan = 1f / (2f * radius);
        double sum = 0;
        int idx = 0;
        for (int r = radius; r < n - radius; r++)
        {
            for (int c = radius; c < n - radius; c++)
            {
                float gx = (grid[r, c + radius] - grid[r, c - radius]) * invSpan;
                float gy = (grid[r + radius, c] - grid[r - radius, c]) * invSpan;
                float m = MathF.Sqrt((gx * gx) + (gy * gy));
                mags[idx++] = m; sum += m;
            }
        }
        mean = (float)(sum / mags.Length);
        return mags;
    }

    private static (float P50, float P90) ComputeGradientP50P90(float[,] grid, int radius)
    {
        float[] mags = ComputeSymmetricGradientMagnitudes(grid, radius, out _);
        Array.Sort(mags);
        return (QuantileSorted(mags, 0.50f), QuantileSorted(mags, 0.90f));
    }

    private static float ComputeSkewness(float[] values)
    {
        if (values.Length < 3) return 0f;
        double sum = 0, sq = 0;
        for (int i = 0; i < values.Length; i++) { sum += values[i]; sq += (double)values[i] * values[i]; }
        double mean = sum / values.Length;
        double std = Math.Sqrt(Math.Max(0.0, (sq / values.Length) - (mean * mean)));
        if (std <= 1e-5) return 0f;
        double cube = 0;
        for (int i = 0; i < values.Length; i++) { double d = (values[i] - mean) / std; cube += d * d * d; }
        return Math.Clamp((float)(cube / values.Length), -5f, 5f);
    }

    private static float[,] BuildCellCentered128(float[,] outer, int cellN)
    {
        const int target = 128;
        float[,] cell = new float[target, target];
        if (cellN == target)
        {
            for (int r = 0; r < target; r++)
                for (int c = 0; c < target; c++)
                    cell[r, c] = 0.25f * (outer[r, c] + outer[r, c + 1] + outer[r + 1, c] + outer[r + 1, c + 1]);
            return cell;
        }

        int maxIdx = outer.GetLength(0) - 1;
        for (int r = 0; r < target; r++)
        {
            float fy = ((r + 0.5f) / target) * maxIdx;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, maxIdx - 1);
            float ty = Math.Clamp(fy - y0, 0f, 1f);
            for (int c = 0; c < target; c++)
            {
                float fx = ((c + 0.5f) / target) * maxIdx;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, maxIdx - 1);
                float tx = Math.Clamp(fx - x0, 0f, 1f);
                float top = outer[y0, x0] + ((outer[y0, x0 + 1] - outer[y0, x0]) * tx);
                float bot = outer[y0 + 1, x0] + ((outer[y0 + 1, x0 + 1] - outer[y0 + 1, x0]) * tx);
                cell[r, c] = top + ((bot - top) * ty);
            }
        }
        return cell;
    }

    private static float[,] Downsample2x2(float[,] src)
    {
        int n = src.GetLength(0) / 2;
        float[,] dst = new float[n, n];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++)
                dst[r, c] = (float)(0.25 * ((double)src[r * 2, c * 2] + src[r * 2, (c * 2) + 1] + src[(r * 2) + 1, c * 2] + src[(r * 2) + 1, (c * 2) + 1]));
        return dst;
    }

    private static float ComputeBandpassRms(float[,] fine, float[,] coarse)
    {
        int n = fine.GetLength(0);
        double sumSq = 0;
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) { double d = fine[r, c] - coarse[r >> 1, c >> 1]; sumSq += d * d; }
        return (float)Math.Sqrt(sumSq / (n * (double)n));
    }

    private static float ComputeGridRms(float[,] grid)
    {
        int n = grid.GetLength(0);
        double sumSq = 0;
        for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) sumSq += (double)grid[r, c] * grid[r, c];
        return (float)Math.Sqrt(sumSq / (n * (double)n));
    }

    private static float[] NormalizeFlatUnitVector(float[,] grid)
    {
        int n = grid.GetLength(0);
        float[] flat = new float[n * n];
        double sum = 0;
        for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) sum += grid[r, c];
        double mean = sum / flat.Length, sumSq = 0;
        int idx = 0;
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) { double d = grid[r, c] - mean; flat[idx++] = (float)d; sumSq += d * d; }
        double norm = Math.Sqrt(sumSq);
        if (norm > 1e-8) { double inv = 1.0 / norm; for (int i = 0; i < flat.Length; i++) flat[i] = (float)(flat[i] * inv); }
        return flat;
    }

    private static string ComputeCanonicalD4PasteGroupId(float[,] thumb8)
    {
        double sum = 0;
        for (int r = 0; r < PasteThumbSize; r++) for (int c = 0; c < PasteThumbSize; c++) sum += thumb8[r, c];
        double mean = sum / (PasteThumbSize * PasteThumbSize), sumSq = 0;
        for (int r = 0; r < PasteThumbSize; r++)
            for (int c = 0; c < PasteThumbSize; c++) { double d = thumb8[r, c] - mean; sumSq += d * d; }
        double scale = Math.Max(Math.Sqrt(sumSq / (PasteThumbSize * PasteThumbSize)), 1e-4);

        byte[,] quant = new byte[PasteThumbSize, PasteThumbSize];
        for (int r = 0; r < PasteThumbSize; r++)
            for (int c = 0; c < PasteThumbSize; c++)
                quant[r, c] = (byte)Math.Clamp((int)Math.Round((((thumb8[r, c] - mean) / scale) * 4.0) + 128.0, MidpointRounding.AwayFromZero), 0, 255);

        byte[] best = new byte[PasteThumbSize * PasteThumbSize];
        byte[] cand = new byte[PasteThumbSize * PasteThumbSize];
        bool hasBest = false;
        for (int t = 0; t < 8; t++)
        {
            int idx = 0;
            for (int r = 0; r < PasteThumbSize; r++)
                for (int c = 0; c < PasteThumbSize; c++)
                {
                    (int tr, int tc) = ApplyD4(r, c, PasteThumbSize, t);
                    cand[idx++] = quant[tr, tc];
                }
            if (!hasBest || cand.AsSpan().SequenceCompareTo(best.AsSpan()) < 0) { cand.CopyTo(best, 0); hasBest = true; }
        }
        return Convert.ToHexString(SHA256.HashData(best).AsSpan(0, 8)).ToLowerInvariant();
    }

    private static (int Row, int Col) ApplyD4(int r, int c, int n, int transform) => transform switch
    {
        0 => (r, c), 1 => (c, n - 1 - r), 2 => (n - 1 - r, n - 1 - c), 3 => (n - 1 - c, r),
        4 => (r, n - 1 - c), 5 => (c, r), 6 => (n - 1 - r, c), 7 => (n - 1 - c, n - 1 - r), _ => (r, c),
    };

    private static float[][] StandardizeVectors(float[][] raw)
    {
        int n = raw.Length;
        if (n == 0) return [];
        int dim = raw[0].Length;
        double[] means = new double[dim], stds = new double[dim];
        for (int i = 0; i < n; i++) for (int d = 0; d < dim; d++) means[d] += raw[i][d];
        for (int d = 0; d < dim; d++) means[d] /= n;
        for (int i = 0; i < n; i++) for (int d = 0; d < dim; d++) { double diff = raw[i][d] - means[d]; stds[d] += diff * diff; }
        for (int d = 0; d < dim; d++) stds[d] = Math.Sqrt(stds[d] / n);

        float[][] res = new float[n][];
        for (int i = 0; i < n; i++)
        {
            float[] z = new float[dim];
            for (int d = 0; d < dim; d++) z[d] = stds[d] > 1e-6 ? (float)((raw[i][d] - means[d]) / stds[d]) : 0f;
            res[i] = z;
        }
        return res;
    }

    private static float QuantileSorted(float[] sorted, float q)
    {
        if (sorted.Length == 0) return 0f;
        if (sorted.Length == 1) return sorted[0];
        float pos = Math.Clamp(q, 0f, 1f) * (sorted.Length - 1);
        int lo = (int)MathF.Floor(pos), hi = Math.Min(sorted.Length - 1, lo + 1);
        return sorted[lo] + ((sorted[hi] - sorted[lo]) * (pos - lo));
    }

    private static double SquaredEuclidean(float[] a, float[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; sum += d * d; }
        return sum;
    }

    private static double SquaredNorm(float[] a)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += (double)a[i] * a[i];
        return sum;
    }

    private static float ComputeMeanAbsDiff(float[] a, float[] b)
    {
        if (a.Length == 0 || a.Length != b.Length) return 1f;
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += Math.Abs(a[i] - b[i]);
        return (float)(sum / a.Length);
    }

    private static int FloorDiv(int value, int divisor)
    {
        int q = value / divisor, r = value % divisor;
        return (r != 0 && ((value < 0) ^ (divisor < 0))) ? q - 1 : q;
    }

    private static float Sanitize(float v) => float.IsFinite(v) ? v : 0f;
}
