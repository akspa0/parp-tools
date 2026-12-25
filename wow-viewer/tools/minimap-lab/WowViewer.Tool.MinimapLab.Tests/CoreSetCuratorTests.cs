using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class CoreSetCuratorTests
{
    [Fact]
    public void TileCurationEvaluator_RejectsTwoLevelAndSixteenLevelStepCliffs()
    {
        // 1. 2-level 500-yd step cliff.
        float[,] cliff2 = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                cliff2[y, x] = x < 128 ? 0f : 500f;
        }

        TerrainTileTensorPack pack2 = BuildTexturedPack("CliffMap", 10, 10, cliff2, out Dictionary<int, byte[,,]> tex2);
        Assert.True(TileCurationEvaluator.TryQuickReject(pack2, tex2, TileCurationOptions.Default, out IReadOnlyList<string> quick2));
        Assert.Contains("step_cliff", quick2);

        using Image<Rgba32> albedo = CreateVariedImage(256, 256, 120, 150, 90, seed: 1);
        float[,] shade = CreateVariedShade(256, 256);

        TileCurationMetrics eval2 = TileCurationEvaluator.Evaluate(pack2, tex2, albedo, shade, 0, 0);
        Assert.False(eval2.Accepted);
        Assert.True(eval2.IsStepCliff);
        Assert.False(eval2.IsCompressedRich);
        Assert.Equal(2, eval2.DistinctHeightLevels);
        Assert.Contains("step_cliff", eval2.RejectReasons);

        // 2. 16-level quantized stair slab over 160 yd.
        float[,] stair16 = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                int step = Math.Min(15, x / 16);
                stair16[y, x] = step * 10f;
            }
        }

        TerrainTileTensorPack pack16 = BuildTexturedPack("CliffMap", 11, 10, stair16, out Dictionary<int, byte[,,]> tex16);
        Assert.True(TileCurationEvaluator.TryQuickReject(pack16, tex16, TileCurationOptions.Default, out IReadOnlyList<string> quick16));
        Assert.Contains("step_cliff", quick16);

        TileCurationMetrics eval16 = TileCurationEvaluator.Evaluate(pack16, tex16, albedo, shade, 0, 0);
        Assert.False(eval16.Accepted);
        Assert.True(eval16.IsStepCliff);
        Assert.Equal(16, eval16.DistinctHeightLevels);
        Assert.Contains("step_cliff", eval16.RejectReasons);
    }

    [Fact]
    public void TileCurationEvaluator_RescuesCompressedRichTerrainAndRejectsFlatSeabed()
    {
        // 1. Continuous smooth 0.8-yd sculpted terrain (compressed ±2.778 / 3.33x-scaled style).
        float[,] smoothCompressed = BuildSmoothTerrain(0.8f, freqX: 2.0f, freqY: 2.5f, phase: 0.3f);
        TerrainTileTensorPack richPack = BuildTexturedPack("CompressedMap", 20, 20, smoothCompressed, out Dictionary<int, byte[,,]> richTex);

        Assert.False(TileCurationEvaluator.TryQuickReject(richPack, richTex, TileCurationOptions.Default, out IReadOnlyList<string> richQuick));
        Assert.Empty(richQuick);

        using Image<Rgba32> albedo = CreateVariedImage(256, 256, 110, 145, 85, seed: 2);
        // Even with gentle hillshade (small shadeStd due to 0.8-yd vertical scale), compressed-rich must be rescued.
        float[,] gentleShade = new float[256, 256];
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
                gentleShade[y, x] = 0.50f + (0.002f * MathF.Sin(x * 0.05f));
        }

        TileCurationMetrics richEval = TileCurationEvaluator.Evaluate(richPack, richTex, albedo, gentleShade, 0, 0);
        Assert.True(richEval.Accepted);
        Assert.True(richEval.IsCompressedRich);
        Assert.False(richEval.IsStepCliff);
        Assert.False(richEval.IsFlat);
        Assert.True(richEval.DistinctHeightLevels >= 128, $"Expected >= 128 distinct levels, got {richEval.DistinctHeightLevels}.");

        // 2. Truly flat 0.2-yd seabed stays rejected.
        float[,] flatSeabed = BuildSmoothTerrain(0.2f, freqX: 1.5f, freqY: 1.5f, phase: 0.0f);
        TerrainTileTensorPack flatPack = BuildTexturedPack("SeaMap", 5, 5, flatSeabed, out Dictionary<int, byte[,,]> flatTex);

        Assert.True(TileCurationEvaluator.TryQuickReject(flatPack, flatTex, TileCurationOptions.Default, out IReadOnlyList<string> flatQuick));
        Assert.Contains("flat", flatQuick);

        TileCurationMetrics flatEval = TileCurationEvaluator.Evaluate(flatPack, flatTex, albedo, gentleShade, 0, 0);
        Assert.False(flatEval.Accepted);
        Assert.False(flatEval.IsCompressedRich);
        Assert.True(flatEval.IsFlat);
        Assert.Contains("flat", flatEval.RejectReasons);

        // 3. Quantized 8-level 0.8-yd slab stays rejected (insufficient distinct height levels).
        float[,] slab8 = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                slab8[y, x] = ((x / 32) % 8) * (0.8f / 7f);
        }

        TerrainTileTensorPack slabPack = BuildTexturedPack("SlabMap", 6, 6, slab8, out Dictionary<int, byte[,,]> slabTex);
        TileCurationMetrics slabEval = TileCurationEvaluator.Evaluate(slabPack, slabTex, albedo, gentleShade, 0, 0);
        Assert.False(slabEval.Accepted);
        Assert.False(slabEval.IsCompressedRich);
        Assert.True(slabEval.IsFlat);

        // 4. Gentle 2.0-yd smooth meadow must NOT be falsely flagged as step_cliff.
        float[,] meadow = BuildSmoothTerrain(2.0f, freqX: 2.0f, freqY: 2.0f, phase: 0.4f);
        TerrainTileTensorPack meadowPack = BuildTexturedPack("MeadowMap", 7, 7, meadow, out Dictionary<int, byte[,,]> meadowTex);
        float[,] strongShade = CreateVariedShade(256, 256);
        TileCurationMetrics meadowEval = TileCurationEvaluator.Evaluate(meadowPack, meadowTex, albedo, strongShade, 0, 0);
        Assert.True(meadowEval.Accepted);
        Assert.False(meadowEval.IsStepCliff);
    }

    [Fact]
    public void CoreSetCurator_CrossBuildDedup_DropsIdenticalCopyAndKeepsDivergentTerrain()
    {
        string tempRoot = CreateTempDir("dedup");
        try
        {
            string root301 = Path.Combine(tempRoot, "curated-301");
            string root053 = Path.Combine(tempRoot, "curated-053");
            string manifestPath = Path.Combine(tempRoot, "coreset-manifest.json");

            float[,] sharedTerrain = BuildAsymmetricTerrain(45f, seed: 11);
            float[,] baseTerrain11 = BuildAsymmetricTerrain(52f, seed: 47);
            float[,] divergentTerrain = BuildAsymmetricTerrain(60f, seed: 99);

            // (Azeroth, 10, 10) identical in both roots -> root301 kept, root053 dropped.
            WriteSyntheticFactorTile(root301, "Azeroth", 10, 10, sharedTerrain, baseR: 95, baseG: 140, baseB: 75, imgSeed: 10);
            WriteSyntheticFactorTile(root053, "Azeroth", 10, 10, sharedTerrain, baseR: 95, baseG: 140, baseB: 75, imgSeed: 10);

            // (Azeroth, 11, 10) genuinely different terrain + minimap in 0.5.3 -> BOTH kept!
            WriteSyntheticFactorTile(root301, "Azeroth", 11, 10, baseTerrain11, baseR: 95, baseG: 140, baseB: 75, imgSeed: 11);
            WriteSyntheticFactorTile(root053, "Azeroth", 11, 10, divergentTerrain, baseR: 170, baseG: 130, baseB: 90, imgSeed: 12);

            CoreSetManifest manifest = CoreSetCuratorService.Curate(new CoreSetCurationOptions(
                Roots: [root301, root053],
                OutputManifestPath: manifestPath,
                BrushClusters: 10,
                ObjectQuota: 0,
                BiomeQuota: 0,
                ValFraction: 0.25f,
                BlockSize: 4,
                Seed: 42));

            Assert.Equal(4, manifest.Stats.ScannedTiles);
            Assert.Equal(1, manifest.Stats.DeduplicatedCrossBuild);
            Assert.Equal(3, manifest.Stats.EligibleTiles);

            CoreSetTileEntry[] allSelected = manifest.Train.Concat(manifest.Val).ToArray();
            Assert.Equal(3, allSelected.Length);

            // The single (Azeroth, 10, 10) survivor must come from the higher-priority first root (curated-301).
            CoreSetTileEntry[] tile1010 = allSelected.Where(static e => e.TileX == 10 && e.TileY == 10).ToArray();
            Assert.Single(tile1010);
            Assert.Contains("curated-301", tile1010[0].TileDir, StringComparison.OrdinalIgnoreCase);

            // Both versions of (Azeroth, 11, 10) must survive.
            CoreSetTileEntry[] tile1110 = allSelected.Where(static e => e.TileX == 11 && e.TileY == 10).ToArray();
            Assert.Equal(2, tile1110.Length);
        }
        finally
        {
            TryDeleteDir(tempRoot);
        }
    }

    [Fact]
    public void CoreSetCurator_BrushDescriptorAndPasteGroup_AreStrictlyD4Invariant()
    {
        float[,] original = BuildAsymmetricTerrain(55f, seed: 7);
        CoreSetCuratorService.ComputeTerrainBrushFeatures(
            original,
            out float[] desc0,
            out string paste0,
            out float slope0,
            out float[] thumb0);

        Assert.Equal(CoreSetCuratorService.BrushDescriptorDimensions, desc0.Length);
        Assert.False(string.IsNullOrWhiteSpace(paste0));

        // All 8 D4 dihedral rotations & flips must yield identical paste_group_id and near-zero descriptor distance.
        for (int t = 1; t < 8; t++)
        {
            float[,] transformed = ApplyD4ToGrid(original, t);
            CoreSetCuratorService.ComputeTerrainBrushFeatures(
                transformed,
                out float[] descT,
                out string pasteT,
                out float slopeT,
                out float[] thumbT);

            Assert.Equal(paste0, pasteT);

            double distSq = 0;
            for (int d = 0; d < desc0.Length; d++)
            {
                double diff = desc0[d] - descT[d];
                distSq += diff * diff;
            }
            double dist = Math.Sqrt(distSq);
            Assert.True(dist < 1e-3, $"D4 transform {t} produced descriptor L2 drift {dist:E3}.");
            Assert.True(MathF.Abs(slope0 - slopeT) < 1e-3f, $"D4 transform {t} drifted steepSlopeP95.");

            float corr = CoreSetCuratorService.ComputeMaxD4Correlation(thumb0, thumbT, 16);
            Assert.True(corr > 0.999f, $"D4 transform {t} height correlation was {corr}.");
        }

        // A genuinely distinct terrain must produce a different paste_group_id and non-trivial descriptor distance.
        float[,] distinct = BuildAsymmetricTerrain(80f, seed: 777);
        CoreSetCuratorService.ComputeTerrainBrushFeatures(distinct, out float[] descOther, out string pasteOther, out _, out _);
        Assert.NotEqual(paste0, pasteOther);

        double otherDist = Math.Sqrt(desc0.Zip(descOther, static (a, b) => (double)(a - b) * (a - b)).Sum());
        Assert.True(otherDist > 0.1, $"Expected distinct terrain descriptor distance > 0.1, got {otherDist}.");
    }

    [Fact]
    public void CoreSetCurator_EndToEndCurate_EmitsValidDeterministicLeakFreeManifest()
    {
        string tempRoot = CreateTempDir("e2e");
        try
        {
            string rootA = Path.Combine(tempRoot, "root-a");
            string rootB = Path.Combine(tempRoot, "root-b");
            string manifestPath1 = Path.Combine(tempRoot, "coreset-manifest-1.json");
            string manifestPath2 = Path.Combine(tempRoot, "coreset-manifest-2.json");

            // 1. 2 step-cliff poison tiles.
            float[,] cliff2 = new float[257, 257];
            float[,] cliff8 = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    cliff2[y, x] = x < 128 ? 0f : 300f;
                    cliff8[y, x] = ((x / 32) % 8) * 20f;
                }
            }
            WriteSyntheticFactorTile(rootA, "Poison", 0, 0, cliff2, 120, 140, 100, imgSeed: 100);
            WriteSyntheticFactorTile(rootA, "Poison", 1, 0, cliff8, 120, 140, 100, imgSeed: 101);

            // 2. 2 visual-void / flat tiles (solid ocean blue + 0.1-yd flat plate).
            WriteSyntheticFactorTile(rootA, "Void", 0, 0, BuildAsymmetricTerrain(30f, seed: 200), 10, 40, 160, imgSeed: 200, solidColor: new Rgba32(10, 35, 145, 255));
            WriteSyntheticFactorTile(rootA, "Void", 1, 0, BuildSmoothTerrain(0.1f, 2f, 2f, 0f), 110, 140, 90, imgSeed: 201);

            // 3. 2 compressed-rich 0.8-yd tiles (must be rescued).
            WriteSyntheticFactorTile(rootA, "Compressed", 4, 4, BuildSmoothTerrain(0.8f, 2.2f, 2.7f, 0.2f), 100, 145, 85, imgSeed: 300);
            WriteSyntheticFactorTile(rootA, "Compressed", 12, 12, BuildSmoothTerrain(0.75f, 3.1f, 1.9f, 1.1f), 130, 120, 80, imgSeed: 301);

            // 4. 2 cross-build identical duplicates in rootB.
            float[,] dupTerrainA = BuildAsymmetricTerrain(42f, seed: 400);
            float[,] dupTerrainB = BuildAsymmetricTerrain(68f, seed: 401);
            WriteSyntheticFactorTile(rootA, "Kalimdor", 8, 8, dupTerrainA, 165, 145, 95, imgSeed: 400, objectCount: 6);
            WriteSyntheticFactorTile(rootB, "Kalimdor", 8, 8, dupTerrainA, 165, 145, 95, imgSeed: 400, objectCount: 6);
            WriteSyntheticFactorTile(rootA, "Kalimdor", 16, 8, dupTerrainB, 155, 130, 85, imgSeed: 401, objectCount: 8);
            WriteSyntheticFactorTile(rootB, "Kalimdor", 16, 8, dupTerrainB, 155, 130, 85, imgSeed: 401, objectCount: 8);

            // 5. D4-rotated Paste pair in DIFFERENT maps & spatial blocks (must share paste_group_id and stay on same split side).
            float[,] pasteTemplate = BuildAsymmetricTerrain(52f, seed: 500);
            WriteSyntheticFactorTile(rootA, "PasteMapA", 20, 20, pasteTemplate, 105, 155, 90, imgSeed: 500, objectCount: 5);
            WriteSyntheticFactorTile(rootA, "PasteMapB", 44, 44, ApplyD4ToGrid(pasteTemplate, 1), 115, 150, 95, imgSeed: 501, objectCount: 10);

            // 6. 18 diverse tiles across disjoint 4x4 spatial blocks with varied objects, water edges, and biomes.
            for (int i = 0; i < 18; i++)
            {
                int bx = (i % 6) * 4 + (i % 2);
                int by = (i / 6) * 4 + ((i + 1) % 2);
                float range = 15f + (i * 8f);
                float[,] h = BuildAsymmetricTerrain(range, seed: 600 + (i * 17));
                byte r = (byte)(60 + ((i * 29) % 160));
                byte g = (byte)(70 + ((i * 43) % 150));
                byte b = (byte)(60 + ((i * 53) % 150));
                int objCount = i < 8 ? 3 + i : 0;
                bool hasShore = i >= 8 && i < 14;
                WriteSyntheticFactorTile(rootA, $"BiomeMap{i % 3}", bx, by, h, r, g, b, imgSeed: 600 + i, objectCount: objCount, hasShorelineWater: hasShore);
            }

            CoreSetCurationOptions opts1 = new(
                Roots: [rootA, rootB],
                OutputManifestPath: manifestPath1,
                BrushClusters: 6,
                ObjectQuota: 4,
                BiomeQuota: 4,
                ValFraction: 0.25f,
                BlockSize: 4,
                Seed: 42);

            CoreSetManifest m1 = CoreSetCuratorService.Curate(opts1);
            CoreSetManifest m2 = CoreSetCuratorService.Curate(opts1 with { OutputManifestPath = manifestPath2 });

            Assert.True(File.Exists(manifestPath1));
            Assert.True(File.Exists(manifestPath2));

            // Deterministic reproducibility: identical JSON output across reruns.
            string json1 = File.ReadAllText(manifestPath1);
            string json2 = File.ReadAllText(manifestPath2);
            Assert.Equal(json1, json2);

            // Validate JSON schema fields directly on parsed document.
            using JsonDocument doc = JsonDocument.Parse(json1);
            JsonElement root = doc.RootElement;
            Assert.Equal(1, root.GetProperty("version").GetInt32());
            Assert.Equal(42, root.GetProperty("seed").GetInt32());
            Assert.Equal(4, root.GetProperty("block_size").GetInt32());

            JsonElement stats = root.GetProperty("stats");
            Assert.Equal(30, stats.GetProperty("scanned_tiles").GetInt32());
            Assert.Equal(2, stats.GetProperty("rejected_step_cliff").GetInt32());
            Assert.Equal(2, stats.GetProperty("rejected_visual_or_flat").GetInt32());
            Assert.Equal(2, stats.GetProperty("rescued_compressed_rich").GetInt32());
            Assert.Equal(2, stats.GetProperty("deduplicated_cross_build").GetInt32());
            Assert.Equal(24, stats.GetProperty("eligible_tiles").GetInt32());

            // Exact 3-bucket quotas with zero duplicates.
            Assert.Equal(6, m1.Stats.SelectedTerrainMedoids);
            Assert.Equal(4, m1.Stats.SelectedObjectRich);
            Assert.Equal(4, m1.Stats.SelectedBiomeEdge);
            Assert.Equal(14, m1.Stats.SelectedTotal);
            Assert.Equal(m1.Stats.SelectedTotal, m1.Stats.TrainCount + m1.Stats.ValCount);
            Assert.True(m1.Stats.TrainCount >= 1);
            Assert.True(m1.Stats.ValCount >= 1);
            Assert.True(double.IsFinite(m1.Stats.BrushExplainedVarianceR2));
            Assert.InRange(m1.Stats.BrushExplainedVarianceR2, 0.0, 1.0);
            Assert.Equal(6, m1.Stats.BrushClusterCount);

            CoreSetTileEntry[] all = m1.Train.Concat(m1.Val).ToArray();
            Assert.Equal(all.Length, all.Select(static e => e.TileDir).Distinct(StringComparer.OrdinalIgnoreCase).Count());

            // Zero spatial_block_id and zero paste_group_id overlap between train and val.
            HashSet<string> trainBlocks = m1.Train.Select(static e => e.SpatialBlockId).ToHashSet(StringComparer.OrdinalIgnoreCase);
            HashSet<string> valBlocks = m1.Val.Select(static e => e.SpatialBlockId).ToHashSet(StringComparer.OrdinalIgnoreCase);
            Assert.Empty(trainBlocks.Intersect(valBlocks, StringComparer.OrdinalIgnoreCase));

            HashSet<string> trainPastes = m1.Train.Select(static e => e.PasteGroupId).ToHashSet(StringComparer.Ordinal);
            HashSet<string> valPastes = m1.Val.Select(static e => e.PasteGroupId).ToHashSet(StringComparer.Ordinal);
            Assert.Empty(trainPastes.Intersect(valPastes, StringComparer.Ordinal));

            // Also verify CLI command entry point succeeds cleanly.
            int cliExit = Program.Main([
                "curate-coreset",
                "--root", rootA,
                "--root", rootB,
                "--out", manifestPath2,
                "--brush-clusters", "6",
                "--object-quota", "4",
                "--biome-quota", "4",
                "--val-fraction", "0.25",
                "--block-size", "4",
                "--seed", "42",
            ]);
            Assert.Equal(0, cliExit);
            Assert.Equal(json1, File.ReadAllText(manifestPath2));
        }
        finally
        {
            TryDeleteDir(tempRoot);
        }
    }

    private static float[,] BuildSmoothTerrain(float targetRange, float freqX, float freqY, float phase)
    {
        float[,] h = new float[257, 257];
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        for (int y = 0; y < 257; y++)
        {
            float v = y / 256f;
            for (int x = 0; x < 257; x++)
            {
                float u = x / 256f;
                float val =
                    MathF.Sin((u * freqX * MathF.Tau) + phase) * MathF.Cos((v * freqY * MathF.Tau) - phase) +
                    (0.35f * MathF.Sin(((u + v) * 3.1f * MathF.Tau) + (phase * 0.5f))) +
                    (0.15f * MathF.Cos(((u * 5.0f) - (v * 4.0f)) * MathF.PI));
                h[y, x] = val;
                if (val < min) min = val;
                if (val > max) max = val;
            }
        }

        float scale = (max - min) > 1e-6f ? targetRange / (max - min) : 0f;
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                h[y, x] = (h[y, x] - min) * scale;
        }
        return h;
    }

    private static float[,] BuildAsymmetricTerrain(float targetRange, int seed)
    {
        float[,] h = new float[257, 257];
        float p1 = (seed * 0.73f) % MathF.Tau;
        float p2 = (seed * 1.37f) % MathF.Tau;
        float f1 = 1.2f + ((seed % 5) * 0.55f);
        float f2 = 1.7f + (((seed / 3) % 4) * 0.65f);
        float cx = 0.25f + (((seed * 19) % 50) * 0.01f);
        float cy = 0.25f + (((seed * 31) % 50) * 0.01f);
        float sigma2 = 0.015f + (((seed % 7) + 1) * 0.008f);

        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        for (int y = 0; y < 257; y++)
        {
            float v = y / 256f;
            for (int x = 0; x < 257; x++)
            {
                float u = x / 256f;
                float dx = u - cx;
                float dy = v - cy;
                float peak = 1.6f * MathF.Exp(-((dx * dx) + (dy * dy)) / sigma2);
                float ridge = MathF.Sin((u * f1 * MathF.Tau) + p1) * MathF.Cos((v * f2 * MathF.Tau) + p2);
                float tilt = (0.35f * u) - (0.22f * v);
                float chisel = ((x & 1) == 1 && (y & 1) == 1)
                    ? 0.06f * MathF.Sin((u * 9f) + (v * 7f) + p1)
                    : 0f;

                float val = peak + (0.7f * ridge) + tilt + chisel;
                h[y, x] = val;
                if (val < min) min = val;
                if (val > max) max = val;
            }
        }

        float scale = (max - min) > 1e-6f ? targetRange / (max - min) : 0f;
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                h[y, x] = ((h[y, x] - min) * scale) + 10f;
        }
        return h;
    }

    private static float[,] ApplyD4ToGrid(float[,] src, int transform)
    {
        int n = src.GetLength(0);
        float[,] dst = new float[n, n];
        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c < n; c++)
            {
                (int sr, int sc) = transform switch
                {
                    0 => (r, c),
                    1 => (c, n - 1 - r),
                    2 => (n - 1 - r, n - 1 - c),
                    3 => (n - 1 - c, r),
                    4 => (r, n - 1 - c),
                    5 => (c, r),
                    6 => (n - 1 - r, c),
                    7 => (n - 1 - c, n - 1 - r),
                    _ => (r, c),
                };
                dst[r, c] = src[sr, sc];
            }
        }
        return dst;
    }

    private static void WriteSyntheticFactorTile(
        string rootDir,
        string map,
        int tileX,
        int tileY,
        float[,] heights,
        byte baseR,
        byte baseG,
        byte baseB,
        int imgSeed,
        int objectCount = 0,
        bool hasShorelineWater = false,
        Rgba32? solidColor = null)
    {
        string tileDir = Path.Combine(rootDir, map, $"{tileX:D2}_{tileY:D2}");
        Directory.CreateDirectory(tileDir);

        NpyWriter.Write(Path.Combine(tileDir, "h_mcvt.npy"), heights);

        using Image<Rgba32> realImg = solidColor.HasValue
            ? new Image<Rgba32>(64, 64, solidColor.Value)
            : CreateVariedImage(64, 64, baseR, baseG, baseB, imgSeed);
        realImg.SaveAsPng(Path.Combine(tileDir, "i_real.png"));

        if (objectCount > 0)
        {
            using Image<Rgba32> objImg = new(64, 64, new Rgba32(0, 0, 0, 255));
            for (int k = 0; k < objectCount; k++)
            {
                int ox = 4 + ((k * 13 + imgSeed) % 48);
                int oy = 4 + ((k * 17 + (imgSeed * 3)) % 48);
                for (int dy = 0; dy < 7; dy++)
                {
                    for (int dx = 0; dx < 7; dx++)
                        objImg[ox + dx, oy + dy] = new Rgba32(255, 255, 255, 255);
                }
            }
            objImg.SaveAsPng(Path.Combine(tileDir, "m_obj.png"));
        }

        if (hasShorelineWater)
        {
            using Image<Rgba32> waterImg = new(64, 64, new Rgba32(0, 0, 0, 255));
            for (int y = 0; y < 64; y++)
            {
                int shore = 28 + (int)(8f * MathF.Sin((y * 0.25f) + imgSeed));
                for (int x = shore; x < 64; x++)
                    waterImg[x, y] = new Rgba32(255, 1, 0, 255);
            }
            waterImg.SaveAsPng(Path.Combine(tileDir, "m_water.png"));
        }

        string metaJson = JsonSerializer.Serialize(new
        {
            map,
            tile_name = $"{map}_{tileX}_{tileY}",
            tile_x = tileX,
            tile_y = tileY,
            has_i_real = true,
            has_height = true,
        });
        File.WriteAllText(Path.Combine(tileDir, "meta.json"), metaJson);
    }

    private static Image<Rgba32> CreateVariedImage(int width, int height, byte baseR, byte baseG, byte baseB, int seed)
    {
        Image<Rgba32> img = new(width, height);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float wave = MathF.Sin((x * 0.18f) + seed) * MathF.Cos((y * 0.15f) - (seed * 0.7f));
                int delta = (int)MathF.Round(wave * 42f);
                byte r = (byte)Math.Clamp(baseR + delta, 5, 250);
                byte g = (byte)Math.Clamp(baseG + (delta / 2), 5, 250);
                byte b = (byte)Math.Clamp(baseB - (delta / 2), 5, 250);
                img[x, y] = new Rgba32(r, g, b, 255);
            }
        }
        return img;
    }

    private static float[,] CreateVariedShade(int width, int height)
    {
        float[,] shade = new float[height, width];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
                shade[y, x] = 0.5f + (0.25f * MathF.Sin(x * 0.05f) * MathF.Cos(y * 0.05f));
        }
        return shade;
    }

    private static TerrainTileTensorPack BuildTexturedPack(
        string map,
        int tileX,
        int tileY,
        float[,] heights,
        out Dictionary<int, byte[,,]> textures)
    {
        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                texIds[cy, cx, 0] = 0;
                texIds[cy, cx, 1] = -1;
                texIds[cy, cx, 2] = -1;
                texIds[cy, cx, 3] = -1;
                layerMask[cy, cx, 0] = true;
            }
        }

        byte[,,] tex0 = new byte[8, 8, 3];
        for (int y = 0; y < 8; y++)
        {
            for (int x = 0; x < 8; x++)
            {
                tex0[y, x, 0] = 110;
                tex0[y, x, 1] = 150;
                tex0[y, x, 2] = 85;
            }
        }

        textures = new Dictionary<int, byte[,,]> { [0] = tex0 };

        return new TerrainTileTensorPack
        {
            TileName = $"{map}_{tileX}_{tileY}",
            MapName = map,
            TileX = tileX,
            TileY = tileY,
            Height257 = heights,
            MclyTextureIds = texIds,
            MclyLayerMask = layerMask,
            MclyTextureNames = ["Tileset\\Test\\Grass.blp"],
        };
    }

    private static string CreateTempDir(string suffix)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"coreset_{suffix}_{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void TryDeleteDir(string path)
    {
        if (Directory.Exists(path))
        {
            try { Directory.Delete(path, recursive: true); } catch { /* best effort */ }
        }
    }
}
