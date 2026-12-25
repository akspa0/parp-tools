using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class DonorMatcherTests
{
    private static readonly DonorDihedralTransform[] AllD4 =
    [
        DonorDihedralTransform.Identity,
        DonorDihedralTransform.Rot90,
        DonorDihedralTransform.Rot180,
        DonorDihedralTransform.Rot270,
        DonorDihedralTransform.FlipX,
        DonorDihedralTransform.FlipY,
        DonorDihedralTransform.Transpose,
        DonorDihedralTransform.AntiTranspose,
    ];

    [Fact]
    public void TransformGrid257_All8D4_AreInvertibleDistinctAndConsistentWithGrid17()
    {
        float[,] src257 = BuildAsymmetricHeight257(seed: 101);
        float[] src17 = DonorClientIndex.DownsampleHeight257ToOuter17(src257);

        List<float[,]> outputs257 = [];
        foreach (DonorDihedralTransform t in AllD4)
        {
            float[,] forward = DonorClientIndex.TransformGrid257(src257, t);
            DonorDihedralTransform inv = DonorClientIndex.GetInverseTransform(t);
            float[,] roundTrip = DonorClientIndex.TransformGrid257(forward, inv);

            for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
            {
                for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
                    Assert.Equal(src257[y, x], roundTrip[y, x]);
            }

            // Verify TransformGrid17 commutes identically with 16x subsampling of TransformGrid257.
            float[] forward17 = DonorClientIndex.TransformGrid17(src17, t);
            float[] subsampledForward = DonorClientIndex.DownsampleHeight257ToOuter17(forward);
            for (int i = 0; i < DonorClientIndex.OuterHeightCount; i++)
                Assert.Equal(subsampledForward[i], forward17[i]);

            outputs257.Add(forward);
        }

        // Verify all 8 transformed outputs are pairwise distinct on an asymmetric pattern.
        for (int i = 0; i < outputs257.Count; i++)
        {
            for (int j = i + 1; j < outputs257.Count; j++)
            {
                bool anyDiff = false;
                for (int y = 0; y < DonorClientIndex.DenseGridSize && !anyDiff; y += 16)
                    for (int x = 0; x < DonorClientIndex.DenseGridSize; x += 16)
                        if (MathF.Abs(outputs257[i][y, x] - outputs257[j][y, x]) > 1e-4f)
                        {
                            anyDiff = true;
                            break;
                        }

                Assert.True(anyDiff, $"Transforms {AllD4[i]} and {AllD4[j]} unexpectedly produced identical outputs.");
            }
        }

        // Verify cyclic rotation group properties: Rot90^2 == Rot180, Rot90^3 == Rot270, Rot90^4 == Identity.
        float[,] r1 = DonorClientIndex.TransformGrid257(src257, DonorDihedralTransform.Rot90);
        float[,] r2 = DonorClientIndex.TransformGrid257(r1, DonorDihedralTransform.Rot90);
        float[,] r3 = DonorClientIndex.TransformGrid257(r2, DonorDihedralTransform.Rot90);
        float[,] r4 = DonorClientIndex.TransformGrid257(r3, DonorDihedralTransform.Rot90);

        float[,] expected180 = DonorClientIndex.TransformGrid257(src257, DonorDihedralTransform.Rot180);
        float[,] expected270 = DonorClientIndex.TransformGrid257(src257, DonorDihedralTransform.Rot270);

        for (int y = 0; y < DonorClientIndex.DenseGridSize; y += 8)
        {
            for (int x = 0; x < DonorClientIndex.DenseGridSize; x += 8)
            {
                Assert.Equal(expected180[y, x], r2[y, x]);
                Assert.Equal(expected270[y, x], r3[y, x]);
                Assert.Equal(src257[y, x], r4[y, x]);
            }
        }
    }

    [Fact]
    public void TransformGrid17_And_TransformThumb16_All8D4_AreInvertibleAndDistinct()
    {
        float[] src17 = BuildAsymmetricOuter17(seed: 202);
        byte[] src16 = BuildAsymmetricThumb(size: DonorClientIndex.LegacyThumbSize, seed: 303);
        byte[] src32 = BuildAsymmetricThumb32(seed: 304);
        byte[] src8 = BuildAsymmetricThumb(size: 8, seed: 305);

        List<float[]> out17 = [];
        List<byte[]> out16 = [];
        List<byte[]> out32 = [];
        List<byte[]> out8 = [];

        foreach (DonorDihedralTransform t in AllD4)
        {
            DonorDihedralTransform inv = DonorClientIndex.GetInverseTransform(t);

            float[] f17 = DonorClientIndex.TransformGrid17(src17, t);
            float[] rt17 = DonorClientIndex.TransformGrid17(f17, inv);
            Assert.Equal(src17, rt17);
            out17.Add(f17);

            byte[] f16 = DonorClientIndex.TransformThumb16(src16, t);
            byte[] rt16 = DonorClientIndex.TransformThumb16(f16, inv);
            Assert.Equal(src16, rt16);
            out16.Add(f16);

            byte[] f32 = DonorClientIndex.TransformThumb(src32, DonorClientIndex.ThumbSize, t);
            byte[] rt32 = DonorClientIndex.TransformThumb(f32, DonorClientIndex.ThumbSize, inv);
            Assert.Equal(src32, rt32);
            out32.Add(f32);

            byte[] f8 = DonorClientIndex.TransformThumb(src8, 8, t);
            byte[] rt8 = DonorClientIndex.TransformThumb(f8, 8, inv);
            Assert.Equal(src8, rt8);
            out8.Add(f8);
        }

        for (int i = 0; i < AllD4.Length; i++)
        {
            for (int j = i + 1; j < AllD4.Length; j++)
            {
                Assert.False(out17[i].SequenceEqual(out17[j]), $"Outer17 {AllD4[i]} == {AllD4[j]}");
                Assert.False(out16[i].SequenceEqual(out16[j]), $"Thumb16 {AllD4[i]} == {AllD4[j]}");
                Assert.False(out32[i].SequenceEqual(out32[j]), $"Thumb32 {AllD4[i]} == {AllD4[j]}");
                Assert.False(out8[i].SequenceEqual(out8[j]), $"Thumb8 {AllD4[i]} == {AllD4[j]}");
            }
        }

        // Verify Rot90 applied 4 times returns exact identity on Thumb16 and Thumb32.
        byte[] t1 = DonorClientIndex.TransformThumb16(src16, DonorDihedralTransform.Rot90);
        byte[] t2 = DonorClientIndex.TransformThumb16(t1, DonorDihedralTransform.Rot90);
        byte[] t3 = DonorClientIndex.TransformThumb16(t2, DonorDihedralTransform.Rot90);
        byte[] t4 = DonorClientIndex.TransformThumb16(t3, DonorDihedralTransform.Rot90);
        Assert.Equal(src16, t4);
        Assert.Equal(DonorClientIndex.TransformThumb16(src16, DonorDihedralTransform.Rot180), t2);
        Assert.Equal(DonorClientIndex.TransformThumb16(src16, DonorDihedralTransform.Rot270), t3);

        byte[] u1 = DonorClientIndex.TransformThumb32(src32, DonorDihedralTransform.Rot90);
        byte[] u2 = DonorClientIndex.TransformThumb32(u1, DonorDihedralTransform.Rot90);
        byte[] u3 = DonorClientIndex.TransformThumb32(u2, DonorDihedralTransform.Rot90);
        byte[] u4 = DonorClientIndex.TransformThumb32(u3, DonorDihedralTransform.Rot90);
        Assert.Equal(src32, u4);
        Assert.Equal(DonorClientIndex.TransformThumb32(src32, DonorDihedralTransform.Rot180), u2);
        Assert.Equal(DonorClientIndex.TransformThumb32(src32, DonorDihedralTransform.Rot270), u3);
    }

    [Fact]
    public void DonorClientIndex_SaveAndLoad_RoundTripsExactDescriptors()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            float[] outer17 = BuildAsymmetricOuter17(seed: 404);
            DonorClientIndex.ComputeHeightStats(outer17, out float hMean, out float hStd);
            byte[] thumb32 = BuildAsymmetricThumb32(seed: 505);
            float mmStd = DonorClientIndex.ComputeThumbLumaStd(thumb32);

            DonorTileDescriptor fullDonor = new(
                ClientRoot: "synthetic/3.3.5",
                ClientTag: "3.3.5",
                MapName: "Azeroth",
                Format: nameof(ClientMapFormat.StandardLK),
                TileX: 31,
                TileY: 48,
                Outer17: outer17,
                HeightStd: hStd,
                HeightMean: hMean,
                MinimapThumb32Rgb: thumb32,
                MinimapLumaStd: mmStd);

            DonorTileDescriptor heightOnlyAlphaDonor = new(
                ClientRoot: "synthetic/0.5.3",
                ClientTag: "0.5.3",
                MapName: "Kalimdor",
                Format: nameof(ClientMapFormat.Alpha053),
                TileX: 12,
                TileY: 19,
                Outer17: outer17,
                HeightStd: hStd,
                HeightMean: hMean,
                MinimapThumb32Rgb: null,
                MinimapLumaStd: 0f);

            DonorIndexFile original = new(
                Version: DonorClientIndex.CurrentVersion,
                CreatedUtc: new DateTimeOffset(2026, 12, 24, 9, 0, 0, TimeSpan.Zero),
                ClientRoots: ["synthetic/3.3.5", "synthetic/0.5.3"],
                Tiles: [fullDonor, heightOnlyAlphaDonor]);

            string indexPath = Path.Combine(tempDir, "cache", "donors.json");
            DonorClientIndex.Save(indexPath, original);
            DonorIndexFile loaded = DonorClientIndex.Load(indexPath);

            Assert.Equal(2, loaded.Version);
            Assert.Equal(original.Version, loaded.Version);
            Assert.Equal(original.CreatedUtc, loaded.CreatedUtc);
            Assert.Equal(original.ClientRoots, loaded.ClientRoots);
            Assert.Equal(2, loaded.Tiles.Count);

            DonorTileDescriptor loadedFull = loaded.Tiles[0];
            Assert.Equal(fullDonor.ClientRoot, loadedFull.ClientRoot);
            Assert.Equal(fullDonor.ClientTag, loadedFull.ClientTag);
            Assert.Equal(fullDonor.MapName, loadedFull.MapName);
            Assert.Equal(fullDonor.Format, loadedFull.Format);
            Assert.Equal(fullDonor.TileX, loadedFull.TileX);
            Assert.Equal(fullDonor.TileY, loadedFull.TileY);
            Assert.Equal(fullDonor.HeightStd, loadedFull.HeightStd, precision: 4);
            Assert.Equal(fullDonor.HeightMean, loadedFull.HeightMean, precision: 4);
            Assert.Equal(fullDonor.MinimapLumaStd, loadedFull.MinimapLumaStd, precision: 4);
            Assert.NotNull(loadedFull.Outer17);
            Assert.Equal(fullDonor.Outer17!.Length, loadedFull.Outer17!.Length);
            for (int i = 0; i < fullDonor.Outer17.Length; i++)
                Assert.Equal(fullDonor.Outer17[i], loadedFull.Outer17[i], precision: 4);
            Assert.Equal(DonorClientIndex.ThumbRgbByteCount, loadedFull.MinimapThumb32Rgb!.Length);
            Assert.Equal(fullDonor.MinimapThumb32Rgb, loadedFull.MinimapThumb32Rgb);

            DonorTileDescriptor loadedAlpha = loaded.Tiles[1];
            Assert.Equal(nameof(ClientMapFormat.Alpha053), loadedAlpha.Format);
            Assert.Null(loadedAlpha.MinimapThumb32Rgb);
            Assert.Equal(0f, loadedAlpha.MinimapLumaStd);

            // Verify legacy v1 JSON containing MinimapThumb16Rgb (768 bytes) loads and resolves cleanly to 32x32x3.
            byte[] legacyThumb16 = BuildAsymmetricThumb(size: DonorClientIndex.LegacyThumbSize, seed: 506);
            string legacyJson = JsonSerializer.Serialize(new
            {
                Version = 1,
                CreatedUtc = original.CreatedUtc,
                ClientRoots = new[] { "synthetic/3.3.5" },
                Tiles = new[]
                {
                    new
                    {
                        ClientRoot = "synthetic/3.3.5",
                        ClientTag = "3.3.5",
                        MapName = "Azeroth",
                        Format = nameof(ClientMapFormat.StandardLK),
                        TileX = 1,
                        TileY = 2,
                        Outer17 = outer17,
                        HeightStd = hStd,
                        HeightMean = hMean,
                        MinimapThumb16Rgb = legacyThumb16,
                        MinimapLumaStd = DonorClientIndex.ComputeThumbLumaStd(legacyThumb16),
                    },
                },
            });
            string legacyPath = Path.Combine(tempDir, "cache", "donors_v1.json");
            File.WriteAllText(legacyPath, legacyJson);
            DonorIndexFile loadedLegacy = DonorClientIndex.Load(legacyPath);
            DonorTileDescriptor legacyTile = Assert.Single(loadedLegacy.Tiles);
            byte[]? resolved32 = DonorClientIndex.ResolveThumb32Rgb(legacyTile);
            Assert.NotNull(resolved32);
            Assert.Equal(DonorClientIndex.ThumbRgbByteCount, resolved32!.Length);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void MatchInMemory_ExactWdlZShiftedAndRot90_FindsExactDonorAndTransform()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 10);
        DonorTileDescriptor truth = pool[3];

        float[] rotatedShiftedWdl = DonorClientIndex.TransformGrid17(truth.Outer17!, DonorDihedralTransform.Rot90);
        for (int i = 0; i < rotatedShiftedWdl.Length; i++)
            rotatedShiftedWdl[i] += 45.0f;

        byte[] rotatedMm = DonorClientIndex.TransformThumb32(truth.MinimapThumb32Rgb!, DonorDihedralTransform.Rot90);

        TargetTileSignals target = new(
            TileX: 22,
            TileY: 31,
            TargetWdl17: rotatedShiftedWdl,
            TargetMinimap32Rgb: rotatedMm);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [target],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true);

        Assert.Equal(1, manifest.TargetTileCount);
        Assert.Equal(1, manifest.MatchedExactOrHigh);
        Assert.Equal(0, manifest.MatchedMedium);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.True(row.HasTargetWdl);
        Assert.True(row.HasTargetMinimap);
        Assert.NotNull(row.Best);

        DonorCandidateMatch best = row.Best!;
        Assert.Equal(truth.MapName, best.DonorMap);
        Assert.Equal(truth.TileX, best.DonorTileX);
        Assert.Equal(truth.TileY, best.DonorTileY);
        Assert.Equal(nameof(DonorDihedralTransform.Rot90), best.Transform);
        Assert.True(best.HeightCorr > 0.999f, $"Expected HeightCorr > 0.999, got {best.HeightCorr}");
        Assert.InRange(best.ZScale, 0.99f, 1.01f);
        Assert.InRange(best.ZOffset, 44.9f, 45.1f);
        Assert.InRange(best.HeightRmseYd, 0f, 0.05f);
        Assert.True(best.MinimapCorr > 0.999f, $"Expected MinimapCorr > 0.999, got {best.MinimapCorr}");
        Assert.Equal("Exact", best.Confidence);
    }

    [Fact]
    public void MatchInMemory_WdlOnlyTargetWithoutMinimap_FindsExactDonor()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 10);
        DonorTileDescriptor truth = pool[6];

        float[] flippedShiftedWdl = DonorClientIndex.TransformGrid17(truth.Outer17!, DonorDihedralTransform.FlipX);
        for (int i = 0; i < flippedShiftedWdl.Length; i++)
            flippedShiftedWdl[i] -= 18.5f;

        TargetTileSignals target = new(
            TileX: 47,
            TileY: 21,
            TargetWdl17: flippedShiftedWdl,
            TargetPredHeight17: null,
            TargetMinimap32Rgb: null,
            TargetAlbedo32Rgb: null);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [target],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.True(row.HasTargetWdl);
        Assert.False(row.HasTargetMinimap);
        Assert.NotNull(row.Best);

        DonorCandidateMatch best = row.Best!;
        Assert.Equal(truth.MapName, best.DonorMap);
        Assert.Equal(truth.TileX, best.DonorTileX);
        Assert.Equal(truth.TileY, best.DonorTileY);
        Assert.Equal(nameof(DonorDihedralTransform.FlipX), best.Transform);
        Assert.True(best.HeightCorr > 0.999f);
        Assert.InRange(best.ZOffset, -18.6f, -18.4f);
        Assert.Equal("Exact", best.Confidence);
    }

    [Fact]
    public void MatchEndToEnd_MinimapOnlyTargetWithStage2Preds_FindsExactDonorFromSavedIndex()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            // Build synthetic donor pool with one donor backed by a known 257x257 heightfield + 256x256 minimap.
            List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 10);
            int targetIdx = 4;
            float[,] truthHeight257 = BuildAsymmetricHeight257(seed: 777);
            float[] truthOuter17 = DonorClientIndex.DownsampleHeight257ToOuter17(truthHeight257);
            DonorClientIndex.ComputeHeightStats(truthOuter17, out float hMean, out float hStd);
            byte[] truthThumb32 = BuildAsymmetricThumb32(seed: 888);
            float mmStd = DonorClientIndex.ComputeThumbLumaStd(truthThumb32);

            DonorTileDescriptor truth = new(
                ClientRoot: "synthetic/3.3.5",
                ClientTag: "3.3.5",
                MapName: "Kalimdor",
                Format: nameof(ClientMapFormat.StandardLK),
                TileX: 28,
                TileY: 35,
                Outer17: truthOuter17,
                HeightStd: hStd,
                HeightMean: hMean,
                MinimapThumb32Rgb: truthThumb32,
                MinimapLumaStd: mmStd);
            pool[targetIdx] = truth;

            string indexPath = Path.Combine(tempDir, "donor_index.json");
            DonorClientIndex.Save(
                indexPath,
                new DonorIndexFile(DonorClientIndex.CurrentVersion, DateTimeOffset.UtcNow, ["synthetic/3.3.5"], pool));

            // Create a minimap-only Stage 2 prediction folder (NO target WDL!) transformed by Rot270,
            // with slight noise on h_mcvt_pred.npy and realistic albedo/input PNGs.
            string predTileDir = Path.Combine(tempDir, "preds", "development", "14_19");
            Directory.CreateDirectory(predTileDir);

            float[,] predHeight = DonorClientIndex.TransformGrid257(truthHeight257, DonorDihedralTransform.Rot270);
            Random rng = new(12345);
            for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
            {
                for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
                    predHeight[y, x] = (predHeight[y, x] * 0.85f) + 12f + ((float)(rng.NextDouble() - 0.5) * 4.0f);
            }
            NpyWriter.Write(Path.Combine(predTileDir, "h_mcvt_pred.npy"), predHeight);

            byte[] rotatedThumb = DonorClientIndex.TransformThumb32(truthThumb32, DonorDihedralTransform.Rot270);
            SaveUpscaledThumbAsPng(rotatedThumb, Path.Combine(predTileDir, "i_input.png"), scale: 8, jitterSeed: 99, maxJitter: 6);
            SaveUpscaledThumbAsPng(rotatedThumb, Path.Combine(predTileDir, "a_albedo_pred.png"), scale: 8, jitterSeed: 100, maxJitter: 4);

            string manifestPath = Path.Combine(tempDir, "out", "matches.json");
            using StringWriter stdout = new();
            using StringWriter stderr = new();

            DonorMatchManifest manifest = DonorMatcherCommand.Match(
                new DonorMatchOptions(
                    MapName: "development",
                    ClientRoots: [],
                    IndexPath: indexPath,
                    GuideMapDir: null,
                    PredDir: Path.Combine(tempDir, "preds"),
                    MinimapDir: null,
                    OutputManifestPath: manifestPath,
                    TopK: 3,
                    MinCombinedScore: 0.72f,
                    AllowD4Rotations: true),
                output: stdout,
                error: stderr);

            Assert.True(File.Exists(manifestPath));
            Assert.Equal(1, manifest.TargetTileCount);

            TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
            Assert.Equal(14, row.TileX);
            Assert.Equal(19, row.TileY);
            Assert.False(row.HasTargetWdl);
            Assert.True(row.HasTargetPred);
            Assert.True(row.HasTargetMinimap);
            Assert.NotNull(row.Best);

            DonorCandidateMatch best = row.Best!;
            Assert.Equal(truth.MapName, best.DonorMap);
            Assert.Equal(truth.TileX, best.DonorTileX);
            Assert.Equal(truth.TileY, best.DonorTileY);
            Assert.Equal(nameof(DonorDihedralTransform.Rot270), best.Transform);
            Assert.True(best.CombinedScore >= 0.85f, $"Expected CombinedScore >= 0.85, got {best.CombinedScore}");
            Assert.True(best.MinimapCorr > 0.90f, $"Expected MinimapCorr > 0.90, got {best.MinimapCorr}");
            Assert.True(best.AlbedoCorr > 0.90f, $"Expected AlbedoCorr > 0.90, got {best.AlbedoCorr}");
            Assert.True(best.HeightCorr > 0.95f, $"Expected HeightCorr > 0.95, got {best.HeightCorr}");
            Assert.Contains(best.Confidence, new[] { "Exact", "High" });

            // Verify written JSON manifest is valid and deserializable.
            DonorMatchManifest? roundTripped = JsonSerializer.Deserialize<DonorMatchManifest>(File.ReadAllText(manifestPath));
            Assert.NotNull(roundTripped);
            TargetDonorMatchRow roundTrippedRow = Assert.Single(roundTripped!.Tiles);
            Assert.Equal(truth.TileX, roundTrippedRow.Best!.DonorTileX);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void MatchInMemory_UnrelatedNoiseTarget_ProducesZeroFalsePositives()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 16);

        Random rng = new(99991);
        float[] randomWdl = new float[DonorClientIndex.OuterHeightCount];
        for (int i = 0; i < randomWdl.Length; i++)
            randomWdl[i] = (float)(rng.NextDouble() * 140.0 - 40.0);

        byte[] randomMm = new byte[DonorClientIndex.ThumbRgbByteCount];
        rng.NextBytes(randomMm);

        TargetTileSignals unrelated = new(
            TileX: 5,
            TileY: 8,
            TargetWdl17: randomWdl,
            TargetMinimap32Rgb: randomMm);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [unrelated],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true);

        Assert.Equal(1, manifest.TargetTileCount);
        Assert.Equal(0, manifest.MatchedExactOrHigh);
        Assert.Equal(0, manifest.MatchedMedium);
        Assert.Equal(0, manifest.MatchedChunkPatches);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.Null(row.Best);
        Assert.Null(row.ChunkPatches);
        Assert.NotEmpty(row.TopCandidates);
        Assert.All(row.TopCandidates, static c => Assert.Equal("None", c.Confidence));
        Assert.All(row.TopCandidates, static c => Assert.True(c.CombinedScore < 0.72f));
    }

    [Fact]
    public void Match_SkipRealAdts_ExcludesRootAdtTilesWhileMatchingWdlOnlyTiles()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 6);
            DonorTileDescriptor truth = pool[2];

            string indexPath = Path.Combine(tempDir, "index.json");
            DonorClientIndex.Save(
                indexPath,
                new DonorIndexFile(DonorClientIndex.CurrentVersion, DateTimeOffset.UtcNow, ["synthetic/3.3.5"], pool));

            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            short[] outerShorts = new short[DonorClientIndex.OuterHeightCount];
            for (int i = 0; i < outerShorts.Length; i++)
                outerShorts[i] = (short)MathF.Round(truth.Outer17![i]);
            short[] innerShorts = new short[16 * 16];

            // Write WDL containing BOTH (10, 10) [which has a real root ADT] and (11, 10) [missing ADT].
            WdlWriter.Write(
                Path.Combine(guideDir, "development.wdl"),
                [
                    new WdlHeightTile(10, 10, outerShorts, innerShorts),
                    new WdlHeightTile(11, 10, outerShorts, innerShorts),
                ]);

            // Place a dummy root ADT file for (10, 10) only.
            File.WriteAllBytes(Path.Combine(guideDir, "development_10_10.adt"), [0x52, 0x45, 0x56, 0x4D]);

            DonorMatchManifest manifest = DonorMatcherCommand.Match(
                new DonorMatchOptions(
                    MapName: "development",
                    ClientRoots: [],
                    IndexPath: indexPath,
                    GuideMapDir: guideDir,
                    SkipRealAdts: true),
                output: TextWriter.Null,
                error: TextWriter.Null);

            TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
            Assert.Equal(11, row.TileX);
            Assert.Equal(10, row.TileY);
            Assert.NotNull(row.Best);
            Assert.Equal(truth.TileX, row.Best!.DonorTileX);
            Assert.Equal(truth.TileY, row.Best.DonorTileY);
            Assert.Equal("Exact", row.Best.Confidence);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void LoadDonorChunkPatch_And_TransformGrid65_All8D4_AreExact()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const string mapName = "Northrend";
            const int tileX = 10;
            const int tileY = 12;
            const int donorChunkX = 8;
            const int donorChunkY = 4;
            const int sizeChunks = 4;

            float[,] src257 = BuildAsymmetricHeight257(seed: 1337);

            // Write an authentic loose LK v18 ADT under tempDir/World/Maps/Northrend/Northrend_10_12.adt.
            string mapDir = Path.Combine(tempDir, "World", "Maps", mapName);
            Directory.CreateDirectory(mapDir);
            string adtPath = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}.adt");
            LkAdtData adt = BuildSyntheticLkAdt(mapName, tileX, tileY, src257);
            LkAdtWriter.Write(adtPath, adt, MapConversionTargetFormat.LkAdtV18);

            using ViewerClientSession session = new(tempDir);

            float[,]? native257 = DonorClientIndex.LoadDonorHeight257(
                session,
                mapName,
                nameof(ClientMapFormat.StandardLK),
                tileX,
                tileY,
                DonorDihedralTransform.Identity);
            Assert.NotNull(native257);

            float[,] expectedPatch65 = DonorClientIndex.ExtractSubGrid(native257!, donorChunkX, donorChunkY, sizeChunks);
            Assert.Equal(65, expectedPatch65.GetLength(0));
            Assert.Equal(65, expectedPatch65.GetLength(1));

            float[] nativeOuter17 = DonorClientIndex.DownsampleHeight257ToOuter17(native257!);
            float[] expectedOuter5 = DonorClientIndex.ExtractOuterSubGrid(nativeOuter17, donorChunkX, donorChunkY, sizeChunks);

            List<float[,]> outputs65 = [];
            foreach (DonorDihedralTransform t in AllD4)
            {
                float[,]? loadedPatch = DonorClientIndex.LoadDonorChunkPatch(
                    session,
                    mapName,
                    nameof(ClientMapFormat.StandardLK),
                    tileX,
                    tileY,
                    donorChunkX,
                    donorChunkY,
                    sizeChunks,
                    t);

                Assert.NotNull(loadedPatch);
                Assert.Equal(65, loadedPatch!.GetLength(0));
                Assert.Equal(65, loadedPatch.GetLength(1));

                float[,] transformedExpected = DonorClientIndex.TransformGrid(expectedPatch65, t);
                for (int y = 0; y < 65; y++)
                {
                    for (int x = 0; x < 65; x++)
                        Assert.Equal(transformedExpected[y, x], loadedPatch[y, x], precision: 5);
                }

                // Verify invertibility on 65x65.
                DonorDihedralTransform inv = DonorClientIndex.GetInverseTransform(t);
                float[,] roundTripped = DonorClientIndex.TransformGrid(loadedPatch, inv);
                for (int y = 0; y < 65; y++)
                {
                    for (int x = 0; x < 65; x++)
                        Assert.Equal(expectedPatch65[y, x], roundTripped[y, x], precision: 5);
                }

                // Verify 5x5 outer patch transform commutes identically with step-16 subsampling of the 65x65 patch.
                float[] transformedOuter5 = DonorClientIndex.TransformFlatGrid(expectedOuter5, 5, t);
                for (int r = 0; r < 5; r++)
                {
                    for (int c = 0; c < 5; c++)
                        Assert.Equal(transformedOuter5[(r * 5) + c], loadedPatch[r * 16, c * 16], precision: 5);
                }

                outputs65.Add(loadedPatch);
            }

            // All 8 D4 orientations must be pairwise distinct on the asymmetric 65x65 patch.
            for (int i = 0; i < outputs65.Count; i++)
            {
                for (int j = i + 1; j < outputs65.Count; j++)
                {
                    bool anyDiff = false;
                    for (int y = 0; y < 65 && !anyDiff; y += 8)
                    {
                        for (int x = 0; x < 65; x += 8)
                        {
                            if (MathF.Abs(outputs65[i][y, x] - outputs65[j][y, x]) > 1e-4f)
                            {
                                anyDiff = true;
                                break;
                            }
                        }
                    }

                    Assert.True(anyDiff, $"65x65 transforms {AllD4[i]} and {AllD4[j]} unexpectedly produced identical outputs.");
                }
            }
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void MatchChunkPatchesInMemory_ShiftedAndRotated4x4ChunkFromAnotherMap_FindsExactDonorChunkAndZOffset()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 8);

        // Build distinctive Northrend (10, 12) donor tile with unrelated surrounding hills
        // and a sharp asymmetric mountain specifically in 4x4 chunk patch (8, 4).
        float[] northrendOuter17 = BuildAsymmetricOuter17(seed: 4100);
        float[] mountain5x5 = BuildAsymmetricPatch5x5(seed: 4200);
        StampOuterSubGrid(northrendOuter17, mountain5x5, chunkX: 8, chunkY: 4, sizeChunks: 4);
        DonorClientIndex.ComputeHeightStats(northrendOuter17, out float nrMean, out float nrStd);

        byte[] northrendThumb32 = BuildAsymmetricThumb32(seed: 4300);
        byte[] mountainThumb8 = BuildAsymmetricThumb(size: 8, seed: 4400);
        StampThumbSubPatch(northrendThumb32, DonorClientIndex.ThumbSize, mountainThumb8, chunkX: 8, chunkY: 4, sizeChunks: 4);
        float nrMmStd = DonorClientIndex.ComputeThumbLumaStd(northrendThumb32);

        DonorTileDescriptor northrendDonor = new(
            ClientRoot: "synthetic/3.3.5",
            ClientTag: "3.3.5",
            MapName: "Northrend",
            Format: nameof(ClientMapFormat.StandardLK),
            TileX: 10,
            TileY: 12,
            Outer17: northrendOuter17,
            HeightStd: nrStd,
            HeightMean: nrMean,
            MinimapThumb32Rgb: northrendThumb32,
            MinimapLumaStd: nrMmStd);
        pool.Add(northrendDonor);

        // Build target development (30, 30) where all other quadrants are unrelated noise,
        // and ONLY quadrant (0, 12) holds the Northrend (8, 4) mountain rotated Rot90 and shifted +35 yd.
        float[] targetWdl17 = BuildRandomNoiseOuter17(seed: 9001);
        float[] rotatedShiftedMountain5x5 = DonorClientIndex.TransformFlatGrid(mountain5x5, 5, DonorDihedralTransform.Rot90);
        for (int i = 0; i < rotatedShiftedMountain5x5.Length; i++)
            rotatedShiftedMountain5x5[i] += 35.0f;
        StampOuterSubGrid(targetWdl17, rotatedShiftedMountain5x5, chunkX: 0, chunkY: 12, sizeChunks: 4);

        byte[] targetMm32 = BuildRandomNoiseThumb32(seed: 9002);
        byte[] rotatedMountainThumb8 = DonorClientIndex.TransformThumb(mountainThumb8, 8, DonorDihedralTransform.Rot90);
        StampThumbSubPatch(targetMm32, DonorClientIndex.ThumbSize, rotatedMountainThumb8, chunkX: 0, chunkY: 12, sizeChunks: 4);

        TargetTileSignals targetWithVisual = new(
            TileX: 30,
            TileY: 30,
            TargetWdl17: targetWdl17,
            TargetMinimap32Rgb: targetMm32);

        // Test both Granularity.Both and Granularity.Chunk4.
        foreach (DonorMatchGranularity granularity in new[] { DonorMatchGranularity.Both, DonorMatchGranularity.Chunk4 })
        {
            DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
                "development",
                pool,
                [targetWithVisual],
                topK: 3,
                minCombinedScore: 0.72f,
                allowD4Rotations: true,
                granularity: granularity,
                chunkStride: 4);

            Assert.Equal(granularity.ToString(), manifest.Granularity);
            Assert.Equal(0, manifest.MatchedExactOrHigh);
            Assert.Equal(0, manifest.MatchedMedium);
            Assert.True(manifest.MatchedChunkPatches >= 1, $"Expected >= 1 matched chunk patch in {granularity} mode.");

            TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
            Assert.Equal(30, row.TileX);
            Assert.Equal(30, row.TileY);
            Assert.Null(row.Best);
            Assert.NotNull(row.ChunkPatches);

            TargetChunkPatchMatchRow quad = Assert.Single(row.ChunkPatches!, static p => p.TargetChunkX == 0 && p.TargetChunkY == 12);
            Assert.Equal(4, quad.SizeChunks);
            Assert.True(quad.HasTargetWdl);
            Assert.NotNull(quad.Best);

            DonorChunkCandidateMatch best = quad.Best!;
            Assert.Equal("Northrend", best.DonorMap);
            Assert.Equal(10, best.DonorTileX);
            Assert.Equal(12, best.DonorTileY);
            Assert.Equal(8, best.DonorChunkX);
            Assert.Equal(4, best.DonorChunkY);
            Assert.Equal(4, best.SizeChunks);
            Assert.Equal("rot90", best.Transform.ToLowerInvariant());
            Assert.True(best.HeightCorr > 0.999f, $"Expected HeightCorr > 0.999, got {best.HeightCorr}");
            Assert.InRange(best.ZScale, 0.99f, 1.01f);
            Assert.InRange(best.ZOffset, 34.9f, 35.1f);
            Assert.InRange(best.HeightRmseYd, 0f, 0.05f);
            Assert.True(best.MinimapCorr > 0.999f, $"Expected MinimapCorr > 0.999, got {best.MinimapCorr}");
            Assert.Equal("Exact", best.Confidence);
        }

        // Also verify height-only (no visual) WDL quadrant match recovers exact donor chunk and +35 yd ZOffset.
        TargetTileSignals targetHeightOnly = new(
            TileX: 30,
            TileY: 30,
            TargetWdl17: targetWdl17,
            TargetMinimap32Rgb: null,
            TargetAlbedo32Rgb: null);

        DonorMatchManifest heightOnlyManifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [targetHeightOnly],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true,
            granularity: DonorMatchGranularity.Both,
            chunkStride: 4);

        TargetDonorMatchRow hoRow = Assert.Single(heightOnlyManifest.Tiles);
        Assert.Null(hoRow.Best);
        Assert.NotNull(hoRow.ChunkPatches);
        TargetChunkPatchMatchRow hoQuad = Assert.Single(hoRow.ChunkPatches!, static p => p.TargetChunkX == 0 && p.TargetChunkY == 12);
        Assert.Equal("Northrend", hoQuad.Best!.DonorMap);
        Assert.Equal(10, hoQuad.Best.DonorTileX);
        Assert.Equal(12, hoQuad.Best.DonorTileY);
        Assert.Equal(8, hoQuad.Best.DonorChunkX);
        Assert.Equal(4, hoQuad.Best.DonorChunkY);
        Assert.Equal("rot90", hoQuad.Best.Transform.ToLowerInvariant());
        Assert.InRange(hoQuad.Best.ZOffset, 34.9f, 35.1f);
        Assert.True(hoQuad.Best.HeightCorr > 0.999f);
        Assert.Equal("Exact", hoQuad.Best.Confidence);
    }

    [Fact]
    public void MatchChunkPatchesInMemory_MinimapOnlyChunkPatchWithoutWdl_FindsDonorViaVisualAndPredRelief()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 8);

        // Donor tile Kalimdor (24, 18) with distinctive 4x4 chunk patch at (4, 8).
        float[] kalimdorOuter17 = BuildAsymmetricOuter17(seed: 5100);
        float[] donorPatch5x5 = BuildAsymmetricPatch5x5(seed: 5200);
        StampOuterSubGrid(kalimdorOuter17, donorPatch5x5, chunkX: 4, chunkY: 8, sizeChunks: 4);
        DonorClientIndex.ComputeHeightStats(kalimdorOuter17, out float kMean, out float kStd);

        byte[] kalimdorThumb32 = BuildAsymmetricThumb32(seed: 5300);
        byte[] donorPatchThumb8 = BuildAsymmetricThumb(size: 8, seed: 5400);
        StampThumbSubPatch(kalimdorThumb32, DonorClientIndex.ThumbSize, donorPatchThumb8, chunkX: 4, chunkY: 8, sizeChunks: 4);
        float kMmStd = DonorClientIndex.ComputeThumbLumaStd(kalimdorThumb32);

        DonorTileDescriptor kalimdorDonor = new(
            ClientRoot: "synthetic/3.3.5",
            ClientTag: "3.3.5",
            MapName: "Kalimdor",
            Format: nameof(ClientMapFormat.StandardLK),
            TileX: 24,
            TileY: 18,
            Outer17: kalimdorOuter17,
            HeightStd: kStd,
            HeightMean: kMean,
            MinimapThumb32Rgb: kalimdorThumb32,
            MinimapLumaStd: kMmStd);
        pool.Add(kalimdorDonor);

        // Target tile has NO WDL — only noisy Stage 2 predicted relief + distinctive 8x8 minimap/albedo in quadrant (12, 4).
        float[] targetPred17 = BuildRandomNoiseOuter17(seed: 9101);
        float[] flippedPred5x5 = DonorClientIndex.TransformFlatGrid(donorPatch5x5, 5, DonorDihedralTransform.FlipX);
        Random noiseRng = new(9102);
        for (int i = 0; i < flippedPred5x5.Length; i++)
            flippedPred5x5[i] = (flippedPred5x5[i] * 0.85f) + 20.0f + ((float)(noiseRng.NextDouble() - 0.5) * 5.0f);
        StampOuterSubGrid(targetPred17, flippedPred5x5, chunkX: 12, chunkY: 4, sizeChunks: 4);

        byte[] targetMm32 = BuildRandomNoiseThumb32(seed: 9103);
        byte[] targetAlb32 = BuildRandomNoiseThumb32(seed: 9104);
        byte[] flippedThumb8 = DonorClientIndex.TransformThumb(donorPatchThumb8, 8, DonorDihedralTransform.FlipX);
        byte[] jitteredMm8 = AddByteJitter(flippedThumb8, seed: 9105, maxJitter: 6);
        byte[] jitteredAlb8 = AddByteJitter(flippedThumb8, seed: 9106, maxJitter: 4);
        StampThumbSubPatch(targetMm32, DonorClientIndex.ThumbSize, jitteredMm8, chunkX: 12, chunkY: 4, sizeChunks: 4);
        StampThumbSubPatch(targetAlb32, DonorClientIndex.ThumbSize, jitteredAlb8, chunkX: 12, chunkY: 4, sizeChunks: 4);

        TargetTileSignals target = new(
            TileX: 41,
            TileY: 17,
            TargetWdl17: null,
            TargetPredHeight17: targetPred17,
            TargetMinimap32Rgb: targetMm32,
            TargetAlbedo32Rgb: targetAlb32);

        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [target],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true,
            granularity: DonorMatchGranularity.Both,
            chunkStride: 4);

        Assert.Equal(0, manifest.MatchedExactOrHigh);
        Assert.True(manifest.MatchedChunkPatches >= 1);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.False(row.HasTargetWdl);
        Assert.True(row.HasTargetPred);
        Assert.True(row.HasTargetMinimap);
        Assert.Null(row.Best);
        Assert.NotNull(row.ChunkPatches);

        TargetChunkPatchMatchRow quad = Assert.Single(row.ChunkPatches!, static p => p.TargetChunkX == 12 && p.TargetChunkY == 4);
        Assert.False(quad.HasTargetWdl);
        Assert.Equal(4, quad.SizeChunks);
        Assert.NotNull(quad.Best);

        DonorChunkCandidateMatch best = quad.Best!;
        Assert.Equal("Kalimdor", best.DonorMap);
        Assert.Equal(24, best.DonorTileX);
        Assert.Equal(18, best.DonorTileY);
        Assert.Equal(4, best.DonorChunkX);
        Assert.Equal(8, best.DonorChunkY);
        Assert.Equal(nameof(DonorDihedralTransform.FlipX), best.Transform);
        Assert.True(best.MinimapCorr > 0.90f, $"Expected MinimapCorr > 0.90, got {best.MinimapCorr}");
        Assert.True(best.AlbedoCorr > 0.90f, $"Expected AlbedoCorr > 0.90, got {best.AlbedoCorr}");
        Assert.True(best.HeightCorr > 0.90f, $"Expected HeightCorr > 0.90, got {best.HeightCorr}");
        Assert.True(best.CombinedScore >= 0.85f, $"Expected CombinedScore >= 0.85, got {best.CombinedScore}");
        Assert.Contains(best.Confidence, new[] { "Exact", "High" });
    }

    [Fact]
    public void ParseGranularity_AcceptsAllSupportedModesIncludingChunk2AndMulti()
    {
        Assert.Equal(DonorMatchGranularity.Both, DonorMatcherCommand.ParseGranularity(null));
        Assert.Equal(DonorMatchGranularity.Tile, DonorMatcherCommand.ParseGranularity("tile"));
        Assert.Equal(DonorMatchGranularity.Chunk4, DonorMatcherCommand.ParseGranularity("chunk4"));
        Assert.Equal(DonorMatchGranularity.Chunk2, DonorMatcherCommand.ParseGranularity("chunk2"));
        Assert.Equal(DonorMatchGranularity.Both, DonorMatcherCommand.ParseGranularity("both"));
        Assert.Equal(DonorMatchGranularity.Multi, DonorMatcherCommand.ParseGranularity("MULTI"));
        Assert.Throws<ArgumentException>(() => DonorMatcherCommand.ParseGranularity("invalid"));
    }

    [Fact]
    public void MatchInMemory_GranularityMultiAndChunk2_Finds2x2CraggyRockRotated180WithZOffset()
    {
        List<DonorTileDescriptor> pool = BuildSyntheticDonorPool(count: 8);

        // Build distinctive Expansion01 (15, 20) donor tile with unrelated surrounding terrain
        // and a sharp asymmetric 2x2-chunk (3x3 outer height, 4x4 RGB) craggy rock feature at chunk (6, 10).
        float[] exp01Outer17 = BuildAsymmetricOuter17(seed: 6100);
        float[] rock3x3 = BuildAsymmetricCraggyPatch3x3(seed: 6200);
        StampOuterSubGrid(exp01Outer17, rock3x3, chunkX: 6, chunkY: 10, sizeChunks: 2);
        DonorClientIndex.ComputeHeightStats(exp01Outer17, out float expMean, out float expStd);

        byte[] exp01Thumb32 = BuildAsymmetricThumb32(seed: 6300);
        byte[] rockThumb4 = BuildAsymmetricThumb(size: 4, seed: 6400);
        StampThumbSubPatch(exp01Thumb32, DonorClientIndex.ThumbSize, rockThumb4, chunkX: 6, chunkY: 10, sizeChunks: 2);
        float expMmStd = DonorClientIndex.ComputeThumbLumaStd(exp01Thumb32);

        DonorTileDescriptor exp01Donor = new(
            ClientRoot: "synthetic/3.3.5",
            ClientTag: "3.3.5",
            MapName: "Expansion01",
            Format: nameof(ClientMapFormat.StandardLK),
            TileX: 15,
            TileY: 20,
            Outer17: exp01Outer17,
            HeightStd: expStd,
            HeightMean: expMean,
            MinimapThumb32Rgb: exp01Thumb32,
            MinimapLumaStd: expMmStd);
        pool.Add(exp01Donor);

        // Build target tile (40, 40) with unrelated noise everywhere else so neither whole-tile nor 4x4-chunk matches,
        // and ONLY 2x2 chunk (2, 2) holds the Expansion01 (6, 10) craggy rock rotated Rot180 and shifted +27.5 yd.
        const float expectedZOffset = 27.5f;
        float[] targetWdl17 = BuildRandomNoiseOuter17(seed: 9501);
        float[] rotatedShiftedRock3x3 = DonorClientIndex.TransformFlatGrid(rock3x3, 3, DonorDihedralTransform.Rot180);
        for (int i = 0; i < rotatedShiftedRock3x3.Length; i++)
            rotatedShiftedRock3x3[i] += expectedZOffset;
        StampOuterSubGrid(targetWdl17, rotatedShiftedRock3x3, chunkX: 2, chunkY: 2, sizeChunks: 2);

        byte[] targetMm32 = BuildRandomNoiseThumb32(seed: 9502);
        byte[] rotatedRockThumb4 = DonorClientIndex.TransformThumb(rockThumb4, 4, DonorDihedralTransform.Rot180);
        StampThumbSubPatch(targetMm32, DonorClientIndex.ThumbSize, rotatedRockThumb4, chunkX: 2, chunkY: 2, sizeChunks: 2);

        TargetTileSignals target = new(
            TileX: 40,
            TileY: 40,
            TargetWdl17: targetWdl17,
            TargetMinimap32Rgb: targetMm32);

        foreach (DonorMatchGranularity granularity in new[] { DonorMatchGranularity.Multi, DonorMatchGranularity.Chunk2 })
        {
            DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
                "development",
                pool,
                [target],
                topK: 3,
                minCombinedScore: 0.72f,
                allowD4Rotations: true,
                granularity: granularity,
                chunkStride: 4);

            Assert.Equal(granularity.ToString(), manifest.Granularity);
            Assert.Equal(0, manifest.MatchedExactOrHigh);
            Assert.Equal(0, manifest.MatchedMedium);
            Assert.True(manifest.MatchedChunkPatches >= 1, $"Expected >= 1 matched 2x2 chunk patch in {granularity} mode.");

            TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
            Assert.Equal(40, row.TileX);
            Assert.Equal(40, row.TileY);
            Assert.Null(row.Best);
            Assert.NotNull(row.ChunkPatches);

            // Parent 4x4 quadrant (0, 0) must NOT have matched at 4x4 because surroundings are unrelated.
            Assert.DoesNotContain(row.ChunkPatches!, static p => p.SizeChunks == 4 && p.TargetChunkX == 0 && p.TargetChunkY == 0);

            TargetChunkPatchMatchRow finePatch = Assert.Single(
                row.ChunkPatches!,
                static p => p.SizeChunks == 2 && p.TargetChunkX == 2 && p.TargetChunkY == 2);
            Assert.True(finePatch.HasTargetWdl);
            Assert.NotNull(finePatch.Best);

            DonorChunkCandidateMatch best = finePatch.Best!;
            Assert.Equal("Expansion01", best.DonorMap);
            Assert.Equal(15, best.DonorTileX);
            Assert.Equal(20, best.DonorTileY);
            Assert.Equal(6, best.DonorChunkX);
            Assert.Equal(10, best.DonorChunkY);
            Assert.Equal(2, best.SizeChunks);
            Assert.Equal("rot180", best.Transform.ToLowerInvariant());
            Assert.True(best.HeightCorr > 0.999f, $"Expected HeightCorr > 0.999, got {best.HeightCorr}");
            Assert.InRange(best.ZScale, 0.99f, 1.01f);
            Assert.InRange(best.ZOffset, expectedZOffset - 0.1f, expectedZOffset + 0.1f);
            Assert.InRange(best.HeightRmseYd, 0f, 0.05f);
            Assert.True(best.MinimapCorr > 0.999f, $"Expected MinimapCorr > 0.999, got {best.MinimapCorr}");
            Assert.Equal("Exact", best.Confidence);
        }

        // Also verify height-only 2x2 matching recovers the exact craggy feature (heightStd >= 4.0 yd, heightCorr >= 0.93).
        TargetTileSignals heightOnlyTarget = new(
            TileX: 40,
            TileY: 40,
            TargetWdl17: targetWdl17,
            TargetMinimap32Rgb: null,
            TargetAlbedo32Rgb: null);

        DonorMatchManifest heightOnlyManifest = DonorMatcherCommand.MatchInMemory(
            "development",
            pool,
            [heightOnlyTarget],
            topK: 3,
            minCombinedScore: 0.72f,
            allowD4Rotations: true,
            granularity: DonorMatchGranularity.Multi,
            chunkStride: 4);

        TargetDonorMatchRow hoRow = Assert.Single(heightOnlyManifest.Tiles);
        Assert.NotNull(hoRow.ChunkPatches);
        TargetChunkPatchMatchRow hoPatch = Assert.Single(
            hoRow.ChunkPatches!,
            static p => p.SizeChunks == 2 && p.TargetChunkX == 2 && p.TargetChunkY == 2);
        Assert.Equal("Expansion01", hoPatch.Best!.DonorMap);
        Assert.Equal(15, hoPatch.Best.DonorTileX);
        Assert.Equal(20, hoPatch.Best.DonorTileY);
        Assert.Equal(6, hoPatch.Best.DonorChunkX);
        Assert.Equal(10, hoPatch.Best.DonorChunkY);
        Assert.Equal("rot180", hoPatch.Best.Transform.ToLowerInvariant());
        Assert.InRange(hoPatch.Best.ZOffset, expectedZOffset - 0.1f, expectedZOffset + 0.1f);
        Assert.True(hoPatch.Best.HeightCorr > 0.999f);
        Assert.Equal("Exact", hoPatch.Best.Confidence);
    }

    [Fact]
    public void GuidedDonorTile_MicroReliefGrafting_PreservesMacroWdlPlateauAddsInnerReliefAndZeroSeamError()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const float plateauZ = 100.0f;
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Write 2 adjacent plateau WDL tiles (20, 20) & (21, 20) at Z = 100 yd, plus disjoint flat ocean tile (25, 20) at Z = 0 yd.
            short[] plateauOuter = new short[DonorClientIndex.OuterHeightCount];
            short[] plateauInner = new short[16 * 16];
            Array.Fill(plateauOuter, (short)plateauZ);
            Array.Fill(plateauInner, (short)plateauZ);

            short[] oceanOuter = new short[DonorClientIndex.OuterHeightCount];
            short[] oceanInner = new short[16 * 16];

            WdlWriter.Write(
                Path.Combine(guideDir, "development.wdl"),
                [
                    new WdlHeightTile(20, 20, plateauOuter, plateauInner),
                    new WdlHeightTile(21, 20, plateauOuter, plateauInner),
                    new WdlHeightTile(25, 20, oceanOuter, oceanInner),
                ]);

            // Synthesize a Blizzard-style donor mesh on a completely unrelated macro mountain (+240 yd base, +60 yd slope)
            // with moderate high-frequency outer rock ridges and crisp 128x128 inner-vertex rock chisel (±1.8 yd).
            float[,] donorRaw257 = new float[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize];
            for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
            {
                float ny = y / 256f;
                for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
                {
                    float nx = x / 256f;
                    float unrelatedMacroHill = 240f + (60f * nx) - (40f * ny) + (35f * MathF.Sin(nx * MathF.PI) * MathF.Sin(ny * MathF.PI));
                    float outerMicroRidge = 0.45f * MathF.Sin(x * 0.42f) * MathF.Cos(y * 0.37f);
                    float innerChisel = ((y & 1) == 1 && (x & 1) == 1)
                        ? (((((y >> 1) + (x >> 1)) & 1) == 0 ? 1.85f : -1.65f) + (0.35f * MathF.Sin(x * 0.25f)))
                        : 0f;
                    donorRaw257[y, x] = unrelatedMacroHill + outerMicroRidge + innerChisel;
                }
            }

            // Extract high-frequency micro-relief and stamp onto tile (20, 20) with 4-vertex border feathering
            // (and also onto disjoint flat ocean tile (25, 20) to verify ocean damping).
            float[,] detail257 = GuidedDonorGeometryBuilder.ExtractMicroReliefDetail(donorRaw257, zScale: 1.0f);
            Dictionary<(int TileX, int TileY), (float[,] DetailWeightedSum, float[,] BlendWeightSum, float[,] MaxWeight)> detailAccum = new();
            GuidedDonorGeometryBuilder.StampDonorDetailPatch(detailAccum, (20, 20), detail257, dstX0: 0, dstY0: 0, confidenceWeight: 0.75f);
            GuidedDonorGeometryBuilder.StampDonorDetailPatch(detailAccum, (25, 20), detail257, dstX0: 0, dstY0: 0, confidenceWeight: 0.75f);

            static GuidedDonorTile BuildDetailOnlyDonorTile(
                (float[,] DetailWeightedSum, float[,] BlendWeightSum, float[,] MaxWeight) acc)
            {
                float[,] dH = new float[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize];
                float[,] dW = new float[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize];
                for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
                    for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
                    {
                        if (acc.BlendWeightSum[y, x] > 0f)
                            dH[y, x] = acc.DetailWeightedSum[y, x] / acc.BlendWeightSum[y, x];
                        dW[y, x] = Math.Clamp(acc.MaxWeight[y, x], 0f, 1f);
                    }

                return new GuidedDonorTile(
                    Height257: new float[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize],
                    HasTargetWdlAnchor: false,
                    Mask257: new bool[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize],
                    AnchoredMask257: new bool[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize],
                    DetailOnlyHeight257: dH,
                    DetailWeight257: dW);
            }

            Dictionary<(int TileX, int TileY), GuidedDonorTile> donorTiles = new()
            {
                [(20, 20)] = BuildDetailOnlyDonorTile(detailAccum[(20, 20)]),
                [(25, 20)] = BuildDetailOnlyDonorTile(detailAccum[(25, 20)]),
            };

            GuidedFusionResult fusion = GuidedTerrainFusionService.Fuse(
                predictedHeights: new Dictionary<(int, int), float[,]>(),
                options: new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "development",
                    PreserveRealAdts: true,
                    IncludeGuideOnlyTiles: true),
                donorTiles: donorTiles);

            // Tile seam error across (20, 20) <-> (21, 20) must remain < 1e-4 yd.
            Assert.True(
                fusion.MaxPostStitchSeamError < 1e-4f,
                $"Expected MaxPostStitchSeamError < 1e-4 yd, got {fusion.MaxPostStitchSeamError}");

            GuidedTileHeight graftedTile = fusion.Tiles[(20, 20)];
            Assert.Equal(GuidedTileTier.GuideOnly, graftedTile.Tier);
            Assert.Equal(0, fusion.DonorAdtCount);

            float[,] h = graftedTile.Height257;

            // Verify macro elevation of the WDL plateau stays within ±1.5 yd across ALL outer vertices.
            double outerSum = 0.0;
            float maxMacroDeviation = 0f;
            for (int r = 0; r <= 128; r++)
            {
                for (int c = 0; c <= 128; c++)
                {
                    float z = h[r * 2, c * 2];
                    outerSum += z;
                    maxMacroDeviation = MathF.Max(maxMacroDeviation, MathF.Abs(z - plateauZ));
                }
            }
            float outerMean = (float)(outerSum / (129 * 129));
            Assert.InRange(outerMean, plateauZ - 1.5f, plateauZ + 1.5f);
            Assert.True(
                maxMacroDeviation <= 1.5f,
                $"Expected plateau outer elevation within ±1.5 yd of {plateauZ}, got max deviation {maxMacroDeviation:F3} yd.");

            // Verify authentic Blizzard inner-vertex rock relief (inner_dev > 0.5 yd) inside the grafted interior.
            double innerDevSum = 0.0;
            int innerCount = 0;
            for (int r = 4; r < 124; r++)
            {
                int dy = (r * 2) + 1;
                for (int c = 4; c < 124; c++)
                {
                    int dx = (c * 2) + 1;
                    float avg4 = 0.25f * (h[r * 2, c * 2] + h[r * 2, (c + 1) * 2] + h[(r + 1) * 2, c * 2] + h[(r + 1) * 2, (c + 1) * 2]);
                    innerDevSum += Math.Abs(h[dy, dx] - avg4);
                    innerCount++;
                }
            }
            float meanInnerDev = (float)(innerDevSum / innerCount);
            Assert.True(
                meanInnerDev > 0.5f,
                $"Expected grafted inner-vertex rock relief inner_dev > 0.5 yd, got {meanInnerDev:F3} yd.");

            // Verify flat ocean tile (25, 20) damps grafted micro-relief completely (stays mirror-flat at Z = 0 yd).
            float[,] hOcean = fusion.Tiles[(25, 20)].Height257;
            double oceanInnerDevSum = 0.0;
            for (int r = 4; r < 124; r++)
            {
                int dy = (r * 2) + 1;
                for (int c = 4; c < 124; c++)
                {
                    int dx = (c * 2) + 1;
                    float avg4 = 0.25f * (hOcean[r * 2, c * 2] + hOcean[r * 2, (c + 1) * 2] + hOcean[(r + 1) * 2, c * 2] + hOcean[(r + 1) * 2, (c + 1) * 2]);
                    oceanInnerDevSum += Math.Abs(hOcean[dy, dx] - avg4);
                }
            }
            float oceanMeanInnerDev = (float)(oceanInnerDevSum / innerCount);
            Assert.True(
                oceanMeanInnerDev < 1e-3f,
                $"Expected flat ocean tile to damp micro-relief completely, got inner_dev={oceanMeanInnerDev:F5} yd.");
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void GuidedDonorTile_PerPatchGradientFusion_AdjacentPatchesAtWildlyDifferentRawZ_FloatSeamlesslyWithZeroBlockWall()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const float plateauZ = 25.0f;
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Smooth WDL plateau at Z = 25 yd across tile (20, 20) and neighbor (21, 20).
            short[] plateauOuter = new short[DonorClientIndex.OuterHeightCount];
            short[] plateauInner = new short[16 * 16];
            Array.Fill(plateauOuter, (short)plateauZ);
            Array.Fill(plateauInner, (short)plateauZ);

            WdlWriter.Write(
                Path.Combine(guideDir, "development.wdl"),
                [
                    new WdlHeightTile(20, 20, plateauOuter, plateauInner),
                    new WdlHeightTile(21, 20, plateauOuter, plateauInner),
                ]);

            // Patch A (4x4 chunks at chunk (0, 0)): hilly donor at raw Z ≈ +25 yd with 3-yd hills + 1.5-yd inner chisel.
            float[,] hillyPatch65 = new float[65, 65];
            for (int sy = 0; sy < 65; sy++)
            {
                float ny = sy / 64f;
                for (int sx = 0; sx < 65; sx++)
                {
                    float nx = sx / 64f;
                    float hill = 3.0f * MathF.Sin(nx * MathF.PI) * MathF.Sin(ny * MathF.PI);
                    float chisel = ((sy & 1) == 1 && (sx & 1) == 1) ? 1.5f : 0f;
                    hillyPatch65[sy, sx] = plateauZ + hill + chisel;
                }
            }

            // Patch B (4x4 chunks at chunk (4, 0)): flat donor (like Ulduar70) at raw Z = +450 yd (+425 yd offset!).
            float[,] highFlatPatch65 = new float[65, 65];
            for (int sy = 0; sy < 65; sy++)
                for (int sx = 0; sx < 65; sx++)
                    highFlatPatch65[sy, sx] = 450.0f;

            GuidedDonorTileAccumulator acc = new();
            acc.AddVerbatimPatch(hillyPatch65, dstChunkX: 0, dstChunkY: 0, sizeChunks: 4, zScale: 1.0f, weight: 0.90f);
            acc.AddVerbatimPatch(highFlatPatch65, dstChunkX: 4, dstChunkY: 0, sizeChunks: 4, zScale: 1.0f, weight: 0.85f);
            GuidedDonorTile donorTile = acc.Build();

            Assert.False(donorTile.HasTargetWdlAnchor);
            Assert.Null(donorTile.AnchoredMask257);
            Assert.NotNull(donorTile.VerbatimGxEdge);
            Assert.NotNull(donorTile.VerbatimGyEdge);
            Assert.NotNull(donorTile.VerbatimInnerDev128);

            GuidedFusionResult fusion = GuidedTerrainFusionService.Fuse(
                predictedHeights: new Dictionary<(int, int), float[,]>(),
                options: new GuidedFusionOptions(
                    GuideMapDir: guideDir,
                    MapName: "development",
                    PreserveRealAdts: true,
                    IncludeGuideOnlyTiles: true),
                donorTiles: new Dictionary<(int TileX, int TileY), GuidedDonorTile>
                {
                    [(20, 20)] = donorTile,
                });

            Assert.Equal(1, fusion.DonorAdtCount);
            Assert.Equal(GuidedTileTier.DonorAdt, fusion.Tiles[(20, 20)].Tier);

            float[,] h = fusion.Tiles[(20, 20)].Height257;

            // 1. Max height across the entire tile stays near Z = 25 yd (NOT +450 yd!).
            float maxAbsDiffFromPlateau = 0f;
            for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
                for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
                    maxAbsDiffFromPlateau = MathF.Max(maxAbsDiffFromPlateau, MathF.Abs(h[y, x] - plateauZ));

            Assert.True(
                maxAbsDiffFromPlateau < 8.0f,
                $"Expected entire tile to float near Z={plateauZ} yd (max |h - 25| < 8 yd), got {maxAbsDiffFromPlateau:F3} yd.");

            // 2. Max outer-edge step across the chunk (0, 0) <-> chunk (4, 0) border (x = 62..66) is < 2.0 yd (ZERO 425-yd wall!).
            float maxBorderStep = 0f;
            for (int y = 0; y <= 64; y += 2)
            {
                maxBorderStep = MathF.Max(maxBorderStep, MathF.Abs(h[y, 64] - h[y, 62]));
                maxBorderStep = MathF.Max(maxBorderStep, MathF.Abs(h[y, 66] - h[y, 64]));
            }
            Assert.True(
                maxBorderStep < 2.0f,
                $"Expected seamless transition across chunk (0,0)<->(4,0) border (step < 2.0 yd), got {maxBorderStep:F3} yd.");

            // 3. Hilly chunk (0, 0) preserves its exact inner-diamond chisel relief (~1.5 yd) and hill relief.
            double innerDevSum = 0.0;
            int innerCount = 0;
            float hillMin = float.PositiveInfinity, hillMax = float.NegativeInfinity;
            for (int r = 0; r < 32; r++)
            {
                int dy = (r * 2) + 1;
                for (int c = 0; c < 32; c++)
                {
                    int dx = (c * 2) + 1;
                    float hTL = h[r * 2, c * 2], hTR = h[r * 2, (c + 1) * 2], hBL = h[(r + 1) * 2, c * 2], hBR = h[(r + 1) * 2, (c + 1) * 2];
                    float avg4 = 0.25f * (hTL + hTR + hBL + hBR);
                    innerDevSum += h[dy, dx] - avg4;
                    innerCount++;
                    hillMin = MathF.Min(hillMin, hTL);
                    hillMax = MathF.Max(hillMax, hTL);
                }
            }
            float meanInnerDev = (float)(innerDevSum / innerCount);
            Assert.InRange(meanInnerDev, 1.4f, 1.6f);
            Assert.True(
                (hillMax - hillMin) > 1.5f,
                $"Expected hilly chunk (0, 0) to preserve hill relief (> 1.5 yd), got range {hillMax - hillMin:F3} yd.");

            // 4. Tile seam error (20, 20) <-> (21, 20) is < 1e-4 yd.
            Assert.True(
                fusion.MaxPostStitchSeamError < 1e-4f,
                $"Expected MaxPostStitchSeamError < 1e-4 yd, got {fusion.MaxPostStitchSeamError}");
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void LoadDonorHeight257_SessionCache_IsMutationSafeAndThreadSafeUnderParallelReads()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const string mapName = "CacheTestMap";
            const int tileX = 14;
            const int tileY = 18;

            float[,] src257 = BuildAsymmetricHeight257(seed: 2026);
            string mapDir = Path.Combine(tempDir, "World", "Maps", mapName);
            Directory.CreateDirectory(mapDir);
            string adtPath = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}.adt");
            LkAdtWriter.Write(adtPath, BuildSyntheticLkAdt(mapName, tileX, tileY, src257), MapConversionTargetFormat.LkAdtV18);

            using ViewerClientSession session = new(tempDir);

            // First read populates cache; mutate returned grid in-place to verify cache isolation.
            float[,]? first = DonorClientIndex.LoadDonorHeight257(
                session, mapName, nameof(ClientMapFormat.StandardLK), tileX, tileY, DonorDihedralTransform.Identity);
            Assert.NotNull(first);
            float expectedCorner = first![0, 0];
            float expectedCenter = first[128, 128];

            first[0, 0] = -99999f;
            first[128, 128] = 99999f;

            // Second read must return pristine cached heights unaffected by caller mutation.
            float[,]? second = DonorClientIndex.LoadDonorHeight257(
                session, mapName, nameof(ClientMapFormat.StandardLK), tileX, tileY, DonorDihedralTransform.Identity);
            Assert.NotNull(second);
            Assert.Equal(expectedCorner, second![0, 0], precision: 5);
            Assert.Equal(expectedCenter, second[128, 128], precision: 5);

            // Concurrent parallel reads of whole tiles and chunk patches across all 8 transforms must match identically.
            Parallel.For(0, 64, i =>
            {
                DonorDihedralTransform xform = AllD4[i % AllD4.Length];
                float[,]? whole = DonorClientIndex.LoadDonorHeight257(
                    session, mapName, nameof(ClientMapFormat.StandardLK), tileX, tileY, xform);
                Assert.NotNull(whole);
                Assert.Equal(expectedCenter, whole![128, 128], precision: 4);

                float[,]? patch = DonorClientIndex.LoadDonorChunkPatch(
                    session, mapName, nameof(ClientMapFormat.StandardLK), tileX, tileY,
                    donorChunkX: (i % 4) * 4, donorChunkY: ((i / 4) % 4) * 4, sizeChunks: 4, transform: xform);
                Assert.NotNull(patch);
                Assert.Equal(65, patch!.GetLength(0));
                Assert.Equal(65, patch.GetLength(1));
            });
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    private static List<DonorTileDescriptor> BuildSyntheticDonorPool(int count)
    {
        List<DonorTileDescriptor> pool = new(count);
        for (int i = 0; i < count; i++)
        {
            float[] outer17 = BuildAsymmetricOuter17(seed: 1000 + (i * 37));
            DonorClientIndex.ComputeHeightStats(outer17, out float hMean, out float hStd);
            byte[] thumb32 = BuildAsymmetricThumb32(seed: 2000 + (i * 53));
            float lumaStd = DonorClientIndex.ComputeThumbLumaStd(thumb32);

            pool.Add(new DonorTileDescriptor(
                ClientRoot: "synthetic/3.3.5",
                ClientTag: "3.3.5",
                MapName: (i % 2 == 0) ? "Azeroth" : "Kalimdor",
                Format: nameof(ClientMapFormat.StandardLK),
                TileX: 10 + i,
                TileY: 20 + (i % 5),
                Outer17: outer17,
                HeightStd: hStd,
                HeightMean: hMean,
                MinimapThumb32Rgb: thumb32,
                MinimapLumaStd: lumaStd));
        }

        return pool;
    }

    private static float[,] BuildAsymmetricHeight257(int seed)
    {
        Random rng = new(seed);
        float px1 = (float)(rng.NextDouble() * 0.7 + 0.15);
        float py1 = (float)(rng.NextDouble() * 0.7 + 0.15);
        float px2 = (float)(rng.NextDouble() * 0.7 + 0.15);
        float py2 = (float)(rng.NextDouble() * 0.7 + 0.15);
        float f1 = (float)(rng.NextDouble() * 3.0 + 1.5);
        float f2 = (float)(rng.NextDouble() * 4.0 + 2.0);
        float phase = (float)(rng.NextDouble() * MathF.Tau);
        float tiltX = (float)((rng.NextDouble() - 0.5) * 35.0);
        float tiltY = (float)((rng.NextDouble() - 0.5) * 35.0);

        float[,] grid = new float[DonorClientIndex.DenseGridSize, DonorClientIndex.DenseGridSize];
        for (int y = 0; y < DonorClientIndex.DenseGridSize; y++)
        {
            float ny = y / 256f;
            for (int x = 0; x < DonorClientIndex.DenseGridSize; x++)
            {
                float nx = x / 256f;
                float d1 = ((nx - px1) * (nx - px1)) + ((ny - py1) * (ny - py1));
                float d2 = ((nx - px2) * (nx - px2)) + ((ny - py2) * (ny - py2));
                float hill1 = 65f * MathF.Exp(-d1 / 0.045f);
                float valley2 = -42f * MathF.Exp(-d2 / 0.03f);
                float ridge = 14f * MathF.Sin((nx * f1 * MathF.PI) + phase) * MathF.Cos((ny * f2 * MathF.PI) - (nx * 1.7f));
                grid[y, x] = 25f + (tiltX * nx) + (tiltY * ny) + hill1 + valley2 + ridge;
            }
        }

        return grid;
    }

    private static float[] BuildAsymmetricOuter17(int seed) =>
        DonorClientIndex.DownsampleHeight257ToOuter17(BuildAsymmetricHeight257(seed));

    private static byte[] BuildAsymmetricThumb32(int seed) =>
        BuildAsymmetricThumb(DonorClientIndex.ThumbSize, seed);

    private static byte[] BuildAsymmetricThumb(int size, int seed)
    {
        Random rng = new(seed);
        float cx = (float)(rng.NextDouble() * (size * 0.625) + (size * 0.1875));
        float cy = (float)(rng.NextDouble() * (size * 0.625) + (size * 0.1875));
        float angle = (float)(rng.NextDouble() * MathF.Tau);
        float ca = MathF.Cos(angle);
        float sa = MathF.Sin(angle);
        int baseR = rng.Next(40, 140);
        int baseG = rng.Next(60, 160);
        int baseB = rng.Next(30, 120);
        float scale = 16f / size;

        byte[] rgb = new byte[size * size * 3];
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float dx = (x - cx) * scale;
                float dy = (y - cy) * scale;
                float dist = MathF.Sqrt((dx * dx) + (dy * dy));
                float band = (dx * ca) + (dy * sa);
                float r = baseR + (60f * MathF.Exp(-dist / 4.5f)) + (25f * MathF.Sin(band * 0.55f)) + (x * scale * 2.5f);
                float g = baseG + (45f * MathF.Cos(band * 0.45f)) - (y * scale * 2.0f) + (dist * 3.0f);
                float b = baseB + (70f * (dist < 4.0f ? 1f : 0f)) + ((x - y) * scale * 1.8f);

                int off = ((y * size) + x) * 3;
                rgb[off + 0] = (byte)Math.Clamp((int)MathF.Round(r), 0, 255);
                rgb[off + 1] = (byte)Math.Clamp((int)MathF.Round(g), 0, 255);
                rgb[off + 2] = (byte)Math.Clamp((int)MathF.Round(b), 0, 255);
            }
        }

        return rgb;
    }

    private static float[] BuildAsymmetricPatch5x5(int seed)
    {
        Random rng = new(seed);
        float[] patch = new float[25];
        for (int r = 0; r < 5; r++)
        {
            for (int c = 0; c < 5; c++)
            {
                float dx = c - 1.3f;
                float dy = r - 2.7f;
                float peak = 78f * MathF.Exp(-((dx * dx) + (dy * dy)) / 2.2f);
                float trough = -34f * MathF.Exp(-(((c - 3.6f) * (c - 3.6f)) + ((r - 0.8f) * (r - 0.8f))) / 1.8f);
                float jitter = (float)((rng.NextDouble() - 0.5) * 18.0);
                patch[(r * 5) + c] = 40f + peak + trough + (c * 4.5f) - (r * 3.1f) + jitter;
            }
        }

        return patch;
    }

    private static float[] BuildAsymmetricCraggyPatch3x3(int seed)
    {
        Random rng = new(seed);
        // Strong asymmetric crag (std >> 4.0 yd) with distinct values at all 9 outer corners
        // so all 8 D4 orientations are clearly distinguishable.
        float[] basePattern =
        [
            12f, 58f, 19f,
            31f, 96f, 44f,
            73f, 8f, -15f,
        ];
        float[] patch = new float[9];
        for (int i = 0; i < 9; i++)
            patch[i] = basePattern[i] + ((float)(rng.NextDouble() - 0.5) * 6.0f);
        return patch;
    }

    private static float[] BuildRandomNoiseOuter17(int seed)
    {
        Random rng = new(seed);
        float[] grid = new float[DonorClientIndex.OuterHeightCount];
        for (int i = 0; i < grid.Length; i++)
            grid[i] = (float)(rng.NextDouble() * 120.0 - 30.0);
        return grid;
    }

    private static byte[] BuildRandomNoiseThumb32(int seed)
    {
        Random rng = new(seed);
        byte[] rgb = new byte[DonorClientIndex.ThumbRgbByteCount];
        rng.NextBytes(rgb);
        return rgb;
    }

    private static byte[] AddByteJitter(byte[] src, int seed, int maxJitter)
    {
        Random rng = new(seed);
        byte[] dst = new byte[src.Length];
        for (int i = 0; i < src.Length; i++)
            dst[i] = (byte)Math.Clamp(src[i] + rng.Next(-maxJitter, maxJitter + 1), 0, 255);
        return dst;
    }

    private static void StampOuterSubGrid(float[] target17, float[] patch, int chunkX, int chunkY, int sizeChunks)
    {
        int side = sizeChunks + 1;
        for (int r = 0; r < side; r++)
        {
            int dstRow = (chunkY + r) * DonorClientIndex.OuterGridSize;
            int srcRow = r * side;
            for (int c = 0; c < side; c++)
                target17[dstRow + chunkX + c] = patch[srcRow + c];
        }
    }

    private static void StampThumbSubPatch(byte[] targetThumb, int thumbSize, byte[] patchRgb, int chunkX, int chunkY, int sizeChunks)
    {
        int pxPerChunk = thumbSize / TerrainVertexLattice.ChunksPerAxis;
        int patchSize = sizeChunks * pxPerChunk;
        int startX = chunkX * pxPerChunk;
        int startY = chunkY * pxPerChunk;
        int rowBytes = patchSize * 3;
        for (int y = 0; y < patchSize; y++)
        {
            int srcOff = y * rowBytes;
            int dstOff = (((startY + y) * thumbSize) + startX) * 3;
            Buffer.BlockCopy(patchRgb, srcOff, targetThumb, dstOff, rowBytes);
        }
    }

    private static LkAdtData BuildSyntheticLkAdt(string mapName, int tileX, int tileY, float[,] height257)
    {
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        const float chunkSize = 33.3333333f;
        List<LkMcnkData> chunks = new(256);

        for (int cy = 0; cy < TerrainVertexLattice.ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < TerrainVertexLattice.ChunksPerAxis; cx++)
            {
                float posX = mapOrigin - (tileY * tileSize) - (cy * chunkSize);
                float posY = mapOrigin - (tileX * tileSize) - (cx * chunkSize);

                float[] absZ = new float[TerrainVertexLattice.SamplesPerChunk];
                float baseHeight = float.PositiveInfinity;
                for (int i = 0; i < TerrainVertexLattice.SamplesPerChunk; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    float z = height257[sy, sx];
                    absZ[i] = z;
                    if (z < baseHeight)
                        baseHeight = z;
                }

                float[] relHeights = new float[TerrainVertexLattice.SamplesPerChunk];
                for (int i = 0; i < TerrainVertexLattice.SamplesPerChunk; i++)
                    relHeights[i] = absZ[i] - baseHeight;

                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = 0,
                    AreaId = 0,
                    NLayers = 0,
                    HoleMask = 0,
                    BaseHeight = baseHeight,
                    Heights = relHeights,
                    Normals = new byte[448],
                    Layers = [],
                    MccvColors = null,
                    PosX = posX,
                    PosY = posY,
                    PosZ = baseHeight,
                });
            }
        }

        return new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = [],
            Chunks = chunks,
        };
    }

    private static void SaveUpscaledThumbAsPng(byte[] thumb32Rgb, string path, int scale, int jitterSeed, int maxJitter)
    {
        int size = DonorClientIndex.ThumbSize * scale;
        Random rng = new(jitterSeed);
        using Image<Rgba32> img = new(size, size);
        for (int ty = 0; ty < DonorClientIndex.ThumbSize; ty++)
        {
            for (int tx = 0; tx < DonorClientIndex.ThumbSize; tx++)
            {
                int off = ((ty * DonorClientIndex.ThumbSize) + tx) * 3;
                byte br = thumb32Rgb[off + 0];
                byte bg = thumb32Rgb[off + 1];
                byte bb = thumb32Rgb[off + 2];

                for (int dy = 0; dy < scale; dy++)
                {
                    for (int dx = 0; dx < scale; dx++)
                    {
                        byte r = (byte)Math.Clamp(br + rng.Next(-maxJitter, maxJitter + 1), 0, 255);
                        byte g = (byte)Math.Clamp(bg + rng.Next(-maxJitter, maxJitter + 1), 0, 255);
                        byte b = (byte)Math.Clamp(bb + rng.Next(-maxJitter, maxJitter + 1), 0, 255);
                        img[(tx * scale) + dx, (ty * scale) + dy] = new Rgba32(r, g, b, 255);
                    }
                }
            }
        }

        img.SaveAsPng(path);
    }

    private static string CreateTestTempDir()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_donor_matcher_{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void TryDeleteDir(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch
        {
        }
    }
}
