using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class LooseFactorExportTests
{
    private const float TileSize = 533.3333333f;

    [Fact]
    public void Export_TrainingMode_SkipsStubAdtAndWhiteplate_AndExportsAllFactorTensors()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string mapDir = Path.Combine(tempDir, "map");
            string minimapDir = Path.Combine(tempDir, "minimap");
            string outDir = Path.Combine(tempDir, "out");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(minimapDir);

            // 1. Tile (10, 10): valid synthetic root ADT with tilted heightfield & known non-trivial normal
            float[,] adtHeight = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                    adtHeight[y, x] = 50f + (0.20f * y) + (0.10f * x);
            }

            Vector3 expectedNormal = Vector3.Normalize(new Vector3(0.30f, -0.40f, 0.8660254f));
            WriteSyntheticRootAdt(
                Path.Combine(mapDir, "devtest_10_10.adt"),
                "devtest",
                10,
                10,
                adtHeight,
                expectedNormal);

            // Auxiliary split ADT files that must be ignored as non-root ADTs
            File.WriteAllBytes(Path.Combine(mapDir, "devtest_10_10_tex0.adt"), [1, 2, 3, 4]);
            File.WriteAllBytes(Path.Combine(mapDir, "devtest_10_10_obj0.adt"), [1, 2, 3, 4]);
            File.WriteAllBytes(Path.Combine(mapDir, "devtest_10_10_lod.adt"), [1, 2, 3, 4]);

            // 2. Tile (10, 11): 0-byte stub root ADT (must be skipped as SkippedNoAdt)
            File.WriteAllBytes(Path.Combine(mapDir, "devtest_10_11.adt"), []);

            // 3. Tile (10, 12): valid synthetic root ADT paired with a pure-white whiteplate minimap (must be skipped)
            WriteSyntheticRootAdt(
                Path.Combine(mapDir, "devtest_10_12.adt"),
                "devtest",
                10,
                12,
                adtHeight,
                expectedNormal);

            // 3b. Tile (10, 13): completely flat synthetic root ADT paired with a varied minimap (must be skipped as SkippedFlat)
            float[,] flatHeight = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    flatHeight[y, x] = 25f;
            WriteSyntheticRootAdt(
                Path.Combine(mapDir, "devtest_10_13.adt"),
                "devtest",
                10,
                13,
                flatHeight,
                Vector3.UnitZ);

            // 4. WDL covering (10, 10)
            WdlWriter.Write(
                Path.Combine(mapDir, "devtest.wdl"),
                [WdlWriter.ExtractTileHeightsFromAlpha(adtHeight, 10, 10)]);

            // 5. PM4 for (10, 10) with all 4 MPRR leaf classes in disjoint quadrants of the 512x512 grid:
            //    - Top-left     [0..127,   0..127]   -> 256px [0..63,   0..63]   : steep (0x05)
            //    - Top-right    [256..383, 0..127]   -> 256px [128..191, 0..63]  : walkable (0x03)
            //    - Bottom-left  [0..127,   256..383] -> 256px [0..63,   128..191]: liquid (0x09, height=40 yd -> 160 qyd)
            //    - Bottom-right [256..383, 256..383] -> 256px [128..191,128..191]: object (0x11)
            WriteSyntheticPm4WithMprr(Path.Combine(mapDir, "devtest_10_10.pm4"));

            // 6. WLW liquid file covering the center-right of tile (10, 10) at surface Z = 72.5 yd
            WriteSyntheticWlwFile(
                Path.Combine(mapDir, "lake_10_10.wlw"),
                tileX: 10,
                tileY: 10,
                minFracX: 0.55f,
                maxFracX: 0.90f,
                minFracY: 0.55f,
                maxFracY: 0.90f,
                surfaceZ: 72.5f);

            // 7. Minimaps: varied PNG for (10, 10), (10, 11), (10, 13), pure-white whiteplate for (10, 12)
            WriteVariedMinimapPng(Path.Combine(minimapDir, "devtest_10_10.png"), width: 128, height: 128);
            WriteVariedMinimapPng(Path.Combine(minimapDir, "devtest_10_11.png"), width: 256, height: 256);
            WriteSolidMinimapPng(Path.Combine(minimapDir, "devtest_10_12.png"), new Rgb24(255, 255, 255));
            WriteVariedMinimapPng(Path.Combine(minimapDir, "devtest_10_13.png"), width: 256, height: 256);

            LooseFactorExportResult result = LooseFactorExportCommand.Export(
                new LooseFactorExportOptions(
                    MapDir: mapDir,
                    MinimapDir: minimapDir,
                    MapName: "devtest",
                    OutputDir: outDir,
                    RequireRealAdt: true,
                    RequireMinimap: true,
                    SkipWhiteplates: true,
                    SkipFlatAdts: true,
                    MinHeightRangeYd: 1.0f,
                    SkipExisting: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(Path.GetFullPath(outDir), result.OutputDir);
            Assert.Equal(1, result.ExportedTiles);
            Assert.Equal(0, result.SkippedExisting);
            Assert.Equal(1, result.SkippedNoAdt);
            Assert.Equal(0, result.SkippedNoMinimap);
            Assert.Equal(1, result.SkippedWhiteplate);
            Assert.Equal(1, result.SkippedFlat);
            Assert.Equal(1, result.TilesWithWdl);
            Assert.Equal(1, result.TilesWithMprr);
            Assert.Equal(1, result.TilesWithWl);

            string tileDir = Path.Combine(outDir, "devtest", "10_10");
            Assert.True(Directory.Exists(tileDir));
            Assert.False(Directory.Exists(Path.Combine(outDir, "devtest", "10_11")));
            Assert.False(Directory.Exists(Path.Combine(outDir, "devtest", "10_12")));
            Assert.False(Directory.Exists(Path.Combine(outDir, "devtest", "10_13")));

            // Verify i_real.png is resized to 256x256 RGB
            string realPath = Path.Combine(tileDir, "i_real.png");
            Assert.True(File.Exists(realPath));
            using (Image<Rgb24> realImg = Image.Load<Rgb24>(realPath))
            {
                Assert.Equal(256, realImg.Width);
                Assert.Equal(256, realImg.Height);
            }

            // Verify h_mcvt.npy (257x257) matches exact ADT heights
            float[,] hMcvt = NpyReader.Read2DFloat32(Path.Combine(tileDir, "h_mcvt.npy"));
            Assert.Equal(257, hMcvt.GetLength(0));
            Assert.Equal(257, hMcvt.GetLength(1));
            for (int y = 0; y < 257; y += 16)
            {
                for (int x = 0; x < 257; x += 16)
                    Assert.InRange(MathF.Abs(hMcvt[y, x] - adtHeight[y, x]), 0f, 1e-3f);
            }

            // Verify n_mcnr.npy (257x257x3) matches AdtTensorPackBuilder unit-normalized (sbyte)b/127f
            float[,,] nMcnr = NpyReader.Read3DFloat32(Path.Combine(tileDir, "n_mcnr.npy"));
            Assert.Equal(257, nMcnr.GetLength(0));
            Assert.Equal(257, nMcnr.GetLength(1));
            Assert.Equal(3, nMcnr.GetLength(2));
            Assert.InRange(MathF.Abs(nMcnr[0, 0, 0] - expectedNormal.X), 0f, 0.02f);
            Assert.InRange(MathF.Abs(nMcnr[0, 0, 1] - expectedNormal.Y), 0f, 0.02f);
            Assert.InRange(MathF.Abs(nMcnr[0, 0, 2] - expectedNormal.Z), 0f, 0.02f);
            float midLen = MathF.Sqrt(
                (nMcnr[128, 129, 0] * nMcnr[128, 129, 0])
                + (nMcnr[128, 129, 1] * nMcnr[128, 129, 1])
                + (nMcnr[128, 129, 2] * nMcnr[128, 129, 2]));
            Assert.InRange(MathF.Abs(midLen - 1f), 0f, 1e-4f);

            // Verify h_wdl_257.npy (257x257) matches OriginalWdlTerrain.Expand
            float[,] hWdl = NpyReader.Read2DFloat32(Path.Combine(tileDir, "h_wdl_257.npy"));
            Assert.Equal(257, hWdl.GetLength(0));
            Assert.Equal(257, hWdl.GetLength(1));
            Assert.InRange(MathF.Abs(hWdl[0, 0] - 50f), 0f, 1.0f);
            Assert.InRange(MathF.Abs(hWdl[256, 256] - adtHeight[256, 256]), 0f, 1.0f);

            // Verify mprr_masks_256.npy (256x256x4) has exact steep/walkable/liquid/object channels
            float[,,] mprrMasks = NpyReader.Read3DFloat32(Path.Combine(tileDir, "mprr_masks_256.npy"));
            Assert.Equal(256, mprrMasks.GetLength(0));
            Assert.Equal(256, mprrMasks.GetLength(1));
            Assert.Equal(4, mprrMasks.GetLength(2));

            // Steep quadrant (y=32, x=32) -> [1, 0, 0, 0]
            Assert.Equal(1f, mprrMasks[32, 32, 0]);
            Assert.Equal(0f, mprrMasks[32, 32, 1]);
            Assert.Equal(0f, mprrMasks[32, 32, 2]);
            Assert.Equal(0f, mprrMasks[32, 32, 3]);

            // Walkable quadrant (y=32, x=160) -> [0, 1, 0, 0]
            Assert.Equal(0f, mprrMasks[32, 160, 0]);
            Assert.Equal(1f, mprrMasks[32, 160, 1]);
            Assert.Equal(0f, mprrMasks[32, 160, 2]);
            Assert.Equal(0f, mprrMasks[32, 160, 3]);

            // Liquid quadrant (y=160, x=32) -> [0, 0, 1, 0]
            Assert.Equal(0f, mprrMasks[160, 32, 0]);
            Assert.Equal(0f, mprrMasks[160, 32, 1]);
            Assert.Equal(1f, mprrMasks[160, 32, 2]);
            Assert.Equal(0f, mprrMasks[160, 32, 3]);

            // Object quadrant (y=160, x=160) -> [0, 0, 0, 1]
            Assert.Equal(0f, mprrMasks[160, 160, 0]);
            Assert.Equal(0f, mprrMasks[160, 160, 1]);
            Assert.Equal(0f, mprrMasks[160, 160, 2]);
            Assert.Equal(1f, mprrMasks[160, 160, 3]);

            // Verify wl_height_256.npy (256x256): surface Z = 72.5 inside WLW patch, NaN outside
            float[,] wlHeight = NpyReader.Read2DFloat32(Path.Combine(tileDir, "wl_height_256.npy"));
            Assert.Equal(256, wlHeight.GetLength(0));
            Assert.Equal(256, wlHeight.GetLength(1));
            Assert.InRange(MathF.Abs(wlHeight[185, 185] - 72.5f), 0f, 1e-3f);
            Assert.True(float.IsNaN(wlHeight[16, 16]), $"Expected NaN outside WLW patch, got {wlHeight[16, 16]}");

            // Verify m_water.png combines BOTH PM4 liquid (y=160, x=32) and WL* liquid (y=185, x=185)
            string waterPath = Path.Combine(tileDir, "m_water.png");
            Assert.True(File.Exists(waterPath));
            using (Image<L8> waterImg = Image.Load<L8>(waterPath))
            {
                Assert.Equal(256, waterImg.Width);
                Assert.Equal(256, waterImg.Height);
                Assert.Equal(255, waterImg[32, 160].PackedValue);   // PM4 liquid
                Assert.Equal(255, waterImg[185, 185].PackedValue); // WLW liquid
                Assert.Equal(0, waterImg[32, 32].PackedValue);     // dry steep area
            }

            // Verify meta.json
            using JsonDocument metaDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(tileDir, "meta.json")));
            JsonElement root = metaDoc.RootElement;
            Assert.Equal("devtest", root.GetProperty("map").GetString());
            Assert.Equal(10, root.GetProperty("tile_x").GetInt32());
            Assert.Equal(10, root.GetProperty("tile_y").GetInt32());
            Assert.True(root.GetProperty("has_real_adt").GetBoolean());
            Assert.True(root.GetProperty("has_wdl").GetBoolean());
            Assert.True(root.GetProperty("has_mprr").GetBoolean());
            Assert.True(root.GetProperty("has_wl").GetBoolean());
            Assert.True(root.GetProperty("has_real_minimap").GetBoolean());
            Assert.InRange(MathF.Abs(root.GetProperty("height_min").GetSingle() - 50f), 0f, 1e-3f);
            Assert.InRange(MathF.Abs(root.GetProperty("height_max").GetSingle() - adtHeight[256, 256]), 0f, 1e-3f);
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("source_adt").GetString()));
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("source_minimap").GetString()));

            // Verify SkipExisting on re-run
            LooseFactorExportResult rerun = LooseFactorExportCommand.Export(
                new LooseFactorExportOptions(
                    MapDir: mapDir,
                    MinimapDir: minimapDir,
                    MapName: "devtest",
                    OutputDir: outDir,
                    RequireRealAdt: true,
                    RequireMinimap: true,
                    SkipWhiteplates: true,
                    SkipFlatAdts: true,
                    SkipExisting: true),
                TextWriter.Null,
                TextWriter.Null);
            Assert.Equal(0, rerun.ExportedTiles);
            Assert.Equal(1, rerun.SkippedExisting);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Export_InferenceGuidePackMode_ExportsWdlPm4MinimapTileWithoutRootAdt()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string mapDir = Path.Combine(tempDir, "map");
            string minimapDir = Path.Combine(tempDir, "minimap");
            string outDir = Path.Combine(tempDir, "out");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(minimapDir);

            // Tile (5, 8): NO root ADT — only WDL + PM4 MPRR + varied Minimap PNG (zero-padded PM4, unpadded PNG)
            short[] outer = new short[17 * 17];
            short[] inner = new short[16 * 16];
            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                    outer[(r * 17) + c] = (short)(10 + (r * 2) + c);
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    inner[(r * 16) + c] = (short)(11 + (r * 2) + c);

            WdlWriter.Write(
                Path.Combine(mapDir, "guidepack.wdl"),
                [new WdlHeightTile(5, 8, outer, inner)]);

            WriteSyntheticPm4WithMprr(Path.Combine(mapDir, "guidepack_05_08.pm4"));
            WriteVariedMinimapPng(Path.Combine(minimapDir, "guidepack_5_8.png"), width: 256, height: 256);

            LooseFactorExportResult result = LooseFactorExportCommand.Export(
                new LooseFactorExportOptions(
                    MapDir: mapDir,
                    MinimapDir: minimapDir,
                    MapName: "guidepack",
                    OutputDir: outDir,
                    RequireRealAdt: false,
                    RequireMinimap: false,
                    SkipWhiteplates: true,
                    SkipFlatAdts: true,
                    SkipExisting: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(1, result.ExportedTiles);
            Assert.Equal(0, result.SkippedNoAdt);
            Assert.Equal(1, result.TilesWithWdl);
            Assert.Equal(1, result.TilesWithMprr);
            Assert.Equal(0, result.TilesWithWl);

            string tileDir = Path.Combine(outDir, "guidepack", "05_08");
            Assert.True(Directory.Exists(tileDir));
            Assert.True(File.Exists(Path.Combine(tileDir, "i_real.png")));
            Assert.True(File.Exists(Path.Combine(tileDir, "h_wdl_257.npy")));
            Assert.True(File.Exists(Path.Combine(tileDir, "mprr_masks_256.npy")));
            Assert.True(File.Exists(Path.Combine(tileDir, "m_water.png"))); // PM4 liquid present
            Assert.False(File.Exists(Path.Combine(tileDir, "h_mcvt.npy")));
            Assert.False(File.Exists(Path.Combine(tileDir, "n_mcnr.npy")));
            Assert.False(File.Exists(Path.Combine(tileDir, "wl_height_256.npy")));

            float[,] hWdl = NpyReader.Read2DFloat32(Path.Combine(tileDir, "h_wdl_257.npy"));
            Assert.Equal(257, hWdl.GetLength(0));
            Assert.Equal(257, hWdl.GetLength(1));
            Assert.InRange(MathF.Abs(hWdl[0, 0] - 10f), 0f, 1e-3f);
            Assert.InRange(MathF.Abs(hWdl[256, 256] - (10f + 32f + 16f)), 0f, 1e-3f);

            float[,,] mprrMasks = NpyReader.Read3DFloat32(Path.Combine(tileDir, "mprr_masks_256.npy"));
            Assert.Equal(256, mprrMasks.GetLength(0));
            Assert.Equal(256, mprrMasks.GetLength(1));
            Assert.Equal(4, mprrMasks.GetLength(2));
            Assert.Equal(1f, mprrMasks[32, 32, 0]);   // steep
            Assert.Equal(1f, mprrMasks[32, 160, 1]);  // walkable
            Assert.Equal(1f, mprrMasks[160, 32, 2]);  // liquid
            Assert.Equal(1f, mprrMasks[160, 160, 3]); // object

            using JsonDocument metaDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(tileDir, "meta.json")));
            JsonElement root = metaDoc.RootElement;
            Assert.Equal("guidepack", root.GetProperty("map").GetString());
            Assert.Equal(5, root.GetProperty("tile_x").GetInt32());
            Assert.Equal(8, root.GetProperty("tile_y").GetInt32());
            Assert.False(root.GetProperty("has_real_adt").GetBoolean());
            Assert.True(root.GetProperty("has_wdl").GetBoolean());
            Assert.True(root.GetProperty("has_mprr").GetBoolean());
            Assert.False(root.GetProperty("has_wl").GetBoolean());
            Assert.True(root.GetProperty("has_real_minimap").GetBoolean());
            Assert.Equal(JsonValueKind.Null, root.GetProperty("source_adt").ValueKind);
            Assert.False(string.IsNullOrWhiteSpace(root.GetProperty("source_minimap").GetString()));
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Export_WithWholeTileDonorManifest_AlignsToWdlMapsConfidenceAndWritesNpyAndMeta()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string mapDir = Path.Combine(tempDir, "map");
            string minimapDir = Path.Combine(tempDir, "minimap");
            string outDir = Path.Combine(tempDir, "out");
            string manifestPath = Path.Combine(tempDir, "donor_manifest.json");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(minimapDir);

            // Build synthetic WDL tiles for (10, 10), (10, 11), and (10, 12).
            float[,] wdl10_10 = MakeSlopedGrid(257, baseZ: 120f, dy: 0.15f, dx: 0.08f);
            float[,] wdl10_11 = MakeSlopedGrid(257, baseZ: 240f, dy: 0.10f, dx: 0.12f);
            float[,] wdl10_12 = MakeSlopedGrid(257, baseZ: 60f, dy: 0.05f, dx: 0.05f);

            WdlWriter.Write(
                Path.Combine(mapDir, "donortest.wdl"),
                [
                    WdlWriter.ExtractTileHeightsFromAlpha(wdl10_10, 10, 10),
                    WdlWriter.ExtractTileHeightsFromAlpha(wdl10_11, 10, 11),
                    WdlWriter.ExtractTileHeightsFromAlpha(wdl10_12, 10, 12),
                ]);

            // Synthetic donor heights intentionally shifted in Z relative to target WDL, with fine relief ripples.
            float[,] rawDonorHigh = new float[257, 257];
            float[,] rawDonorMed = new float[257, 257];
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    float ripple = 2.5f * MathF.Sin(x * 0.25f) * MathF.Cos(y * 0.25f);
                    rawDonorHigh[y, x] = wdl10_10[y, x] - 48.0f + ripple;
                    rawDonorMed[y, x] = (wdl10_11[y, x] * 0.8f) + 75.0f + ripple;
                }
            }

            DonorMatchManifest manifest = new(
                Version: DonorMatcherCommand.CurrentManifestVersion,
                TargetMap: "donortest",
                CreatedUtc: DateTimeOffset.UtcNow,
                TargetTileCount: 3,
                DonorPoolCount: 10,
                MatchedExactOrHigh: 1,
                MatchedMedium: 1,
                Tiles:
                [
                    new TargetDonorMatchRow(
                        TileX: 10,
                        TileY: 10,
                        HasTargetWdl: true,
                        HasTargetPred: false,
                        HasTargetMinimap: false,
                        Best: MakeWholeCandidate("Azeroth", 20, 20, combinedScore: 0.90f, zScale: 1.0f, zOffset: 0f, confidence: "High"),
                        TopCandidates: []),
                    new TargetDonorMatchRow(
                        TileX: 10,
                        TileY: 11,
                        HasTargetWdl: true,
                        HasTargetPred: false,
                        HasTargetMinimap: false,
                        Best: MakeWholeCandidate("Kalimdor", 21, 21, combinedScore: 0.73f, zScale: 1.25f, zOffset: 0f, confidence: "Medium"),
                        TopCandidates: []),
                    new TargetDonorMatchRow(
                        TileX: 10,
                        TileY: 12,
                        HasTargetWdl: true,
                        HasTargetPred: false,
                        HasTargetMinimap: false,
                        Best: MakeWholeCandidate("Northrend", 22, 22, combinedScore: 0.55f, zScale: 1.0f, zOffset: 0f, confidence: "None"),
                        TopCandidates: []),
                ]);

            File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest));

            Func<DonorCandidateMatch, float[,]?> wholeLoader = match => match.DonorMap switch
            {
                "Azeroth" => rawDonorHigh,
                "Kalimdor" => rawDonorMed,
                _ => null,
            };

            LooseFactorExportResult result = LooseFactorExportCommand.Export(
                new LooseFactorExportOptions(
                    MapDir: mapDir,
                    MinimapDir: minimapDir,
                    MapName: "donortest",
                    OutputDir: outDir,
                    RequireRealAdt: false,
                    RequireMinimap: false,
                    SkipWhiteplates: true,
                    SkipFlatAdts: true,
                    SkipExisting: false,
                    DonorManifestPath: manifestPath,
                    DonorMinScore: 0.65f,
                    DonorVerbatimScore: 0.82f),
                wholeLoader,
                chunkPatchLoader: static _ => null,
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(3, result.ExportedTiles);
            Assert.Equal(3, result.TilesWithWdl);
            Assert.Equal(2, result.TilesWithDonor);

            // Tile (10, 10): verbatim confidence >= 0.82 -> 1.0, exact mean Z alignment to h_wdl_257.npy
            string dirHigh = Path.Combine(outDir, "donortest", "10_10");
            float[,] hWdlHigh = NpyReader.Read2DFloat32(Path.Combine(dirHigh, "h_wdl_257.npy"));
            float[,] donorHHigh = NpyReader.Read2DFloat32(Path.Combine(dirHigh, "donor_height_257.npy"));
            float[,] donorMHigh = NpyReader.Read2DFloat32(Path.Combine(dirHigh, "donor_mask_256.npy"));

            Assert.Equal(257, donorHHigh.GetLength(0));
            Assert.Equal(257, donorHHigh.GetLength(1));
            Assert.Equal(256, donorMHigh.GetLength(0));
            Assert.Equal(256, donorMHigh.GetLength(1));
            AssertAllFinite(donorHHigh);
            AssertAllFinite(donorMHigh);

            Assert.InRange(MathF.Abs(ComputeGridMean(donorHHigh) - ComputeGridMean(hWdlHigh)), 0f, 1e-2f);
            Assert.Equal(1.0f, donorMHigh[0, 0]);
            Assert.Equal(1.0f, donorMHigh[128, 128]);
            Assert.Equal(1.0f, donorMHigh[255, 255]);

            using (JsonDocument metaHigh = JsonDocument.Parse(File.ReadAllText(Path.Combine(dirHigh, "meta.json"))))
            {
                JsonElement root = metaHigh.RootElement;
                Assert.True(root.GetProperty("has_donor").GetBoolean());
                Assert.InRange(MathF.Abs(root.GetProperty("donor_coverage").GetSingle() - 1.0f), 0f, 1e-5f);
                Assert.InRange(MathF.Abs(root.GetProperty("donor_best_score").GetSingle() - 0.90f), 0f, 1e-5f);
            }

            // Tile (10, 11): medium confidence 0.73 -> Lerp(0.35, 0.95, (0.73 - 0.65) / (0.82 - 0.65)) ~= 0.63235
            string dirMed = Path.Combine(outDir, "donortest", "10_11");
            float[,] hWdlMed = NpyReader.Read2DFloat32(Path.Combine(dirMed, "h_wdl_257.npy"));
            float[,] donorHMed = NpyReader.Read2DFloat32(Path.Combine(dirMed, "donor_height_257.npy"));
            float[,] donorMMed = NpyReader.Read2DFloat32(Path.Combine(dirMed, "donor_mask_256.npy"));

            AssertAllFinite(donorHMed);
            AssertAllFinite(donorMMed);
            Assert.InRange(MathF.Abs(ComputeGridMean(donorHMed) - ComputeGridMean(hWdlMed)), 0f, 1e-2f);
            float expectedMedConf = 0.35f + (0.60f * ((0.73f - 0.65f) / (0.82f - 0.65f)));
            Assert.InRange(MathF.Abs(expectedMedConf - 0.63235f), 0f, 1e-3f);
            Assert.InRange(MathF.Abs(donorMMed[0, 0] - expectedMedConf), 0f, 1e-4f);
            Assert.InRange(MathF.Abs(donorMMed[128, 128] - expectedMedConf), 0f, 1e-4f);
            Assert.InRange(MathF.Abs(donorMMed[255, 255] - expectedMedConf), 0f, 1e-4f);

            using (JsonDocument metaMed = JsonDocument.Parse(File.ReadAllText(Path.Combine(dirMed, "meta.json"))))
            {
                JsonElement root = metaMed.RootElement;
                Assert.True(root.GetProperty("has_donor").GetBoolean());
                Assert.InRange(MathF.Abs(root.GetProperty("donor_coverage").GetSingle() - 1.0f), 0f, 1e-5f);
                Assert.InRange(MathF.Abs(root.GetProperty("donor_best_score").GetSingle() - 0.73f), 0f, 1e-5f);
            }

            // Tile (10, 12): below DonorMinScore (0.55 < 0.65) -> no donor files written
            string dirBelow = Path.Combine(outDir, "donortest", "10_12");
            Assert.False(File.Exists(Path.Combine(dirBelow, "donor_height_257.npy")));
            Assert.False(File.Exists(Path.Combine(dirBelow, "donor_mask_256.npy")));
            using (JsonDocument metaBelow = JsonDocument.Parse(File.ReadAllText(Path.Combine(dirBelow, "meta.json"))))
            {
                JsonElement root = metaBelow.RootElement;
                Assert.False(root.GetProperty("has_donor").GetBoolean());
                Assert.Equal(0f, root.GetProperty("donor_coverage").GetSingle());
                Assert.Equal(0f, root.GetProperty("donor_best_score").GetSingle());
            }
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Export_WithChunk4AndChunk2DonorPatches_StampsWithRaisedCosineInternalFeatheringAndZeroTileEdgeFeather()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string mapDir = Path.Combine(tempDir, "map");
            string minimapDir = Path.Combine(tempDir, "minimap");
            string outDir = Path.Combine(tempDir, "out");
            string manifestPath = Path.Combine(tempDir, "donor_chunks_manifest.json");
            Directory.CreateDirectory(mapDir);
            Directory.CreateDirectory(minimapDir);

            float[,] wdl6_7 = MakeSlopedGrid(257, baseZ: 80f, dy: 0.12f, dx: 0.06f);
            WdlWriter.Write(
                Path.Combine(mapDir, "patchtest.wdl"),
                [WdlWriter.ExtractTileHeightsFromAlpha(wdl6_7, 6, 7)]);

            // Patch A: 4x4 chunk patch touching top-left tile edge (TargetChunk 0,0 -> px [0..63, 0..63], verts [0..64, 0..64])
            float[,] patch4TopLeft = new float[65, 65];
            for (int y = 0; y < 65; y++)
                for (int x = 0; x < 65; x++)
                    patch4TopLeft[y, x] = wdl6_7[y, x] + 35.0f + (3.0f * MathF.Sin((x + y) * 0.2f));

            // Patch B: 2x2 chunk patch strictly interior (TargetChunk 8,8 -> px [128..159, 128..159], verts [128..160, 128..160])
            float[,] patch2Interior = new float[33, 33];
            for (int y = 0; y < 33; y++)
                for (int x = 0; x < 33; x++)
                    patch2Interior[y, x] = wdl6_7[128 + y, 128 + x] - 60.0f + (2.0f * MathF.Cos(x * 0.3f));

            // Patch C: 4x4 chunk patch touching bottom-right tile edge (TargetChunk 12,12 -> px [192..255, 192..255])
            float[,] patch4BottomRight = new float[65, 65];
            for (int y = 0; y < 65; y++)
                for (int x = 0; x < 65; x++)
                    patch4BottomRight[y, x] = wdl6_7[192 + y, 192 + x] + 15.0f;

            // Patch D: higher-score 2x2 patch overlapping the interior of Patch C (TargetChunk 13,13 -> px [208..239, 208..239])
            float[,] patch2Overlap = new float[33, 33];
            for (int y = 0; y < 33; y++)
                for (int x = 0; x < 33; x++)
                    patch2Overlap[y, x] = wdl6_7[208 + y, 208 + x] + 4.0f;

            DonorMatchManifest manifest = new(
                Version: DonorMatcherCommand.CurrentManifestVersion,
                TargetMap: "patchtest",
                CreatedUtc: DateTimeOffset.UtcNow,
                TargetTileCount: 1,
                DonorPoolCount: 10,
                MatchedExactOrHigh: 0,
                MatchedMedium: 0,
                Tiles:
                [
                    new TargetDonorMatchRow(
                        TileX: 6,
                        TileY: 7,
                        HasTargetWdl: true,
                        HasTargetPred: false,
                        HasTargetMinimap: false,
                        Best: null,
                        TopCandidates: [],
                        ChunkPatches:
                        [
                            new TargetChunkPatchMatchRow(
                                TargetChunkX: 0,
                                TargetChunkY: 0,
                                SizeChunks: 4,
                                HasTargetWdl: true,
                                Best: MakeChunkCandidate("Patch4TL", 1, 1, 0, 0, 4, combinedScore: 0.88f),
                                TopCandidates: []),
                            new TargetChunkPatchMatchRow(
                                TargetChunkX: 8,
                                TargetChunkY: 8,
                                SizeChunks: 2,
                                HasTargetWdl: true,
                                Best: MakeChunkCandidate("Patch2Mid", 2, 2, 4, 4, 2, combinedScore: 0.85f),
                                TopCandidates: []),
                            new TargetChunkPatchMatchRow(
                                TargetChunkX: 12,
                                TargetChunkY: 12,
                                SizeChunks: 4,
                                HasTargetWdl: true,
                                Best: MakeChunkCandidate("Patch4BR", 3, 3, 0, 0, 4, combinedScore: 0.74f),
                                TopCandidates: []),
                            new TargetChunkPatchMatchRow(
                                TargetChunkX: 13,
                                TargetChunkY: 13,
                                SizeChunks: 2,
                                HasTargetWdl: true,
                                Best: MakeChunkCandidate("Patch2Over", 4, 4, 2, 2, 2, combinedScore: 0.94f),
                                TopCandidates: []),
                        ]),
                ],
                Granularity: "Multi",
                MatchedChunkPatches: 4);

            File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest));

            Func<DonorChunkCandidateMatch, float[,]?> chunkLoader = match => match.DonorMap switch
            {
                "Patch4TL" => patch4TopLeft,
                "Patch2Mid" => patch2Interior,
                "Patch4BR" => patch4BottomRight,
                "Patch2Over" => patch2Overlap,
                _ => null,
            };

            LooseFactorExportResult result = LooseFactorExportCommand.Export(
                new LooseFactorExportOptions(
                    MapDir: mapDir,
                    MinimapDir: minimapDir,
                    MapName: "patchtest",
                    OutputDir: outDir,
                    RequireRealAdt: false,
                    RequireMinimap: false,
                    SkipWhiteplates: true,
                    SkipFlatAdts: true,
                    SkipExisting: false,
                    DonorManifestPath: manifestPath,
                    DonorMinScore: 0.65f,
                    DonorVerbatimScore: 0.82f),
                wholeTileLoader: static _ => null,
                chunkLoader,
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(1, result.ExportedTiles);
            Assert.Equal(1, result.TilesWithDonor);

            string tileDir = Path.Combine(outDir, "patchtest", "06_07");
            float[,] hWdl = NpyReader.Read2DFloat32(Path.Combine(tileDir, "h_wdl_257.npy"));
            float[,] donorH = NpyReader.Read2DFloat32(Path.Combine(tileDir, "donor_height_257.npy"));
            float[,] donorM = NpyReader.Read2DFloat32(Path.Combine(tileDir, "donor_mask_256.npy"));

            Assert.Equal(257, donorH.GetLength(0));
            Assert.Equal(257, donorH.GetLength(1));
            Assert.Equal(256, donorM.GetLength(0));
            Assert.Equal(256, donorM.GetLength(1));
            AssertAllFinite(donorH);
            AssertAllFinite(donorM);

            // 1. Top-left 4x4 patch: ZERO feathering along x==0 and y==0 tile edges; interior > 0.9
            Assert.Equal(1.0f, donorM[0, 0]);
            Assert.Equal(1.0f, donorM[0, 20]);
            Assert.Equal(1.0f, donorM[20, 0]);
            Assert.True(donorM[20, 20] > 0.9f, $"Expected 4x4 interior > 0.9, got {donorM[20, 20]}");

            // Smooth raised-cosine feather along internal right border (x = 59..63 at y = 20)
            Assert.Equal(1.0f, donorM[20, 59]);
            Assert.InRange(donorM[20, 60], 0.80f, 0.90f);
            Assert.InRange(donorM[20, 61], 0.45f, 0.55f);
            Assert.InRange(donorM[20, 62], 0.10f, 0.20f);
            Assert.Equal(0.0f, donorM[20, 63]);
            Assert.Equal(0.0f, donorM[20, 64]);

            // 2. Interior 2x2 patch [128..159, 128..159]: interior > 0.9, smooth feather on all 4 internal borders
            Assert.True(donorM[144, 144] > 0.9f, $"Expected 2x2 interior > 0.9, got {donorM[144, 144]}");
            Assert.Equal(0.0f, donorM[144, 128]);
            Assert.True(donorM[144, 129] > 0f && donorM[144, 129] < donorM[144, 130]);
            Assert.True(donorM[144, 130] < donorM[144, 131] && donorM[144, 131] < donorM[144, 132]);
            Assert.Equal(1.0f, donorM[144, 132]);

            // 3. Bottom-right 4x4 patch [192..255, 192..255]: ZERO feathering on x==255 and y==255 tile edges
            float expectedBrConf = LooseFactorExportCommand.ComputeDonorConfidence(0.74f, 0.65f, 0.82f);
            Assert.InRange(MathF.Abs(donorM[255, 255] - expectedBrConf), 0f, 1e-4f);
            Assert.InRange(MathF.Abs(donorM[255, 220] - expectedBrConf), 0f, 1e-4f);
            Assert.InRange(MathF.Abs(donorM[220, 255] - expectedBrConf), 0f, 1e-4f);

            // Overlapping higher-score 2x2 patch [208..239, 208..239] raises interior confidence cleanly to 1.0
            Assert.Equal(1.0f, donorM[224, 224]);
            Assert.InRange(donorM[224, 209], expectedBrConf, 1.0f);

            // 4. Uncovered outside pixels are strictly 0.0 and donorHeight257 retains exact WDL baseline
            Assert.Equal(0.0f, donorM[100, 100]);
            Assert.Equal(0.0f, donorM[100, 200]);
            Assert.Equal(0.0f, donorM[200, 100]);
            Assert.InRange(MathF.Abs(donorH[100, 100] - hWdl[100, 100]), 0f, 1e-4f);

            // 5. Interior of Patch B is Z-aligned to WDL over its footprint (not stuck at raw -60 yd offset)
            Assert.InRange(MathF.Abs(donorH[144, 144] - hWdl[144, 144]), 0f, 4.0f);

            // 6. Verify meta.json fields
            int expectedCovered = 0;
            for (int y = 0; y < 256; y++)
                for (int x = 0; x < 256; x++)
                    if (donorM[y, x] > 0.05f)
                        expectedCovered++;
            float expectedCoverage = expectedCovered / (256f * 256f);

            using JsonDocument metaDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(tileDir, "meta.json")));
            JsonElement root = metaDoc.RootElement;
            Assert.True(root.GetProperty("has_donor").GetBoolean());
            Assert.InRange(MathF.Abs(root.GetProperty("donor_coverage").GetSingle() - expectedCoverage), 0f, 1e-5f);
            Assert.InRange(MathF.Abs(root.GetProperty("donor_best_score").GetSingle() - 0.94f), 0f, 1e-5f);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static float[,] MakeSlopedGrid(int size, float baseZ, float dy, float dx)
    {
        float[,] grid = new float[size, size];
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                grid[y, x] = baseZ + (dy * y) + (dx * x);
        return grid;
    }

    private static DonorCandidateMatch MakeWholeCandidate(
        string donorMap,
        int donorTileX,
        int donorTileY,
        float combinedScore,
        float zScale,
        float zOffset,
        string confidence) => new(
            ClientRoot: "synthetic-client",
            ClientTag: "synthetic",
            DonorMap: donorMap,
            DonorFormat: "StandardLk",
            DonorTileX: donorTileX,
            DonorTileY: donorTileY,
            Transform: "Identity",
            HeightCorr: combinedScore,
            HeightRmseYd: 2.0f,
            ZScale: zScale,
            ZOffset: zOffset,
            MinimapCorr: combinedScore,
            AlbedoCorr: 0f,
            CombinedScore: combinedScore,
            Confidence: confidence);

    private static DonorChunkCandidateMatch MakeChunkCandidate(
        string donorMap,
        int donorTileX,
        int donorTileY,
        int donorChunkX,
        int donorChunkY,
        int sizeChunks,
        float combinedScore) => new(
            ClientRoot: "synthetic-client",
            ClientTag: "synthetic",
            DonorMap: donorMap,
            DonorFormat: "StandardLk",
            DonorTileX: donorTileX,
            DonorTileY: donorTileY,
            DonorChunkX: donorChunkX,
            DonorChunkY: donorChunkY,
            SizeChunks: sizeChunks,
            Transform: "Identity",
            HeightCorr: combinedScore,
            HeightRmseYd: 2.0f,
            ZScale: 1.0f,
            ZOffset: 0f,
            MinimapCorr: combinedScore,
            AlbedoCorr: 0f,
            CombinedScore: combinedScore,
            Confidence: combinedScore >= 0.82f ? "High" : "Medium");

    private static float ComputeGridMean(float[,] grid)
    {
        double sum = 0.0;
        int rows = grid.GetLength(0);
        int cols = grid.GetLength(1);
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                sum += grid[y, x];
        return (float)(sum / (rows * cols));
    }

    private static void AssertAllFinite(float[,] grid)
    {
        int rows = grid.GetLength(0);
        int cols = grid.GetLength(1);
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                Assert.True(float.IsFinite(grid[y, x]), $"Expected finite value at [{y}, {x}], got {grid[y, x]}.");
    }

    private static void WriteSyntheticRootAdt(
        string path,
        string mapName,
        int tileX,
        int tileY,
        float[,] height257,
        Vector3 unitNormal)
    {
        const float mapOrigin = 17066.6666667f;
        const float chunkSize = 33.3333333f;
        List<LkMcnkData> chunks = new(256);

        byte nxByte = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(unitNormal.X * 127f), -127, 127));
        byte nyByte = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(unitNormal.Y * 127f), -127, 127));
        byte nzByte = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(unitNormal.Z * 127f), -127, 127));

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float minZ = float.PositiveInfinity;
                float[] absZ = new float[145];
                for (int i = 0; i < 145; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    absZ[i] = height257[sy, sx];
                    if (absZ[i] < minZ) minZ = absZ[i];
                }

                float[] rel = new float[145];
                byte[] norms = new byte[448];
                for (int i = 0; i < 145; i++)
                {
                    rel[i] = absZ[i] - minZ;
                    int off = i * 3;
                    norms[off + 0] = nxByte;
                    norms[off + 1] = nyByte;
                    norms[off + 2] = nzByte;
                }

                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = minZ,
                    Heights = rel,
                    Normals = norms,
                    Layers = [],
                    PosX = mapOrigin - (tileY * TileSize) - (cy * chunkSize),
                    PosY = mapOrigin - (tileX * TileSize) - (cx * chunkSize),
                    PosZ = minZ,
                });
            }
        }

        LkAdtData adt = new()
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = [],
            Chunks = chunks,
        };
        LkAdtWriter.Write(path, adt, MapConversionTargetFormat.LkAdtV18);
    }

    private static void WriteSyntheticPm4WithMprr(string path)
    {
        List<Pm4GenerationMprr> mprrWords = [];
        AppendMprrLeaf(mprrWords, typeFlags: 0x05, liquidQuarterYards: unchecked((short)0xFFFF), minX: 0, minY: 0, maxX: 127, maxY: 127);
        AppendMprrLeaf(mprrWords, typeFlags: 0x03, liquidQuarterYards: unchecked((short)0xFFFF), minX: 256, minY: 0, maxX: 383, maxY: 127);
        AppendMprrLeaf(mprrWords, typeFlags: 0x09, liquidQuarterYards: 160, minX: 0, minY: 256, maxX: 127, maxY: 383);
        AppendMprrLeaf(mprrWords, typeFlags: 0x11, liquidQuarterYards: unchecked((short)0xFFFF), minX: 256, minY: 256, maxX: 383, maxY: 383);

        Pm4GenerationData pm4Data = new(
            Version: 12304,
            Mshd: new Pm4GenerationMshd(0, 1, 0, 0, 0, 0, 0, 0),
            Mspv: [],
            Mspi: [],
            Msvt: [],
            Msvi: [],
            Msur: [],
            Mscn: [],
            Mprl: [],
            Mprr: mprrWords,
            Mslk: [],
            Mdbh: null,
            Mdbi: [],
            Mdbf: [],
            Mdos: [],
            Mdsf: []);

        File.WriteAllBytes(path, Pm4BinaryWriter.Write(pm4Data));
    }

    private static void AppendMprrLeaf(
        List<Pm4GenerationMprr> words,
        byte typeFlags,
        short liquidQuarterYards,
        ushort minX,
        ushort minY,
        ushort maxX,
        ushort maxY)
    {
        ushort pair0Low = 0;
        ushort pair0High = (ushort)(typeFlags << 8);
        ushort pair1Low = unchecked((ushort)liquidQuarterYards);
        ushort pair1High = 0;
        words.Add(new Pm4GenerationMprr(pair0Low, pair0High));
        words.Add(new Pm4GenerationMprr(pair1Low, pair1High));
        words.Add(new Pm4GenerationMprr(minX, minY));
        words.Add(new Pm4GenerationMprr(maxX, maxY));
    }

    private static void WriteSyntheticWlwFile(
        string path,
        int tileX,
        int tileY,
        float minFracX,
        float maxFracX,
        float minFracY,
        float maxFracY,
        float surfaceZ)
    {
        WlBlockRecord block = new();
        for (int row = 0; row < 4; row++)
        {
            float localY = (minFracY + ((row / 3f) * (maxFracY - minFracY))) * WlLiquidRasterizer.TileWorldSize;
            float worldX = WlLiquidRasterizer.MapOrigin - ((tileY * WlLiquidRasterizer.TileWorldSize) + localY);
            for (int col = 0; col < 4; col++)
            {
                float localX = (minFracX + ((col / 3f) * (maxFracX - minFracX))) * WlLiquidRasterizer.TileWorldSize;
                float worldY = WlLiquidRasterizer.MapOrigin - ((tileX * WlLiquidRasterizer.TileWorldSize) + localX);
                block.Vertices[15 - ((row * 4) + col)] = new Vector3(worldX, worldY, surfaceZ);
            }
        }

        WlFileDocument doc = new()
        {
            Format = WlFileType.WLW,
            Magic = "*QIL"u8.ToArray(),
            Version = 1,
            Unk06 = 1,
            RawLiquidType = 0,
            Block2Count = 0,
            TrailingFlagByte = 1,
        };
        doc.Blocks.Add(block);
        WlFileWriter.Write(path, doc);
    }

    private static void WriteVariedMinimapPng(string path, int width, int height)
    {
        using Image<Rgb24> img = new(width, height);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                byte r = (byte)(60 + ((x * 140) / Math.Max(1, width - 1)));
                byte g = (byte)(90 + ((y * 120) / Math.Max(1, height - 1)));
                byte b = (byte)(50 + (((x + y) * 80) / Math.Max(1, width + height - 2)));
                img[x, y] = new Rgb24(r, g, b);
            }
        }

        img.SaveAsPng(path);
    }

    private static void WriteSolidMinimapPng(string path, Rgb24 color)
    {
        using Image<Rgb24> img = new(256, 256, color);
        img.SaveAsPng(path);
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_loose_export_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
