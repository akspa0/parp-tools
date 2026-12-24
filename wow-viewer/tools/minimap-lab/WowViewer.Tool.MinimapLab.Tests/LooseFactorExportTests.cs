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
