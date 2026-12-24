using System.Buffers.Binary;
using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class FactorExportTests
{
    [Fact]
    public void WriteTile_SyntheticSlopedTerrain_EmitsAllFactorsWithExpectedDimensionsAndShading()
    {
        string tempDir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_test_{Guid.NewGuid():N}");
        try
        {
            TerrainTileTensorPack pack = BuildSyntheticPack(out Dictionary<int, byte[,,]> textures);

            FactorExportResult result = FactorExportWriter.WriteTile(
                pack,
                textures,
                tempDir,
                new FactorExportOptions(
                    BuildVersion: "3.3.5.12340",
                    DetailTexels: false,
                    Format: ClientMapFormat.StandardLK,
                    DecodedTextureCount: 2));

            Assert.False(result.HasRealMinimap);
            Assert.True(result.LiquidPixelCount > 0);
            Assert.True(result.ObjectPixelCount > 0);

            string[] expectedFiles =
            [
                "a_albedo.png",
                "s_shade.png",
                "s_shade.npy",
                "i_clean.png",
                "m_water.png",
                "m_obj.png",
                "n_mcnr.npy",
                "h_mcvt.npy",
                "m_alpha.npy",
                "meta.json",
                "preview.png",
            ];

            foreach (string file in expectedFiles)
            {
                string fullPath = Path.Combine(tempDir, file);
                Assert.True(File.Exists(fullPath), $"Missing expected file: {file}");
                Assert.True(new FileInfo(fullPath).Length > 0, $"Empty output file: {file}");
            }

            Assert.False(File.Exists(Path.Combine(tempDir, "i_real.png")));

            using Image<Rgba32> albedo = Image.Load<Rgba32>(Path.Combine(tempDir, "a_albedo.png"));
            using Image<Rgba32> shade = Image.Load<Rgba32>(Path.Combine(tempDir, "s_shade.png"));
            using Image<Rgba32> clean = Image.Load<Rgba32>(Path.Combine(tempDir, "i_clean.png"));
            using Image<Rgba32> water = Image.Load<Rgba32>(Path.Combine(tempDir, "m_water.png"));
            using Image<Rgba32> obj = Image.Load<Rgba32>(Path.Combine(tempDir, "m_obj.png"));
            using Image<Rgba32> preview = Image.Load<Rgba32>(Path.Combine(tempDir, "preview.png"));

            Assert.Equal((256, 256), (albedo.Width, albedo.Height));
            Assert.Equal((256, 256), (shade.Width, shade.Height));
            Assert.Equal((256, 256), (clean.Width, clean.Height));
            Assert.Equal((256, 256), (water.Width, water.Height));
            Assert.Equal((256, 256), (obj.Width, obj.Height));
            Assert.Equal((1024, 256), (preview.Width, preview.Height));

            // In the top half (y=16, dry uniform base texture 0 with alpha1=0), a_albedo must be flat
            // across x even though the terrain normal tilts across x!
            Rgba32 albedoLeft = albedo[20, 16];
            Rgba32 albedoRight = albedo[236, 16];
            Assert.Equal(albedoLeft, albedoRight);

            // Meanwhile s_shade must show real directional slope contrast across the tilted ridge!
            float[,] shadeNpy = ReadNpy2D(Path.Combine(tempDir, "s_shade.npy"));
            Assert.Equal(256, shadeNpy.GetLength(0));
            Assert.Equal(256, shadeNpy.GetLength(1));
            float shadeMin = float.PositiveInfinity;
            float shadeMax = float.NegativeInfinity;
            for (int y = 0; y < 256; y++)
            {
                for (int x = 0; x < 256; x++)
                {
                    if (shadeNpy[y, x] < shadeMin) shadeMin = shadeNpy[y, x];
                    if (shadeNpy[y, x] > shadeMax) shadeMax = shadeNpy[y, x];
                }
            }

            Assert.True(shadeMax - shadeMin > 0.15f, $"Expected strong slope shading contrast, got range [{shadeMin}, {shadeMax}].");

            // i_clean must differ meaningfully from flat a_albedo (hillshade + liquid overlay).
            int differingPixels = 0;
            for (int y = 0; y < 256; y++)
            {
                for (int x = 0; x < 256; x++)
                {
                    if (clean[x, y] != albedo[x, y])
                        differingPixels++;
                }
            }

            Assert.True(differingPixels > 256 * 128, $"Expected i_clean to differ from flat a_albedo, only {differingPixels} pixels differed.");

            // Water mask pixel inside the bottom-right liquid corner must carry R>0 and G=1 (Water basicType 0 + 1).
            Rgba32 waterPx = water[220, 220];
            Assert.True(waterPx.R > 200);
            Assert.Equal(1, waterPx.G);
            Assert.Equal(0, waterPx.B);

            // Object mask pixel inside the object box must be bright.
            Assert.True(obj[60, 60].R > 200);

            // Verify meta.json parses cleanly and records core fields.
            using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(tempDir, "meta.json")));
            JsonElement root = meta.RootElement;
            Assert.Equal("SyntheticMap", root.GetProperty("map").GetString());
            Assert.Equal(32, root.GetProperty("tile_x").GetInt32());
            Assert.Equal(32, root.GetProperty("tile_y").GetInt32());
            Assert.False(root.GetProperty("has_i_real").GetBoolean());
            Assert.Equal(2, root.GetProperty("decoded_texture_count").GetInt32());
            Assert.Equal(0u, root.GetProperty("wdt_mphd_flags").GetUInt32());
            Assert.False(root.GetProperty("use_weighted_alpha").GetBoolean());
            Assert.True(root.GetProperty("curation").GetProperty("accepted").GetBoolean());
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void Curation_RejectsOceanAndWhiteplatesWithoutWritingAndAcceptsSnowyMountains()
    {
        // 1. Flat 100% ocean tile -> rejected as ocean + flat; EnforceCuration skips writing to disk.
        TerrainTileTensorPack oceanPack = BuildSyntheticPack(out Dictionary<int, byte[,,]> oceanTextures);
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                oceanPack.Height257![y, x] = -652.9f;
                oceanPack.UnifiedLiquidMask![y, x] = 1.0f;
                oceanPack.UnifiedLiquidHeight![y, x] = 0.0f;
            }
        }

        Assert.True(TileCurationEvaluator.TryQuickReject(oceanPack, oceanTextures, TileCurationOptions.Default, out IReadOnlyList<string> oceanReasons));
        Assert.Contains("ocean", oceanReasons);
        Assert.Contains("flat", oceanReasons);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_curate_{Guid.NewGuid():N}");
        try
        {
            FactorExportResult skippedOcean = FactorExportWriter.WriteTile(
                oceanPack,
                oceanTextures,
                tempDir,
                new FactorExportOptions(EnforceCuration: true));
            Assert.False(skippedOcean.Written);
            Assert.False(Directory.Exists(tempDir));

            // 2. Untextured whiteplate -> rejected as whiteplate.
            TerrainTileTensorPack emptyTexPack = BuildSyntheticPack(out _);
            TerrainTileTensorPack untexturedPack = new()
            {
                TileName = "Whiteplate_0_0",
                MapName = "Test",
                Height257 = emptyTexPack.Height257,
                McnrNormalXyz = emptyTexPack.McnrNormalXyz,
                MclyTextureNames = [],
            };
            Assert.True(TileCurationEvaluator.TryQuickReject(untexturedPack, new Dictionary<int, byte[,,]>(), TileCurationOptions.Default, out IReadOnlyList<string> wpReasons));
            Assert.Contains("whiteplate", wpReasons);

            // 3. Textured uniform solid whiteplate -> rejected by full evaluation (white albedo + near-zero std).
            TerrainTileTensorPack solidWhitePack = BuildSyntheticPack(out Dictionary<int, byte[,,]> whiteTextures);
            whiteTextures[0] = CreateSolidTexture(8, 8, 255, 255, 255);
            whiteTextures[1] = CreateSolidTexture(8, 8, 255, 255, 255);
            FactorExportResult skippedWhite = FactorExportWriter.WriteTile(
                solidWhitePack,
                whiteTextures,
                tempDir,
                new FactorExportOptions(EnforceCuration: true));
            Assert.False(skippedWhite.Written);
            Assert.NotNull(skippedWhite.Curation);
            Assert.True(skippedWhite.Curation!.IsWhiteplate);

            // 4. Snowy mountain with dark rock contrast -> ACCEPTED (not false-positive whiteplate).
            TerrainTileTensorPack snowMountainPack = BuildSyntheticPack(out Dictionary<int, byte[,,]> snowTextures);
            snowTextures[0] = CreateSolidTexture(8, 8, 250, 252, 255); // bright snow
            snowTextures[1] = CreateSolidTexture(8, 8, 45, 50, 58);    // dark mountain rock
            FactorExportResult keptSnow = FactorExportWriter.WriteTile(
                snowMountainPack,
                snowTextures,
                tempDir,
                new FactorExportOptions(EnforceCuration: true));
            Assert.True(keptSnow.Written);
            Assert.NotNull(keptSnow.Curation);
            Assert.True(keptSnow.Curation!.Accepted);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void WeightedAlpha_ThreeLayerOverlap_EliminatesBaseLayerBleedAndPropagatesThroughExport()
    {
        // Reproduces the WotLK 3.0.1 / 3.3.x MPHD & 0x04 snow-contour-ring bug:
        // Layer 0 = black rock (0,0,0), Layer 1 = white snow (255,255,255) at a1=0.5,
        // Layer 2 = white snow (255,255,255) at a2=0.5.
        // Sequential Lerp leaves 25% of Layer 0 -> RGB = 191 (dark gray contour ring).
        // Weighted sum (w0 = max(0, 1 - a1 - a2) = 0) yields pure white (RGB = 255).
        TerrainTileTensorPack pack = BuildThreeLayerOverlapPack(out Dictionary<int, byte[,,]> textures);

        using Image<Rgba32> sequential = TerrainMinimapCompositor.Compose(
            pack,
            textures,
            new TerrainMinimapCompositionOptions(256, TerrainMinimapLighting.Neutral, DetailTexels: false, UseWeightedAlpha: false));
        using Image<Rgba32> weighted = TerrainMinimapCompositor.Compose(
            pack,
            textures,
            new TerrainMinimapCompositionOptions(256, TerrainMinimapLighting.Neutral, DetailTexels: false, UseWeightedAlpha: true));

        Rgba32 seqPx = sequential[128, 128];
        Rgba32 wgtPx = weighted[128, 128];

        Assert.InRange(seqPx.R, 189, 193);
        Assert.InRange(seqPx.G, 189, 193);
        Assert.InRange(seqPx.B, 189, 193);

        Assert.Equal(255, wgtPx.R);
        Assert.Equal(255, wgtPx.G);
        Assert.Equal(255, wgtPx.B);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_wgt_{Guid.NewGuid():N}");
        try
        {
            FactorExportWriter.WriteTile(
                pack,
                textures,
                tempDir,
                new FactorExportOptions(
                    BuildVersion: "3.0.1.8303",
                    DetailTexels: false,
                    Format: ClientMapFormat.StandardLK,
                    DecodedTextureCount: 3,
                    WdtMphdFlags: 0x04u,
                    UseWeightedAlpha: true));

            using Image<Rgba32> exportedAlbedo = Image.Load<Rgba32>(Path.Combine(tempDir, "a_albedo.png"));
            Assert.Equal(new Rgba32(255, 255, 255, 255), exportedAlbedo[128, 128]);

            using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(tempDir, "meta.json")));
            Assert.Equal(0x04u, meta.RootElement.GetProperty("wdt_mphd_flags").GetUInt32());
            Assert.True(meta.RootElement.GetProperty("use_weighted_alpha").GetBoolean());
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Theory]
    [InlineData(0x4D504844u, 0x00000004u, true)]  // "MPHD" with adt_has_big_alpha
    [InlineData(0x4448504Du, 0x00000004u, true)]  // "DHPM" (little-endian on disk) with adt_has_big_alpha
    [InlineData(0x4448504Du, 0x00000008u, false)] // "DHPM" without bit 0x04
    [InlineData(0x4448504Du, 0x00000000u, false)] // "DHPM" zero flags
    public void ReadWdtMphdFlags_ParsesForwardAndReversedMphdChunkHeaders(uint mphdMagic, uint expectedFlags, bool expectBigAlpha)
    {
        // MVER chunk (8-byte header + 4-byte payload) followed by MPHD chunk (8-byte header + 32-byte payload).
        byte[] wdt = new byte[12 + 40];
        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(0, 4), 0x4D564552u); // MVER
        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(4, 4), 4u);
        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(8, 4), 18u);

        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(12, 4), mphdMagic);
        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(16, 4), 32u);
        BinaryPrimitives.WriteUInt32LittleEndian(wdt.AsSpan(20, 4), expectedFlags);

        uint parsed = TileFactorExtractor.ReadWdtMphdFlags(wdt);
        Assert.Equal(expectedFlags, parsed);
        Assert.Equal(expectBigAlpha, (parsed & 0x04u) != 0);
    }

    [Fact]
    public void ReadWdtMphdFlags_ReturnsZeroWhenMphdMissingOrTruncated()
    {
        Assert.Equal(0u, TileFactorExtractor.ReadWdtMphdFlags([]));

        byte[] truncated = new byte[10];
        BinaryPrimitives.WriteUInt32LittleEndian(truncated.AsSpan(0, 4), 0x4448504Du);
        BinaryPrimitives.WriteUInt32LittleEndian(truncated.AsSpan(4, 4), 32u);
        Assert.Equal(0u, TileFactorExtractor.ReadWdtMphdFlags(truncated));
    }

    private static TerrainTileTensorPack BuildThreeLayerOverlapPack(out Dictionary<int, byte[,,]> textures)
    {
        const int grid = 257;
        const int img = 256;

        float[,] heights = new float[grid, grid];
        float[,,] normals = new float[grid, grid, 3];
        for (int y = 0; y < grid; y++)
        {
            for (int x = 0; x < grid; x++)
            {
                normals[y, x, 2] = 1f;
            }
        }

        float[,,] alpha256 = new float[img, img, 4];
        for (int y = 0; y < img; y++)
        {
            for (int x = 0; x < img; x++)
            {
                alpha256[y, x, 0] = 1f;
                alpha256[y, x, 1] = 0.5f;
                alpha256[y, x, 2] = 0.5f;
                alpha256[y, x, 3] = 0f;
            }
        }

        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                texIds[cy, cx, 0] = 0;
                texIds[cy, cx, 1] = 1;
                texIds[cy, cx, 2] = 2;
                texIds[cy, cx, 3] = -1;
                layerMask[cy, cx, 0] = true;
                layerMask[cy, cx, 1] = true;
                layerMask[cy, cx, 2] = true;
            }
        }

        textures = new Dictionary<int, byte[,,]>
        {
            [0] = CreateSolidTexture(8, 8, 0, 0, 0),       // dark base rock
            [1] = CreateSolidTexture(8, 8, 255, 255, 255), // bright snow A
            [2] = CreateSolidTexture(8, 8, 255, 255, 255), // bright snow B
        };

        return new TerrainTileTensorPack
        {
            TileName = "Northrend_31_19",
            MapName = "Northrend",
            BuildKey = "3.0.1.8303",
            SourceAdtPath = @"World\Maps\Northrend\Northrend_31_19.adt",
            TileX = 31,
            TileY = 19,
            Height257 = heights,
            McnrNormalXyz = normals,
            MclyTextureIds = texIds,
            MclyLayerMask = layerMask,
            MclyTextureNames =
            [
                "Tileset\\Northrend\\RockBase.blp",
                "Tileset\\Northrend\\SnowA.blp",
                "Tileset\\Northrend\\SnowB.blp",
            ],
            McalAlphaPack256 = alpha256,
        };
    }

    private static TerrainTileTensorPack BuildSyntheticPack(out Dictionary<int, byte[,,]> textures)
    {
        const int grid = 257;
        const int img = 256;

        float[,] heights = new float[grid, grid];
        float[,,] normals = new float[grid, grid, 3];
        float[,] liquidMask = new float[grid, grid];
        float[,] liquidHeight = new float[grid, grid];
        byte[,] liquidType = new byte[grid, grid];
        float[,] objectMask = new float[grid, grid];

        // Build a symmetric ridge along x (rising to a peak at x=128, falling toward x=256)
        // so opposite slopes face toward and away from the northwest sun.
        for (int y = 0; y < grid; y++)
        {
            for (int x = 0; x < grid; x++)
            {
                float distFromCenter = MathF.Abs(x - 128f);
                heights[y, x] = MathF.Max(0f, 80f - (distFromCenter * 0.6f));

                float slopeX = x < 128 ? -0.65f : 0.65f;
                Vector3 n = Vector3.Normalize(new Vector3(slopeX, -0.25f, 1.0f));
                normals[y, x, 0] = n.X;
                normals[y, x, 1] = n.Y;
                normals[y, x, 2] = n.Z;

                liquidType[y, x] = 0xFF;
                if (x >= 180 && y >= 180)
                {
                    liquidMask[y, x] = 1.0f;
                    liquidHeight[y, x] = heights[y, x] + 5.0f;
                    liquidType[y, x] = (byte)AdtLiquidBasicType.Water;
                }

                if (x is >= 40 and <= 80 && y is >= 40 and <= 80)
                    objectMask[y, x] = 1.0f;
            }
        }

        // Two-layer alpha: top half (y < 64) pure texture 0 so uniform albedo is trivially verifiable;
        // bottom portion blends texture 1 via a vertical gradient.
        float[,,] alpha256 = new float[img, img, 4];
        for (int y = 0; y < img; y++)
        {
            float blend = y < 64 ? 0f : (y - 64f) / 191f;
            for (int x = 0; x < img; x++)
            {
                alpha256[y, x, 0] = 1f;
                alpha256[y, x, 1] = blend;
            }
        }

        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                texIds[cy, cx, 0] = 0;
                texIds[cy, cx, 1] = 1;
                texIds[cy, cx, 2] = -1;
                texIds[cy, cx, 3] = -1;
                layerMask[cy, cx, 0] = true;
                layerMask[cy, cx, 1] = true;
            }
        }

        textures = new Dictionary<int, byte[,,]>
        {
            [0] = CreateSolidTexture(8, 8, 120, 170, 90),  // uniform green grass
            [1] = CreateSolidTexture(8, 8, 175, 140, 100), // uniform dirt
        };

        return new TerrainTileTensorPack
        {
            TileName = "SyntheticMap_32_32",
            MapName = "SyntheticMap",
            BuildKey = "3.3.5.12340",
            SourceAdtPath = @"World\Maps\SyntheticMap\SyntheticMap_32_32.adt",
            TileX = 32,
            TileY = 32,
            Height257 = heights,
            McnrNormalXyz = normals,
            MclyTextureIds = texIds,
            MclyLayerMask = layerMask,
            MclyTextureNames = ["Tileset\\Synthetic\\Grass.blp", "Tileset\\Synthetic\\Dirt.blp"],
            McalAlphaPack256 = alpha256,
            UnifiedLiquidMask = liquidMask,
            UnifiedLiquidHeight = liquidHeight,
            LiquidBasicType257 = liquidType,
            ObjectGeometryVisibleMask257 = objectMask,
        };
    }

    private static byte[,,] CreateSolidTexture(int width, int height, byte r, byte g, byte b)
    {
        byte[,,] tex = new byte[height, width, 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                tex[y, x, 0] = r;
                tex[y, x, 1] = g;
                tex[y, x, 2] = b;
            }
        }

        return tex;
    }

    private static float[,] ReadNpy2D(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        ushort headerLen = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
        int offset = 10 + headerLen;
        float[,] result = new float[256, 256];
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
            {
                result[y, x] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(offset, sizeof(float)));
                offset += sizeof(float);
            }
        }

        return result;
    }
}
