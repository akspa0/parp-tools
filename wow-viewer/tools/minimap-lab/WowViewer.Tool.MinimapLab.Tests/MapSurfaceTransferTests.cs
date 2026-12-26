using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MapSurfaceTransferTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = 33.3333333f;

    [Fact]
    public void Tier1_SplitRootAndCataclysmTex0_TransfersMtexBigAlphaMcshMh2oAreaHoleMfboAndMccvPolicy()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            const int tx = 5;
            const int ty = 7;

            // Build authentic root ADT (no textures, carries MH2O, AreaId, HoleMask, MFBO, and authentic MCCV on chunk 1 only).
            int[,,] expectedMfbo = new int[2, 3, 3];
            for (int p = 0; p < 2; p++)
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        expectedMfbo[p, r, c] = (p == 0 ? 500 : -100) + (r * 10) + c;

            byte[] authenticMccv = new byte[580];
            for (int i = 0; i < 145; i++)
            {
                authenticMccv[(i * 4) + 0] = 90;
                authenticMccv[(i * 4) + 1] = 140;
                authenticMccv[(i * 4) + 2] = 200;
                authenticMccv[(i * 4) + 3] = 255;
            }

            float[] liquidHeights = new float[81];
            Array.Fill(liquidHeights, 42.5f);
            byte[] liquidExists = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
            AdtLiquidChunk chunk0Liquid = new(
                chunkIndex: 0,
                fishableMask: 0x0123456789ABCDEFUL,
                deepMask: 0xF0F0F0F00F0F0F0FUL,
                layers:
                [
                    new AdtLiquidLayer(
                        liquidTypeId: 1,
                        basicType: AdtLiquidBasicType.Water,
                        vertexFormat: AdtLiquidVertexFormat.HeightDepth,
                        minHeight: 42.5f,
                        maxHeight: 42.5f,
                        xOffset: 0,
                        yOffset: 0,
                        width: 8,
                        height: 8,
                        existsBitmap: liquidExists,
                        heights: liquidHeights,
                        depths: new byte[81],
                        uvs: null),
                ]);

            LkAdtData rootAdt = CreateSyntheticRootAdt(
                "splitmap",
                tx,
                ty,
                baseZ: 50f,
                mfbo: expectedMfbo,
                customizeChunk: (cx, cy, chunk) =>
                {
                    int idx = (cy * 16) + cx;
                    if (idx == 0)
                    {
                        return CloneChunk(chunk, areaId: 1234, holeMask: 0x0024, liquid: chunk0Liquid, flags: 0x40); // stale 0x40 with no MCCV
                    }
                    if (idx == 1)
                    {
                        return CloneChunk(chunk, areaId: 5678, mccv: authenticMccv, flags: 0x40);
                    }
                    return chunk;
                });

            File.WriteAllBytes(Path.Combine(guideDir, $"splitmap_{tx}_{ty}.adt"), LkAdtWriter.Build(rootAdt, MapConversionTargetFormat.LkAdtV18));

            // Build authentic headerless Cataclysm _tex0.adt (REVM + PMAM + XETM + 256 headerless KNCM chunks).
            byte[] expectedAlphaLayer1 = CreateGradientAlpha64(offset: 13);
            byte[] expectedShadow512 = CreateCheckerShadow512();
            WriteHeaderlessCataclysmTex0Adt(
                Path.Combine(guideDir, $"splitmap_{tx}_{ty}_tex0.adt"),
                textures: [@"tileset\elwynn\elwynngrassbase.blp", @"tileset\elwynn\elwynndirt.blp"],
                chunk0Alpha1: expectedAlphaLayer1,
                chunk0Shadow512: expectedShadow512);

            TileSurfaceData? surface = MapSurfaceTransferService.LoadTier1TileSurface(guideDir, "splitmap", tx, ty);
            Assert.NotNull(surface);
            Assert.Equal(2, surface!.TextureNames.Count);
            Assert.Equal(@"tileset\elwynn\elwynngrassbase.blp", surface.TextureNames[0]);
            Assert.Equal(@"tileset\elwynn\elwynndirt.blp", surface.TextureNames[1]);
            Assert.NotNull(surface.MfboFlightBounds);
            Assert.Equal(expectedMfbo[0, 2, 1], surface.MfboFlightBounds![0, 2, 1]);
            Assert.Equal(expectedMfbo[1, 1, 2], surface.MfboFlightBounds[1, 1, 2]);

            // Chunk 0: 2 layers (canonical Big-Alpha), 512-byte MCSH, MH2O, AreaId, HoleMask, stale 0x40 cleared.
            TileChunkSurface? c0 = surface.Chunks[0];
            Assert.NotNull(c0);
            Assert.True(c0!.HasTextureData);
            Assert.Equal(2, c0.Layers.Count);
            Assert.Equal(0u, c0.Layers[0].TextureId);
            Assert.Equal(0u, c0.Layers[0].Flags & 0x300u);
            Assert.Equal(0u, c0.Layers[0].AlphaOffset);
            Assert.Equal(1u, c0.Layers[1].TextureId);
            Assert.Equal(0x100u, c0.Layers[1].Flags & 0x300u);
            Assert.Equal(0u, c0.Layers[1].AlphaOffset);
            Assert.NotNull(c0.AlphaMapData);
            Assert.Equal(4096, c0.AlphaMapData!.Length);
            Assert.Equal(expectedAlphaLayer1, c0.AlphaMapData);
            Assert.NotNull(c0.ShadowMap);
            Assert.Equal(512, c0.ShadowMap!.Length);
            Assert.Equal(expectedShadow512, c0.ShadowMap);
            Assert.Equal(1234, c0.AreaId);
            Assert.Equal(0x0024, c0.HoleMask);
            // Spec 328 US3: textured chunks without authentic MCCV receive the deterministic neutral fallback.
            Assert.NotNull(c0.AuthenticMccvColors);
            Assert.Equal(580, c0.AuthenticMccvColors!.Length);
            Assert.All(Enumerable.Range(0, 145), i =>
            {
                int off = i * 4;
                Assert.Equal(new byte[] { 127, 127, 127, 255 }, c0.AuthenticMccvColors[off..(off + 4)]);
            });
            Assert.NotEqual(0, c0.Flags & 0x40); // MCCV flag set for the neutral fallback
            Assert.NotEqual(0, c0.Flags & 0x01); // MCSH bit set
            Assert.NotNull(c0.LiquidData);
            Assert.Single(c0.LiquidData!.Layers);
            Assert.Equal(42.5f, c0.LiquidData.Layers[0].MinHeight, precision: 3);

            // Chunk 1: authentic MCCV preserved.
            TileChunkSurface? c1 = surface.Chunks[1];
            Assert.NotNull(c1);
            Assert.True(c1!.HasTextureData);
            Assert.Equal(5678, c1.AreaId);
            Assert.NotNull(c1.AuthenticMccvColors);
            Assert.Equal(authenticMccv, c1.AuthenticMccvColors);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier1_RleCompressedAndPacked4BitMcal_DecodesToCanonicalBigAlphaWithExactPixelParity()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Chunk 0: RLE-compressed (0x300 = 0x100 | 0x200) MCAL with mix of fill and literal runs.
            byte[] expectedRlePixels = new byte[4096];
            for (int y = 0; y < 64; y++)
            {
                for (int x = 0; x < 64; x++)
                    expectedRlePixels[(y * 64) + x] = (x < 32) ? (byte)(y * 3) : (byte)((x + y) & 0xFF);
            }
            byte[] rleEncoded = EncodeMcalRle(expectedRlePixels);

            // Chunk 1: 4-bit packed (2048 bytes, flag 0x100, non-BigAlpha WDT).
            // Note: 4-bit packed values quantize to multiples of 17 (0x0..0xF * 17) and column 63 duplicates column 62.
            byte[] packed2048 = new byte[2048];
            byte[] expectedPackedPixels = new byte[4096];
            for (int row = 0; row < 64; row++)
            {
                for (int colPair = 0; colPair < 32; colPair++)
                {
                    int loNibble = (row + colPair) & 0x0F;
                    int hiNibble = (row * 3 + colPair + 5) & 0x0F;
                    packed2048[(row * 32) + colPair] = (byte)(loNibble | (hiNibble << 4));
                    byte loVal = (byte)(loNibble * 17);
                    byte hiVal = (byte)(hiNibble * 17);
                    expectedPackedPixels[(row * 64) + (colPair * 2)] = loVal;
                    expectedPackedPixels[(row * 64) + (colPair * 2) + 1] = colPair == 31 ? loVal : hiVal;
                }
            }

            LkAdtData monoAdt = CreateSyntheticRootAdt(
                "monomap",
                tileX: 12,
                tileY: 14,
                baseZ: 20f,
                textures: [@"tileset\base.blp", @"tileset\overlay.blp"],
                customizeChunk: (cx, cy, chunk) =>
                {
                    int idx = (cy * 16) + cx;
                    if (idx == 0)
                    {
                        return CloneChunk(
                            chunk,
                            flags: 0x8000, // do_not_fix_alpha_map so RLE edges stay exact
                            layers: [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x300u, 0u, 0u)],
                            alphaData: rleEncoded);
                    }
                    if (idx == 1)
                    {
                        return CloneChunk(
                            chunk,
                            flags: 0x8000, // preserve decoded 4-bit rows cleanly
                            layers: [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
                            alphaData: packed2048);
                    }
                    return chunk;
                });

            string adtPath = Path.Combine(guideDir, "monomap_12_14.adt");
            File.WriteAllBytes(adtPath, LkAdtWriter.Build(monoAdt, MapConversionTargetFormat.LkAdtV18));

            TileSurfaceData? surface = MapSurfaceTransferService.LoadTier1TileSurface(
                guideDir, "monomap", 12, 14, guideWdtBigAlpha: false);
            Assert.NotNull(surface);

            // Re-serialize through LkAdtWriter and read back with LkAdtReader to verify full LK Big-Alpha round-trip.
            LkAdtData rebuilt = CreateSyntheticRootAdt(
                "monomap",
                tileX: 12,
                tileY: 14,
                baseZ: 20f,
                textures: surface!.TextureNames,
                customizeChunk: (cx, cy, chunk) =>
                {
                    TileChunkSurface? s = surface.Chunks[(cy * 16) + cx];
                    return s is null
                        ? chunk
                        : CloneChunk(chunk, flags: s.Flags, layers: s.Layers, alphaData: s.AlphaMapData);
                });

            byte[] rebuiltBytes = LkAdtWriter.Build(rebuilt, MapConversionTargetFormat.LkAdtV18);
            LkAdtData roundTripped = LkAdtReader.Read(rebuiltBytes, null, null, 12, 14);

            // Verify Chunk 0 (decoded from RLE -> canonical uncompressed Big-Alpha).
            LkMcnkData rt0 = roundTripped.Chunks[0];
            Assert.Equal(2, rt0.Layers.Count);
            Assert.Equal(0u, rt0.Layers[0].Flags & 0x300u);
            Assert.Equal(0x100u, rt0.Layers[1].Flags & 0x300u); // 0x200 cleared, 0x100 set
            Assert.Equal(0u, rt0.Layers[1].AlphaOffset);
            Assert.NotNull(rt0.AlphaMapData);
            Assert.Equal(4096, rt0.AlphaMapData!.Length);
            Assert.Equal(expectedRlePixels, rt0.AlphaMapData);

            // Verify Chunk 1 (decoded from 4-bit packed 2048 -> canonical uncompressed Big-Alpha 4096).
            LkMcnkData rt1 = roundTripped.Chunks[1];
            Assert.Equal(2, rt1.Layers.Count);
            Assert.Equal(0x100u, rt1.Layers[1].Flags & 0x300u);
            Assert.NotNull(rt1.AlphaMapData);
            Assert.Equal(4096, rt1.AlphaMapData!.Length);
            Assert.Equal(expectedPackedPixels, rt1.AlphaMapData);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Theory]
    [InlineData(DonorDihedralTransform.Rot90)]
    [InlineData(DonorDihedralTransform.FlipX)]
    [InlineData(DonorDihedralTransform.Rot180)]
    [InlineData(DonorDihedralTransform.Rot270)]
    [InlineData(DonorDihedralTransform.FlipY)]
    [InlineData(DonorDihedralTransform.Transpose)]
    [InlineData(DonorDihedralTransform.AntiTranspose)]
    public void Tier2_AllD4Transforms_AlignChunksMcalMcshHoleMaskAndRebasedMh2oWithDonorHeight257Sampler(
        DonorDihedralTransform transform)
    {
        // Build a synthetic donor tile with distinct identifiable patterns at donor chunk (srcCx=2, srcCy=5).
        const int srcCx = 2;
        const int srcCy = 5;
        int srcIdx = (srcCy * 16) + srcCx;

        // Asymmetric donor 257x257 heightfield: donor chunk (2, 5) center sits at Z = 110 yd; target fused terrain sits at Z = 175 yd (dz = +65 yd).
        // Donor liquid (102..108.5 yd) sits below donor ground and rebased liquid (167..173.5 yd) sits below
        // target ground, so the Spec 328 terrain-conformance gate admits it (tolerance 2.6666667 yd).
        float[,] donorH257 = CreateConstantGrid(110f);
        float[,] targetFusedH257 = CreateConstantGrid(175f);

        // Unique 64x64 MCAL pattern (distinct value at asymmetric pixel (11, 27)).
        byte[] srcAlpha = new byte[4096];
        srcAlpha[(27 * 64) + 11] = 231;
        srcAlpha[(3 * 64) + 59] = 117;

        // Unique 64x64 bit-packed MCSH shadow bit at (x=19, y=41).
        byte[] srcShadow = new byte[512];
        srcShadow[(41 * 8) + (19 >> 3)] |= (byte)(1 << (19 & 7));

        // Unique 4x4 HoleMask bit at (hx=1, hy=3).
        int srcHoleMask = 1 << ((3 * 4) + 1);

        // Unique MH2O liquid sub-rect: XOffset=1, YOffset=2, Width=3, Height=2 (cells x=1..3, y=2..3).
        // Cell (lx=2, ly=0) => global chunk cell (3, 2) exists; vertex (vx=2, vy=1) => global vertex (3, 3) has height 108.5f.
        byte[] subExists = [0b0000_0100]; // bit 2 = (lx=2, ly=0) -> global cell (x=3, y=2)
        float[] subHeights = new float[(3 + 1) * (2 + 1)];
        Array.Fill(subHeights, 102.0f);
        subHeights[(1 * 4) + 2] = 108.5f; // global vertex (gx=3, gy=3)
        ulong srcFishable = 1UL << ((2 * 8) + 3); // cell (3, 2)
        ulong srcDeep = 1UL << ((6 * 8) + 1);     // cell (1, 6)

        AdtLiquidChunk srcLiquid = new(
            chunkIndex: srcIdx,
            fishableMask: srcFishable,
            deepMask: srcDeep,
            layers:
            [
                new AdtLiquidLayer(
                    liquidTypeId: 1,
                    basicType: AdtLiquidBasicType.Water,
                    vertexFormat: AdtLiquidVertexFormat.HeightDepth,
                    minHeight: 102.0f,
                    maxHeight: 108.5f,
                    xOffset: 1,
                    yOffset: 2,
                    width: 3,
                    height: 2,
                    existsBitmap: subExists,
                    heights: subHeights,
                    depths: new byte[12],
                    uvs: null),
            ]);

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[srcIdx] = new TileChunkSurface(
            Layers: [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            AlphaMapData: srcAlpha,
            ShadowMap: srcShadow,
            LiquidData: srcLiquid,
            AreaId: 777,
            HoleMask: srcHoleMask,
            Flags: 0x8001,
            AuthenticMccvColors: null,
            MclvLighting: null,
            McseData: null,
            HasTextureData: true);

        TileSurfaceData donorSurface = new(
            TextureNames: [@"tileset\donor_base.blp", @"tileset\donor_path.blp"],
            Chunks: donorChunks,
            MfboFlightBounds: null,
            MhdrFlags: 0u,
            SourceTag: "SyntheticDonor");

        // Apply whole-tile donor with D4 transform onto empty target surface.
        TileSurfaceData? targetSurface = null;
        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donorSurface,
            donorH257,
            donorChunkX: 0,
            donorChunkY: 0,
            targetChunkX: 0,
            targetChunkY: 0,
            sizeChunks: 16,
            transform,
            targetFusedH257,
            ref targetSurface,
            out bool skippedZero);

        Assert.True(applied);
        Assert.False(skippedZero);
        Assert.NotNull(targetSurface);
        Assert.Equal(2, targetSurface!.TextureNames.Count);

        // Find the exact target chunk that maps back to (srcCx, srcCy) via DonorHeight257Sampler.TransformDensePoint!
        int expectedDstCx = -1, expectedDstCy = -1;
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                (float sx, float sy) = DonorHeight257Sampler.TransformDensePoint((cx * 16) + 8, (cy * 16) + 8, transform, 256f);
                if ((int)(sx / 16f) == srcCx && (int)(sy / 16f) == srcCy)
                {
                    expectedDstCx = cx;
                    expectedDstCy = cy;
                }
            }
        }
        Assert.InRange(expectedDstCx, 0, 15);
        Assert.InRange(expectedDstCy, 0, 15);

        int dstIdx = (expectedDstCy * 16) + expectedDstCx;
        TileChunkSurface? dstChunk = targetSurface.Chunks[dstIdx];
        Assert.NotNull(dstChunk);
        Assert.True(dstChunk!.HasTextureData);
        Assert.Equal(777, dstChunk.AreaId);

        // 1. Verify 64x64 MCAL pixel parity against DonorHeight257Sampler.TransformDensePoint.
        Assert.NotNull(dstChunk.AlphaMapData);
        for (int py = 0; py < 64; py++)
        {
            for (int px = 0; px < 64; px++)
            {
                (float spx, float spy) = DonorHeight257Sampler.TransformDensePoint(px, py, transform, 63f);
                byte expected = srcAlpha[((int)MathF.Round(spy) * 64) + (int)MathF.Round(spx)];
                Assert.Equal(expected, dstChunk.AlphaMapData![(py * 64) + px]);
            }
        }

        // 2. Verify 64x64 bit-packed MCSH shadow bit parity.
        Assert.NotNull(dstChunk.ShadowMap);
        int shadowBitsSet = 0;
        for (int py = 0; py < 64; py++)
        {
            for (int px = 0; px < 64; px++)
            {
                bool actualBit = (dstChunk.ShadowMap![(py * 8) + (px >> 3)] & (1 << (px & 7))) != 0;
                (float spx, float spy) = DonorHeight257Sampler.TransformDensePoint(px, py, transform, 63f);
                int ix = (int)MathF.Round(spx);
                int iy = (int)MathF.Round(spy);
                bool expectedBit = (srcShadow[(iy * 8) + (ix >> 3)] & (1 << (ix & 7))) != 0;
                Assert.Equal(expectedBit, actualBit);
                if (actualBit) shadowBitsSet++;
            }
        }
        Assert.Equal(1, shadowBitsSet);

        // 3. Donor HoleMask is always cleared to 0 (donor holes never punch holes in the target).
        Assert.Equal(0, dstChunk.HoleMask);

        // 4. Verify MH2O liquid 8x8 mask, FishableMask/DeepMask, and 9x9 heights Z-rebased by +65 yd!
        Assert.NotNull(dstChunk.LiquidData);
        Assert.Equal(dstIdx, dstChunk.LiquidData!.ChunkIndex);
        Assert.Single(dstChunk.LiquidData.Layers);
        AdtLiquidLayer dstLayer = dstChunk.LiquidData.Layers[0];
        Assert.Equal(0, dstLayer.XOffset);
        Assert.Equal(0, dstLayer.YOffset);
        Assert.Equal(8, dstLayer.Width);
        Assert.Equal(8, dstLayer.Height);

        int liquidCellsSet = 0;
        for (int cy = 0; cy < 8; cy++)
        {
            for (int cx = 0; cx < 8; cx++)
            {
                (float scx, float scy) = DonorHeight257Sampler.TransformDensePoint(cx, cy, transform, 7f);
                int isx = (int)MathF.Round(scx);
                int isy = (int)MathF.Round(scy);
                bool expectedCell = (isx == 3 && isy == 2);
                Assert.Equal(expectedCell, dstLayer.TileExists(cx, cy));
                if (expectedCell) liquidCellsSet++;

                bool actualFish = ((dstChunk.LiquidData.FishableMask!.Value >> ((cy * 8) + cx)) & 1UL) != 0UL;
                Assert.Equal(isx == 3 && isy == 2, actualFish);

                bool actualDeep = ((dstChunk.LiquidData.DeepMask!.Value >> ((cy * 8) + cx)) & 1UL) != 0UL;
                Assert.Equal(isx == 1 && isy == 6, actualDeep);
            }
        }
        Assert.Equal(1, liquidCellsSet);

        Assert.NotNull(dstLayer.Heights);
        Assert.Equal(81, dstLayer.Heights!.Length);
        const float expectedDz = 65.0f;
        for (int vy = 0; vy < 9; vy++)
        {
            for (int vx = 0; vx < 9; vx++)
            {
                (float svx, float svy) = DonorHeight257Sampler.TransformDensePoint(vx, vy, transform, 8f);
                int ivx = (int)MathF.Round(svx);
                int ivy = (int)MathF.Round(svy);
                if (ivx == 3 && ivy == 3)
                {
                    Assert.Equal(108.5f + expectedDz, dstLayer.Heights[(vy * 9) + vx], precision: 3);
                }
            }
        }
    }

    [Fact]
    public void Tier2_SubTile4x4Patch_AndTier1LiquidOnlyPreservation_RemapsTexturesWithoutOverwritingTier1Metadata()
    {
        // Target tile has Tier 1 root .adt metadata (AreaId=999, HoleMask=0x000F, MH2O liquid at Z=30) on chunk (4, 4),
        // but NO Tier 1 textures (TextureNames empty).
        TileChunkSurface?[] targetChunks = new TileChunkSurface?[256];
        int chunk44 = (4 * 16) + 4;
        AdtLiquidChunk tier1Liquid = new(
            chunk44,
            null,
            null,
            [
                new AdtLiquidLayer(1, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth, 30f, 30f, 0, 0, 8, 8, null, Enumerable.Repeat(30f, 81).ToArray(), new byte[81], null),
            ]);

        targetChunks[chunk44] = new TileChunkSurface(
            Layers: [],
            AlphaMapData: null,
            ShadowMap: null,
            LiquidData: tier1Liquid,
            AreaId: 999,
            HoleMask: 0x000F,
            Flags: 0,
            AuthenticMccvColors: null,
            MclvLighting: null,
            McseData: null,
            HasTextureData: false);

        TileSurfaceData? targetSurface = new([], targetChunks, null, 0u, "Tier1_GuideRoot");

        // Donor 4x4 patch at donor chunks (8..11, 8..11) -> target chunks (4..7, 4..7) under Rot90.
        // Under Rot90 on a 4x4 patch (maxLocal=3), localDst (0, 0) => localSrc (3, 0) => donor chunk (11, 8).
        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        int donorChunk11_8 = (8 * 16) + 11;
        donorChunks[donorChunk11_8] = new TileChunkSurface(
            Layers: [new LkMclyEntry(0u, 0u, 0u, 0u)],
            AlphaMapData: null,
            ShadowMap: null,
            LiquidData: new AdtLiquidChunk(donorChunk11_8, null, null,
                [new AdtLiquidLayer(1, AdtLiquidBasicType.Magma, AdtLiquidVertexFormat.HeightDepth, 200f, 200f, 0, 0, 8, 8, null, Enumerable.Repeat(200f, 81).ToArray(), new byte[81], null)]),
            AreaId: 111,
            HoleMask: 0xF000,
            Flags: 0,
            AuthenticMccvColors: null,
            MclvLighting: null,
            McseData: null,
            HasTextureData: true);

        TileSurfaceData donorSurface = new(
            TextureNames: [@"tileset\patch_grass.blp"],
            Chunks: donorChunks,
            MfboFlightBounds: null,
            MhdrFlags: 0u,
            SourceTag: "SyntheticPatchDonor");

        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donorSurface,
            CreateConstantGrid(50f),
            donorChunkX: 8,
            donorChunkY: 8,
            targetChunkX: 4,
            targetChunkY: 4,
            sizeChunks: 4,
            DonorDihedralTransform.Rot90,
            CreateConstantGrid(50f),
            ref targetSurface,
            out bool skippedZero);

        Assert.True(applied);
        Assert.False(skippedZero);
        Assert.Single(targetSurface!.TextureNames);
        Assert.Equal(@"tileset\patch_grass.blp", targetSurface.TextureNames[0]);

        TileChunkSurface? merged = targetSurface.Chunks[chunk44];
        Assert.NotNull(merged);
        Assert.True(merged!.HasTextureData);
        Assert.Single(merged.Layers);
        Assert.Equal(0u, merged.Layers[0].TextureId);
        // Tier 1 metadata and liquid MUST be preserved untouched!
        Assert.Equal(999, merged.AreaId);
        Assert.Equal(0x000F, merged.HoleMask);
        Assert.NotNull(merged.LiquidData);
        Assert.Equal(AdtLiquidBasicType.Water, merged.LiquidData!.Layers[0].BasicType);
        Assert.Equal(30f, merged.LiquidData.Layers[0].MinHeight, precision: 3);
    }

    [Fact]
    public void Tier2_ZeroTextureDonorGuard_SkipsZeroTextureDonorAndCountsReport()
    {
        // Direct guard check on ApplyDonorTileSurface.
        TileChunkSurface?[] emptyTexChunks = new TileChunkSurface?[256];
        emptyTexChunks[0] = new TileChunkSurface(
            Layers: [],
            AlphaMapData: null,
            ShadowMap: null,
            LiquidData: null,
            AreaId: 42,
            HoleMask: 0,
            Flags: 0,
            AuthenticMccvColors: null,
            MclvLighting: null,
            McseData: null,
            HasTextureData: false);

        TileSurfaceData zeroTexDonor = new(
            TextureNames: [],
            Chunks: emptyTexChunks,
            MfboFlightBounds: null,
            MhdrFlags: 0u,
            SourceTag: "ZeroTexDonor");

        TileSurfaceData? targetSurface = null;
        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            zeroTexDonor,
            CreateConstantGrid(10f),
            0, 0, 0, 0, 16,
            DonorDihedralTransform.Identity,
            CreateConstantGrid(10f),
            ref targetSurface,
            out bool skippedZeroTexture);

        Assert.False(applied);
        Assert.True(skippedZeroTexture);
        Assert.Null(targetSurface);
    }

    [Fact]
    public void EndToEnd_MapBuilderGuidedWithTier1Tex0AndMh2o_WritesValidLkAdtAndOmitsDoubleMultipliedMccv()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string reportPath = Path.Combine(tempDir, "guide-report.json");
            Directory.CreateDirectory(guideDir);

            // Tile (20, 20): Tier 1 Real ADT with root .adt (MH2O + AreaId + HoleMask + MFBO) AND Cataclysm _tex0.adt.
            int[,,] mfbo = new int[2, 3, 3];
            mfbo[0, 1, 1] = 640;
            mfbo[1, 1, 1] = -80;

            float[] waterHeights = new float[81];
            Array.Fill(waterHeights, 55.25f);
            AdtLiquidChunk waterChunk = new(
                chunkIndex: 0,
                fishableMask: null,
                deepMask: null,
                layers:
                [
                    new AdtLiquidLayer(1, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth, 55.25f, 55.25f, 0, 0, 8, 8, null, waterHeights, new byte[81], null),
                ]);

            LkAdtData root2020 = CreateSyntheticRootAdt(
                "devtest",
                tileX: 20,
                tileY: 20,
                baseZ: 60f,
                mfbo: mfbo,
                customizeChunk: (cx, cy, chunk) =>
                {
                    if (cx == 0 && cy == 0)
                        return CloneChunk(chunk, areaId: 4321, holeMask: 0x0011, liquid: waterChunk);
                    return chunk;
                });

            File.WriteAllBytes(Path.Combine(guideDir, "devtest_20_20.adt"), LkAdtWriter.Build(root2020, MapConversionTargetFormat.LkAdtV18));
            byte[] expectedAlpha = CreateGradientAlpha64(offset: 5);
            byte[] expectedShadow = CreateCheckerShadow512();
            WriteHeaderlessCataclysmTex0Adt(
                Path.Combine(guideDir, "devtest_20_20_tex0.adt"),
                textures: [@"tileset\dev\grass.blp", @"tileset\dev\rock.blp"],
                chunk0Alpha1: expectedAlpha,
                chunk0Shadow512: expectedShadow);

            // Prediction folders for BOTH (20, 20) (textured Tier 1) and (21, 20) (untextured neighbor).
            WritePredTile(Path.Combine(predDir, "20_20"), baseZ: 60f, color: new Rgba32(220, 60, 40, 255));
            WritePredTile(Path.Combine(predDir, "21_20"), baseZ: 60f, color: new Rgba32(40, 180, 220, 255));

            using StringWriter logOut = new();
            using StringWriter logErr = new();

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "devtest",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Albedo,
                    MccvSharpen: 0f,
                    BuildWdl: true,
                    GuideMapDir: guideDir,
                    GuideReportPath: reportPath,
                    TransferSurfaces: true,
                    DonorSurfaceMinScore: 0.82f),
                logOut,
                logErr);

            Assert.Equal(2, result.TilesWritten);
            Assert.NotNull(result.SurfaceTransfer);
            Assert.Equal(1, result.SurfaceTransfer!.Tier1TexturedTiles);
            Assert.Equal(1, result.SurfaceTransfer.Tier1LiquidTiles);
            Assert.Equal(256, result.SurfaceTransfer.TotalTexturedChunks);
            Assert.Equal(1, result.SurfaceTransfer.TotalLiquidChunks);
            Assert.Equal(0, result.SurfaceTransfer.SkippedZeroTextureDonors);
            Assert.Contains("Surface transfer:", logOut.ToString(), StringComparison.Ordinal);

            // Verify tile (20, 20): real textures, Big-Alpha MCAL, MCSH, MH2O, AreaId, HoleMask, MFBO, and NO double-multiplied predicted MCCV!
            string out2020Path = Path.Combine(result.MapDirectory, "devtest_20_20.adt");
            byte[] out2020Bytes = File.ReadAllBytes(out2020Path);
            LkAdtData rt2020 = LkAdtReader.Read(out2020Bytes, null, null, 20, 20);

            Assert.Equal(2, rt2020.TextureNames.Count);
            Assert.Equal(@"tileset\dev\grass.blp", rt2020.TextureNames[0]);
            Assert.Equal(@"tileset\dev\rock.blp", rt2020.TextureNames[1]);
            Assert.Equal(256, rt2020.Chunks.Count);

            LkMcnkData c0 = rt2020.Chunks[0];
            Assert.Equal(2, c0.Layers.Count);
            Assert.Equal(0x100u, c0.Layers[1].Flags & 0x300u);
            Assert.NotNull(c0.AlphaMapData);
            Assert.Equal(expectedAlpha, c0.AlphaMapData);
            Assert.NotNull(c0.ShadowMap);
            Assert.Equal(expectedShadow, c0.ShadowMap);
            Assert.Equal(4321, c0.AreaId);
            Assert.Equal(0x0011, c0.HoleMask);
            // Spec 328 US3: neutral MCCV fallback (no double-multiplied predicted minimap albedo).
            Assert.NotNull(c0.MccvColors);
            Assert.Equal(580, c0.MccvColors!.Length);
            Assert.Equal(new byte[] { 127, 127, 127, 255 }, c0.MccvColors[..4]);
            Assert.NotNull(c0.LiquidData);
            Assert.Single(c0.LiquidData!.Layers);
            Assert.Equal(55.25f, c0.LiquidData.Layers[0].MinHeight, precision: 3);

            // Verify MFBO survived into the written ADT bytes (OBFM chunk).
            using (MemoryStream ms = new(out2020Bytes, writable: false))
            {
                MapFileSummary summary = MapFileSummaryReader.Read(ms, out2020Path);
                Assert.True(summary.HasChunk(MapChunkIds.Mfbo));
            }

            // Verify untextured neighbor tile (21, 20): retains predicted albedo MCCV!
            string out2120Path = Path.Combine(result.MapDirectory, "devtest_21_20.adt");
            LkAdtData rt2120 = LkAdtReader.Read(File.ReadAllBytes(out2120Path), null, null, 21, 20);
            Assert.Empty(rt2120.TextureNames);
            Assert.NotNull(rt2120.Chunks[0].MccvColors);
            Assert.Equal(580, rt2120.Chunks[0].MccvColors!.Length);
            Assert.Equal(2, result.MccvTilesWritten); // both tiles carry MCCV (neutral fallback on textured tile)

            // Verify guide-report.json includes surface_transfer block.
            using JsonDocument reportDoc = JsonDocument.Parse(File.ReadAllText(reportPath));
            JsonElement st = reportDoc.RootElement.GetProperty("surface_transfer");
            Assert.Equal(1, st.GetProperty("tier1_textured_tiles").GetInt32());
            Assert.Equal(1, st.GetProperty("tier1_liquid_tiles").GetInt32());
            Assert.Equal(256, st.GetProperty("total_textured_chunks").GetInt32());
            Assert.Equal(1, st.GetProperty("total_liquid_chunks").GetInt32());

            // Verify TransferSurfaces = false cleanly disables surface transfer.
            string outDisabledDir = Path.Combine(tempDir, "out-disabled");
            MapBuilderResult disabled = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "devtest",
                    OutputDir: outDisabledDir,
                    MccvSource: MccvSourceMode.Albedo,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    TransferSurfaces: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Null(disabled.SurfaceTransfer);
            LkAdtData rtDisabled = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(disabled.MapDirectory, "devtest_20_20.adt")), null, null, 20, 20);
            Assert.Empty(rtDisabled.TextureNames);
            Assert.NotNull(rtDisabled.Chunks[0].MccvColors);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Theory]
    [InlineData(2.0f, true)]
    [InlineData(MapSurfaceTransferService.DonorLiquidGroundToleranceYards - 0.1f, true)]
    [InlineData(MapSurfaceTransferService.DonorLiquidGroundToleranceYards + 0.1f, false)]
    [InlineData(8.0f, false)]
    public void Tier2_LiquidConformanceTolerance_AdmitsWithinToleranceAndRejectsFloating(float aboveGround, bool expectedAdmitted)
    {
        const int cx = 2, cy = 3;
        int idx = (cy * 16) + cx;
        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx] = CreateTexturedChunk(
            layers: [new LkMclyEntry(0u, 0u, 0u, 0u)],
            liquid: CreateLiquidChunk(idx, 100f + aboveGround));

        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\donor.blp");
        TileSurfaceData? target = null;

        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref target, out bool skippedZero,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.True(applied);
        Assert.False(skippedZero);
        Assert.NotNull(target);
        Assert.Equal(expectedAdmitted ? 0 : 1, rejectedFloatingLiquidChunks);
        Assert.Equal(0, textureMccvDropouts);
        Assert.True(target!.Chunks[idx]!.HasTextureData);
        AssertNeutralMccv(target.Chunks[idx]!.AuthenticMccvColors);
        if (expectedAdmitted)
        {
            Assert.NotNull(target.Chunks[idx]!.LiquidData);
            Assert.Equal(100f + aboveGround, target.Chunks[idx]!.LiquidData!.Layers[0].MinHeight, precision: 3);
        }
        else
        {
            Assert.Null(target.Chunks[idx]!.LiquidData);
        }
    }

    [Fact]
    public void Tier2_ConformingValleyLiquid_AdmittedWithFiniteOrderedRebasedHeights()
    {
        const int cx = 6, cy = 9;
        int idx = (cy * 16) + cx;
        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx] = CreateTexturedChunk(
            layers: [new LkMclyEntry(0u, 0u, 0u, 0u)],
            liquid: CreateLiquidChunk(idx, 98.5f));

        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\valley.blp");
        TileSurfaceData? target = null;

        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(120f), ref target, out _,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.True(applied);
        Assert.Equal(0, rejectedFloatingLiquidChunks);
        Assert.Equal(0, textureMccvDropouts);
        AdtLiquidLayer layer = Assert.Single(target!.Chunks[idx]!.LiquidData!.Layers);
        Assert.Equal(118.5f, layer.MinHeight, precision: 3);
        Assert.Equal(118.5f, layer.MaxHeight, precision: 3);
        Assert.True(layer.MinHeight <= layer.MaxHeight);
        Assert.NotNull(layer.Heights);
        Assert.All(layer.Heights!, h => Assert.True(float.IsFinite(h)));
        Assert.All(layer.Heights!, h => Assert.Equal(118.5f, h, precision: 3));
    }

    [Fact]
    public void Tier2_ChunkCenterDzReliefMismatch_RejectsFloatingCornerWhileAdmittingMatchedValley()
    {
        const int badCx = 2, badCy = 2, goodCx = 5, goodCy = 5;
        int badIdx = (badCy * 16) + badCx, goodIdx = (goodCy * 16) + goodCx;

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[badIdx] = CreateTexturedChunk([new LkMclyEntry(0u, 0u, 0u, 0u)], liquid: CreateLiquidChunk(badIdx, 99f));
        donorChunks[goodIdx] = CreateTexturedChunk([new LkMclyEntry(0u, 0u, 0u, 0u)], liquid: CreateLiquidChunk(goodIdx, 99f));

        // Target chunk (2,2) has a deep pocket at its top-left corner (80 yd) while its center stays at 100 yd,
        // so the single chunk-center dz=0 leaves the 99 yd donor water floating 19 yd above that corner.
        float[,] targetGround = CreateConstantGrid(100f);
        targetGround[badCy * 16, badCx * 16] = 80f;

        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\relief.blp");
        TileSurfaceData? target = null;

        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            targetGround, ref target, out _,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.Equal(1, rejectedFloatingLiquidChunks);
        Assert.Equal(0, textureMccvDropouts);
        Assert.Null(target!.Chunks[badIdx]!.LiquidData);
        Assert.NotNull(target.Chunks[goodIdx]!.LiquidData);
        Assert.Equal(99f, target.Chunks[goodIdx]!.LiquidData!.Layers[0].MinHeight, precision: 3);
    }

    [Fact]
    public void Tier2_AuthenticTargetLiquid_PreservedOverFloatingDonorLiquid()
    {
        const int cx = 4, cy = 4;
        int idx = (cy * 16) + cx;
        AdtLiquidChunk authenticLiquid = CreateLiquidChunk(idx, 30f, AdtLiquidBasicType.Water);
        TileChunkSurface?[] targetChunks = new TileChunkSurface?[256];
        targetChunks[idx] = new TileChunkSurface(
            [], null, null, authenticLiquid, 999, 0x000F, 0, null, null, null, false);
        TileSurfaceData? target = new([], targetChunks, null, 0u, "Tier1_GuideRoot");

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u)], liquid: CreateLiquidChunk(idx, 200f, AdtLiquidBasicType.Magma));
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\donor.blp");

        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(50f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(50f), ref target, out _,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.True(applied);
        Assert.Equal(0, rejectedFloatingLiquidChunks); // authentic liquid wins before donor gating
        Assert.Equal(0, textureMccvDropouts);
        Assert.Same(authenticLiquid, target!.Chunks[idx]!.LiquidData);
        Assert.Equal(AdtLiquidBasicType.Water, target.Chunks[idx]!.LiquidData!.Layers[0].BasicType);
        Assert.Equal(30f, target.Chunks[idx]!.LiquidData!.Layers[0].MinHeight, precision: 3);
        Assert.True(target.Chunks[idx]!.HasTextureData);
        AssertNeutralMccv(target.Chunks[idx]!.AuthenticMccvColors);
    }

    [Theory]
    [InlineData(DonorDihedralTransform.Identity)]
    [InlineData(DonorDihedralTransform.Rot90)]
    [InlineData(DonorDihedralTransform.FlipX)]
    [InlineData(DonorDihedralTransform.Transpose)]
    public void Tier2_DonorTexturesAndMccv_AppliedAtomicallyUnderD4Transform(DonorDihedralTransform transform)
    {
        const int srcCx = 2, srcCy = 5;
        int srcIdx = (srcCy * 16) + srcCx;
        byte[] donorMccv = CreateMccvPattern(17);
        byte[] donorAlpha = CreateGradientAlpha64(offset: 29);

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[srcIdx] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: donorAlpha,
            mccv: donorMccv);
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\donor_base.blp", @"tileset\donor_overlay.blp");

        TileSurfaceData? target = null;
        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, transform,
            CreateConstantGrid(100f), ref target, out _,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.Equal(0, rejectedFloatingLiquidChunks);
        Assert.Equal(0, textureMccvDropouts);
        Assert.NotNull(target);

        int dstCx = -1, dstCy = -1;
        for (int cy = 0; cy < 16; cy++)
            for (int cx = 0; cx < 16; cx++)
                if (MapSurfaceTransferService.TransformDiscretePoint(cx, cy, transform, 15) == (srcCx, srcCy))
                {
                    dstCx = cx;
                    dstCy = cy;
                }
        Assert.InRange(dstCx, 0, 15);
        Assert.InRange(dstCy, 0, 15);

        TileChunkSurface dst = target!.Chunks[(dstCy * 16) + dstCx]!;
        Assert.True(dst.HasTextureData);
        Assert.Equal(2, dst.Layers.Count);
        Assert.Equal(MapSurfaceTransferService.TransformAlphaLayer64(donorAlpha, transform), dst.AlphaMapData);
        Assert.NotEqual(0, dst.Flags & 0x40);

        byte[] expectedMccv = new byte[580];
        for (int i = 0; i < 145; i++)
        {
            TerrainVertexLattice.ResolveLocalHalfStepCoordinates(i, out int lx, out int ly);
            (int tx, int ty) = MapSurfaceTransferService.TransformDiscretePoint(lx, ly, transform, 16);
            int dstIdx = TerrainVertexLattice.ResolveSampleIndex(tx, ty);
            Buffer.BlockCopy(donorMccv, i * 4, expectedMccv, dstIdx * 4, 4);
        }
        Assert.Equal(expectedMccv, dst.AuthenticMccvColors);
        AssertTextureMccvInvariant(target);
    }

    [Fact]
    public void Tier2_AuthenticTargetMccvWinsOverDonorMccv_AndExplicitVertexColorsOverrideWins()
    {
        const int cx = 3, cy = 3;
        int idx = (cy * 16) + cx;
        byte[] authenticMccv = CreateMccvPattern(91);
        byte[] donorMccv = CreateMccvPattern(17);

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: CreateGradientAlpha64(offset: 7),
            mccv: donorMccv);
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\donor_a.blp", @"tileset\donor_b.blp");

        TileChunkSurface?[] MakeTargetChunks() =>
        [
            .. Enumerable.Range(0, 256).Select(_ => (TileChunkSurface?)null),
        ];

        TileChunkSurface?[] defaultTargetChunks = MakeTargetChunks();
        defaultTargetChunks[idx] = new TileChunkSurface([], null, null, null, 0, 0, 0x40, authenticMccv, null, null, false);
        TileSurfaceData? defaultTarget = new([], defaultTargetChunks, null, 0u, "Tier1_GuideRoot");

        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref defaultTarget, out _,
            out _, out int defaultDropouts);

        Assert.Equal(0, defaultDropouts);
        Assert.Equal(2, defaultTarget!.Chunks[idx]!.Layers.Count);
        Assert.Equal(authenticMccv, defaultTarget.Chunks[idx]!.AuthenticMccvColors);
        AssertTextureMccvInvariant(defaultTarget);

        TileChunkSurface?[] overrideTargetChunks = MakeTargetChunks();
        overrideTargetChunks[idx] = new TileChunkSurface([], null, null, null, 0, 0, 0x40, authenticMccv, null, null, false);
        TileSurfaceData? overrideTarget = new([], overrideTargetChunks, null, 0u, "Tier1_GuideRoot");

        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref overrideTarget, out _,
            out _, out int overrideDropouts, preferDonorVertexColors: true);

        Assert.Equal(0, overrideDropouts);
        Assert.Equal(donorMccv, overrideTarget!.Chunks[idx]!.AuthenticMccvColors);
        AssertTextureMccvInvariant(overrideTarget);
    }

    [Fact]
    public void Tier2_DonorTexturesWithoutAnyMccv_GetDeterministicNeutralFallback()
    {
        const int idx = (7 * 16) + 11;
        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx] = CreateTexturedChunk([new LkMclyEntry(0u, 0u, 0u, 0u)], mccv: null);
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\plain.blp");

        TileSurfaceData? first = null, second = null;
        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref first, out _, out _, out int firstDropouts);
        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref second, out _, out _, out int secondDropouts);

        Assert.Equal(0, firstDropouts);
        Assert.Equal(0, secondDropouts);
        AssertNeutralMccv(first!.Chunks[idx]!.AuthenticMccvColors);
        Assert.Equal(first.Chunks[idx]!.AuthenticMccvColors, second!.Chunks[idx]!.AuthenticMccvColors);
        Assert.NotEqual(0, first.Chunks[idx]!.Flags & 0x40);
        AssertTextureMccvInvariant(first);
    }

    [Fact]
    public void Tier2_MixedAuthenticAndDonorTile_ZeroTextureMccvDropouts()
    {
        int idx00 = 0, idx01 = 1, idx10 = 16, idx11 = 17;
        byte[] authenticMccv00 = CreateMccvPattern(31);
        byte[] authenticMccv10 = CreateMccvPattern(41);
        byte[] donorMccv00 = CreateMccvPattern(17);
        byte[] donorMccv10 = CreateMccvPattern(23);
        byte[] authenticAlpha00 = CreateGradientAlpha64(offset: 3);
        byte[] donorAlpha00 = CreateGradientAlpha64(offset: 19);
        byte[] donorAlpha10 = CreateGradientAlpha64(offset: 37);
        AdtLiquidChunk authenticLiquid = CreateLiquidChunk(idx00, 30f, AdtLiquidBasicType.Water);

        TileChunkSurface?[] targetChunks = new TileChunkSurface?[256];
        targetChunks[idx00] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: authenticAlpha00, mccv: authenticMccv00, liquid: authenticLiquid, areaId: 999);
        targetChunks[idx01] = CreateTexturedChunk([new LkMclyEntry(0u, 0u, 0u, 0u)], mccv: null, areaId: 888);
        targetChunks[idx10] = new TileChunkSurface([], null, null, null, 0, 0, 0x40, authenticMccv10, null, null, false);
        TileSurfaceData? target = new([@"tileset\authentic_a.blp", @"tileset\authentic_b.blp"], targetChunks, null, 0u, "Tier1_GuideSplit");

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[idx00] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: donorAlpha00, mccv: donorMccv00, liquid: CreateLiquidChunk(idx00, 200f, AdtLiquidBasicType.Magma));
        donorChunks[idx01] = CreateTexturedChunk([new LkMclyEntry(0u, 0u, 0u, 0u)], mccv: null);
        donorChunks[idx10] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: donorAlpha10, mccv: donorMccv10);
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\donor_a.blp", @"tileset\donor_b.blp");

        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref target, out _,
            out int rejectedFloatingLiquidChunks, out int textureMccvDropouts);

        Assert.Equal(0, rejectedFloatingLiquidChunks);
        Assert.Equal(0, textureMccvDropouts);
        AssertTextureMccvInvariant(target!);

        // Authentic chunk (0,0): layers, alpha, MCCV, liquid and AreaId all preserved.
        Assert.Equal(authenticAlpha00, target!.Chunks[idx00]!.AlphaMapData);
        Assert.Equal(authenticMccv00, target.Chunks[idx00]!.AuthenticMccvColors);
        Assert.Same(authenticLiquid, target.Chunks[idx00]!.LiquidData);
        Assert.Equal(999, target.Chunks[idx00]!.AreaId);

        // Authentic chunk (0,1): layers preserved, deterministic neutral MCCV fills the gap.
        Assert.Equal(888, target.Chunks[idx01]!.AreaId);
        AssertNeutralMccv(target.Chunks[idx01]!.AuthenticMccvColors);

        // Chunk (1,0): donor layers applied, authentic MCCV wins over donor MCCV.
        Assert.Equal(2, target.Chunks[idx10]!.Layers.Count);
        Assert.Equal(donorAlpha10, target.Chunks[idx10]!.AlphaMapData);
        Assert.Equal(authenticMccv10, target.Chunks[idx10]!.AuthenticMccvColors);

        // Chunk (1,1): no authentic or donor data, remains untouched.
        Assert.Null(target.Chunks[idx11]);
    }

    [Fact]
    public void TransferAll_ReportExposesLiquidRejectionAndTextureMccvDropoutCounters()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);
            LkAdtData rootAdt = CreateSyntheticRootAdt(
                "countermap", 8, 9, 50f,
                textures: [@"tileset\grass.blp", @"tileset\dirt.blp"],
                customizeChunk: (cx, cy, chunk) => (cx == 0 && cy == 0)
                    ? CloneChunk(chunk, layers: [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)], alphaData: CreateGradientAlpha64(offset: 11))
                    : chunk);
            File.WriteAllBytes(Path.Combine(guideDir, "countermap_8_9.adt"), LkAdtWriter.Build(rootAdt, MapConversionTargetFormat.LkAdtV18));

            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(8, 9)] = new GuidedTileHeight(8, 9, CreateConstantGrid(50f), GuidedTileTier.RealAdt, Anchored: true),
            };

            (Dictionary<(int TileX, int TileY), TileSurfaceData> surfaces, MapSurfaceTransferReport report) =
                MapSurfaceTransferService.TransferAll("countermap", guideDir, fused);

            Assert.Single(surfaces);
            Assert.Equal(1, report.Tier1TexturedTiles);
            Assert.Equal(1, report.TotalTexturedChunks);
            Assert.Equal(0, report.RejectedFloatingLiquidChunks);
            Assert.Equal(0, report.TextureMccvDropouts);
            AssertTextureMccvInvariant(surfaces[(8, 9)]);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void TransferAll_TransferTexturesFalse_SuppressesTexturesButPreservesLiquidHolesAreaAndAuthenticMccv()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);
            byte[] authenticMccv = CreateMccvPattern(17);
            AdtLiquidChunk liquid = CreateLiquidChunk(0, 50f);
            LkAdtData rootAdt = CreateSyntheticRootAdt(
                "notex", 3, 4, 50f,
                textures: [@"tileset\grass.blp", @"tileset\dirt.blp"],
                customizeChunk: (cx, cy, chunk) => (cx == 0 && cy == 0)
                    ? CloneChunk(chunk, areaId: 4321, holeMask: 0x0011, liquid: liquid, mccv: authenticMccv, flags: 0x40)
                    : ((cx == 1 && cy == 0) ? CloneChunk(chunk, mccv: authenticMccv, flags: 0x40) : chunk));
            File.WriteAllBytes(Path.Combine(guideDir, "notex_3_4.adt"), LkAdtWriter.Build(rootAdt, MapConversionTargetFormat.LkAdtV18));
            WriteHeaderlessCataclysmTex0Adt(
                Path.Combine(guideDir, "notex_3_4_tex0.adt"),
                textures: [@"tileset\grass.blp", @"tileset\dirt.blp"],
                chunk0Alpha1: CreateGradientAlpha64(offset: 7),
                chunk0Shadow512: CreateCheckerShadow512());

            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(3, 4)] = new GuidedTileHeight(3, 4, CreateConstantGrid(50f), GuidedTileTier.RealAdt, Anchored: true),
            };

            (Dictionary<(int TileX, int TileY), TileSurfaceData> surfaces, MapSurfaceTransferReport report) =
                MapSurfaceTransferService.TransferAll("notex", guideDir, fused, transferTextures: false);

            Assert.Single(surfaces);
            Assert.Equal(0, report.Tier1TexturedTiles);
            Assert.Equal(0, report.TotalTexturedChunks);
            Assert.Equal(1, report.Tier1LiquidTiles);
            Assert.Equal(1, report.TotalLiquidChunks);
            Assert.Equal(0, report.TextureMccvDropouts);

            TileSurfaceData surface = surfaces[(3, 4)];
            Assert.Empty(surface.TextureNames);
            TileChunkSurface? c0 = surface.Chunks[0];
            Assert.NotNull(c0);
            Assert.False(c0!.HasTextureData);
            Assert.Empty(c0.Layers);
            Assert.Null(c0.AlphaMapData);
            Assert.NotNull(c0.LiquidData);
            Assert.Single(c0.LiquidData!.Layers);
            Assert.Equal(4321, c0.AreaId);
            Assert.Equal(0x0011, c0.HoleMask);
            Assert.Equal(authenticMccv, c0.AuthenticMccvColors);
            Assert.Equal(authenticMccv, surface.Chunks[1]!.AuthenticMccvColors);
            Assert.Null(surface.Chunks[2]?.AuthenticMccvColors); // no neutral fallback for untextured chunks
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ApplyDonorTileSurface_TransferTexturesFalse_SuppressesLayersButTransfersConformingLiquidAndMetadata()
    {
        byte[] donorMccv = CreateMccvPattern(31);
        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[0] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
            alpha: CreateGradientAlpha64(offset: 3),
            mccv: donorMccv,
            liquid: CreateLiquidChunk(0, 100f),
            areaId: 777,
            holeMask: 0x0005,
            flags: 0x40);
        TileSurfaceData donor = CreateDonorSurface(donorChunks, @"tileset\a.blp", @"tileset\b.blp");

        TileSurfaceData? target = null;
        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref target, out bool skippedZeroTexture,
            out int rejectedLiquid, out int dropouts, transferTextures: false);

        Assert.True(applied);
        Assert.False(skippedZeroTexture);
        Assert.Equal(0, rejectedLiquid);
        Assert.Equal(0, dropouts);
        Assert.NotNull(target);
        Assert.Empty(target!.TextureNames);
        TileChunkSurface? c0 = target.Chunks[0];
        Assert.NotNull(c0);
        Assert.False(c0!.HasTextureData);
        Assert.Empty(c0.Layers);
        Assert.Null(c0.AlphaMapData);
        Assert.NotNull(c0.LiquidData);
        Assert.Single(c0.LiquidData!.Layers);
        Assert.Equal(777, c0.AreaId);
        Assert.Equal(0, c0.HoleMask); // Donor holes are cleared even on metadata-only paths.
        Assert.Equal(donorMccv, c0.AuthenticMccvColors);

        // Floating donor liquid is still rejected by the terrain-conformance gate.
        TileChunkSurface?[] floatingChunks = new TileChunkSurface?[256];
        floatingChunks[0] = CreateTexturedChunk(
            [new LkMclyEntry(0u, 0u, 0u, 0u)],
            mccv: donorMccv,
            liquid: CreateLiquidChunk(0, 110f),
            flags: 0x40);
        TileSurfaceData floatingDonor = CreateDonorSurface(floatingChunks, @"tileset\a.blp");
        TileSurfaceData? floatingTarget = null;
        MapSurfaceTransferService.ApplyDonorTileSurface(
            floatingDonor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(50f), ref floatingTarget, out _, out int floatingRejected, out _, transferTextures: false);
        Assert.Equal(1, floatingRejected);
        Assert.Null(floatingTarget!.Chunks[0]!.LiquidData);
    }

    [Fact]
    public void EndToEnd_MapBuilderNoTransferTexturesMinimapMccv_BakesMinimapMccvAndPreservesLiquid()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string reportPath = Path.Combine(tempDir, "guide-report.json");
            Directory.CreateDirectory(guideDir);

            AdtLiquidChunk water = CreateLiquidChunk(0, 55.25f);
            LkAdtData root = CreateSyntheticRootAdt(
                "minimapnotex", 20, 20, 60f,
                textures: [@"tileset\dev\grass.blp", @"tileset\dev\rock.blp"],
                customizeChunk: (cx, cy, chunk) => (cx == 0 && cy == 0)
                    ? CloneChunk(chunk, areaId: 4321, holeMask: 0x0011, liquid: water)
                    : chunk);
            File.WriteAllBytes(Path.Combine(guideDir, "minimapnotex_20_20.adt"), LkAdtWriter.Build(root, MapConversionTargetFormat.LkAdtV18));
            WriteHeaderlessCataclysmTex0Adt(
                Path.Combine(guideDir, "minimapnotex_20_20_tex0.adt"),
                textures: [@"tileset\dev\grass.blp", @"tileset\dev\rock.blp"],
                chunk0Alpha1: CreateGradientAlpha64(offset: 5),
                chunk0Shadow512: CreateCheckerShadow512());

            string tilePredDir = Path.Combine(predDir, "20_20");
            WritePredTile(tilePredDir, baseZ: 60f, color: new Rgba32(220, 60, 40, 255));
            using (Image<Rgba32> minimap = new(64, 64, new Rgba32(40, 180, 220, 255)))
                minimap.SaveAsPng(Path.Combine(tilePredDir, "i_input.png"));

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "minimapnotex",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Minimap,
                    MccvGain: 1f,
                    MccvSharpen: 0f,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    GuideReportPath: reportPath,
                    TransferSurfaces: true,
                    TransferTextures: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(1, result.TilesWritten);
            Assert.Equal(1, result.MccvTilesWritten);
            Assert.NotNull(result.SurfaceTransfer);
            Assert.Equal(0, result.SurfaceTransfer!.Tier1TexturedTiles);
            Assert.Equal(0, result.SurfaceTransfer.TotalTexturedChunks);
            Assert.Equal(1, result.SurfaceTransfer.Tier1LiquidTiles);
            Assert.Equal(1, result.SurfaceTransfer.TotalLiquidChunks);

            LkAdtData adt = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(result.MapDirectory, "minimapnotex_20_20.adt")), null, null, 20, 20);
            Assert.Empty(adt.TextureNames);
            Assert.All(adt.Chunks, c =>
            {
                Assert.Empty(c.Layers);
                Assert.Null(c.AlphaMapData);
                Assert.NotNull(c.MccvColors);
                Assert.Equal(580, c.MccvColors!.Length);
                Assert.NotEqual(new byte[] { 127, 127, 127, 255 }, c.MccvColors[..4]);
            });
            // Minimap (40,180,220) encoded as BGRA MCCV = (110,90,20,255), not albedo (20,30,110,255).
            Assert.Equal(new byte[] { 110, 90, 20, 255 }, adt.Chunks[0].MccvColors![..4]);
            Assert.NotNull(adt.Chunks[0].LiquidData);
            Assert.Single(adt.Chunks[0].LiquidData!.Layers);
            Assert.Equal(4321, adt.Chunks[0].AreaId);
            Assert.Equal(0x0011, adt.Chunks[0].HoleMask);

            using JsonDocument reportDoc = JsonDocument.Parse(File.ReadAllText(reportPath));
            Assert.False(reportDoc.RootElement.GetProperty("options").GetProperty("transfer_textures").GetBoolean());
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void DonorLockTextureLayersOverride_AppliesEvenWhenAutomaticTextureTransferDisabled()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string lockDonorDir = Path.Combine(tempDir, "lockdonor");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string lockPath = Path.Combine(tempDir, "locks.json");
            Directory.CreateDirectory(guideDir);
            Directory.CreateDirectory(lockDonorDir);

            byte[] lockMccv = CreateMccvPattern(53);
            LkAdtData lockDonorAdt = CreateSyntheticRootAdt(
                "lockdonor", 20, 20, 60f,
                textures: [@"tileset\locked\stone.blp"],
                customizeChunk: (cx, cy, chunk) => CloneChunk(
                    chunk,
                    layers: [new LkMclyEntry(0u, 0u, 0u, 0u)],
                    mccv: lockMccv,
                    flags: 0x40));
            File.WriteAllBytes(
                Path.Combine(lockDonorDir, "lockdonor_20_20.adt"),
                LkAdtWriter.Build(lockDonorAdt, MapConversionTargetFormat.LkAdtV18));

            DonorLockManifest lockManifest = new()
            {
                MapName = "locktest",
                Locks =
                [
                    new DonorLockEntry
                    {
                        LayerName = "lockdonor",
                        DonorTileX = 20,
                        DonorTileY = 20,
                        TargetTileX = 20,
                        TargetTileY = 20,
                        Channels = (int)PhaseDataChannel.TextureLayers,
                    },
                ],
            };
            lockManifest.Save(lockPath);

            string tilePredDir = Path.Combine(predDir, "20_20");
            WritePredTile(tilePredDir, baseZ: 60f, color: new Rgba32(220, 60, 40, 255));
            using (Image<Rgba32> minimap = new(64, 64, new Rgba32(40, 180, 220, 255)))
                minimap.SaveAsPng(Path.Combine(tilePredDir, "i_input.png"));

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "locktest",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.Minimap,
                    MccvGain: 1f,
                    MccvSharpen: 0f,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    DonorLockManifestPath: lockPath,
                    TransferSurfaces: true,
                    TransferTextures: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.NotNull(result.LockTransfer);
            Assert.Equal(1, result.LockTransfer!.AppliedLocks);
            Assert.Equal(0, result.SurfaceTransfer!.TotalTexturedChunks);

            LkAdtData adt = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(result.MapDirectory, "locktest_20_20.adt")), null, null, 20, 20);
            Assert.Equal([@"tileset\locked\stone.blp"], adt.TextureNames);
            Assert.Single(adt.Chunks[0].Layers);
            Assert.Equal(0u, adt.Chunks[0].Layers[0].TextureId);
            Assert.Equal(lockMccv, adt.Chunks[0].MccvColors);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void EndToEnd_MapBuilderGuided_TransferredObjectsReceiveMapWideSequentialUniqueIds()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            string predDir = Path.Combine(tempDir, "preds");
            string outDir = Path.Combine(tempDir, "out");
            string pm4Path = Path.Combine(tempDir, "pm4.json");
            Directory.CreateDirectory(guideDir);

            // Two tiles whose PM4 placements both restart their source uniqueIDs at 1.
            List<Pm4MatchedPlacementEntry> entries = [];
            foreach ((int tx, int ty) in new[] { (20, 20), (21, 20) })
            {
                float originX = MapOrigin - (ty * TileSize);
                float originY = MapOrigin - (tx * TileSize);
                WritePredTile(Path.Combine(predDir, $"{tx}_{ty}"), baseZ: 60f, color: new Rgba32(120, 120, 120, 255));
                for (int i = 0; i < 3; i++)
                {
                    entries.Add(new Pm4MatchedPlacementEntry(
                        tx, ty,
                        ModelPath: @"World\Generic\Lamp.m2",
                        AssetKind: "m2",
                        PositionX: originX - 100f - (i * 10f), PositionY: originY - 100f, PositionZ: 60f,
                        RotationX: 0f, RotationY: 0f, RotationZ: 0f,
                        Scale: 1.0f,
                        BoundsMinX: 0f, BoundsMinY: 0f, BoundsMinZ: 0f,
                        BoundsMaxX: 0f, BoundsMaxY: 0f, BoundsMaxZ: 0f,
                        Score: 0.9f));
                }
            }
            File.WriteAllText(pm4Path, JsonSerializer.Serialize(new Pm4MatchedPlacementManifest("uidmap", entries.Count, entries)));

            MapBuilderResult result = MapBuilderCommand.Build(
                new MapBuilderOptions(
                    PredDir: predDir,
                    MapName: "uidmap",
                    OutputDir: outDir,
                    MccvSource: MccvSourceMode.None,
                    BuildWdl: false,
                    GuideMapDir: guideDir,
                    Pm4PlacementsPath: pm4Path,
                    TransferSurfaces: false),
                TextWriter.Null,
                TextWriter.Null);

            Assert.Equal(2, result.TilesWritten);
            List<int> ids = [];
            foreach ((int tx, int ty) in new[] { (20, 20), (21, 20) })
            {
                LkAdtData adt = LkAdtReader.Read(
                    File.ReadAllBytes(Path.Combine(result.MapDirectory, $"uidmap_{tx}_{ty}.adt")), null, null, tx, ty);
                Assert.Equal(3, adt.ModelPlacements.Count);
                ids.AddRange(adt.ModelPlacements.Select(static p => p.UniqueId));
            }
            Assert.Equal([1, 2, 3, 4, 5, 6], ids);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    private static AdtLiquidChunk CreateLiquidChunk(
        int chunkIndex, float height, AdtLiquidBasicType basicType = AdtLiquidBasicType.Water)
    {
        float[] heights = new float[81];
        Array.Fill(heights, height);
        return new AdtLiquidChunk(
            chunkIndex, null, null,
            [
                new AdtLiquidLayer(
                    1, basicType, AdtLiquidVertexFormat.HeightDepth, height, height,
                    0, 0, 8, 8, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
                    heights, new byte[81], null),
            ]);
    }

    private static TileChunkSurface CreateTexturedChunk(
        IReadOnlyList<LkMclyEntry> layers,
        byte[]? alpha = null,
        byte[]? mccv = null,
        AdtLiquidChunk? liquid = null,
        int areaId = 0,
        int holeMask = 0,
        int flags = 0)
    {
        int sanitizedFlags = flags;
        if (alpha is not null) sanitizedFlags |= 0x8000;
        if (mccv is { Length: >= 580 }) sanitizedFlags |= 0x40;
        return new TileChunkSurface(
            layers, alpha, null, liquid, areaId, holeMask, sanitizedFlags, mccv, null, null, true);
    }

    private static TileSurfaceData CreateDonorSurface(TileChunkSurface?[] chunks, params string[] textures) =>
        new([.. textures], chunks, null, 0u, "SyntheticDonor");

    private static byte[] CreateMccvPattern(byte seed)
    {
        byte[] mccv = new byte[580];
        for (int i = 0; i < 145; i++)
        {
            int off = i * 4;
            mccv[off + 0] = (byte)((i * 3) + seed);
            mccv[off + 1] = (byte)((i * 5) + seed);
            mccv[off + 2] = (byte)((i * 7) + seed);
            mccv[off + 3] = 255;
        }
        return mccv;
    }

    private static void AssertNeutralMccv(byte[]? mccv)
    {
        Assert.NotNull(mccv);
        Assert.Equal(580, mccv!.Length);
        for (int i = 0; i < 145; i++)
            Assert.Equal(new byte[] { 127, 127, 127, 255 }, mccv[(i * 4)..((i * 4) + 4)]);
    }

    private static void AssertTextureMccvInvariant(TileSurfaceData surface)
    {
        for (int i = 0; i < surface.Chunks.Length; i++)
        {
            TileChunkSurface? c = surface.Chunks[i];
            if (c is null || !c.HasTextureData) continue;
            Assert.True(c.Layers.Count is > 0 and <= 4, $"chunk {i} has invalid layer count");
            Assert.All(c.Layers, l => Assert.True(l.TextureId < (uint)surface.TextureNames.Count, $"chunk {i} has out-of-range texture id"));
            if (c.Layers.Count > 1)
                Assert.True(c.AlphaMapData is { Length: >= 4096 } && c.AlphaMapData.Length >= (c.Layers.Count - 1) * 4096,
                    $"chunk {i} is missing canonical Big-Alpha data");
            Assert.NotNull(c.AuthenticMccvColors);
            Assert.Equal(580, c.AuthenticMccvColors!.Length);
            Assert.NotEqual(0, c.Flags & 0x40);
        }
    }

    private static LkAdtData CreateSyntheticRootAdt(
        string mapName,
        int tileX,
        int tileY,
        float baseZ,
        IReadOnlyList<string>? textures = null,
        int[,,]? mfbo = null,
        Func<int, int, LkMcnkData, LkMcnkData>? customizeChunk = null)
    {
        List<LkMcnkData> chunks = new(256);
        byte[] flatNormals = new byte[448];
        for (int i = 0; i < 145; i++)
            flatNormals[(i * 3) + 2] = 127;

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                LkMcnkData chunk = new()
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = baseZ,
                    Heights = new float[145],
                    Normals = flatNormals,
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = baseZ,
                };
                if (customizeChunk is not null)
                    chunk = customizeChunk(cx, cy, chunk);
                chunks.Add(chunk);
            }
        }

        return new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = textures ?? [],
            Chunks = chunks,
            MfboFlightBounds = mfbo,
        };
    }

    private static LkMcnkData CloneChunk(
        LkMcnkData c,
        int? flags = null,
        int? areaId = null,
        int? holeMask = null,
        IReadOnlyList<LkMclyEntry>? layers = null,
        byte[]? alphaData = null,
        byte[]? shadowMap = null,
        AdtLiquidChunk? liquid = null,
        byte[]? mccv = null)
    {
        IReadOnlyList<LkMclyEntry> outLayers = layers ?? c.Layers;
        return new LkMcnkData
        {
            IndexX = c.IndexX,
            IndexY = c.IndexY,
            Flags = flags ?? c.Flags,
            AreaId = areaId ?? c.AreaId,
            NLayers = outLayers.Count,
            HoleMask = holeMask ?? c.HoleMask,
            BaseHeight = c.BaseHeight,
            Heights = c.Heights,
            Normals = c.Normals,
            ShadowMap = shadowMap ?? c.ShadowMap,
            AlphaMapData = alphaData ?? c.AlphaMapData,
            AlphaMapSize = (alphaData ?? c.AlphaMapData)?.Length ?? 0,
            Layers = outLayers,
            DoodadRefs = c.DoodadRefs,
            WorldModelRefs = c.WorldModelRefs,
            LiquidData = liquid ?? c.LiquidData,
            MccvColors = mccv ?? c.MccvColors,
            MclvLighting = c.MclvLighting,
            McseData = c.McseData,
            PosX = c.PosX,
            PosY = c.PosY,
            PosZ = c.PosZ,
        };
    }

    /// <summary>
    /// Writes a genuine Cataclysm headerless <c>_tex0.adt</c> (REVM + PMAM + XETM + 256 headerless KNCM chunks),
    /// matching the exact binary layout of <c>original_development/World/Maps/development/*_tex0.adt</c>.
    /// </summary>
    private static void WriteHeaderlessCataclysmTex0Adt(
        string path,
        IReadOnlyList<string> textures,
        byte[] chunk0Alpha1,
        byte[] chunk0Shadow512)
    {
        using MemoryStream ms = new();
        using BinaryWriter bw = new(ms, Encoding.ASCII, leaveOpen: true);

        // MVER = 18
        bw.Write(FourCC.FromString("MVER").ToFileBytes());
        bw.Write(4);
        bw.Write(18);

        // MAMP = 0
        bw.Write(FourCC.FromString("MAMP").ToFileBytes());
        bw.Write(4);
        bw.Write(0);

        // MTEX
        using MemoryStream mtexMs = new();
        foreach (string tex in textures)
        {
            byte[] utf8 = Encoding.ASCII.GetBytes(tex);
            mtexMs.Write(utf8);
            mtexMs.WriteByte(0);
        }
        byte[] mtexBytes = mtexMs.ToArray();
        bw.Write(FourCC.FromString("MTEX").ToFileBytes());
        bw.Write(mtexBytes.Length);
        bw.Write(mtexBytes);

        // 256 headerless MCNK chunks (subchunks directly inside KNCM, no 128-byte header).
        for (int i = 0; i < 256; i++)
        {
            using MemoryStream chunkMs = new();
            using BinaryWriter cbw = new(chunkMs, Encoding.ASCII, leaveOpen: true);

            if (i == 0)
            {
                // 2 layers: base tex 0 + overlay tex 1 with 4096-byte Big-Alpha + 512-byte MCSH.
                cbw.Write(FourCC.FromString("MCLY").ToFileBytes());
                cbw.Write(32);
                WriteMclyEntry(cbw, 0u, 0u, 0u, 0u);
                WriteMclyEntry(cbw, 1u, 0x100u, 0u, 0u);

                cbw.Write(FourCC.FromString("MCSH").ToFileBytes());
                cbw.Write(chunk0Shadow512.Length);
                cbw.Write(chunk0Shadow512);

                cbw.Write(FourCC.FromString("MCAL").ToFileBytes());
                cbw.Write(chunk0Alpha1.Length);
                cbw.Write(chunk0Alpha1);
            }
            else
            {
                // 1 base layer (tex 0).
                cbw.Write(FourCC.FromString("MCLY").ToFileBytes());
                cbw.Write(16);
                WriteMclyEntry(cbw, 0u, 0u, 0u, 0u);
            }

            byte[] chunkPayload = chunkMs.ToArray();
            bw.Write(FourCC.FromString("MCNK").ToFileBytes());
            bw.Write(chunkPayload.Length);
            bw.Write(chunkPayload);
        }

        File.WriteAllBytes(path, ms.ToArray());
    }

    private static void WriteMclyEntry(BinaryWriter bw, uint texId, uint flags, uint alphaOffset, uint effectId)
    {
        bw.Write(texId);
        bw.Write(flags);
        bw.Write(alphaOffset);
        bw.Write(effectId);
    }

    private static byte[] EncodeMcalRle(byte[] pixels4096)
    {
        using MemoryStream ms = new();
        int i = 0;
        while (i < pixels4096.Length)
        {
            // Check for run of identical bytes >= 3.
            int run = 1;
            while (i + run < pixels4096.Length && run < 127 && pixels4096[i + run] == pixels4096[i])
                run++;

            if (run >= 3)
            {
                ms.WriteByte((byte)(0x80 | run));
                ms.WriteByte(pixels4096[i]);
                i += run;
                continue;
            }

            int litStart = i;
            int litCount = 0;
            while (i < pixels4096.Length && litCount < 127)
            {
                if (i + 2 < pixels4096.Length &&
                    pixels4096[i] == pixels4096[i + 1] &&
                    pixels4096[i] == pixels4096[i + 2])
                {
                    break;
                }
                i++;
                litCount++;
            }

            ms.WriteByte((byte)litCount);
            ms.Write(pixels4096, litStart, litCount);
        }

        return ms.ToArray();
    }

    private static byte[] CreateGradientAlpha64(int offset)
    {
        byte[] data = new byte[4096];
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                data[(y * 64) + x] = (byte)((x * 3 + y * 5 + offset) & 0xFF);
        return data;
    }

    private static byte[] CreateCheckerShadow512()
    {
        byte[] data = new byte[512];
        for (int y = 0; y < 64; y++)
        {
            for (int x = 0; x < 64; x++)
            {
                if (((x / 4) + (y / 4)) % 2 == 0)
                    data[(y * 8) + (x >> 3)] |= (byte)(1 << (x & 7));
            }
        }
        return data;
    }

    private static float[,] CreateConstantGrid(float value)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = value;
        return grid;
    }

    private static void WritePredTile(string tileDir, float baseZ, Rgba32 color)
    {
        Directory.CreateDirectory(tileDir);
        NpyWriter.Write(Path.Combine(tileDir, "h_mcvt_pred.npy"), CreateConstantGrid(baseZ));
        using Image<Rgba32> img = new(64, 64, color);
        img.SaveAsPng(Path.Combine(tileDir, "a_albedo_pred.png"));
    }

    private static string CreateTestTempDir()
    {
        string path = Path.Combine(
            Path.GetFullPath("."),
            "wow-viewer",
            "output",
            "tmp",
            $"surface-transfer-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void CleanupTestTempDir(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch
        {
            // Ignore transient test cleanup locks.
        }
    }
}
