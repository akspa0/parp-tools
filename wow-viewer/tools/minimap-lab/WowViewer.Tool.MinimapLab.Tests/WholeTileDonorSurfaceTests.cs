using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using System.Text.Json;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Focused coverage for accepted Alpha 0.5.3 whole-tile verbatim donor copies:
/// wholesale surface replacement, donor HoleMask=0 everywhere, disabled chunk patches,
/// and the lowered whole-tile threshold for surface and object transfer.
/// </summary>
public sealed class WholeTileDonorSurfaceTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;
    private const string DonorMap = "AlphaDonor";
    private const string DonorModelPath = @"World\Alpha\DonorTree.m2";
    private const string Tier1ModelPath = @"World\Guide\Tier1Rock.m2";

    [Fact]
    public void ApplyVerbatimWholeTileSurface_ReplacesTier1Wholesale_TransformsD4_AndClearsAllHoleMasks()
    {
        const DonorDihedralTransform transform = DonorDihedralTransform.Rot90;
        TileSurfaceData donor = CreateFullDonorSurface();
        TileSurfaceData tier1 = CreateFullTier1Surface();
        float[,] donorHeight = CreateConstantGrid(100f);
        float[,] targetHeight = CreateConstantGrid(100f);

        TileSurfaceData result = MapSurfaceTransferService.ApplyVerbatimWholeTileSurface(
            donor, donorHeight, transform, targetHeight);

        Assert.Equal("Tier2_DonorWholeVerbatim", result.SourceTag);
        Assert.Equal(donor.TextureNames, result.TextureNames);
        Assert.DoesNotContain(tier1.TextureNames[0], result.TextureNames);
        Assert.Equal(256, result.Chunks.Length);

        for (int dstCy = 0; dstCy < 16; dstCy++)
        {
            for (int dstCx = 0; dstCx < 16; dstCx++)
            {
                int dstIdx = (dstCy * 16) + dstCx;
                (int srcCx, int srcCy) = MapSurfaceTransferService.TransformDiscretePoint(dstCx, dstCy, transform, 15);
                int srcIdx = (srcCy * 16) + srcCx;
                TileChunkSurface src = donor.Chunks[srcIdx]!;
                TileChunkSurface old = tier1.Chunks[dstIdx]!;
                TileChunkSurface dst = Assert.IsType<TileChunkSurface>(result.Chunks[dstIdx]);

                Assert.Equal(0, dst.HoleMask);
                Assert.Equal(src.AreaId, dst.AreaId);
                Assert.NotEqual(old.AreaId, dst.AreaId);
                Assert.True(dst.HasTextureData);
                Assert.Equal(2, dst.Layers.Count);
                Assert.Equal(src.Layers[0].TextureId, dst.Layers[0].TextureId);
                Assert.Equal(src.Layers[1].TextureId, dst.Layers[1].TextureId);
                Assert.Equal(
                    MapSurfaceTransferService.TransformAlphaLayer64(src.AlphaMapData!, transform),
                    dst.AlphaMapData);
                Assert.NotEqual(old.AlphaMapData, dst.AlphaMapData);
                Assert.Equal(
                    MapSurfaceTransferService.TransformShadowMap512(src.ShadowMap!, transform),
                    dst.ShadowMap);
                Assert.Equal(TransformMccv(src.AuthenticMccvColors!, transform), dst.AuthenticMccvColors);
                Assert.NotEqual(old.AuthenticMccvColors, dst.AuthenticMccvColors);
                Assert.Equal(src.MclvLighting, dst.MclvLighting);
                Assert.Equal(src.McseData, dst.McseData);
                Assert.NotEqual(0, dst.Flags & 0x40);
                Assert.NotEqual(0, dst.Flags & 0x01);

                // Donor liquid replaces Tier 1 liquid (no merge), with chunk index and D4 transform applied.
                Assert.NotNull(dst.LiquidData);
                Assert.Equal(dstIdx, dst.LiquidData!.ChunkIndex);
                Assert.NotSame(old.LiquidData, dst.LiquidData);
                Assert.Equal(100f, dst.LiquidData.Layers[0].MinHeight, precision: 3);
            }
        }

        AssertTextureMccvInvariant(result);
    }

    [Fact]
    public void TransferAll_Alpha053WholeTileAt0_7056593_ReplacesTier1SurfaceAndClearsHoles()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            string guideDir = Path.Combine(tempDir, "guide");
            WriteSyntheticAlphaClientRoot(clientRoot, DonorMap, 0, 0, includeDoodad: true);
            WriteSyntheticTier1RootAdt(guideDir, "devmap", 38, 25);

            string manifestPath = WriteManifest(tempDir,
                MakeRow(38, 25, MakeCandidate("Alpha053", 0.7056593f, clientRoot, DonorMap, 0, 0)));

            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(38, 25)] = new GuidedTileHeight(38, 25, CreateConstantGrid(100f), GuidedTileTier.GuideOnly, false),
            };

            (Dictionary<(int TileX, int TileY), TileSurfaceData> surfaces, MapSurfaceTransferReport report) =
                MapSurfaceTransferService.TransferAll(
                    "devmap", guideDir, fused, manifestPath, donorSurfaceMinScore: 0.82f,
                    alpha053MinScore: WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore);

            Assert.Equal(1, report.Tier1TexturedTiles);
            Assert.Equal(1, report.Tier2WholeTiles);
            Assert.Equal(0, report.Tier2PatchTiles);
            Assert.Equal(0, report.TextureMccvDropouts);
            Assert.True(surfaces.TryGetValue((38, 25), out TileSurfaceData? surface));
            Assert.Equal("Tier2_DonorWholeVerbatim", surface!.SourceTag);
            Assert.Equal([@"tileset\alpha_grass.blp", @"tileset\alpha_dirt.blp"], surface.TextureNames);
            Assert.DoesNotContain(@"tileset\tier1.blp", surface.TextureNames);
            Assert.Equal(256, surface.Chunks.Count(static c => c is not null));
            Assert.All(surface.Chunks, c =>
            {
                Assert.NotNull(c);
                Assert.Equal(0, c!.HoleMask);
                Assert.True(c.HasTextureData);
                Assert.Equal(2, c.Layers.Count);
                Assert.NotNull(c.AlphaMapData);
                Assert.Equal(4096, c.AlphaMapData!.Length);
                Assert.NotNull(c.AuthenticMccvColors);
                Assert.Equal(580, c.AuthenticMccvColors!.Length);
                Assert.NotEqual(0, c.Flags & 0x40);
                Assert.Null(c.LiquidData); // Tier 1 liquid is not merged into a verbatim copy.
            });
            AssertTextureMccvInvariant(surface);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void TransferAll_NonAlpha053RequiresGeneralThreshold_AndChunkPatchesAreIgnored()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            string guideDir = Path.Combine(tempDir, "guide");
            WriteSyntheticAlphaClientRoot(clientRoot, DonorMap, 0, 0, includeDoodad: false);
            WriteSyntheticTier1RootAdt(guideDir, "devmap", 38, 25);

            // Row 1: StandardLK at 0.81 < general 0.82 -> rejected.
            // Row 2: no whole-tile Best, only a high-scoring 4x4 chunk patch -> ignored.
            string manifestPath = WriteManifest(tempDir,
                MakeRow(38, 25, MakeCandidate("StandardLK", 0.81f, clientRoot, DonorMap, 0, 0)),
                MakeRow(39, 25, null,
                    chunkPatches:
                    [
                        new TargetChunkPatchMatchRow(0, 0, 4, false,
                            MakeChunkCandidate(0.99f, clientRoot, DonorMap), []),
                    ]));

            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(38, 25)] = new GuidedTileHeight(38, 25, CreateConstantGrid(100f), GuidedTileTier.GuideOnly, false),
                [(39, 25)] = new GuidedTileHeight(39, 25, CreateConstantGrid(100f), GuidedTileTier.GuideOnly, false),
            };

            (Dictionary<(int TileX, int TileY), TileSurfaceData> surfaces, MapSurfaceTransferReport report) =
                MapSurfaceTransferService.TransferAll("devmap", guideDir, fused, manifestPath, donorSurfaceMinScore: 0.82f);

            Assert.Equal(0, report.Tier2WholeTiles);
            Assert.Equal(0, report.Tier2PatchTiles);
            Assert.Equal("Tier1_GuideRoot", surfaces[(38, 25)].SourceTag);
            Assert.Equal([@"tileset\tier1.blp"], surfaces[(38, 25)].TextureNames);
            Assert.Equal(0x0024, surfaces[(38, 25)].Chunks[0]!.HoleMask);
            Assert.False(surfaces.ContainsKey((39, 25)));
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ApplyDonorTileSurface_PreservesAuthenticTier1GuideHoles_AndClearsDonorHoles()
    {
        TileChunkSurface?[] targetChunks = new TileChunkSurface?[256];
        targetChunks[0] = new TileChunkSurface([], null, null, null, 999, 0x0024, 0, null, null, null, false);
        TileSurfaceData? target = new([], targetChunks, null, 0u, "Tier1_GuideRoot");

        TileChunkSurface?[] donorChunks = new TileChunkSurface?[256];
        donorChunks[0] = new TileChunkSurface(
            [new LkMclyEntry(0u, 0u, 0u, 0u)], null, null, null, 777, 0xF000, 0, null, null, null, true);
        TileSurfaceData donor = new([@"tileset\donor.blp"], donorChunks, null, 0u, "SyntheticDonor");

        bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref target, out _, out _, out int dropouts);

        Assert.True(applied);
        Assert.Equal(0, dropouts);
        Assert.Equal(0x0024, target!.Chunks[0]!.HoleMask); // Authentic Tier 1 guide hole preserved.
        Assert.Equal(999, target.Chunks[0]!.AreaId);

        // When no Tier 1 chunk exists, donor holes are cleared to 0.
        TileSurfaceData? emptyTarget = null;
        MapSurfaceTransferService.ApplyDonorTileSurface(
            donor, CreateConstantGrid(100f), 0, 0, 0, 0, 16, DonorDihedralTransform.Identity,
            CreateConstantGrid(100f), ref emptyTarget, out _, out _, out _);
        Assert.Equal(0, emptyTarget!.Chunks[0]!.HoleMask);
        Assert.Equal(777, emptyTarget.Chunks[0]!.AreaId);
    }

    [Fact]
    public void DonorLockApplicationService_HolesChannel_ClearsHoleMaskToZero()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            WriteSyntheticAlphaClientRoot(clientRoot, DonorMap, 0, 0, includeDoodad: false);

            string manifestPath = WriteManifest(tempDir,
                MakeRow(38, 25, MakeCandidate("Alpha053", 0.95f, clientRoot, DonorMap, 0, 0)));

            DonorLockManifest lockManifest = new()
            {
                SchemaVersion = 1,
                MapName = "devmap",
                Locks =
                [
                    new DonorLockEntry
                    {
                        LayerIndex = 0,
                        LayerName = DonorMap,
                        DonorTileX = 0,
                        DonorTileY = 0,
                        TargetTileX = 38,
                        TargetTileY = 25,
                        Channels = (int)PhaseDataChannel.Holes,
                    },
                ],
            };

            TileChunkSurface?[] targetChunks = new TileChunkSurface?[256];
            targetChunks[0] = new TileChunkSurface([], null, null, null, 999, 0x0024, 0, null, null, null, false);
            Dictionary<(int TileX, int TileY), TileSurfaceData>? surfaces = new()
            {
                [(38, 25)] = new([], targetChunks, null, 0u, "Tier1_GuideRoot"),
            };
            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(38, 25)] = new GuidedTileHeight(38, 25, CreateConstantGrid(100f), GuidedTileTier.GuideOnly, false),
            };
            Dictionary<(int TileX, int TileY), TileObjectPlacements>? placements = null;

            DonorLockApplicationReport report = DonorLockApplicationService.Apply(
                lockManifest, fused, ref surfaces, ref placements, manifestPath, null, TextWriter.Null, TextWriter.Null);

            Assert.Equal(1, report.AppliedLocks);
            Assert.NotNull(surfaces);
            Assert.Equal(0, surfaces![(38, 25)].Chunks[0]!.HoleMask);
            Assert.Equal(999, surfaces[(38, 25)].Chunks[0]!.AreaId); // Only Holes channel was locked.
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void MapObjectTransferService_Alpha053WholeTile_ReplacesTier1PlacementsAndChunkPatchAddsToUnmatchedTile()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            string guideDir = Path.Combine(tempDir, "guide");
            WriteSyntheticAlphaClientRoot(clientRoot, DonorMap, 0, 0, includeDoodad: true);
            WriteSyntheticTier1Obj0Adt(guideDir, "devmap", 38, 25);

            // Row 1: accepted Alpha053 whole-tile copy at 0.7056593 replaces Tier 1 placements.
            // Row 2: chunk patch only -> donor objects transferred into the 4x4 target chunk rect.
            string manifestPath = WriteManifest(tempDir,
                MakeRow(38, 25, MakeCandidate("Alpha053", 0.7056593f, clientRoot, DonorMap, 0, 0)),
                MakeRow(39, 25, null,
                    chunkPatches:
                    [
                        new TargetChunkPatchMatchRow(0, 0, 4, false,
                            MakeChunkCandidate(0.99f, clientRoot, DonorMap), []),
                    ]));

            Dictionary<(int TileX, int TileY), GuidedTileHeight> fused = new()
            {
                [(38, 25)] = new GuidedTileHeight(38, 25, CreateConstantGrid(100f), GuidedTileTier.DonorAdt, true),
                [(39, 25)] = new GuidedTileHeight(39, 25, CreateConstantGrid(100f), GuidedTileTier.GuideOnly, false),
            };

            (Dictionary<(int TileX, int TileY), TileObjectPlacements> placements, MapObjectTransferReport report) =
                MapObjectTransferService.TransferAll(
                    "devmap", guideDir, fused, manifestPath, donorObjectMinScore: 0.85f,
                    alpha053MinScore: WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore);

            Assert.Equal(2, report.Tier2DonorTiles);
            Assert.True(placements.TryGetValue((38, 25), out TileObjectPlacements? tilePlacements));
            Assert.Equal([DonorModelPath], tilePlacements!.ModelNames);
            Assert.DoesNotContain(Tier1ModelPath, tilePlacements.ModelNames);
            Assert.Single(tilePlacements.ModelPlacements);
            Assert.Empty(tilePlacements.WorldModelPlacements);
            Assert.True(placements.TryGetValue((39, 25), out TileObjectPlacements? patchPlacements));
            Assert.Equal([DonorModelPath], patchPlacements!.ModelNames);
            Assert.Single(patchPlacements.ModelPlacements);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    // ---------- Synthetic fixtures ----------

    private static TileSurfaceData CreateFullDonorSurface()
    {
        TileChunkSurface?[] chunks = new TileChunkSurface?[256];
        for (int idx = 0; idx < 256; idx++)
        {
            byte[] alpha = CreateGradientAlpha64(offset: idx + 1);
            byte[] shadow = new byte[512];
            shadow[(idx % 64) * 8 + ((idx / 64) & 7)] |= (byte)(1 << (idx & 7));
            byte[] mccv = CreateMccvPattern(idx + 17);
            chunks[idx] = new TileChunkSurface(
                [new LkMclyEntry(0u, 0u, 0u, 0u), new LkMclyEntry(1u, 0x100u, 0u, 0u)],
                alpha, shadow, CreateLiquidChunk(idx, 100f), 700 + idx, 0x000F, 0x41,
                mccv, CreateMccvPattern(idx + 91), [1, 2, 3, 4], true);
        }
        return new TileSurfaceData(
            [@"tileset\donor_a.blp", @"tileset\donor_b.blp"], chunks, null, 0u, "SyntheticDonor");
    }

    private static TileSurfaceData CreateFullTier1Surface()
    {
        TileChunkSurface?[] chunks = new TileChunkSurface?[256];
        for (int idx = 0; idx < 256; idx++)
        {
            chunks[idx] = new TileChunkSurface(
                [new LkMclyEntry(0u, 0u, 0u, 0u)],
                CreateGradientAlpha64(offset: 200 + idx), CreateCheckerShadow512(),
                CreateLiquidChunk(idx, 30f), 999, 0x0024, 0x41,
                CreateMccvPattern(200 + idx), null, null, true);
        }
        return new TileSurfaceData([@"tileset\tier1.blp"], chunks, null, 0u, "Tier1_GuideSplit");
    }

    private static void WriteSyntheticAlphaClientRoot(
        string clientRoot, string mapName, int tileX, int tileY, bool includeDoodad)
    {
        string mapDir = Path.Combine(clientRoot, "World", "Maps", mapName);
        Directory.CreateDirectory(mapDir);

        float[,] heightmap = CreateConstantGrid(100f);
        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        bool[,] holes = new bool[16, 16];
        float[,,] alphaPack = new float[256, 256, 4];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                texIds[cx, cy, 0] = 0;
                texIds[cx, cy, 1] = 1;
                layerMask[cx, cy, 0] = true;
                layerMask[cx, cy, 1] = true;
            }
        }
        holes[0, 0] = true;
        holes[5, 5] = true;
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++)
                alphaPack[y, x, 1] = 0.5f;

        List<AlphaModelPlacement> models = includeDoodad
            ?
            [
                new AlphaModelPlacement(
                    0, DonorModelPath, 4242,
                    new Vector3(MapOrigin - (tileY * TileSize) - 100f, MapOrigin - (tileX * TileSize) - 100f, 100f),
                    Vector3.Zero, 1f),
            ]
            : [];

        AlphaTileData tile = new(
            sourcePath: "synthetic-alpha",
            heightmap: heightmap,
            mcalAlphaPack: alphaPack,
            mclyTextureIds: texIds,
            mclyLayerMask: layerMask,
            holeMask: holes,
            textureNames: [@"tileset\alpha_grass.blp", @"tileset\alpha_dirt.blp"],
            modelPlacements: models,
            worldModelPlacements: [],
            liquidChunks: []);

        byte[] wdt = AlphaWdtWriter.Build(mapName, new Dictionary<(int, int), AlphaTileData> { [(tileX, tileY)] = tile });
        File.WriteAllBytes(Path.Combine(mapDir, $"{mapName}.wdt"), wdt);
    }

    private static void WriteSyntheticTier1RootAdt(string guideDir, string mapName, int tileX, int tileY)
    {
        Directory.CreateDirectory(guideDir);
        List<LkMcnkData> chunks = new(256);
        byte[] normals = new byte[448];
        for (int i = 0; i < 145; i++) normals[(i * 3) + 2] = 127;

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = 100f,
                    Heights = new float[145],
                    Normals = normals,
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = 100f,
                    Layers = [new LkMclyEntry(0u, 0u, 0u, 0u)],
                    NLayers = 1,
                    HoleMask = (cx == 0 && cy == 0) ? 0x0024 : 0,
                    AreaId = 999,
                    MccvColors = CreateMccvPattern(200 + (cy * 16) + cx),
                    LiquidData = (cx == 0 && cy == 0) ? CreateLiquidChunk(0, 30f) : null,
                });
            }
        }

        LkAdtData adt = new()
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = [@"tileset\tier1.blp"],
            Chunks = chunks,
        };
        File.WriteAllBytes(Path.Combine(guideDir, $"{mapName}_{tileX}_{tileY}.adt"),
            LkAdtWriter.Build(adt, MapConversionTargetFormat.LkAdtV18));
    }

    private static void WriteSyntheticTier1Obj0Adt(string guideDir, string mapName, int tileX, int tileY)
    {
        Directory.CreateDirectory(guideDir);
        string path = Path.Combine(guideDir, $"{mapName}_{tileX}_{tileY}_obj0.adt");
        using FileStream fs = File.Create(path);
        using BinaryWriter bw = new(fs, Encoding.ASCII, leaveOpen: true);

        byte[] mver = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(mver, 18);
        WriteChunk(bw, "MVER", mver);
        WriteChunk(bw, "MMDX", BuildStringBlock([Tier1ModelPath], out byte[] mmid));
        WriteChunk(bw, "MMID", mmid);
        WriteChunk(bw, "MWMO", []);
        WriteChunk(bw, "MWID", []);

        Vector3 pos = new(MapOrigin - (tileY * TileSize) - 120f, MapOrigin - (tileX * TileSize) - 120f, 100f);
        byte[] mddf = new byte[36];
        BinaryPrimitives.WriteInt32LittleEndian(mddf.AsSpan(0), 0);
        BinaryPrimitives.WriteInt32LittleEndian(mddf.AsSpan(4), 1001);
        BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(8), MapOrigin - pos.Y);
        BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(12), pos.Z);
        BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(16), MapOrigin - pos.X);
        BinaryPrimitives.WriteUInt16LittleEndian(mddf.AsSpan(32), 1024);
        WriteChunk(bw, "MDDF", mddf);
        WriteChunk(bw, "MODF", []);
    }

    private static void WriteChunk(BinaryWriter bw, string tag, byte[] payload)
    {
        bw.Write(FourCC.FromString(tag).ToFileBytes());
        bw.Write(payload.Length);
        bw.Write(payload);
    }

    private static byte[] BuildStringBlock(IReadOnlyList<string> names, out byte[] offsets)
    {
        offsets = new byte[names.Count * 4];
        using MemoryStream ms = new();
        for (int i = 0; i < names.Count; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(offsets.AsSpan(i * 4), (uint)ms.Position);
            byte[] utf8 = Encoding.UTF8.GetBytes(names[i]);
            ms.Write(utf8, 0, utf8.Length);
            ms.WriteByte(0);
        }
        return ms.ToArray();
    }

    private static string WriteManifest(string tempDir, params TargetDonorMatchRow[] rows)
    {
        DonorMatchManifest manifest = new(
            Version: 2,
            TargetMap: "devmap",
            CreatedUtc: DateTimeOffset.UtcNow,
            TargetTileCount: rows.Length,
            DonorPoolCount: 1,
            MatchedExactOrHigh: rows.Count(static r => r.Best is not null),
            MatchedMedium: 0,
            Tiles: rows);
        string path = Path.Combine(tempDir, "donor_manifest.json");
        File.WriteAllText(path, JsonSerializer.Serialize(manifest));
        return path;
    }

    private static DonorCandidateMatch MakeCandidate(
        string format, float score, string clientRoot, string donorMap, int tileX, int tileY) =>
        new(
            ClientRoot: clientRoot,
            ClientTag: "synthetic",
            DonorMap: donorMap,
            DonorFormat: format,
            DonorTileX: tileX,
            DonorTileY: tileY,
            Transform: "Identity",
            HeightCorr: score,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: score,
            CombinedScore: score,
            Confidence: "High");

    private static DonorChunkCandidateMatch MakeChunkCandidate(
        float score, string clientRoot, string donorMap) =>
        new(
            ClientRoot: clientRoot,
            ClientTag: "synthetic",
            DonorMap: donorMap,
            DonorFormat: "Alpha053",
            DonorTileX: 0,
            DonorTileY: 0,
            DonorChunkX: 0,
            DonorChunkY: 0,
            SizeChunks: 4,
            Transform: "Identity",
            HeightCorr: score,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: score,
            CombinedScore: score,
            Confidence: "High");

    private static TargetDonorMatchRow MakeRow(
        int tileX, int tileY, DonorCandidateMatch? best,
        IReadOnlyList<TargetChunkPatchMatchRow>? chunkPatches = null) =>
        new(
            TileX: tileX,
            TileY: tileY,
            HasTargetWdl: false,
            HasTargetPred: false,
            HasTargetMinimap: true,
            Best: best,
            TopCandidates: best is null ? [] : [best],
            ChunkPatches: chunkPatches);

    private static float[,] CreateConstantGrid(float value)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = value;
        return grid;
    }

    private static byte[] CreateGradientAlpha64(int offset)
    {
        byte[] alpha = new byte[4096];
        for (int i = 0; i < alpha.Length; i++) alpha[i] = (byte)((i + offset) & 0xFF);
        return alpha;
    }

    private static byte[] CreateCheckerShadow512()
    {
        byte[] shadow = new byte[512];
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                if (((x + y) & 1) == 0)
                    shadow[(y * 8) + (x >> 3)] |= (byte)(1 << (x & 7));
        return shadow;
    }

    private static byte[] CreateMccvPattern(int seed)
    {
        byte[] mccv = new byte[580];
        for (int i = 0; i < 145; i++)
        {
            int off = i * 4;
            mccv[off + 0] = (byte)((seed + i) & 0xFF);
            mccv[off + 1] = (byte)((seed + (i * 2)) & 0xFF);
            mccv[off + 2] = (byte)((seed + (i * 3)) & 0xFF);
            mccv[off + 3] = 255;
        }
        return mccv;
    }

    private static byte[] TransformMccv(byte[] src580, DonorDihedralTransform transform)
    {
        byte[] dst = new byte[580];
        for (int i = 0; i < 145; i++)
        {
            TerrainVertexLattice.ResolveLocalHalfStepCoordinates(i, out int lx, out int ly);
            (int tx, int ty) = MapSurfaceTransferService.TransformDiscretePoint(lx, ly, transform, 16);
            int dstIdx = TerrainVertexLattice.ResolveSampleIndex(tx, ty);
            Buffer.BlockCopy(src580, i * 4, dst, dstIdx * 4, 4);
        }
        return dst;
    }

    private static AdtLiquidChunk CreateLiquidChunk(int chunkIndex, float height) =>
        new(
            chunkIndex, null, null,
            [
                new AdtLiquidLayer(
                    1, AdtLiquidBasicType.Water, AdtLiquidVertexFormat.HeightDepth,
                    height, height, 0, 0, 8, 8,
                    [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
                    Enumerable.Repeat(height, 81).ToArray(), new byte[81], null),
            ]);

    private static void AssertTextureMccvInvariant(TileSurfaceData surface)
    {
        foreach (TileChunkSurface? c in surface.Chunks)
        {
            if (c is null || !c.HasTextureData) continue;
            Assert.InRange(c.Layers.Count, 1, 4);
            Assert.All(c.Layers, l => Assert.True(l.TextureId < (uint)surface.TextureNames.Count));
            Assert.NotNull(c.AlphaMapData);
            Assert.True(c.AlphaMapData!.Length >= (c.Layers.Count - 1) * 4096);
            Assert.NotNull(c.AuthenticMccvColors);
            Assert.Equal(580, c.AuthenticMccvColors!.Length);
            Assert.NotEqual(0, c.Flags & 0x40);
        }
    }

    private static string CreateTestTempDir()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "whole-tile-donor-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void CleanupTestTempDir(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); }
        catch (IOException) { }
    }
}
