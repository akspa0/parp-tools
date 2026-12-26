using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// All-or-nothing multi-chunk agreement tests: a 4x4 or 8x2 patch is accepted only when
/// every constituent 1x1 chunk agrees with the same donor transform; 15/16 good chunks
/// and 1 bad chunk must reject the entire patch.
/// </summary>
public sealed class ChunkPatchAllOrNothingTests
{
    [Fact]
    public void VerifyAllChunksAgree_15Of16GoodSubBlocks_RejectsEntire4x4Patch()
    {
        float[] donor17 = BuildReliefOuter17(seed: 11);
        float[] target17 = BuildReliefOuter17(seed: 11);
        for (int i = 0; i < target17.Length; i++)
            target17[i] += 25f;

        Assert.True(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 4, 4, DonorDihedralTransform.Identity));

        // Flatten exactly one of the 16 constituent 1x1 chunks in the target patch.
        FlattenChunk(target17, chunkX: 3, chunkY: 2);

        Assert.False(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 4, 4, DonorDihedralTransform.Identity));

        DonorTileDescriptor donor = MakeDonor("GoodMap", donor17);
        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [donor],
            [new TargetTileSignals(10, 10, TargetWdl17: target17)],
            allowD4Rotations: false,
            granularity: DonorMatchGranularity.Chunk4,
            chunkStride: 4);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.Null(row.Best);
        Assert.DoesNotContain(row.ChunkPatches ?? [], static p => p.TargetChunkX == 0 && p.TargetChunkY == 0);
    }

    [Fact]
    public void VerifyAllChunksAgree_15Of16GoodSubBlocks_RejectsEntire8x2Patch()
    {
        float[] donor17 = BuildReliefOuter17(seed: 23);
        float[] target17 = BuildReliefOuter17(seed: 23);
        for (int i = 0; i < target17.Length; i++)
            target17[i] += 12f;

        Assert.True(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 8, 2, DonorDihedralTransform.Identity));

        FlattenChunk(target17, chunkX: 6, chunkY: 1);

        Assert.False(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 8, 2, DonorDihedralTransform.Identity));

        DonorTileDescriptor donor = MakeDonor("GoodMap", donor17);
        IReadOnlyDictionary<(int TileX, int TileY), IReadOnlyList<TargetChunkPatchMatchRow>> patches =
            WideChunkPatchMatcher.MatchWidePatches(
                [donor],
                [new TargetTileSignals(10, 10, TargetWdl17: target17)],
                [DonorDihedralTransform.Identity],
                topK: 3,
                minCombinedScore: 0.72f,
                chunkStride: 4);

        Assert.False(patches.TryGetValue((10, 10), out IReadOnlyList<TargetChunkPatchMatchRow>? rows) &&
                     rows.Any(static p => p.TargetChunkX == 0 && p.TargetChunkY == 0));
    }

    [Fact]
    public void MultiGranularity_AcceptsFullyAgreeing8x2Patch()
    {
        float[] donor17 = BuildReliefOuter17(seed: 37);
        float[] target17 = new float[DonorClientIndex.OuterHeightCount];
        Array.Fill(target17, -999f);
        // Copy donor 8x2 patch (4, 4) into target (0, 0) with a +18 yd Z shift.
        for (int r = 0; r <= 2; r++)
            for (int c = 0; c <= 8; c++)
                target17[(r * 17) + c] = donor17[((4 + r) * 17) + 4 + c] + 18f;

        DonorTileDescriptor donor = MakeDonor("WideDonor", donor17);
        DonorMatchManifest manifest = DonorMatcherCommand.MatchInMemory(
            "ektarget",
            [donor],
            [new TargetTileSignals(10, 10, TargetWdl17: target17)],
            allowD4Rotations: false,
            granularity: DonorMatchGranularity.Multi,
            chunkStride: 4);

        TargetDonorMatchRow row = Assert.Single(manifest.Tiles);
        Assert.NotNull(row.ChunkPatches);
        TargetChunkPatchMatchRow wide = Assert.Single(
            row.ChunkPatches!,
            static p => p.SizeChunks == DonorMatcherCommand.WidePatchWidth && p.HeightChunks == DonorMatcherCommand.WidePatchHeight);
        Assert.NotNull(wide.Best);
        Assert.Equal("WideDonor", wide.Best.DonorMap);
        Assert.Equal(4, wide.Best.DonorChunkX);
        Assert.Equal(4, wide.Best.DonorChunkY);
        Assert.InRange(wide.Best.ZOffset, 17.9f, 18.1f);
        Assert.True(wide.Best.HeightCorr > 0.999f);
    }

    [Fact]
    public void VerifyAllChunksAgree_Rot90_All16SubBlocksAgree()
    {
        float[] donor17 = BuildReliefOuter17(seed: 41);
        float[] target17 = new float[DonorClientIndex.OuterHeightCount];
        Array.Fill(target17, -999f);
        float[] donorPatch = ChunkPatchGeometry.ExtractOuterRect(donor17, 4, 4, 4, 4);
        float[] rotated = ChunkPatchGeometry.TransformFlatRect(donorPatch, 5, 5, DonorDihedralTransform.Rot90);
        for (int r = 0; r < 5; r++)
            for (int c = 0; c < 5; c++)
                target17[(r * 17) + c] = rotated[(r * 5) + c] + 30f;

        Assert.True(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 4, 4, DonorDihedralTransform.Rot90));

        FlattenChunk(target17, chunkX: 1, chunkY: 1);
        Assert.False(ChunkPatchGeometry.VerifyAllChunksAgree(
            target17, donor17, null, null, 0, 0, 4, 4, 4, 4, DonorDihedralTransform.Rot90));
    }

    [Fact]
    public void LoadDonorTiles_Restores4x4And8x2ChunkPatches_ForTilesWithoutWholeMatch()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "minimaplab-patch-graft-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            float[,] donor257 = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    donor257[y, x] = 100f + (20f * MathF.Sin(x * 0.05f)) + (15f * MathF.Cos(y * 0.04f));

            string mapDir = Path.Combine(tempDir, "World", "Maps", "DonorMap");
            Directory.CreateDirectory(mapDir);
            File.WriteAllBytes(
                Path.Combine(mapDir, "DonorMap_0_0.adt"),
                LkAdtWriter.Build(BuildSyntheticLkAdt("DonorMap", 0, 0, donor257), MapConversionTargetFormat.LkAdtV18));

            DonorChunkCandidateMatch patch4 = MakeChunkCandidate(tempDir, 4, 4, 0, 0, 0.95f);
            DonorChunkCandidateMatch patch8x2 = MakeChunkCandidate(tempDir, 8, 2, 0, 8, 0.94f);
            DonorMatchManifest manifest = new(
                Version: DonorMatcherCommand.CurrentManifestVersion,
                TargetMap: "ektarget",
                CreatedUtc: DateTimeOffset.UtcNow,
                TargetTileCount: 2,
                DonorPoolCount: 1,
                MatchedExactOrHigh: 2,
                MatchedMedium: 0,
                Tiles:
                [
                    new TargetDonorMatchRow(10, 10, true, false, false, null, [],
                        [new TargetChunkPatchMatchRow(0, 0, 4, true, patch4, [])]),
                    new TargetDonorMatchRow(11, 10, true, false, false, null, [],
                        [new TargetChunkPatchMatchRow(0, 0, 8, true, patch8x2, [], HeightChunks: 2)]),
                ]);

            using StringWriter logOut = new();
            using StringWriter logErr = new();
            Dictionary<(int TileX, int TileY), GuidedDonorTile> tiles = DonorPatchGraftingService.LoadDonorTiles(
                manifest, "synthetic-manifest.json", minScore: 0.82f, detailMinScore: 0.68f,
                detailStrength: 0f, logOut, logErr);

            Assert.Equal(2, tiles.Count);
            Assert.True(tiles.ContainsKey((10, 10)));
            Assert.True(tiles.ContainsKey((11, 10)));
            Assert.True(logOut.ToString().Contains("2/2 chunk patch(es)", StringComparison.Ordinal), logOut.ToString());
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch (IOException) { }
        }
    }

    private static DonorChunkCandidateMatch MakeChunkCandidate(
        string clientRoot, int sizeChunks, int heightChunks, int donorChunkX, int donorChunkY, float score) =>
        new(
            ClientRoot: clientRoot,
            ClientTag: "synthetic",
            DonorMap: "DonorMap",
            DonorFormat: nameof(ClientMapFormat.StandardLK),
            DonorTileX: 0,
            DonorTileY: 0,
            DonorChunkX: donorChunkX,
            DonorChunkY: donorChunkY,
            SizeChunks: sizeChunks,
            Transform: "Identity",
            HeightCorr: 0.99f,
            HeightRmseYd: 0.1f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: 0f,
            AlbedoCorr: 0f,
            CombinedScore: score,
            Confidence: "Exact",
            HeightChunks: heightChunks);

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
                    if (z < baseHeight) baseHeight = z;
                }
                float[] relHeights = new float[TerrainVertexLattice.SamplesPerChunk];
                for (int i = 0; i < relHeights.Length; i++)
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

    private static void FlattenChunk(float[] outer17, int chunkX, int chunkY)
    {
        for (int r = 0; r <= 1; r++)
            for (int c = 0; c <= 1; c++)
                outer17[((chunkY + r) * 17) + chunkX + c] = 50f;
    }

    private static float[] BuildReliefOuter17(int seed)
    {
        float[] grid = new float[DonorClientIndex.OuterHeightCount];
        Random rng = new(seed);
        for (int y = 0; y < 17; y++)
        {
            for (int x = 0; x < 17; x++)
            {
                // Every 2x2 chunk sub-block has strong non-flat relief and a unique signature.
                float checker = (((x & 1) == 0) ? 1f : -1f) * 9f + (((y & 1) == 0) ? 1f : -1f) * 7f;
                grid[(y * 17) + x] = 100f + checker + ((x * 3) + (y * 5)) + ((float)rng.NextDouble() * 2f);
            }
        }
        return grid;
    }

    private static DonorTileDescriptor MakeDonor(string mapName, float[] outer17)
    {
        DonorClientIndex.ComputeHeightStats(outer17, out float mean, out float std);
        return new DonorTileDescriptor(
            ClientRoot: "synthetic/client",
            ClientTag: "synthetic",
            MapName: mapName,
            Format: nameof(ClientMapFormat.StandardLK),
            TileX: 0,
            TileY: 0,
            Outer17: outer17,
            HeightStd: std,
            HeightMean: mean,
            MinimapThumb32Rgb: null,
            MinimapLumaStd: 0f);
    }
}
