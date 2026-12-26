using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Focused coverage for Tier 2 donor object transfer from accepted chunk patches
/// (4x4, 8x2, 2x2): unmatched target tiles, rectangular chunk bounds, and
/// overlap deduplication against whole-tile matches and higher-scoring patches.
/// </summary>
public sealed class ChunkPatchObjectTransferTests
{
    private const float MapOrigin = MapObjectTransferService.MapOrigin;
    private const float TileSize = MapObjectTransferService.TileSize;
    private const float ChunkSize = MapObjectTransferService.ChunkSize;
    private const string DonorMap = "PatchDonor";
    private const string ModelA = @"World\Patch\TreeA.m2";
    private const string ModelB = @"World\Patch\TreeB.m2";
    private const string ModelC = @"World\Patch\TreeC.m2";

    [Fact]
    public void ChunkPatch_AddsPlacementsToTargetTileWithoutWholeTileMatch_AndRespects4x4ChunkBounds()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            WriteAlphaDonorRoot(clientRoot, 0, 0,
                (1, 1, ModelA, 101),
                (5, 5, ModelB, 102),
                (10, 10, ModelC, 103));

            // Only donor chunk (1,1) lies inside the 4x4 donor rect [0..4) x [0..4).
            TargetChunkPatchMatchRow patch = MakePatch(
                targetChunkX: 0, targetChunkY: 0, width: 4, height: 4,
                donorChunkX: 0, donorChunkY: 0, score: 0.95f, clientRoot, transform: "Identity");
            string manifestPath = WriteManifest(tempDir,
                new TargetDonorMatchRow(20, 20, true, false, true, null, [], [patch]));

            Dictionary<(int, int), GuidedTileHeight> fused = new()
            {
                [(20, 20)] = MakeFusedTile(20, 20),
            };
            using StringWriter logOut = new();

            (Dictionary<(int, int), TileObjectPlacements> placements, MapObjectTransferReport report) =
                MapObjectTransferService.TransferAll("devmap", null, fused, manifestPath,
                    donorObjectMinScore: 0.85f, output: logOut);

            Assert.Equal(1, report.Tier2DonorTiles);
            Assert.Contains("patchItems=1", logOut.ToString(), StringComparison.Ordinal);
            Assert.True(placements.TryGetValue((20, 20), out TileObjectPlacements? tile));
            Assert.Equal([ModelA], tile!.ModelNames);
            LkMddfEntry placed = Assert.Single(tile.ModelPlacements);
            Assert.Equal(ChunkCenter(20, 20, 1, 1).X, placed.Position.X, precision: 2);
            Assert.Equal(ChunkCenter(20, 20, 1, 1).Y, placed.Position.Y, precision: 2);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Theory]
    [InlineData("Identity", 9, 5)]
    [InlineData("Rot180", 6, 4)]
    public void ChunkPatch_8x2RectangularPatch_RespectsWidthAndHeightBounds(string transform, int expectedChunkX, int expectedChunkY)
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            WriteAlphaDonorRoot(clientRoot, 0, 0,
                (9, 5, ModelA, 201),   // inside donor rect [4..12) x [4..6)
                (9, 7, ModelB, 202),   // outside height (row 7 >= 6)
                (13, 5, ModelC, 203)); // outside width (col 13 >= 12)

            TargetChunkPatchMatchRow patch = MakePatch(
                targetChunkX: 4, targetChunkY: 4, width: 8, height: 2,
                donorChunkX: 4, donorChunkY: 4, score: 0.96f, clientRoot, transform);
            string manifestPath = WriteManifest(tempDir,
                new TargetDonorMatchRow(21, 21, true, false, true, null, [], [patch]));

            Dictionary<(int, int), GuidedTileHeight> fused = new()
            {
                [(21, 21)] = MakeFusedTile(21, 21),
            };

            (Dictionary<(int, int), TileObjectPlacements> placements, MapObjectTransferReport report) =
                MapObjectTransferService.TransferAll("devmap", null, fused, manifestPath,
                    donorObjectMinScore: 0.85f);

            Assert.Equal(1, report.Tier2DonorTiles);
            Assert.True(placements.TryGetValue((21, 21), out TileObjectPlacements? tile));
            Assert.Equal([ModelA], tile!.ModelNames);
            LkMddfEntry placed = Assert.Single(tile.ModelPlacements);
            Vector3 expected = ChunkCenter(21, 21, expectedChunkX, expectedChunkY);
            Assert.Equal(expected.X, placed.Position.X, precision: 2);
            Assert.Equal(expected.Y, placed.Position.Y, precision: 2);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ChunkPatch_OverlappingPatches_HighestScoreWinsAndDisjointPatchStillApplies()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            WriteAlphaDonorRoot(clientRoot,
                (0, 0, 1, 1, ModelA, 301),
                (1, 0, 1, 1, ModelB, 302),
                (2, 0, 9, 9, ModelC, 303));

            TargetChunkPatchMatchRow lower = MakePatch(
                0, 0, 4, 4, 0, 0, 0.90f, clientRoot, "Identity", donorTileX: 0, donorTileY: 0);
            TargetChunkPatchMatchRow higher = MakePatch(
                0, 0, 4, 4, 0, 0, 0.96f, clientRoot, "Identity", donorTileX: 1, donorTileY: 0);
            TargetChunkPatchMatchRow disjoint = MakePatch(
                8, 8, 2, 2, 8, 8, 0.88f, clientRoot, "Identity", donorTileX: 2, donorTileY: 0);

            string manifestPath = WriteManifest(tempDir,
                new TargetDonorMatchRow(22, 22, true, false, true, null, [], [lower, higher, disjoint]));

            Dictionary<(int, int), GuidedTileHeight> fused = new()
            {
                [(22, 22)] = MakeFusedTile(22, 22),
            };
            using StringWriter logOut = new();

            (Dictionary<(int, int), TileObjectPlacements> placements, MapObjectTransferReport report) =
                MapObjectTransferService.TransferAll("devmap", null, fused, manifestPath,
                    donorObjectMinScore: 0.85f, output: logOut);

            Assert.Equal(1, report.Tier2DonorTiles);
            Assert.Contains("patchItems=2", logOut.ToString(), StringComparison.Ordinal);
            Assert.True(placements.TryGetValue((22, 22), out TileObjectPlacements? tile));
            Assert.Equal([ModelB, ModelC], tile!.ModelNames.OrderBy(static n => n, StringComparer.Ordinal).ToArray());
            Assert.Equal(2, tile.ModelPlacements.Count);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void ChunkPatch_WholeTileMatchClaimsAllChunks_AndMirroredOrLowScorePatchesAreRejected()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string clientRoot = Path.Combine(tempDir, "client");
            WriteAlphaDonorRoot(clientRoot,
                (0, 0, 1, 1, ModelA, 401),
                (1, 0, 1, 1, ModelB, 402),
                (2, 0, 1, 1, ModelC, 403));

            DonorCandidateMatch whole = MakeWholeCandidate(0.95f, clientRoot, 0, 0, "Alpha053");
            TargetChunkPatchMatchRow overlappingWhole = MakePatch(
                0, 0, 4, 4, 0, 0, 0.99f, clientRoot, "Identity", donorTileX: 1, donorTileY: 0);
            TargetChunkPatchMatchRow mirrored = MakePatch(
                8, 8, 2, 2, 8, 8, 0.95f, clientRoot, "FlipX", donorTileX: 2, donorTileY: 0);
            TargetChunkPatchMatchRow lowScore = MakePatch(
                12, 12, 2, 2, 12, 12, 0.70f, clientRoot, "Identity", donorTileX: 2, donorTileY: 0);

            string manifestPath = WriteManifest(tempDir,
                new TargetDonorMatchRow(23, 23, true, false, true, whole, [whole],
                    [overlappingWhole, mirrored, lowScore]));

            Dictionary<(int, int), GuidedTileHeight> fused = new()
            {
                [(23, 23)] = MakeFusedTile(23, 23),
            };
            using StringWriter logOut = new();

            (Dictionary<(int, int), TileObjectPlacements> placements, MapObjectTransferReport report) =
                MapObjectTransferService.TransferAll("devmap", null, fused, manifestPath,
                    donorObjectMinScore: 0.85f, output: logOut);

            Assert.Equal(1, report.Tier2DonorTiles);
            Assert.Equal(1, report.SkippedMirroredDonors);
            Assert.Contains("patchItems=0", logOut.ToString(), StringComparison.Ordinal);
            Assert.True(placements.TryGetValue((23, 23), out TileObjectPlacements? tile));
            Assert.Equal([ModelA], tile!.ModelNames);
            Assert.Single(tile.ModelPlacements);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    // ---------- Synthetic fixtures ----------

    private static GuidedTileHeight MakeFusedTile(int tileX, int tileY)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = 100f;
        return new GuidedTileHeight(tileX, tileY, grid, GuidedTileTier.DonorAdt, true);
    }

    private static Vector3 ChunkCenter(int tileX, int tileY, int chunkX, int chunkY) =>
        new(
            MapOrigin - (tileY * TileSize) - ((chunkY + 0.5f) * ChunkSize),
            MapOrigin - (tileX * TileSize) - ((chunkX + 0.5f) * ChunkSize),
            100f);

    private static DonorCandidateMatch MakeWholeCandidate(
        float score, string clientRoot, int donorTileX, int donorTileY, string format) =>
        new(
            ClientRoot: clientRoot,
            ClientTag: "synthetic",
            DonorMap: DonorMap,
            DonorFormat: format,
            DonorTileX: donorTileX,
            DonorTileY: donorTileY,
            Transform: "Identity",
            HeightCorr: score,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: score,
            CombinedScore: score,
            Confidence: "High");

    private static TargetChunkPatchMatchRow MakePatch(
        int targetChunkX, int targetChunkY, int width, int height,
        int donorChunkX, int donorChunkY, float score, string clientRoot, string transform,
        int donorTileX = 0, int donorTileY = 0)
    {
        DonorChunkCandidateMatch best = new(
            ClientRoot: clientRoot,
            ClientTag: "synthetic",
            DonorMap: DonorMap,
            DonorFormat: "Alpha053",
            DonorTileX: donorTileX,
            DonorTileY: donorTileY,
            DonorChunkX: donorChunkX,
            DonorChunkY: donorChunkY,
            SizeChunks: width,
            Transform: transform,
            HeightCorr: score,
            HeightRmseYd: 0f,
            ZScale: 1f,
            ZOffset: 0f,
            MinimapCorr: score,
            AlbedoCorr: score,
            CombinedScore: score,
            Confidence: "High",
            HeightChunks: height);
        return new TargetChunkPatchMatchRow(
            targetChunkX, targetChunkY, width, true, best, [best], HeightChunks: height);
    }

    private static string WriteManifest(string tempDir, params TargetDonorMatchRow[] rows)
    {
        DonorMatchManifest manifest = new(
            Version: DonorMatcherCommand.CurrentManifestVersion,
            TargetMap: "devmap",
            CreatedUtc: DateTimeOffset.UtcNow,
            TargetTileCount: rows.Length,
            DonorPoolCount: 1,
            MatchedExactOrHigh: rows.Count(static r => r.Best is not null),
            MatchedMedium: 0,
            Tiles: rows,
            MatchedChunkPatches: rows.Sum(static r => r.ChunkPatches?.Count ?? 0));
        string path = Path.Combine(tempDir, "donor_manifest.json");
        File.WriteAllText(path, JsonSerializer.Serialize(manifest));
        return path;
    }

    private static void WriteAlphaDonorRoot(
        string clientRoot, int tileX, int tileY,
        params (int ChunkX, int ChunkY, string ModelPath, int UniqueId)[] placements) =>
        WriteAlphaDonorRoot(clientRoot,
            placements.Select(p => (tileX, tileY, p.ChunkX, p.ChunkY, p.ModelPath, p.UniqueId)).ToArray());

    private static void WriteAlphaDonorRoot(
        string clientRoot,
        params (int TileX, int TileY, int ChunkX, int ChunkY, string ModelPath, int UniqueId)[] placements)
    {
        string mapDir = Path.Combine(clientRoot, "World", "Maps", DonorMap);
        Directory.CreateDirectory(mapDir);

        float[,] heightmap = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                heightmap[y, x] = 100f;

        int[,,] texIds = new int[16, 16, 4];
        bool[,,] layerMask = new bool[16, 16, 4];
        bool[,] holes = new bool[16, 16];
        float[,,] alphaPack = new float[256, 256, 4];
        for (int cy = 0; cy < 16; cy++)
            for (int cx = 0; cx < 16; cx++)
            {
                texIds[cx, cy, 0] = 0;
                layerMask[cx, cy, 0] = true;
            }

        Dictionary<(int, int), AlphaTileData> tiles = new();
        foreach (IGrouping<(int TileX, int TileY), (int TileX, int TileY, int ChunkX, int ChunkY, string ModelPath, int UniqueId)> group
            in placements.GroupBy(static p => (p.TileX, p.TileY)))
        {
            List<AlphaModelPlacement> models = new();
            foreach (var p in group)
            {
                Vector3 pos = ChunkCenter(group.Key.TileX, group.Key.TileY, p.ChunkX, p.ChunkY);
                models.Add(new AlphaModelPlacement(0, p.ModelPath, p.UniqueId, pos, Vector3.Zero, 1f));
            }

            tiles[group.Key] = new AlphaTileData(
                sourcePath: "synthetic-patch-donor",
                heightmap: heightmap,
                mcalAlphaPack: alphaPack,
                mclyTextureIds: texIds,
                mclyLayerMask: layerMask,
                holeMask: holes,
                textureNames: [@"tileset\alpha_grass.blp"],
                modelPlacements: models,
                worldModelPlacements: [],
                liquidChunks: []);
        }

        byte[] wdt = AlphaWdtWriter.Build(DonorMap, tiles);
        File.WriteAllBytes(Path.Combine(mapDir, $"{DonorMap}.wdt"), wdt);
    }

    private static string CreateTestTempDir()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "chunk-patch-object-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void CleanupTestTempDir(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); }
        catch (IOException) { }
    }
}
