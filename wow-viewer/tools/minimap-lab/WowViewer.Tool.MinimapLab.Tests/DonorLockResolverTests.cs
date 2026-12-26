using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class DonorLockResolverTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;

    [Fact]
    public void Resolve_LaterLayerAndLaterEntryWin_ReportsSupersededByIndex()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers),
                MakeLock(1, "Northrend", 3, 4, 10, 10, PhaseDataChannel.TextureLayers, ChunkMaskFor(0)),
                MakeLock(1, "Kalimdor", 5, 6, 10, 10, PhaseDataChannel.TextureLayers, ChunkMaskFor(0)),
            ],
        };

        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest);

        Assert.Equal(3, resolution.AppliedLocks);
        Assert.Equal(2, resolution.ConflictedLocks);
        Assert.Equal(0, resolution.UnfulfilledLocks);
        Assert.Equal([0, 1, 2], resolution.AppliedEntryIndices);
        Assert.Equal([0, 1], resolution.ConflictedEntryIndices);
        Assert.Contains(resolution.Diagnostics, d => d.Code == DonorLockValidationCodes.SupersededByIndex && d.EntryIndex == 0 && d.Message.Contains("entry 1", StringComparison.Ordinal));
        Assert.Contains(resolution.Diagnostics, d => d.Code == DonorLockValidationCodes.SupersededByIndex && d.EntryIndex == 1 && d.Message.Contains("entry 2", StringComparison.Ordinal));

        Assert.True(resolution.TryGetDecision(10, 10, 0, out ResolvedLockDecision chunk0));
        Assert.Equal(PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers, chunk0.ChannelWinner);
        Assert.Equal(2, chunk0.WinningEntryIndex);
        Assert.Equal(DonorLockValidationCodes.SupersededByIndex, chunk0.Diagnostic);
        Assert.True(resolution.TryGetWinningEntry(10, 10, 0, PhaseDataChannel.Heightmap, out int heightOwner));
        Assert.Equal(0, heightOwner);
        Assert.True(resolution.TryGetWinningEntry(10, 10, 0, PhaseDataChannel.TextureLayers, out int textureOwner));
        Assert.Equal(2, textureOwner);

        Assert.True(resolution.TryGetDecision(10, 10, 1, out ResolvedLockDecision chunk1));
        Assert.Equal(PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers, chunk1.ChannelWinner);
        Assert.Equal(0, chunk1.WinningEntryIndex);
        Assert.Null(chunk1.Diagnostic);
    }

    [Fact]
    public void Resolve_InvalidEntries_ProduceNamedDiagnosticsAndDoNotAffectValidLocks()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 64, 0, 10, 10, PhaseDataChannel.All),
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.All, new string('0', 64)),
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.All, "deadbeef"),
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.None),
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.All, locked: false),
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.All, included: false),
                MakeLock(2, "Northrend", 7, 8, 12, 14, PhaseDataChannel.Liquid, ChunkMaskFor(42)),
            ],
        };

        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest);

        Assert.Equal(1, resolution.AppliedLocks);
        Assert.Equal(0, resolution.ConflictedLocks);
        Assert.Equal(4, resolution.UnfulfilledLocks);
        Assert.Equal([0, 1, 2, 3], resolution.UnfulfilledEntryIndices);
        Assert.Equal(
            [DonorLockValidationCodes.InvalidCoordinate, DonorLockValidationCodes.EmptyChunkMask,
             DonorLockValidationCodes.InvalidChunkMaskHex, DonorLockValidationCodes.NoOpLock],
            resolution.Diagnostics.Select(static d => d.Code).ToArray());

        Assert.True(resolution.IsChannelLocked(12, 14, 42, PhaseDataChannel.Liquid));
        Assert.False(resolution.IsChannelLocked(12, 14, 41, PhaseDataChannel.Liquid));
        Assert.False(resolution.HasAnyLock(10, 10, 0));
    }

    [Fact]
    public void Resolve_MissingDonor_ReportsUnresolvedDonorAndContinues()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "MissingMap", 1, 1, 20, 20, PhaseDataChannel.All),
                MakeLock(1, "Azeroth", 2, 3, 20, 20, PhaseDataChannel.TextureLayers | PhaseDataChannel.Liquid, ChunkMaskFor(7)),
            ],
        };

        DonorLockResolution resolution = DonorLockResolver.Resolve(
            manifest, static e => !string.Equals(e.LayerName, "MissingMap", StringComparison.OrdinalIgnoreCase));

        Assert.Equal(1, resolution.AppliedLocks);
        Assert.Equal(0, resolution.ConflictedLocks);
        Assert.Equal(1, resolution.UnfulfilledLocks);
        Assert.Equal([0], resolution.UnfulfilledEntryIndices);
        Assert.Contains(resolution.Diagnostics, d => d.Code == DonorLockValidationCodes.UnresolvedDonor && d.EntryIndex == 0);
        Assert.True(resolution.IsChannelLocked(20, 20, 7, PhaseDataChannel.TextureLayers));
        Assert.True(resolution.IsChannelLocked(20, 20, 7, PhaseDataChannel.Liquid));
        Assert.False(resolution.HasAnyLock(20, 20, 8));
    }

    [Fact]
    public void Resolve_InvalidChannels_ReportsNamedDiagnosticAndContinues()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 1, 2, 30, 30, (PhaseDataChannel)1024),
                MakeLock(1, "Northrend", 3, 4, 30, 30, PhaseDataChannel.Liquid, ChunkMaskFor(9)),
            ],
        };

        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest);

        Assert.Equal(1, resolution.AppliedLocks);
        Assert.Equal(1, resolution.UnfulfilledLocks);
        Assert.Equal([0], resolution.UnfulfilledEntryIndices);
        Assert.Contains(resolution.Diagnostics, d => d.Code == DonorLockValidationCodes.InvalidChannels && d.EntryIndex == 0);
        Assert.True(resolution.IsChannelLocked(30, 30, 9, PhaseDataChannel.Liquid));
        Assert.False(resolution.HasAnyLock(30, 30, 8));
    }

    [Fact]
    public void SuppressLockedAreaObjects_ExcludedChunksSuppressed_OutsideUnchanged()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 1, 1, 5, 5,
                    PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers, ChunkMaskFor(50)),
            ],
        };
        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest);

        Vector3 insideLocked = WorldPositionForChunk(5, 5, 2, 3);
        Vector3 outsideLocked = WorldPositionForChunk(5, 5, 10, 10);
        TileObjectPlacements placements = new(
            ["World\\Doodads\\locked.mdx", "World\\Doodads\\outside.mdx"],
            ["World\\Maps\\locked.wmo"],
            [
                new LkMddfEntry(0, 101, insideLocked, Vector3.Zero, 1f),
                new LkMddfEntry(1, 102, outsideLocked, Vector3.Zero, 1f),
            ],
            [
                new LkModfEntry(0, 201, insideLocked, Vector3.Zero,
                    insideLocked - new Vector3(4f, 4f, 4f), insideLocked + new Vector3(4f, 4f, 4f), 0, 0, 0, 1f),
            ],
            "Test");
        Dictionary<(int TileX, int TileY), TileObjectPlacements> byTile = new() { [(5, 5)] = placements };

        int suppressed = DonorLockApplicationService.SuppressLockedAreaObjects(resolution, byTile);

        Assert.Equal(2, suppressed);
        Assert.Single(byTile[(5, 5)].ModelPlacements);
        Assert.Equal(102, byTile[(5, 5)].ModelPlacements[0].UniqueId);
        Assert.Empty(byTile[(5, 5)].WorldModelPlacements);
    }

    [Fact]
    public void SuppressLockedAreaObjects_ObjectIncludedChunksClearedButNotCountedAsExcluded()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 1, 1, 5, 5,
                    PhaseDataChannel.Doodads | PhaseDataChannel.WorldObjects, ChunkMaskFor(50)),
            ],
        };
        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest);

        Vector3 insideLocked = WorldPositionForChunk(5, 5, 2, 3);
        TileObjectPlacements placements = new(
            ["World\\Doodads\\locked.mdx"], [],
            [new LkMddfEntry(0, 101, insideLocked, Vector3.Zero, 1f)], [], "Test");
        Dictionary<(int TileX, int TileY), TileObjectPlacements> byTile = new() { [(5, 5)] = placements };

        int suppressed = DonorLockApplicationService.SuppressLockedAreaObjects(resolution, byTile);

        Assert.Equal(0, suppressed);
        Assert.Empty(byTile[(5, 5)].ModelPlacements);
    }

    [Fact]
    public void Resolve_TwoRuns_ProduceIdenticalOutput()
    {
        DonorLockManifest manifest = new()
        {
            SchemaVersion = 1,
            MapName = "development",
            Locks =
            [
                MakeLock(0, "Azeroth", 1, 2, 10, 10, PhaseDataChannel.All),
                MakeLock(1, "Northrend", 3, 4, 10, 10, PhaseDataChannel.TextureLayers, ChunkMaskFor(0)),
                MakeLock(1, "Kalimdor", 5, 6, 10, 10, PhaseDataChannel.Liquid, ChunkMaskFor(0)),
                MakeLock(2, "MissingMap", 9, 9, 10, 10, PhaseDataChannel.Heightmap),
                MakeLock(2, "Azeroth", 64, 0, 10, 10, PhaseDataChannel.All),
            ],
        };

        DonorLockResolution first = DonorLockResolver.Resolve(
            manifest, static e => !string.Equals(e.LayerName, "MissingMap", StringComparison.OrdinalIgnoreCase));
        DonorLockResolution second = DonorLockResolver.Resolve(
            manifest, static e => !string.Equals(e.LayerName, "MissingMap", StringComparison.OrdinalIgnoreCase));

        Assert.Equal(first.AppliedLocks, second.AppliedLocks);
        Assert.Equal(first.ConflictedLocks, second.ConflictedLocks);
        Assert.Equal(first.UnfulfilledLocks, second.UnfulfilledLocks);
        Assert.Equal(
            JsonSerializer.Serialize(first.Diagnostics),
            JsonSerializer.Serialize(second.Diagnostics));
        Assert.Equal(
            JsonSerializer.Serialize(FlattenDecisions(first)),
            JsonSerializer.Serialize(FlattenDecisions(second)));
    }

    [Fact]
    public void BuildMap_UnsupportedSchemaVersion_RejectedWithNamedErrorAndNonZeroExit()
    {
        string tempDir = CreateTestTempDir();
        TextWriter originalError = Console.Error;
        try
        {
            string predDir = Path.Combine(tempDir, "pred");
            Directory.CreateDirectory(predDir);
            string lockPath = Path.Combine(tempDir, "locked-donors.json");
            File.WriteAllText(lockPath, """
                {
                  "schema_version": 2,
                  "map_name": "development",
                  "locks": []
                }
                """);

            using StringWriter capturedError = new();
            Console.SetError(capturedError);
            int exitCode = Program.Main([
                "build-map", "--pred-dir", predDir, "--map", "development",
                "--out", Path.Combine(tempDir, "out"), "--donor-lock-manifest", lockPath,
            ]);

            Assert.Equal(2, exitCode);
            Assert.Contains(DonorLockValidationCodes.UnsupportedSchemaVersion, capturedError.ToString(), StringComparison.Ordinal);
        }
        finally
        {
            Console.SetError(originalError);
            CleanupTestTempDir(tempDir);
        }
    }

    private static ResolvedLockDecision[] FlattenDecisions(DonorLockResolution resolution)
        => resolution.DecisionsByTile
            .OrderBy(static kv => kv.Key.TileY)
            .ThenBy(static kv => kv.Key.TileX)
            .SelectMany(static kv => kv.Value.Where(static d => d is not null))
            .ToArray();

    private static DonorLockEntry MakeLock(
        int layerIndex, string layerName, int donorX, int donorY, int targetX, int targetY,
        PhaseDataChannel channels, string? chunkMaskHex = null, bool locked = true, bool included = true) => new()
        {
            LayerIndex = layerIndex,
            LayerName = layerName,
            DonorTileX = donorX,
            DonorTileY = donorY,
            TargetTileX = targetX,
            TargetTileY = targetY,
            Channels = (int)channels,
            ChunkMaskHex = chunkMaskHex,
            Locked = locked,
            Included = included,
        };

    private static string ChunkMaskFor(int chunkIndex)
    {
        ulong[] words = [0, 0, 0, 0];
        words[chunkIndex >> 6] = 1UL << (chunkIndex & 63);
        return $"{words[0]:X16}{words[1]:X16}{words[2]:X16}{words[3]:X16}";
    }

    private static Vector3 WorldPositionForChunk(int tileX, int tileY, int chunkX, int chunkY)
    {
        float tileOriginX = MapOrigin - (tileY * TileSize);
        float tileOriginY = MapOrigin - (tileX * TileSize);
        return new Vector3(
            tileOriginX - ((chunkY + 0.5f) * ChunkSize),
            tileOriginY - ((chunkX + 0.5f) * ChunkSize),
            0f);
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"donor_lock_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
