using System.Text.Json;
using WowViewer.Core.Maps;
using Xunit;

namespace WowViewer.Core.Tests.Maps;

/// <summary>
/// Spec 328 T003: the v1 donor lock manifest contract round-trips every field, emits deterministic
/// bytes, rejects unknown schema versions with a named reason, and enforces the data-model rules.
/// </summary>
public sealed class DonorLockManifestTests
{
    private static DonorLockManifest CreateSampleManifest() => new()
    {
        SchemaVersion = 1,
        MapName = "development",
        Locks =
        [
            new DonorLockEntry
            {
                LayerIndex = 0,
                LayerName = "Azeroth",
                DonorTileX = 12,
                DonorTileY = 34,
                TargetTileX = 40,
                TargetTileY = 16,
                Channels = (int)PhaseDataChannel.All,
                ChunkMaskHex = null,
                Locked = true,
                Included = true,
                ZOffset = -12.5f,
                ZScale = 1.25f,
                RotationDegrees = 90f,
                MirrorHorizontal = true,
                MirrorVertical = false,
                TileOffsetX = 2,
                TileOffsetY = -3,
                UsePlacedTilesOnly = true,
                GroupTransform = new DonorGroupTransform(17.5f, 2f, -1f, 32.5f, 32.5f),
            },
            new DonorLockEntry
            {
                LayerIndex = 2,
                LayerName = "dat:terrain-v22",
                DonorTileX = 5,
                DonorTileY = 6,
                TargetTileX = 7,
                TargetTileY = 8,
                Channels = (int)(PhaseDataChannel.Heightmap | PhaseDataChannel.Liquid),
                ChunkMaskHex = PhaseChunkMask.All.With(0, 0, false).With(15, 15, false).ToHex(),
                Locked = true,
                Included = true,
                ZOffset = 0f,
                ZScale = 1f,
                UsePlacedTilesOnly = false,
            },
        ],
    };

    [Fact]
    public void V1_RoundTrip_PreservesAllFieldsAndSnakeCaseContract()
    {
        DonorLockManifest original = CreateSampleManifest();
        string json = original.ToJson();

        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        Assert.Equal(1, root.GetProperty("schema_version").GetInt32());
        Assert.Equal("development", root.GetProperty("map_name").GetString());
        Assert.Equal(2, root.GetProperty("locks").GetArrayLength());

        JsonElement first = root.GetProperty("locks")[0];
        foreach (string key in new[]
        {
            "layer_index", "layer_name", "donor_tile_x", "donor_tile_y", "target_tile_x", "target_tile_y",
            "channels", "chunk_mask_hex", "locked", "included", "z_offset", "z_scale", "rotation_degrees",
            "mirror_horizontal", "mirror_vertical", "tile_offset_x", "tile_offset_y",
            "use_placed_tiles_only", "group_transform",
        })
        {
            Assert.True(first.TryGetProperty(key, out _), $"Missing contract property '{key}'.");
        }

        Assert.Equal(1023, first.GetProperty("channels").GetInt32());
        Assert.Equal(JsonValueKind.Null, first.GetProperty("chunk_mask_hex").ValueKind);
        Assert.Equal(JsonValueKind.Object, first.GetProperty("group_transform").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("locks")[1].GetProperty("group_transform").ValueKind);

        DonorLockManifest loaded = DonorLockManifest.FromJson(json);
        Assert.Equal(1, loaded.SchemaVersion);
        Assert.Equal("development", loaded.MapName);
        Assert.Equal(2, loaded.Locks.Count);

        DonorLockEntry a = loaded.Locks[0];
        Assert.Equal((0, "Azeroth"), (a.LayerIndex, a.LayerName));
        Assert.Equal((12, 34, 40, 16), (a.DonorTileX, a.DonorTileY, a.TargetTileX, a.TargetTileY));
        Assert.Equal(PhaseDataChannel.All, a.ChannelFlags);
        Assert.Null(a.ChunkMaskHex);
        Assert.Null(a.ParsedChunkMask);
        Assert.True(a.Locked);
        Assert.True(a.Included);
        Assert.Equal(-12.5f, a.ZOffset);
        Assert.Equal(1.25f, a.ZScale);
        Assert.Equal(90f, a.RotationDegrees);
        Assert.True(a.MirrorHorizontal);
        Assert.False(a.MirrorVertical);
        Assert.Equal((2, -3), (a.TileOffsetX, a.TileOffsetY));
        Assert.True(a.UsePlacedTilesOnly);

        DonorLockEntry b = loaded.Locks[1];
        Assert.Equal((2, "dat:terrain-v22"), (b.LayerIndex, b.LayerName));
        Assert.Equal(PhaseDataChannel.Heightmap | PhaseDataChannel.Liquid, b.ChannelFlags);
        Assert.NotNull(b.ChunkMaskHex);
        Assert.Equal(64, b.ChunkMaskHex!.Length);
        Assert.Equal(254, b.ParsedChunkMask!.Value.IncludedCount);
        Assert.False(b.ParsedChunkMask.Value.IsIncluded(0, 0));
        Assert.False(b.ParsedChunkMask.Value.IsIncluded(15, 15));
        Assert.True(b.ParsedChunkMask.Value.IsIncluded(1, 1));
        Assert.Empty(loaded.Validate());
    }

    [Fact]
    public void Serialization_IsDeterministicAcrossRunsAndFiles()
    {
        DonorLockManifest manifest = CreateSampleManifest();
        string firstJson = manifest.ToJson();
        string secondJson = DonorLockManifest.FromJson(firstJson).ToJson();
        Assert.Equal(firstJson, secondJson);

        string dir = Path.Combine(Path.GetTempPath(), $"donor-lock-{Guid.NewGuid():N}");
        try
        {
            string firstPath = Path.Combine(dir, "run1.json");
            string secondPath = Path.Combine(dir, "run2.json");
            manifest.Save(firstPath);
            manifest.Save(secondPath);

            byte[] firstBytes = File.ReadAllBytes(firstPath);
            byte[] secondBytes = File.ReadAllBytes(secondPath);
            Assert.Equal(firstBytes, secondBytes);
            Assert.Equal(firstJson, File.ReadAllText(secondPath));
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(-1)]
    public void UnknownSchemaVersion_IsRejectedWithNamedReason(int version)
    {
        string json = CreateSampleManifest().ToJson()
            .Replace("\"schema_version\": 1", $"\"schema_version\": {version}", StringComparison.Ordinal);

        DonorLockManifestException ex = Assert.Throws<DonorLockManifestException>(() => DonorLockManifest.FromJson(json));
        Assert.Equal(DonorLockValidationCodes.UnsupportedSchemaVersion, ex.Code);
        Assert.Contains("schema_version", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Validation_ReportsNamedReasonsForInvalidEntries()
    {
        var manifest = new DonorLockManifest
        {
            MapName = "development",
            Locks =
            [
                new DonorLockEntry { DonorTileX = 64, TargetTileY = -1 },
                new DonorLockEntry { ChunkMaskHex = PhaseChunkMask.None.ToHex() },
                new DonorLockEntry { Channels = 0 },
                new DonorLockEntry { ChunkMaskHex = new string('Z', 64) },
            ],
        };

        IReadOnlyList<DonorLockValidationIssue> issues = manifest.Validate();
        Assert.Equal(4, issues.Count);
        Assert.Equal(DonorLockValidationCodes.InvalidCoordinate, issues[0].Code);
        Assert.Equal(0, issues[0].EntryIndex);
        Assert.Equal(DonorLockValidationCodes.EmptyChunkMask, issues[1].Code);
        Assert.Equal(1, issues[1].EntryIndex);
        Assert.Equal(DonorLockValidationCodes.NoOpLock, issues[2].Code);
        Assert.Equal(2, issues[2].EntryIndex);
        Assert.Equal(DonorLockValidationCodes.InvalidChunkMaskHex, issues[3].Code);
        Assert.Equal(3, issues[3].EntryIndex);
    }

    [Theory]
    [InlineData(1024)]
    [InlineData(-1)]
    [InlineData(int.MinValue)]
    public void Validation_RejectsChannelsOutsideTenBitMask(int channels)
    {
        var manifest = new DonorLockManifest
        {
            MapName = "development",
            Locks = [new DonorLockEntry { Channels = channels }],
        };

        IReadOnlyList<DonorLockValidationIssue> issues = manifest.Validate();
        DonorLockValidationIssue issue = Assert.Single(issues);
        Assert.Equal(DonorLockValidationCodes.InvalidChannels, issue.Code);
        Assert.Equal(0, issue.EntryIndex);
    }

    [Fact]
    public void FromJson_MalformedJson_ReportsInvalidJson()
    {
        DonorLockManifestException ex = Assert.Throws<DonorLockManifestException>(
            () => DonorLockManifest.FromJson("{ not json"));
        Assert.Equal(DonorLockValidationCodes.InvalidJson, ex.Code);
    }
}
