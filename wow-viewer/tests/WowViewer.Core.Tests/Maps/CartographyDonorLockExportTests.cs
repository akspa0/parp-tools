using System.Text.Json;
using System.Text.Json.Serialization;
using WoWViewer;
using WowViewer.Core.Maps;
using Xunit;

namespace WowViewer.Core.Tests.Maps;

/// <summary>
/// Spec 328 T006: the viewer's "Export Locked Donors" service filters to locked, included
/// placements on enabled layers, preserves channel/mask/transform fidelity and layer order,
/// handles empty projects, and produces byte-identical output across two runs.
/// </summary>
public sealed class CartographyDonorLockExportTests
{
    private static string CreateTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"donor-lock-export-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    /// <summary>
    /// Writes a layer project with explicit defaults: PhaseLayerProjectFile.Save uses
    /// WhenWritingDefault, which omits Enabled=false so a disabled layer would reload as enabled.
    /// </summary>
    private static void SaveProjectWithExplicitDefaults(string path, PhaseLayerProjectFile project)
    {
        File.WriteAllText(path, JsonSerializer.Serialize(project, new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        }));
    }

    private static PhaseLayerProjectFile CreateProject()
    {
        var disabled = new PhaseLayerSettings
        {
            MapName = "DisabledDonor",
            Enabled = false,
            Channels = PhaseDataChannel.All,
        };
        disabled.TilePlacements.Add(new PhaseTilePlacement(1, 1, 20, 20, Locked: true));

        var first = new PhaseLayerSettings
        {
            MapName = "Azeroth",
            Enabled = true,
            Channels = PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers | PhaseDataChannel.Liquid,
            TileOffsetX = 3,
            TileOffsetY = -4,
            RotationDegrees = 90f,
            MirrorHorizontal = true,
            MirrorVertical = false,
            UsePlacedTilesOnly = true,
            ZOffset = 10f,
            ZScale = 2f,
            GroupTransform = new DonorGroupTransform(17.5f, 2f, -1f, 32.5f, 32.5f),
        };
        PhaseChunkMask mask = PhaseChunkMask.All.With(0, 0, false).With(7, 8, false);
        first.TilePlacements.Add(new PhaseTilePlacement(12, 34, 40, 16, Locked: true, Included: true,
            ZOffset: 5f, ZScale: 1.5f, ChunkMask: mask));
        first.TilePlacements.Add(new PhaseTilePlacement(13, 34, 41, 16, Locked: false, Included: true));
        first.TilePlacements.Add(new PhaseTilePlacement(14, 34, 42, 16, Locked: true, Included: false));

        var second = new PhaseLayerSettings
        {
            MapName = "Northrend",
            Enabled = true,
            Channels = PhaseDataChannel.Objects,
            UsePlacedTilesOnly = false,
        };
        second.TilePlacements.Add(new PhaseTilePlacement(2, 3, 4, 5, Locked: true, Included: true));

        return PhaseLayerProjectFile.FromLayers("development", [disabled, first, second], PhaseDataChannel.All);
    }

    [Fact]
    public void BuildManifest_ExportsOnlyLockedIncludedPlacementsOnEnabledLayers()
    {
        DonorLockManifest manifest = CartographyDonorLockExportService.BuildManifest(CreateProject());

        Assert.Equal(DonorLockManifest.CurrentSchemaVersion, manifest.SchemaVersion);
        Assert.Equal("development", manifest.MapName);
        Assert.Equal(2, manifest.Locks.Count);
        Assert.All(manifest.Locks, static entry =>
        {
            Assert.True(entry.Locked);
            Assert.True(entry.Included);
        });
        Assert.Equal([1, 2], manifest.Locks.Select(static e => e.LayerIndex).ToArray());
        Assert.Equal(["Azeroth", "Northrend"], manifest.Locks.Select(static e => e.LayerName).ToArray());
        Assert.Empty(manifest.Validate());
    }

    [Fact]
    public void BuildManifest_PreservesChannelsMaskTransformsAndLayerOrder()
    {
        DonorLockManifest manifest = CartographyDonorLockExportService.BuildManifest(CreateProject());
        DonorLockEntry entry = manifest.Locks[0];

        Assert.Equal((12, 34, 40, 16), (entry.DonorTileX, entry.DonorTileY, entry.TargetTileX, entry.TargetTileY));
        Assert.Equal(
            PhaseDataChannel.Heightmap | PhaseDataChannel.TextureLayers | PhaseDataChannel.Liquid,
            entry.ChannelFlags);
        Assert.Equal(PhaseChunkMask.All.With(0, 0, false).With(7, 8, false).ToHex(), entry.ChunkMaskHex);
        Assert.Equal(254, entry.ParsedChunkMask!.Value.IncludedCount);
        // z' = z * (layerScale * tileScale) + (layerOffset * tileScale + tileOffset)
        Assert.Equal(20f, entry.ZOffset);
        Assert.Equal(3f, entry.ZScale);
        Assert.Equal(90f, entry.RotationDegrees);
        Assert.True(entry.MirrorHorizontal);
        Assert.False(entry.MirrorVertical);
        Assert.Equal((3, -4), (entry.TileOffsetX, entry.TileOffsetY));
        Assert.True(entry.UsePlacedTilesOnly);
        Assert.Equal(new DonorGroupTransform(17.5f, 2f, -1f, 32.5f, 32.5f), entry.GroupTransform);

        DonorLockEntry second = manifest.Locks[1];
        Assert.Null(second.ChunkMaskHex);
        Assert.Null(second.GroupTransform);
        Assert.Equal(PhaseDataChannel.Objects, second.ChannelFlags);
        Assert.False(second.UsePlacedTilesOnly);
        Assert.Equal(1f, second.ZScale);
    }

    [Fact]
    public void Export_EmptyProject_WritesValidEmptyLockSet()
    {
        string dir = CreateTempDir();
        try
        {
            string projectPath = Path.Combine(dir, "development.layers.json");
            PhaseLayerProjectFile.FromLayers("development", [], PhaseDataChannel.All).Save(projectPath);
            string outputPath = Path.Combine(dir, "empty.donor-locks.json");

            CartographyDonorLockExportResult result =
                CartographyDonorLockExportService.Export("development", projectPath, outputPath);

            Assert.True(result.Success);
            Assert.Equal(0, result.LockCount);
            Assert.Contains("empty lock set", result.StatusMessage, StringComparison.Ordinal);
            DonorLockManifest loaded = DonorLockManifest.Load(outputPath);
            Assert.Equal(1, loaded.SchemaVersion);
            Assert.Equal("development", loaded.MapName);
            Assert.Empty(loaded.Locks);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Export_LiveLayerReconciliation_ExcludesDisabledLayerAndExcludedPlacement()
    {
        string dir = CreateTempDir();
        try
        {
            PhaseLayerProjectFile project = CreateProject();
            string projectPath = Path.Combine(dir, "development.layers.json");
            project.Save(projectPath); // PhaseLayerProjectFile.Save omits Enabled=false.

            CartographyDonorLockExportResult result = CartographyDonorLockExportService.Export(
                "development", projectPath, Path.Combine(dir, "out.json"),
                liveLayers: project.ToLayers());

            Assert.True(result.Success);
            Assert.Equal(2, result.LockCount);
            DonorLockManifest loaded = DonorLockManifest.Load(result.OutputPath!);
            Assert.Equal([1, 2], loaded.Locks.Select(static e => e.LayerIndex).ToArray());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Export_TwoRuns_AreByteIdentical()
    {
        string dir = CreateTempDir();
        try
        {
            string projectPath = Path.Combine(dir, "development.layers.json");
            SaveProjectWithExplicitDefaults(projectPath, CreateProject());
            string firstPath = Path.Combine(dir, "run1.donor-locks.json");
            string secondPath = Path.Combine(dir, "run2.donor-locks.json");

            CartographyDonorLockExportResult first =
                CartographyDonorLockExportService.Export("development", projectPath, firstPath);
            CartographyDonorLockExportResult second =
                CartographyDonorLockExportService.Export("development", projectPath, secondPath);

            Assert.True(first.Success);
            Assert.True(second.Success);
            Assert.Equal(2, first.LockCount);
            Assert.Equal(first.LockCount, second.LockCount);
            Assert.Equal(File.ReadAllBytes(firstPath), File.ReadAllBytes(secondPath));
            Assert.Equal(DonorLockManifest.Load(firstPath).ToJson(), DonorLockManifest.Load(secondPath).ToJson());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Export_MissingSavedProject_ReportsFailure()
    {
        string dir = CreateTempDir();
        try
        {
            CartographyDonorLockExportResult result = CartographyDonorLockExportService.Export(
                "development", Path.Combine(dir, "missing.layers.json"), Path.Combine(dir, "out.json"));

            Assert.False(result.Success);
            Assert.Null(result.OutputPath);
            Assert.Contains("Save the layer project", result.StatusMessage, StringComparison.Ordinal);
            Assert.False(File.Exists(Path.Combine(dir, "out.json")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
