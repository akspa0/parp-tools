using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 Amendment A2 PM4 → LK ADT/WDT/WDL folder regeneration tests.</summary>
public sealed class Pm4TerrainFolderExporterTests
{
    [Fact]
    public void ExportRegeneratesFolderWithPatchedAndInferredTiles()
    {
        string? root = FindRoot();
        if (root is null) return;

        string source = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        if (!Directory.Exists(source)) return;

        string work = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-test-output");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        var exporter = new Pm4TerrainFolderExporter();
        Pm4FolderExportResult result = exporter.Export(source, work, "development", source, null);

        Assert.True(result.TilesExported >= 4);
        Assert.True(result.TilesPatched >= 2);
        Assert.True(result.TilesInferred >= 1);
        Assert.True(File.Exists(result.WdtPath));
        Assert.True(File.Exists(result.WdlPath));
        Assert.True(File.Exists(result.ManifestPath));

        foreach (string adt in Directory.EnumerateFiles(work, "development_*.adt"))
        {
            var data = LkAdtReader.Read(File.ReadAllBytes(adt), null, null, 0, 0);
            Assert.Equal(256, data.Chunks.Count);
            Assert.All(data.Chunks, c => Assert.Equal(145, c.Heights.Length));
        }

        Directory.Delete(work, recursive: true);
    }

    private static string? FindRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx"))) return current.FullName;
            current = current.Parent;
        }
        return null;
    }
}
