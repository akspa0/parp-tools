using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class Pm4ChunkPositionProbeTests
{
    [Fact]
    public void ExportedChunkPositionsMatchRealAdt()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string pm4 = Path.Combine(dir, "development_14_50.pm4");
        string donor = Path.Combine(dir, "development_14_50.adt");
        if (!File.Exists(pm4) || !File.Exists(donor)) return;

        string work = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-position-test");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        new WowViewer.Core.IO.PM4Terrain.Pm4AdtTerrainExporter()
            .Export(pm4, work, "development", 14, 50, donor, null);

        var real = LkAdtReader.Read(File.ReadAllBytes(donor), null, null, 14, 50);
        var exported = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(work, "development_14_50.adt")), null, null, 14, 50);

        for (int i = 0; i < 256; i++)
        {
            Assert.InRange(exported.Chunks[i].PosX, real.Chunks[i].PosX - 0.01f, real.Chunks[i].PosX + 0.01f);
            Assert.InRange(exported.Chunks[i].PosY, real.Chunks[i].PosY - 0.01f, real.Chunks[i].PosY + 0.01f);
        }

        Directory.Delete(work, recursive: true);
    }

    [Fact]
    public void PrintChunkPositions()
    {
        string? root = FindRoot();
        if (root is null) return;
        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string real = Path.Combine(dir, "development_14_50.adt");
        string exported = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-output", "development_14_50.adt");
        if (!File.Exists(real) || !File.Exists(exported)) return;

        var a = LkAdtReader.Read(File.ReadAllBytes(real), null, null, 14, 50);
        var b = LkAdtReader.Read(File.ReadAllBytes(exported), null, null, 14, 50);
        for (int i = 0; i < 3; i++)
        {
            Console.WriteLine($"PROBE real[{i}] Pos=({a.Chunks[i].PosX:F1},{a.Chunks[i].PosY:F1},{a.Chunks[i].PosZ:F1}) Base={a.Chunks[i].BaseHeight:F1}");
            Console.WriteLine($"PROBE export[{i}] Pos=({b.Chunks[i].PosX:F1},{b.Chunks[i].PosY:F1},{b.Chunks[i].PosZ:F1}) Base={b.Chunks[i].BaseHeight:F1}");
        }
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
