using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

public sealed class Pm4AllEdgeProbeTests
{
    [Fact]
    public void ProbeWdlAndAllEdges()
    {
        string? root = FindRoot();
        if (root is null) return;
        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string wdlPath = Path.Combine(dir, "development.wdl");
        if (!File.Exists(wdlPath)) return;

        var summary = WdlSummaryReader.Read(wdlPath);
        foreach (var (label, x, y) in new[] { ("42_49", 42, 49), ("33_38", 33, 38), ("14_50", 14, 50) })
        {
            bool fileOrder = summary.TryGetTile(x, y, out _);
            bool viewerOrder = summary.TryGetTile(y, x, out _);
            Console.WriteLine($"PROBE {label} WDL fileOrder={fileOrder} viewerOrder={viewerOrder}");
        }

        string folder = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-output");
        foreach (string label in new[] { "42_49", "33_38" })
        {
            string path = Path.Combine(folder, $"development_{label}.adt");
            if (!File.Exists(path)) continue;
            var data = LkAdtReader.Read(File.ReadAllBytes(path), null, null, 0, 0);

            double maxH = 0, maxV = 0;
            for (int cy = 0; cy < 16; cy++)
            {
                for (int cx = 0; cx < 16; cx++)
                {
                    var c = data.Chunks[(cy * 16) + cx];
                    if (cx < 15)
                    {
                        // cx-adjacent chunks differ in PosY; shared edge is the outer-grid ROW.
                        var r = data.Chunks[(cy * 16) + cx + 1];
                        for (int col = 0; col < 9; col++)
                            maxH = Math.Max(maxH, MathF.Abs((c.BaseHeight + c.Heights[(8 * 9) + col]) - (r.BaseHeight + r.Heights[col])));
                    }
                    if (cy < 15)
                    {
                        // cy-adjacent chunks differ in PosX; shared edge is the outer-grid COLUMN.
                        var b = data.Chunks[((cy + 1) * 16) + cx];
                        for (int row = 0; row < 9; row++)
                            maxV = Math.Max(maxV, MathF.Abs((c.BaseHeight + c.Heights[(row * 9) + 8]) - (b.BaseHeight + b.Heights[row * 9])));
                    }
                }
            }
            Console.WriteLine($"PROBE {label} maxHorizontalSeam={maxH:F4} maxVerticalSeam={maxV:F4}");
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
