using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class Pm4WorldEdgeProbeTests
{
    [Fact]
    public void ProbeWorldEdgePositions()
    {
        string? root = FindRoot();
        if (root is null) return;
        string folder = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-output");

        foreach (string label in new[] { "42_49", "33_38", "14_50" })
        {
            string path = Path.Combine(folder, $"development_{label}.adt");
            if (!File.Exists(path)) continue;
            var data = LkAdtReader.Read(File.ReadAllBytes(path), null, null, 0, 0);

            double maxGap = 0;
            for (int cy = 0; cy < 16; cy++)
            {
                for (int cx = 0; cx < 15; cx++)
                {
                    var a = data.Chunks[(cy * 16) + cx];
                    var b = data.Chunks[(cy * 16) + cx + 1];
                    for (int row = 0; row < 9; row++)
                    {
                        // World X = PosX + row*4.1667, World Y = PosY + col*4.1667
                        // cx-adjacent chunks differ in PosY; shared edge is col 8 vs col 0.
                        float ax = a.PosX + (row * 4.1666667f);
                        float ay = a.PosY + (8 * 4.1666667f);
                        float az = a.BaseHeight + a.Heights[(row * 9) + 8];
                        float bx = b.PosX + (row * 4.1666667f);
                        float by = b.PosY;
                        float bz = b.BaseHeight + b.Heights[row * 9];
                        float gap = MathF.Sqrt(((ax - bx) * (ax - bx)) + ((ay - by) * (ay - by)) + ((az - bz) * (az - bz)));
                        maxGap = Math.Max(maxGap, gap);
                    }
                }
            }
            Console.WriteLine($"PROBE {label} maxWorldEdgeGap={maxGap:F4}");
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
