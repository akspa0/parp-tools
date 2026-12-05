using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Regression guard for the 2026-12-05 WL* alignment fixes: raw WL* X/Y are already viewer-ordered
/// renderer coordinates. Neither subtracting MapOrigin nor swapping axes is valid — both push
/// bodies off-map or onto the transposed tile (e.g. 16_18 rendered as 18_16).
/// </summary>
public sealed class WlWorldAlignmentRegressionTests
{
    [Fact]
    public void AlignedVerticesStayInsideRendererRangeOnRealFixtures()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "original_development", "World", "Maps", "development");
        if (!Directory.Exists(dir)) return;

        int checkedBlocks = 0;
        foreach (string path in Directory.EnumerateFiles(dir, "*.wl*")
            .Where(p => p.EndsWith(".wlw", StringComparison.OrdinalIgnoreCase)
                     || p.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase)
                     || p.EndsWith(".wll", StringComparison.OrdinalIgnoreCase))
            .Take(12))
        {
            WlFileDocument doc = WlFileReader.Read(path);
            foreach (WlBlockRecord block in doc.Blocks)
            {
                foreach (Vector3 raw in block.Vertices)
                {
                    if (!float.IsFinite(raw.X) || !float.IsFinite(raw.Y))
                        continue;

                    Vector3 world = WlDisplayProcessor.ToWorld(raw, WlCoordinateMode.WowWorldAligned);
                    Assert.InRange(world.X, -WlDisplayProcessor.MapOrigin, WlDisplayProcessor.MapOrigin);
                    Assert.InRange(world.Y, -WlDisplayProcessor.MapOrigin, WlDisplayProcessor.MapOrigin);
                    Assert.Equal(raw.Z, world.Z, 4);
                    checkedBlocks++;
                }
            }
        }

        Assert.True(checkedBlocks > 0, "No real WL* vertices were checked.");
    }

    [Fact]
    public void AlignedWorldTileMatchesLoaderBinTile()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "original_development", "World", "Maps", "development");
        string path = Path.Combine(dir, "Clayton Test.wlw");
        if (!File.Exists(path)) return;

        WlFileDocument doc = WlFileReader.Read(path);
        Assert.NotEmpty(doc.Blocks);

        Vector3 raw = doc.Blocks[0].Vertices[0];
        Vector3 world = WlDisplayProcessor.ToWorld(raw, WlCoordinateMode.WowWorldAligned);

        // Loader bins from raw centre in viewer order: tile X from raw X, tile Y from raw Y.
        int loaderX = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - raw.X) / 533.33333f);
        int loaderY = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - raw.Y) / 533.33333f);

        // Renderer tile from the transformed vertex uses the same convention.
        int worldX = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - world.X) / 533.33333f);
        int worldY = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - world.Y) / 533.33333f);

        Assert.Equal(loaderX, worldX);
        Assert.Equal(loaderY, worldY);
        // development_62_1.adt is the liquid tile; its viewer coordinates are (1, 62).
        Assert.Equal((1, 62), (loaderX, loaderY));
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
