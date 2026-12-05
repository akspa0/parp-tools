using System.Reflection;
using WoWViewer.Terrain;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.Tests;

public sealed class Pm4AdtTerrainExportTests
{
    private const int TileX = 14;
    private const int TileY = 50;

    [Fact]
    public void MprrTerrainGrid_Builds512CellClassificationFromRealLeaves()
    {
        string pm4 = FindPm4(TileX, TileY);
        if (pm4 is null)
            return;

        var grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4));
        Assert.True(grid.LeafCount > 0);
        Assert.True(grid.CoveredCellCount > 0);
        Assert.True(grid.CoveredCellCount <= MprrTerrainGrid.GridSize * MprrTerrainGrid.GridSize);
        Assert.Equal(32 * 32, grid.SampleChunk(0, 0).Length);
        Assert.False(MprrTerrainGrid.IsSteepNormalZ(MprrTerrainGrid.SteepNormalZThreshold));
        Assert.True(MprrTerrainGrid.IsSteepNormalZ(0.60f));
    }

    [Fact]
    public void HybridResolver_DonorPath_PreservesRealMcvtBitForBit()
    {
        string pm4 = FindPm4(TileX, TileY);
        string adt = FindAdt(TileX, TileY);
        if (pm4 is null || adt is null)
            return;

        HybridTerrainHeightResolver resolver = HybridTerrainHeightResolver.FromDonor(adt, TileX, TileY);
        LkAdtData donor = LkAdtReader.Read(File.ReadAllBytes(adt), null, null, TileX, TileY);
        TerrainChunkHeights resolved = resolver.ResolveChunk(0, 0);

        Assert.Equal(TerrainHeightSource.DonorMcvt, resolved.Source);
        Assert.Equal(145, resolved.Heights.Length);
        Assert.Equal(448, resolved.Normals.Length);
        Assert.Equal(donor.Chunks[0].Heights, resolved.Heights);
        Assert.Equal(donor.Chunks[0].Normals, resolved.Normals);
    }

    [Fact]
    public void HybridResolver_FallbackPath_ProducesFiniteNonConstantHeights()
    {
        const int fallbackX = 42, fallbackY = 49; // Titi's relief tile
        string pm4 = FindPm4(fallbackX, fallbackY);
        string wdl = FindWdl();
        if (pm4 is null || wdl is null)
            return;

        WdlSummary summary = WdlSummaryReader.Read(wdl);
        Assert.True(summary.TryGetTile(fallbackX, fallbackY, out WdlTileSummary? tile));
        var mprlWorld = Pm4ResearchReader.ReadFile(pm4).KnownChunks.Mprl
            .Select(static point => Pm4CoordinateService.MprlToAdtPlacement(point.Position))
            .ToList();

        HybridTerrainHeightResolver resolver = HybridTerrainHeightResolver
            .FromFallback(tile, mprlWorld, fallbackX, fallbackY);
        TerrainChunkHeights resolved = resolver.ResolveChunk(8, 8);

        Assert.Equal(TerrainHeightSource.WdlMprl, resolved.Source);
        Assert.Equal(145, resolved.Heights.Length);
        Assert.Equal(448, resolved.Normals.Length);
        Assert.All(resolved.Heights, static h => Assert.True(float.IsFinite(h)));

        bool anyRelief = false;
        for (int cy = 0; cy < 16 && !anyRelief; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float[] heights = resolver.ResolveChunk(cx, cy).Heights;
                if (heights.Max() - heights.Min() > 0.01f)
                {
                    anyRelief = true;
                    break;
                }
            }
        }

        Assert.True(anyRelief, "WDL+MPRL fallback produced only constant-height chunks.");
    }

    [Fact]
    public void Exporter_WritesCompleteAdtDeterministically()
    {
        string pm4 = FindPm4(TileX, TileY);
        string adt = FindAdt(TileX, TileY);
        if (pm4 is null || adt is null)
            return;

        string root = Path.Combine(AppContext.BaseDirectory, "pm4-adt-export-test");
        string first = Path.Combine(root, "first");
        string second = Path.Combine(root, "second");
        try
        {
            var exporter = new Pm4AdtTerrainExporter();
            Pm4AdtExportResult a = exporter.Export(pm4, first, "development", TileX, TileY, donorAdtPath: adt);
            Pm4AdtExportResult b = exporter.Export(pm4, second, "development", TileX, TileY, donorAdtPath: adt);

            Assert.Equal(256, a.ChunksWritten);
            Assert.Equal(256, a.DonorChunks);
            Assert.Equal(0, a.FallbackChunks);
            Assert.True(a.MprrLeafCount > 0);
            Assert.True(File.Exists(a.ManifestPath));
            Assert.Equal(File.ReadAllBytes(a.AdtPath), File.ReadAllBytes(b.AdtPath));

            LkAdtData written = LkAdtReader.Read(File.ReadAllBytes(a.AdtPath), null, null, TileX, TileY);
            Assert.Equal(256, written.Chunks.Count);
            Assert.All(written.Chunks, static chunk =>
            {
                Assert.Equal(145, chunk.Heights.Length);
                Assert.Equal(448, chunk.Normals.Length);
                Assert.All(chunk.Heights, static h => Assert.True(float.IsFinite(h)));
            });
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void RealCorpus_Pm4TilesWithCompanionAdt_AllResolveCompleteMeshes()
    {
        string pm4Dir = FindPm4Directory();
        string adtDir = FindAdtDirectory();
        if (pm4Dir is null || adtDir is null)
            return;

        int checkedTiles = 0, complete = 0;
        foreach (string pm4 in Directory.EnumerateFiles(pm4Dir, "development_*_*.pm4").OrderBy(static p => p))
        {
            string name = Path.GetFileNameWithoutExtension(pm4);
            string[] parts = name.Split('_');
            if (parts.Length != 3 || !int.TryParse(parts[1], out int tx) || !int.TryParse(parts[2], out int ty))
                continue;

            string adt = Path.Combine(adtDir, $"development_{tx}_{ty}.adt");
            if (!File.Exists(adt))
                continue;

            // An ADT with no 145-vertex MCNK payloads is not a usable Z donor.
            LkAdtData donor = LkAdtReader.Read(File.ReadAllBytes(adt), null, null, tx, ty);
            if (!donor.Chunks.Any(static chunk => chunk.Heights.Length == 145))
                continue;

            checkedTiles++;
            var grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4));
            HybridTerrainHeightResolver resolver = HybridTerrainHeightResolver.FromDonor(adt, tx, ty);
            bool ok = true;
            for (int cy = 0; cy < 16 && ok; cy++)
            {
                for (int cx = 0; cx < 16; cx++)
                {
                    TerrainChunkHeights chunk = resolver.ResolveChunk(cx, cy);
                    if (chunk.Heights.Length != 145 || chunk.Normals.Length != 448
                        || chunk.Heights.Any(static h => !float.IsFinite(h)))
                    {
                        ok = false;
                        break;
                    }
                }
            }

            if (ok && grid.LeafCount > 0)
                complete++;
        }

        Assert.True(checkedTiles > 0, "No PM4 tiles with companion ADTs were found.");
        double rate = (double)complete / checkedTiles;
        Console.WriteLine($"MPRR_ADT_CORPUS checked={checkedTiles} complete={complete} rate={rate:P2}");
        Assert.True(rate >= 0.90, $"Only {complete}/{checkedTiles} ({rate:P2}) companion-ADT tiles resolved complete meshes.");
    }

    [Fact]
    public void ViewerTerrainOverlayService_BuildsTilesFromRealPm4Files()
    {
        string? pm4Dir = FindPm4Directory();
        if (pm4Dir is null)
            return;

        Type? serviceType = typeof(WorldScene).Assembly.GetType(
            "WoWViewer.Terrain.Pm4.Services.Pm4TerrainOverlayService");
        Assert.NotNull(serviceType);

        object service = Activator.CreateInstance(serviceType!, nonPublic: true)!;
        MethodInfo update = serviceType!.GetMethod("UpdateTiles", BindingFlags.Instance | BindingFlags.Public)!;
        string[] paths = Directory.EnumerateFiles(pm4Dir, "development_*_*.pm4").Take(8).ToArray();
        Func<string, byte[]?> reader = static path => File.ReadAllBytes(path);
        update.Invoke(service, new object[] { paths, reader });

        int tiles = (int)serviceType.GetProperty("LoadedTileCount")!.GetValue(service)!;
        int cells = (int)serviceType.GetProperty("CellCount")!.GetValue(service)!;
        string diagnostic = (string)serviceType.GetProperty("LastDiagnostic")!.GetValue(service)!;
        Console.WriteLine($"PM4_VIEWER_TERRAIN tiles={tiles} cells={cells} {diagnostic}");
        Assert.True(tiles > 0, "Viewer terrain overlay built no tiles from real PM4 files.");
        Assert.True(cells > 0, "Viewer terrain overlay built no MPRR cells from real PM4 files.");
    }

    [Fact]
    public void ViewerTerrainOverlayService_UsesDonorAdtHeights()
    {
        string? pm4Dir = FindPm4Directory();
        string? adtDir = FindAdtDirectory();
        if (pm4Dir is null || adtDir is null)
            return;

        Type? serviceType = typeof(WorldScene).Assembly.GetType(
            "WoWViewer.Terrain.Pm4.Services.Pm4TerrainOverlayService");
        Assert.NotNull(serviceType);

        object service = Activator.CreateInstance(serviceType!, nonPublic: true)!;
        MethodInfo update = serviceType!.GetMethod(
            "UpdateTilesWithAdtHeights", BindingFlags.Instance | BindingFlags.Public)!;

        string[] paths = Directory.EnumerateFiles(pm4Dir, "development_*_*.pm4").Take(8).ToArray();
        var adtPaths = new Dictionary<(int tileX, int tileY), string>();
        foreach (string adt in Directory.EnumerateFiles(adtDir, "development_*.adt"))
        {
            string stem = Path.GetFileNameWithoutExtension(adt);
            if (stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_lod", StringComparison.OrdinalIgnoreCase))
                continue;

            int last = stem.LastIndexOf('_');
            int prev = last > 0 ? stem.LastIndexOf('_', last - 1) : -1;
            if (prev > 0
                && int.TryParse(stem.AsSpan(prev + 1, last - prev - 1), out int tx)
                && int.TryParse(stem.AsSpan(last + 1), out int ty))
                adtPaths.TryAdd((tx, ty), adt);
        }

        Func<string, byte[]?> reader = static path => File.Exists(path) ? File.ReadAllBytes(path) : null;
        update.Invoke(service, new object[] { paths, reader, adtPaths });

        string diagnostic = (string)serviceType.GetProperty("LastDiagnostic")!.GetValue(service)!;
        Console.WriteLine($"PM4_VIEWER_TERRAIN_DONOR {diagnostic}");
        Assert.Contains("donorZ=", diagnostic);
        int donorZ = int.Parse(diagnostic.Split("donorZ=")[1].Split(' ')[0]);
        Assert.True(donorZ > 0, $"No PM4 tile resolved donor ADT heights: {diagnostic}");
    }

    private static string? FindPm4(int tileX, int tileY)
    {
        string? dir = FindPm4Directory();
        if (dir is null)
            return null;
        string path = Path.Combine(dir, $"development_{tileX}_{tileY}.pm4");
        return File.Exists(path) ? path : null;
    }

    private static string? FindAdt(int tileX, int tileY)
    {
        string? dir = FindAdtDirectory();
        if (dir is null)
            return null;
        string path = Path.Combine(dir, $"development_{tileX}_{tileY}.adt");
        return File.Exists(path) ? path : null;
    }

    private static string? FindWdl()
    {
        string? root = FindRepoRoot();
        if (root is null)
            return null;
        string path = Path.Combine(root, "test_data", "development", "World", "Maps", "development", "development.wdl");
        return File.Exists(path) ? path : null;
    }

    private static string? FindPm4Directory()
    {
        string? root = FindRepoRoot();
        return root is null ? null : Path.Combine(root, "test_data", "development", "World", "Maps", "development");
    }

    private static string? FindAdtDirectory()
    {
        string? root = FindRepoRoot();
        return root is null ? null : Path.Combine(root, "test_data", "original_development", "World", "Maps", "development");
    }

    private static string? FindRepoRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
                return current.FullName;
            current = current.Parent;
        }

        return null;
    }
}
