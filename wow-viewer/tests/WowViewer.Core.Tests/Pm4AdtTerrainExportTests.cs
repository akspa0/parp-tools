using System.Collections;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Reflection;
using WoWViewer.DataSources;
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
    public async Task ViewerTerrainOverlay_LoadsTerrainOnlyTileAndReturnsAfterCameraMoves()
    {
        string? terrainOnly = FindPm4(13, 28);
        string? otherTile = FindPm4(42, 49);
        string? wdl = FindWdl();
        if (terrainOnly is null || otherTile is null || wdl is null)
            return;

        Pm4ResearchDocument pm4 = Pm4ResearchReader.ReadFile(terrainOnly);
        Assert.Empty(pm4.KnownChunks.Msvt);
        Assert.Empty(pm4.KnownChunks.Msur);
        const string first = @"World\Maps\development\development_13_28.pm4";
        const string second = @"World\Maps\development\development_42_49.pm4";
        const string foreign = @"World\Maps\Other\Other_13_28.pm4";
        using var source = new TerrainFixtureSource(new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            [foreign] = otherTile,
            [first] = terrainOnly,
            [second] = otherTile,
            [@"World\Maps\development\development.wdl"] = wdl
        });
        using IDisposable service = CreateTerrainService();

        Assert.Empty(UpdateTerrain(service, source, 28, 13, master: false, terrain: true));
        Assert.Empty(UpdateTerrain(service, source, 28, 13, master: true, terrain: false));
        Assert.Equal(0, source.FileListCalls);
        Assert.Empty(source.ReadCounts);

        object firstMesh = await WaitForTerrain(service, source, 28, 13);
        Vector3[] vertices = MeshProperty<Vector3[]>(firstMesh, "Vertices");
        ushort[] indices = MeshProperty<ushort[]>(firstMesh, "Indices");
        byte[] classes = MeshProperty<byte[]>(firstMesh, "Classification");
        Assert.Equal(1024 * 3, indices.Length);
        Assert.InRange(vertices.Max(static v => v.X), 2133.32f, 2133.35f);
        Assert.InRange(vertices.Min(static v => v.X), 1599.98f, 1600.02f);
        Assert.InRange(vertices.Max(static v => v.Y), 10133.31f, 10133.36f);
        Assert.All(vertices, static v => Assert.True(float.IsFinite(v.Z)));
        Assert.Equal(512 * 512, classes.Length);
        Assert.Contains(classes, static value => value != 0);
        Assert.Equal(1, source.ReadCounts.GetValueOrDefault(first));
        Assert.Empty(UpdateTerrain(service, source, 28, 13, master: true, terrain: false));
        Assert.Same(firstMesh, Assert.Single(UpdateTerrain(service, source, 28, 13)));

        Assert.Empty(UpdateTerrain(service, source, 49, 42));
        object fallbackMesh = await WaitForTerrain(service, source, 49, 42);
        Vector3[] fallback = MeshProperty<Vector3[]>(fallbackMesh, "Vertices");
        Assert.True(fallback.Max(static v => v.Z) - fallback.Min(static v => v.Z) > 1f);
        Assert.Empty(UpdateTerrain(service, source, 28, 13));
        await WaitForTerrain(service, source, 28, 13);
        Assert.Equal(2, source.ReadCounts.GetValueOrDefault(first));
        Assert.Equal(1, source.ReadCounts.GetValueOrDefault(second));
        Assert.Equal(1, source.FileListCalls);
        Assert.False(source.ReadCounts.ContainsKey(foreign));

        Console.WriteLine($"PM4_TERRAIN_ONLY tile=28,13 msvt={pm4.KnownChunks.Msvt.Count} "
            + $"triangles={indices.Length / 3} classes={classes.Length} z={vertices.Min(v => v.Z):F2}..{vertices.Max(v => v.Z):F2} "
            + $"tileReads={source.ReadCounts[first]} catalogScans={source.FileListCalls}");
        Console.WriteLine($"PM4_TERRAIN_WDL tile=49,42 z={fallback.Min(v => v.Z):F2}..{fallback.Max(v => v.Z):F2}");

        MethodInfo register = service.GetType().GetMethod("RegisterLooseTile", BindingFlags.Instance | BindingFlags.NonPublic)!;
        Assert.True((bool)register.Invoke(service, [terrainOnly, pm4])!);
        await WaitForTerrain(service, null, 28, 13);
        Assert.Equal(2, source.ReadCounts.GetValueOrDefault(first));
        Console.WriteLine("PM4_TERRAIN_LOOSE terrain-only mesh built without a world data source");
    }

    [Fact]
    public async Task ViewerTerrainOverlay_MatchesRealAdtSurfaceAndFullMprrClassification()
    {
        string? pm4 = FindPm4(14, 50);
        string? adt = FindAdt(14, 50);
        string? adtDirectory = FindAdtDirectory();
        if (pm4 is null || adt is null || adtDirectory is null)
            return;

        const string donorPath = @"World\Maps\development\development_14_50.adt";
        const string transposedAdt = @"World\Maps\development\development_50_14.adt";
        using var source = new TerrainFixtureSource(new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            [@"World\Maps\development\development_14_50.pm4"] = pm4,
            [donorPath] = adt,
            [transposedAdt] = Path.Combine(adtDirectory, "development_50_14.adt")
        });
        using IDisposable service = CreateTerrainService();
        object mesh = await WaitForTerrain(service, source, 50, 14);
        Assert.Equal(1, source.ReadCounts.GetValueOrDefault(donorPath));
        Assert.False(source.ReadCounts.ContainsKey(transposedAdt));

        var adapter = new StandardTerrainAdapter(
            File.ReadAllBytes(Path.Combine(adtDirectory, "development.wdt")), "development", source);
        var chunks = adapter.LoadTileWithPlacements(50, 14).Chunks
            .OrderBy(static chunk => chunk.ChunkY)
            .ThenBy(static chunk => chunk.ChunkX)
            .ToArray();
        var vertices = MeshProperty<Vector3[]>(mesh, "Vertices");
        ushort[] indices = MeshProperty<ushort[]>(mesh, "Indices");
        Assert.Equal(256, chunks.Length);
        Assert.Equal(chunks.Length * 145, vertices.Length);
        Assert.Equal(chunks.Length * 256 * 3, indices.Length);
        Assert.InRange(vertices.Max(static v => v.X), -9600.02f, -9599.98f);
        Assert.InRange(vertices.Max(static v => v.Y), 9599.98f, 9600.02f);
        for (int i = 0; i < chunks.Length; i++)
        {
            var chunk = chunks[i];
            int offset = i * 145;
            Assert.Equal(chunk.WorldPosition.X, vertices[offset].X);
            Assert.Equal(chunk.WorldPosition.Y, vertices[offset].Y);
            Assert.InRange(chunk.WorldPosition.X - vertices[offset + 9].X, 2.08f, 2.09f);
            Assert.InRange(chunk.WorldPosition.Y - vertices[offset + 9].Y, 2.08f, 2.09f);
            for (int sample = 0; sample < chunk.Heights.Length; sample++)
                Assert.Equal(chunk.Heights[sample], vertices[offset + sample].Z);
        }

        MprrTerrainGrid grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4));
        byte[] classes = MeshProperty<byte[]>(mesh, "Classification");
        Assert.Equal(512 * 512, classes.Length);
        for (int y = 0; y < 512; y++)
        {
            for (int x = 0; x < 512; x++)
            {
                MprrTerrainCell cell = grid[x, y];
                // Matches Pm4SemanticLabels.BuildMprrTerrainClassification: a cell owned by a leaf
                // maps its leaf type via ToTerrainShaderClass (0x03->1, 0x05->2, 0x09->3, 0x11->4,
                // 0x19->5, 0x29->6); otherwise (or when the leaf type is unknown) it falls back to
                // the cell flags (HasLiquid->3, IsSteep->2, IsObjectCovered->4, IsWalkable->1, else 0).
                MprrLeaf? leaf = grid.LeafAt(x, y);
                int expected = leaf is null ? 0 : leaf.Type switch
                {
                    0x03 => 1,
                    0x05 => 2,
                    0x09 => 3,
                    0x11 => 4,
                    0x19 => 5,
                    0x29 => 6,
                    _ => 0
                };
                if (expected == 0)
                    expected = cell.HasLiquid ? 3 : cell.IsSteep ? 2 : cell.IsObjectCovered ? 4 : cell.IsWalkable ? 1 : 0;
                Assert.Equal(expected, classes[y * 512 + x]);
            }
        }

        Console.WriteLine($"PM4_TERRAIN_ADT tile=50,14 adt=14_50 vertices={vertices.Length} triangles={indices.Length / 3} "
            + $"classes={classes.Length} z={vertices.Min(v => v.Z):F2}..{vertices.Max(v => v.Z):F2}");
    }

    private static IDisposable CreateTerrainService()
    {
        Type type = typeof(WorldScene).Assembly.GetType(
            "WoWViewer.Terrain.Pm4.Services.Pm4TerrainOverlayService", throwOnError: true)!;
        return (IDisposable)Activator.CreateInstance(type, nonPublic: true)!;
    }

    private static object[] UpdateTerrain(
        IDisposable service, IDataSource? source, int tileX, int tileY, bool master = true, bool terrain = true)
    {
        var camera = new Vector3(17066.666f - (tileX + 0.5f) * 533.33333f,
            17066.666f - (tileY + 0.5f) * 533.33333f, 200f);
        MethodInfo update = service.GetType().GetMethod("Update", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var meshes = (IEnumerable)update.Invoke(service, [source, "development", camera, master, terrain])!;
        return meshes.Cast<object>().ToArray();
    }

    private static async Task<object> WaitForTerrain(IDisposable service, IDataSource? source, int tileX, int tileY)
    {
        Stopwatch timeout = Stopwatch.StartNew();
        while (timeout.Elapsed < TimeSpan.FromSeconds(10))
        {
            object[] meshes = UpdateTerrain(service, source, tileX, tileY);
            if (meshes.Length != 0)
            {
                object mesh = Assert.Single(meshes);
                Assert.Equal(tileX, MeshProperty<int>(mesh, "TileX"));
                Assert.Equal(tileY, MeshProperty<int>(mesh, "TileY"));
                return mesh;
            }
            await Task.Delay(10);
        }
        throw new InvalidOperationException($"The terrain window did not publish tile ({tileX},{tileY}).");
    }

    private static T MeshProperty<T>(object mesh, string name) => (T)mesh.GetType().GetProperty(name)!.GetValue(mesh)!;

    private sealed class TerrainFixtureSource(IReadOnlyDictionary<string, string> paths) : IDataSource
    {
        private int _fileListCalls;

        public string Name => "PM4 terrain fixtures";
        public bool IsLoaded => true;
        public int FileListCalls => Volatile.Read(ref _fileListCalls);
        public ConcurrentDictionary<string, int> ReadCounts { get; } = new(StringComparer.OrdinalIgnoreCase);

        public bool FileExists(string virtualPath) => paths.ContainsKey(virtualPath);

        public byte[]? ReadFile(string virtualPath)
        {
            ReadCounts.AddOrUpdate(virtualPath, 1, static (_, count) => count + 1);
            return paths.TryGetValue(virtualPath, out string? path) ? File.ReadAllBytes(path) : null;
        }

        public IReadOnlyList<string> GetFileList(string? extensionFilter)
        {
            Interlocked.Increment(ref _fileListCalls);
            return paths.Keys.Where(path => extensionFilter is null || path.EndsWith(extensionFilter, StringComparison.OrdinalIgnoreCase))
                .ToArray();
        }

        public bool TryResolveWritablePath(string virtualPath, out string? fullPath)
        {
            fullPath = null;
            return false;
        }

        public void Dispose() { }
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
