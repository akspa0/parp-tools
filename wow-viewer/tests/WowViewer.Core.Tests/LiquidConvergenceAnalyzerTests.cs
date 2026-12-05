using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class LiquidConvergenceAnalyzerTests
{
    [Fact]
    public void ClassifiesPopulations_Accurately_AndVerifiesUnion()
    {
        const int res = 257;
        float[,] mclqHeight = new float[res, res];
        bool[,] mclqPresence = new bool[res, res];
        float[,] wlMask = new float[res, res];
        float[,] wlHeight = new float[res, res];
        float[,] terrainHeights = new float[res, res];

        // Pixel (10, 10): Both MCLQ and WL
        mclqPresence[10, 10] = true;
        mclqHeight[10, 10] = 50.0f;
        wlMask[10, 10] = 1.0f;
        wlHeight[10, 10] = 52.5f;

        // Pixel (10, 11): MCLQ only
        mclqPresence[10, 11] = true;
        mclqHeight[10, 11] = 50.0f;

        // Pixel (10, 12): WL only
        wlMask[10, 12] = 1.0f;
        wlHeight[10, 12] = 48.0f;

        // Terrain heights safely below water so no culling occurs
        for (int y = 0; y < res; y++)
        {
            for (int x = 0; x < res; x++)
                terrainHeights[y, x] = 10.0f;
        }

        LiquidConvergenceTileReport report = LiquidConvergenceAnalyzer.Analyze(
            30, 48, "Azeroth_30_48",
            mclqHeight, mclqPresence,
            wlMask, wlHeight,
            terrainHeights,
            resolution: res);

        Assert.True(report.HasMclq);
        Assert.True(report.HasWl);
        Assert.Equal(1, report.Populations.BothCount);
        Assert.Equal(1, report.Populations.MclqOnlyCount);
        Assert.Equal(1, report.Populations.WlOnlyCount);
        Assert.Equal(res * res - 3, report.Populations.NeitherCount);

        // Difference at (10,10): |50.0 - 52.5| = 2.5
        Assert.Equal(1, report.HeightDifference.Count);
        Assert.Equal(2.5f, report.HeightDifference.Mean, tolerance: 1e-4f);
        Assert.Equal(2.5f, report.HeightDifference.Min, tolerance: 1e-4f);
        Assert.Equal(2.5f, report.HeightDifference.Max, tolerance: 1e-4f);
        // 2.5 falls in bucket 4 (1.00 .. 5.00)
        Assert.Equal(1, report.HeightDifference.HistogramBuckets[4]);

        // Union property
        Assert.Equal(0, report.MissingFromUnifiedCount);
    }

    [Fact]
    public void DetectsMechanismA_PartiallyPresentQuads()
    {
        const int quadGridSize = 129;
        float[,] mclqHeight = new float[quadGridSize, quadGridSize];
        bool[,] mclqPresence = new bool[quadGridSize, quadGridSize];

        // Isolated Single-vertex at (10, 10):
        // Affects 4 quads around it: (9,9), (9,10), (10,9), (10,10).
        // Each has exactly 1 corner present, so all 4 are partially present!
        mclqPresence[10, 10] = true;
        mclqHeight[10, 10] = 20f;

        // Fully present isolated 2x2 vertices (1 quad) at (50, 50):
        // Corners: (50,50), (50,51), (51,50), (51,51) all true
        mclqPresence[50, 50] = true; mclqHeight[50, 50] = 20f;
        mclqPresence[50, 51] = true; mclqHeight[50, 51] = 20f;
        mclqPresence[51, 50] = true; mclqHeight[51, 50] = 20f;
        mclqPresence[51, 51] = true; mclqHeight[51, 51] = 20f;
        // Quad (50, 50) is fully present (all 4 corners true).
        // The 8 border quads surrounding it have 1 or 2 corners present (partially present).

        LiquidConvergenceTileReport report = LiquidConvergenceAnalyzer.Analyze(
            30, 48, "Azeroth_30_48",
            mclqHeight, mclqPresence,
            wlMaskRaw: null, wlHeightRaw: null,
            terrainHeights: null);

        // Quad (50, 50) is the only fully present quad
        Assert.Equal(1, report.MechanismA.FullyPresentQuadCount);
        // 4 partial quads around (10,10) + 8 partial quads around (50,50) = 12 partial quads
        Assert.Equal(12, report.MechanismA.PartiallyPresentQuadCount);
        Assert.True(report.MechanismA.AffectedUpsampledCellCount > 0);
    }

    [Fact]
    public void MeasuresMechanismB_TerrainCullingAtWaterline()
    {
        const int res = 257;
        float[,] wlMask = new float[res, res];
        float[,] wlHeight = new float[res, res];
        float[,] terrain = new float[res, res];
        bool[,] mclqPresence = new bool[res, res];
        float[,] mclqHeight = new float[res, res];

        // Cell (5, 5): Water 30.0, terrain 35.0 -> CULLED (terrain rises above water)
        // No MCLQ -> creates potential waterline gap!
        wlMask[5, 5] = 1.0f;
        wlHeight[5, 5] = 30.0f;
        terrain[5, 5] = 35.0f;

        // Cell (5, 6): Water 30.0, terrain 35.0 -> CULLED
        // Has MCLQ -> MCLQ covers the culled cell
        wlMask[5, 6] = 1.0f;
        wlHeight[5, 6] = 30.0f;
        terrain[5, 6] = 35.0f;
        mclqPresence[5, 6] = true;
        mclqHeight[5, 6] = 32.0f;

        // Cell (5, 7): Water 30.0, terrain 20.0 -> SURVIVES (above terrain)
        wlMask[5, 7] = 1.0f;
        wlHeight[5, 7] = 30.0f;
        terrain[5, 7] = 20.0f;

        LiquidConvergenceTileReport report = LiquidConvergenceAnalyzer.Analyze(
            30, 48, "Azeroth_30_48",
            mclqHeight, mclqPresence,
            wlMask, wlHeight,
            terrain,
            resolution: res);

        Assert.Equal(3, report.MechanismB.WlCellsBeforeTerrainCull);
        Assert.Equal(1, report.MechanismB.WlCellsAfterTerrainCull);
        Assert.Equal(2, report.MechanismB.WlCellsCulledByTerrain);
        Assert.Equal(1, report.MechanismB.CulledCellsWithoutMclq);
        Assert.Equal(1, report.MechanismB.CulledCellsWithMclq);
    }

    [Fact]
    public void WlFileReaderWriter_RoundTripsAllRealWlFilesByteForByte()
    {
        string directory = FindOriginalDevelopmentDirectory();
        if (!Directory.Exists(directory))
            return;

        string[] files = Directory.EnumerateFiles(directory)
            .Where(static path =>
                path.EndsWith(".wlw", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wll", StringComparison.OrdinalIgnoreCase))
            .OrderBy(static path => path, StringComparer.Ordinal)
            .ToArray();

        Assert.Equal(70, files.Length);

        var versions = new HashSet<ushort>();
        foreach (string path in files)
        {
            byte[] original = File.ReadAllBytes(path);
            WlFileDocument document = WlFileReader.Read(path);
            versions.Add(document.Version);

            using var output = new MemoryStream();
            WlFileWriter.Write(output, document);
            byte[] roundTripped = output.ToArray();

            Assert.Equal(original.Length, roundTripped.Length);
            Assert.True(
                original.AsSpan().SequenceEqual(roundTripped),
                $"WL* round-trip mismatch for {Path.GetFileName(path)}.");
        }

        Assert.Contains((ushort)0, versions);
        Assert.Contains((ushort)1, versions);
        Assert.Contains((ushort)2, versions);
    }

    [Fact]
    public void WlFileReader_DecodesWeldLinksAndTrailingFooter()
    {
        string directory = FindOriginalDevelopmentDirectory();
        if (!Directory.Exists(directory))
            return;

        string[] files = Directory.EnumerateFiles(directory)
            .Where(static path =>
                path.EndsWith(".wlw", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wll", StringComparison.OrdinalIgnoreCase))
            .OrderBy(static path => path, StringComparer.Ordinal)
            .ToArray();

        int weldedSlots = 0;
        bool sawVersion0 = false;
        bool sawVersion1Or2 = false;

        foreach (string path in files)
        {
            WlFileDocument document = WlFileReader.Read(path);
            if (document.Version == 0)
                sawVersion0 = true;
            else
                sawVersion1Or2 = true;

            foreach (WlBlockRecord block in document.Blocks)
            {
                Assert.Equal(16, block.WeldLinks.Length);
                Assert.Equal(16, block.TailPadding.Length);
                foreach (WlWeldLink link in block.WeldLinks)
                {
                    Assert.InRange(link.SubIndex, 0u, 3u);
                    if (!link.IsUnwelded)
                    {
                        Assert.InRange(link.NeighborBlockIndex, 0, document.Blocks.Count - 1);
                        weldedSlots++;
                    }
                }
            }
        }

        Assert.True(weldedSlots > 0, "Expected at least one welded slot in the corpus.");
        Assert.True(sawVersion0, "Expected at least one version 0 WL* file.");
        Assert.True(sawVersion1Or2, "Expected at least one version 1/2 WL* file.");
    }

    [Fact]
    public void HeightDifferenceDistribution_CalculatesQuartilesAndBuckets()
    {
        float[] diffs = [0.005f, 0.05f, 0.25f, 0.75f, 2.5f, 10.0f];
        HeightDifferenceDistribution dist = HeightDifferenceDistribution.Calculate(diffs);

        Assert.Equal(6, dist.Count);
        Assert.Equal(0.005f, dist.Min);
        Assert.Equal(10.0f, dist.Max);
        Assert.Equal(1, dist.HistogramBuckets[0]); // < 0.01
        Assert.Equal(1, dist.HistogramBuckets[1]); // 0.01 .. 0.10
        Assert.Equal(1, dist.HistogramBuckets[2]); // 0.10 .. 0.50
        Assert.Equal(1, dist.HistogramBuckets[3]); // 0.50 .. 1.00
        Assert.Equal(1, dist.HistogramBuckets[4]); // 1.00 .. 5.00
        Assert.Equal(1, dist.HistogramBuckets[5]); // >= 5.00
    }

    private static string FindOriginalDevelopmentDirectory()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
            {
                return Path.Combine(
                    current.FullName,
                    "test_data",
                    "original_development",
                    "World",
                    "Maps",
                    "development");
            }

            current = current.Parent;
        }

        return string.Empty;
    }

    [Fact]
    public void WlDisplayProcessor_ToWorld_UsesWowAlignedAxes()
    {
        var raw = new Vector3(100f, 200f, 30f);
        Vector3 world = WlDisplayProcessor.ToWorld(raw, WlCoordinateMode.WowWorldAligned);

        // Raw WL* X/Y are already viewer-ordered renderer coordinates; no transform is applied.
        Assert.Equal(100f, world.X, 4);
        Assert.Equal(200f, world.Y, 4);
        Assert.Equal(30f, world.Z, 4);
        Assert.Equal(raw, WlDisplayProcessor.ToWorld(raw, WlCoordinateMode.LegacyUnswapped));
    }

    [Fact]
    public void WlDisplayProcessor_DisplayModes_LiftSkirtsAndDropSubmergedTriangles()
    {
        Vector3[] vertices =
        [
            new(0f, 0f, 10f),   // above terrain
            new(1f, 0f, -5f),   // below terrain
            new(0f, 1f, -6f),   // below terrain
            new(10f, 10f, -7f), // fully submerged triangle
            new(11f, 10f, -8f),
            new(10f, 11f, -9f)
        ];
        int[] indices = [0, 1, 2, 3, 4, 5];
        Vector3[] original = (Vector3[])vertices.Clone();
        Func<float, float, float> terrain = static (_, _) => 0f;

        Assert.True(WlDisplayProcessor.Apply(vertices, indices, WlDisplayMode.SkirtDimmed, terrain,
            out Vector3[] dimmed, out int[] dimmedIndices));
        Assert.Equal(0f, dimmed[1].Z, 4);
        Assert.Equal(0f, dimmed[2].Z, 4);
        Assert.Equal(indices, dimmedIndices);
        Assert.Equal(original, vertices); // source document geometry is never mutated

        Assert.True(WlDisplayProcessor.Apply(vertices, indices, WlDisplayMode.ClippedAboveTerrain, terrain,
            out Vector3[] clipped, out int[] clippedIndices));
        Assert.Equal(3, clippedIndices.Length); // fully submerged triangle removed
        Assert.Equal(new[] { 0, 1, 2 }, clippedIndices);
        Assert.Equal(0f, clipped[1].Z, 4);
        Assert.Equal(original, vertices);
    }

    [Fact]
    public void WlWorldAlignment_OverlapsAdtLiquidTilesOnRealDevelopmentCorpus()
    {
        string directory = FindOriginalDevelopmentDirectory();
        if (string.IsNullOrEmpty(directory) || !Directory.Exists(directory))
            return; // corpus not staged in this checkout

        string[] wlFiles = Directory.EnumerateFiles(directory, "*.wl*")
            .Where(path => path.EndsWith(".wlw", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase)
                || path.EndsWith(".wll", StringComparison.OrdinalIgnoreCase))
            .OrderBy(Path.GetFileName)
            .ToArray();

        var liquidTiles = new Dictionary<(int tileX, int tileY), bool>();
        int nonEmpty = 0, aligned = 0;
        foreach (string path in wlFiles)
        {
            WlFileDocument document = WlFileReader.Read(path);
            if (document.Blocks.Count == 0)
                continue;

            nonEmpty++;
            foreach (WlBlockRecord block in document.Blocks)
            {
                foreach (Vector3 rawVertex in block.Vertices)
                {
                    Vector3 world = WlDisplayProcessor.ToWorld(rawVertex, WlCoordinateMode.WowWorldAligned);
                    int viewerX = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - world.X) / WlLiquidRasterizer.TileWorldSize);
                    int viewerY = (int)MathF.Floor((WlDisplayProcessor.MapOrigin - world.Y) / WlLiquidRasterizer.TileWorldSize);
                    if ((uint)viewerX >= 64u || (uint)viewerY >= 64u)
                        continue;

                    var key = (viewerX, viewerY);
                    if (!liquidTiles.TryGetValue(key, out bool hasLiquid))
                    {
                        // ADT filenames are development_{viewerY}_{viewerX}.adt.
                        string adtPath = Path.Combine(directory, $"development_{viewerY}_{viewerX}.adt");
                        hasLiquid = false;
                        if (File.Exists(adtPath))
                        {
                            try
                            {
                                hasLiquid = AdtLiquidReader.Read(adtPath).Chunks.Any(static chunk => chunk.Layers.Count > 0);
                            }
                            catch (IOException) { }
                            catch (InvalidDataException) { }
                        }

                        liquidTiles.Add(key, hasLiquid);
                    }

                    if (!hasLiquid)
                        continue;

                    aligned++;
                    goto nextFile;
                }
            }

        nextFile:;
        }

        Console.WriteLine($"WL_ALIGNMENT_METRIC aligned={aligned} nonEmpty={nonEmpty}");
        Assert.True(nonEmpty >= 60, $"Expected at least 60 non-empty WL* files, found {nonEmpty}.");
        Assert.True(aligned >= 51,
            $"WowWorldAligned placed {aligned}/{nonEmpty} WL* files onto ADT tiles with liquid (expected >= 51/60).");
    }

    [Fact]
    public void WlLiquidRasterizer_BelongsToTile_TestsFullSixteenVertexAabb()
    {
        const float mapOrigin = WlLiquidRasterizer.MapOrigin;
        var block = new WlBlockRecord();
        for (int i = 0; i < block.Vertices.Length; i++)
        {
            // First vertex sits in tile (0,0); the rest straddle into tile (1,0).
            float y = i == 0 ? mapOrigin - 100f : mapOrigin - 600f;
            block.Vertices[i] = new Vector3(mapOrigin - 100f, y, 10f);
        }

        Assert.True(WlLiquidRasterizer.BelongsToTile(block, 0, 0));
        Assert.True(WlLiquidRasterizer.BelongsToTile(block, 1, 0));
        Assert.False(WlLiquidRasterizer.BelongsToTile(block, 2, 0));
        Assert.False(WlLiquidRasterizer.BelongsToTile(block, 0, 1));
    }
}
