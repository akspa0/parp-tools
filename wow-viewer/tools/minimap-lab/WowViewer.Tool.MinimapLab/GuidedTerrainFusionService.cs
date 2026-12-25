using System.Globalization;
using System.Numerics;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

public enum GuidedTileTier { RealAdt, DonorAdt, WdlPlusMinimap, GuideOnly, Pm4PlusMinimap, MinimapOnly }

public sealed record GuidedFusionOptions(
    string GuideMapDir,
    string MapName,
    bool PreserveRealAdts = true,
    bool IncludeGuideOnlyTiles = true,
    float? ExplicitHeightScale = null,
    float DetailWeight = 1.0f,
    float SteepBoost = 0.35f,
    int SeamBlendWidth = 8,
    int HarmonicSweeps = 6,
    float ObjectMaskDamping = 0.85f);

public sealed record GuidedTileHeight(int TileX, int TileY, float[,] Height257, GuidedTileTier Tier, bool Anchored);

public sealed record GuidedFusionResult(
    IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> Tiles,
    float AppliedHeightScale,
    int CalibrationSampleCount,
    int RealAdtCount,
    int WdlPlusMinimapCount,
    int GuideOnlyCount,
    int Pm4PlusMinimapCount,
    int MinimapOnlyCount,
    int AnchoredComponentTiles,
    int IsolatedComponentTiles,
    float MaxPostStitchSeamError,
    float MedianTileSeamKink = 0f,
    float MedianChunkCreaseRatio = 0f,
    float MedianInnerDevRatio = 0f,
    int DonorAdtCount = 0,
    int WlFileCount = 0,
    int WlTileCount = 0,
    int WlGroundedTileCount = 0);

/// <summary>
/// Unified continent-wide 5-level multigrid Screened Poisson terrain fusion service.
/// Solves all adjacent tiles as one continuous outer 129x129 mesh with hard-Dirichlet Real ADTs,
/// soft-spring WDL/PM4 anchors, MPRR gradient steepness constraints, cross-tile bicubic Catmull-Rom
/// prolongation, and direct gradient-solved 128x128 inner diamond vertices.
/// </summary>
public static class GuidedTerrainFusionService
{
    public const int DenseGridSize = 257;
    private const int OuterCells = 128;
    private const int OuterGridSize = 129;
    private const int MaxTileCoord = 63;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float OuterCellSpacing = TileSize / OuterCells;
    private const float MinNormalZ = 0.18f;
    private const float MprrSteepMinSlope = 1.326f;
    private const float MprrSteepMinTrigger = 0.15f;
    private const float MprrWalkableMaxSlope = 1.50f;
    private const float MprlMinResidual = -1.6f;
    private const float MprlMaxResidual = 1.5f;
    private const float WlBedDepthYards = 2.7f;

    private static readonly int[] LevelCells = [8, 16, 32, 64, 128];
    private static readonly float[] LevelOmega = [1.85f, 1.75f, 1.65f, 1.55f, 1.45f];
    private static readonly int[] LevelIterations = [400, 120, 60, 30, 25];
    // Physically scaled uniform dense Screened Poisson weights (scale ~1/4 per 2x refinement,
    // corresponding to a constant ~45 yd cutoff wavelength) against the C1 smooth WDL macro prior.
    // Applying WDL densely instead of at isolated 1-in-64 point vertices eliminates 2D Laplacian
    // ln(r) dimpling ("tufted mattress" / tenderizer artifacts) while preserving high-frequency detail.
    private static readonly float[] LevelWdlWeight = [4.0f, 2.0f, 0.50f, 0.12f, 0.03f];
    private static readonly float[] LevelGuideOnlyWdlWeight = [4.0f, 2.5f, 1.20f, 0.45f, 0.20f];
    private static readonly float[] LevelDonorWeight = [6.0f, 4.0f, 2.00f, 1.00f, 0.50f];
    private static readonly float[] LevelWlWeight = [3.0f, 2.0f, 1.0f, 0.35f, 0.12f];
    private static readonly string[] WlFileExtensions = [".wlw", ".wlm", ".wlq", ".wll"];

    public static GuidedFusionResult Fuse(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> predictedHeights,
        GuidedFusionOptions options,
        TextWriter? output = null,
        TextWriter? error = null,
        IReadOnlyDictionary<(int TileX, int TileY), float[,,]>? predictedNormals = null,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedDonorTile>? donorTiles = null,
        IReadOnlyDictionary<(int TileX, int TileY), float[,]>? predictedObjectMasks = null)
    {
        ArgumentNullException.ThrowIfNull(predictedHeights);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.GuideMapDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MapName);
        if (!float.IsFinite(options.DetailWeight) || options.DetailWeight < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"DetailWeight must be finite and >= 0, got {options.DetailWeight}.");
        if (!float.IsFinite(options.SteepBoost) || options.SteepBoost < 0f)
            throw new ArgumentOutOfRangeException(nameof(options), $"SteepBoost must be finite and >= 0, got {options.SteepBoost}.");
        if (options.ExplicitHeightScale.HasValue && !float.IsFinite(options.ExplicitHeightScale.Value))
            throw new ArgumentOutOfRangeException(nameof(options), $"ExplicitHeightScale must be finite, got {options.ExplicitHeightScale.Value}.");
        if (options.SeamBlendWidth < 0 || options.SeamBlendWidth > 64)
            throw new ArgumentOutOfRangeException(nameof(options), $"SeamBlendWidth must be in [0, 64], got {options.SeamBlendWidth}.");
        if (options.HarmonicSweeps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"HarmonicSweeps must be >= 0, got {options.HarmonicSweeps}.");
        if (!float.IsFinite(options.ObjectMaskDamping))
            throw new ArgumentOutOfRangeException(nameof(options), $"ObjectMaskDamping must be finite, got {options.ObjectMaskDamping}.");

        string fullGuideDir = Path.GetFullPath(options.GuideMapDir);
        if (!Directory.Exists(fullGuideDir))
            throw new DirectoryNotFoundException($"Guide map directory not found: '{fullGuideDir}'.");

        string mapName = options.MapName.Trim();
        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;

        ReferenceGuides guides = LoadReferenceGuides(fullGuideDir, mapName, options.PreserveRealAdts, logErr);
        (float appliedHeightScale, int calibrationSamples) = CalibrateHeightScale(predictedHeights, guides.Wdl, options.ExplicitHeightScale);

        logOut.WriteLine(
            $"Guided guides loaded from '{fullGuideDir}': realAdts={guides.RealAdts.Count}, wdlTiles={guides.Wdl?.TileCount ?? 0}, pm4Tiles={guides.Pm4s.Count}, wlFiles={guides.WlFileCount}, wlTiles={guides.Wls.Count}, heightScale={appliedHeightScale:F4} (samples={calibrationSamples}).");

        List<(int TileX, int TileY)> orderedCoords = CollectTargetTiles(predictedHeights, predictedNormals, donorTiles, guides, options)
            .OrderBy(static c => c.TileY).ThenBy(static c => c.TileX).ToList();

        TileSolverData[] tiles = BuildTileSolverInputs(
            orderedCoords, predictedHeights, predictedNormals, donorTiles, predictedObjectMasks, guides, appliedHeightScale, options,
            out int realAdtCount, out int donorAdtCount, out int wdlPlusMinimapCount, out int guideOnlyCount,
            out int pm4PlusMinimapCount, out int minimapOnlyCount, out int wlGroundedTileCount);

        if (tiles.Length == 0)
            return new GuidedFusionResult(
                new Dictionary<(int, int), GuidedTileHeight>(), appliedHeightScale, calibrationSamples,
                0, 0, 0, 0, 0, 0, 0, 0f,
                WlFileCount: guides.WlFileCount, WlTileCount: guides.Wls.Count, WlGroundedTileCount: 0);

        LinkTileNeighbors(tiles);
        AverageCrossTileGradients(tiles);
        SharedCorner[] sharedCorners = CollectSharedCorners(tiles);
        List<TileComponent> components = FindConnectedComponents(tiles, out int anchoredCompTiles, out int isolatedCompTiles);

        float[][] solvedOuter = SolveUnifiedMultigrid(tiles, sharedCorners, components);
        Dictionary<(int TileX, int TileY), GuidedTileHeight> finalTiles = AssembleDenseGridsAndApplyLiquidBeds(
            tiles, sharedCorners, solvedOuter, appliedHeightScale, options);

        ParityMetrics metrics = MeasureSeamAndParityMetrics(finalTiles);
        return new GuidedFusionResult(
            finalTiles, appliedHeightScale, calibrationSamples,
            realAdtCount, wdlPlusMinimapCount, guideOnlyCount, pm4PlusMinimapCount, minimapOnlyCount,
            anchoredCompTiles, isolatedCompTiles,
            metrics.MaxPostStitchSeamError, metrics.MedianTileSeamKink, metrics.MedianChunkCreaseRatio, metrics.MedianInnerDevRatio,
            donorAdtCount, guides.WlFileCount, guides.Wls.Count, wlGroundedTileCount);
    }

    /// <summary>Exact float equivalent of <see cref="OriginalWdlTerrain.Expand"/> (4-triangle barycentric per 16x16 cell).</summary>
    public static float[,] ExpandWdlFloat(float[,] outer17, float[,] inner16)
    {
        ArgumentNullException.ThrowIfNull(outer17);
        ArgumentNullException.ThrowIfNull(inner16);
        if (outer17.GetLength(0) != 17 || outer17.GetLength(1) != 17) throw new ArgumentException("outer17 must be 17x17.", nameof(outer17));
        if (inner16.GetLength(0) != 16 || inner16.GetLength(1) != 16) throw new ArgumentException("inner16 must be 16x16.", nameof(inner16));

        float[,] heights = new float[DenseGridSize, DenseGridSize];
        for (int y = 0; y <= 256; y++)
        {
            int cy = Math.Min(y / 16, 15), dy = y - (cy * 16) - 8, absDy = Math.Abs(dy);
            for (int x = 0; x <= 256; x++)
            {
                int cx = Math.Min(x / 16, 15), dx = x - (cx * 16) - 8, absDx = Math.Abs(dx);
                bool horizontalEdge = absDy >= absDx;
                int ex = cx + (!horizontalEdge && dx > 0 ? 1 : 0);
                int ey = cy + (horizontalEdge && dy > 0 ? 1 : 0);
                float a = outer17[ey, ex], b = horizontalEdge ? outer17[ey, ex + 1] : outer17[ey + 1, ex];
                int distance = horizontalEdge ? absDy : absDx, along = horizontalEdge ? dx : dy;
                heights[y, x] = (((distance - along) * a) + ((distance + along) * b) + ((16 - (2 * distance)) * inner16[cy, cx])) / 16f;
            }
        }
        return heights;
    }

    /// <summary>Expands a <see cref="WdlTileSummary"/> into a 257x257 dense height grid via <see cref="OriginalWdlTerrain.Expand"/>.</summary>
    public static float[,] ExpandWdlSummary(WdlTileSummary tile)
    {
        ArgumentNullException.ThrowIfNull(tile);
        float[] flat = OriginalWdlTerrain.Expand(tile);
        float[,] grid = new float[DenseGridSize, DenseGridSize];
        for (int y = 0; y < DenseGridSize; y++)
            for (int x = 0; x < DenseGridSize; x++)
                grid[y, x] = flat[(y * DenseGridSize) + x];
        return grid;
    }

    // Step 1: Load reference guides (WDL, root ADTs, PM4 MPRR/MPRL, WL* liquid bodies)

    private static ReferenceGuides LoadReferenceGuides(string guideDir, string mapName, bool loadRealAdts, TextWriter logErr)
    {
        Dictionary<(int TileX, int TileY), WlGuideData> wls = LoadWlGuides(guideDir, logErr, out int wlFileCount);
        return new ReferenceGuides(
            TryLoadWdl(guideDir, mapName, logErr),
            loadRealAdts ? LoadRealRootAdts(guideDir, mapName, logErr) : [],
            LoadPm4Guides(guideDir, mapName, logErr),
            wls,
            wlFileCount);
    }

    private static Dictionary<(int TileX, int TileY), WlGuideData> LoadWlGuides(string guideDir, TextWriter logErr, out int wlFileCount)
    {
        wlFileCount = 0;
        Dictionary<(int TileX, int TileY), List<WlFileDocument>> buckets = new();
        IEnumerable<string> wlPaths = Directory.EnumerateFiles(guideDir, "*.*", SearchOption.TopDirectoryOnly)
            .Where(static p => WlFileExtensions.Any(ext => string.Equals(Path.GetExtension(p), ext, StringComparison.OrdinalIgnoreCase)))
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase);

        float maxMapCoord = (MaxTileCoord + 1) * WlLiquidRasterizer.TileWorldSize;
        foreach (string path in wlPaths)
        {
            WlFileDocument doc;
            try { doc = WlFileReader.Read(path); }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException or EndOfStreamException)
            {
                logErr.WriteLine($"Warning: failed to read guide WL* '{Path.GetFileName(path)}': {ex.Message}");
                continue;
            }

            wlFileCount++;
            if (doc.Blocks.Count == 0) continue;

            HashSet<(int TileX, int TileY)> touchedTiles = [];
            foreach (WlBlockRecord block in doc.Blocks)
            {
                if (block.Vertices.Length < 16) continue;
                float minX = float.MaxValue, maxX = float.MinValue, minY = float.MaxValue, maxY = float.MinValue;
                int finite = 0;
                foreach (Vector3 v in block.Vertices)
                {
                    if (!float.IsFinite(v.X) || !float.IsFinite(v.Y) || !float.IsFinite(v.Z)) continue;
                    float tsX = WlLiquidRasterizer.MapOrigin - v.Y, tsY = WlLiquidRasterizer.MapOrigin - v.X;
                    minX = MathF.Min(minX, tsX); maxX = MathF.Max(maxX, tsX);
                    minY = MathF.Min(minY, tsY); maxY = MathF.Max(maxY, tsY);
                    finite++;
                }
                if (finite == 0 || maxX < 0f || minX > maxMapCoord || maxY < 0f || minY > maxMapCoord) continue;

                int tx0 = Math.Clamp((int)MathF.Floor((minX - 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int tx1 = Math.Clamp((int)MathF.Floor((maxX + 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int ty0 = Math.Clamp((int)MathF.Floor((minY - 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                int ty1 = Math.Clamp((int)MathF.Floor((maxY + 1e-3f) / WlLiquidRasterizer.TileWorldSize), 0, MaxTileCoord);
                for (int ty = ty0; ty <= ty1; ty++)
                    for (int tx = tx0; tx <= tx1; tx++)
                        if (WlLiquidRasterizer.BelongsToTile(block, tx, ty)) touchedTiles.Add((tx, ty));
            }

            foreach ((int tx, int ty) key in touchedTiles)
            {
                if (!buckets.TryGetValue(key, out List<WlFileDocument>? list)) buckets[key] = list = [];
                list.Add(doc);
            }
        }

        Dictionary<(int TileX, int TileY), WlGuideData> result = new(buckets.Count);
        if (buckets.Count == 0) return result;

        KeyValuePair<(int TileX, int TileY), List<WlFileDocument>>[] entries = buckets.ToArray();
        WlGuideData?[] rasterized = new WlGuideData?[entries.Length];
        Parallel.For(0, entries.Length, i =>
        {
            (int tx, int ty) = entries[i].Key;
            if (!WlLiquidRasterizer.TryRasterize(entries[i].Value, tx, ty, out float[,]? mask, out float[,]? heights, out _, resolution: OuterGridSize)
                || mask is null || heights is null) return;

            float[,] surfaceZ129 = new float[OuterGridSize, OuterGridSize];
            bool[,] covered129 = new bool[OuterGridSize, OuterGridSize];
            double sumZ = 0.0, sumX = 0.0, sumY = 0.0;
            int count = 0;
            for (int y = 0; y < OuterGridSize; y++)
                for (int x = 0; x < OuterGridSize; x++)
                    if (mask[y, x] > 0f && float.IsFinite(heights[y, x]))
                    {
                        surfaceZ129[y, x] = heights[y, x]; covered129[y, x] = true;
                        sumZ += heights[y, x]; sumX += x; sumY += y; count++;
                    }
            if (count > 0)
                rasterized[i] = new WlGuideData(surfaceZ129, covered129, (float)(sumZ / count), count, (float)(sumX / count), (float)(sumY / count));
        });

        for (int i = 0; i < entries.Length; i++)
            if (rasterized[i] is not null) result[entries[i].Key] = rasterized[i]!;
        return result;
    }

    private static WdlSummary? TryLoadWdl(string guideDir, string mapName, TextWriter logErr)
    {
        string expectedName = $"{mapName}.wdl", exactPath = Path.Combine(guideDir, expectedName);
        string? resolved = File.Exists(exactPath)
            ? exactPath
            : Directory.EnumerateFiles(guideDir, "*.wdl", SearchOption.TopDirectoryOnly)
                .FirstOrDefault(p => string.Equals(Path.GetFileName(p), expectedName, StringComparison.OrdinalIgnoreCase));
        if (resolved is null) return null;
        try { return WdlSummaryReader.Read(resolved); }
        catch (Exception ex) when (ex is IOException or InvalidDataException) { logErr.WriteLine($"Warning: failed to read guide WDL '{resolved}': {ex.Message}"); return null; }
    }

    private static Dictionary<(int TileX, int TileY), float[,]> LoadRealRootAdts(string guideDir, string mapName, TextWriter logErr)
    {
        Dictionary<(int TileX, int TileY), float[,]> result = new();
        Regex pattern = new($"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.adt$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        foreach (string path in Directory.EnumerateFiles(guideDir, "*.adt", SearchOption.TopDirectoryOnly).OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);
            Match m = pattern.Match(fileName);
            if (!m.Success || !TryParseTilePair(m.Groups["x"].Value, m.Groups["y"].Value, out int tx, out int ty)) continue;
            try
            {
                LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, tx, ty);
                if (adt.Chunks.Count == 0) { logErr.WriteLine($"Warning: guide ADT '{fileName}' contains no MCNK chunks; ignoring."); continue; }
                result[(tx, ty)] = AssembleDenseAdtHeight257(adt);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException) { logErr.WriteLine($"Warning: failed to read guide ADT '{fileName}': {ex.Message}"); }
        }
        return result;
    }

    internal static float[,] AssembleDenseAdtHeight257(LkAdtData adt)
    {
        float[,] dense = new float[DenseGridSize, DenseGridSize];
        bool[,] filled = new bool[DenseGridSize, DenseGridSize];
        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= TerrainVertexLattice.ChunksPerAxis || (uint)chunk.IndexY >= TerrainVertexLattice.ChunksPerAxis || chunk.Heights is not { Length: > 0 }) continue;
            float baseZ = float.IsFinite(chunk.BaseHeight) ? chunk.BaseHeight : 0f;
            int count = Math.Min(chunk.Heights.Length, TerrainVertexLattice.SamplesPerChunk);
            for (int i = 0; i < count; i++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                dense[sy, sx] = float.IsFinite(chunk.Heights[i]) ? baseZ + chunk.Heights[i] : baseZ;
                filled[sy, sx] = true;
            }
        }
        for (int y = 0; y < DenseGridSize; y++)
            for (int x = 0; x < DenseGridSize; x++)
            {
                if (filled[y, x]) continue;
                bool yEven = (y & 1) == 0, xEven = (x & 1) == 0;
                if (yEven && !xEven && x > 0 && x < 256 && filled[y, x - 1] && filled[y, x + 1]) { dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]); filled[y, x] = true; }
                else if (!yEven && xEven && y > 0 && y < 256 && filled[y - 1, x] && filled[y + 1, x]) { dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]); filled[y, x] = true; }
            }
        for (int pass = 0; pass < 4; pass++)
        {
            bool anyMissing = false;
            for (int y = 0; y < DenseGridSize; y++)
                for (int x = 0; x < DenseGridSize; x++)
                {
                    if (filled[y, x]) continue;
                    float sum = 0f; int cnt = 0;
                    if (x > 0 && filled[y, x - 1]) { sum += dense[y, x - 1]; cnt++; }
                    if (x < 256 && filled[y, x + 1]) { sum += dense[y, x + 1]; cnt++; }
                    if (y > 0 && filled[y - 1, x]) { sum += dense[y - 1, x]; cnt++; }
                    if (y < 256 && filled[y + 1, x]) { sum += dense[y + 1, x]; cnt++; }
                    if (cnt > 0) { dense[y, x] = sum / cnt; filled[y, x] = true; } else anyMissing = true;
                }
            if (!anyMissing) break;
        }
        return dense;
    }

    private static Dictionary<(int TileX, int TileY), Pm4GuideData> LoadPm4Guides(string guideDir, string mapName, TextWriter logErr)
    {
        Dictionary<(int TileX, int TileY), Pm4GuideData> result = new();
        Regex pattern = new($"^{Regex.Escape(mapName)}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.pm4$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        const float densePerYard = 256f / TileSize;

        foreach (string path in Directory.EnumerateFiles(guideDir, "*.pm4", SearchOption.TopDirectoryOnly).OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);
            Match m = pattern.Match(fileName);
            if (!m.Success || !TryParseTilePair(m.Groups["x"].Value, m.Groups["y"].Value, out int tx, out int ty)) continue;
            try
            {
                Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(path);
                MprrTerrainGrid? grid = null;
                if (doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR") is { Payload.Length: >= 16 } mprrChunk)
                {
                    MprrTerrainGrid built = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload));
                    if (built.LeafCount > 0) grid = built;
                }
                List<MprlContact> contacts = [];
                float tileOriginX = MapOrigin - (ty * TileSize), tileOriginY = MapOrigin - (tx * TileSize);
                foreach (Pm4MprlEntry entry in doc.KnownChunks.Mprl)
                {
                    Vector3 p = Pm4CoordinateService.MprlToAdtPlacement(entry.Position);
                    if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z)) continue;
                    float denseY = (tileOriginX - p.X) * densePerYard, denseX = (tileOriginY - p.Y) * densePerYard;
                    if (denseX < -12f || denseX > 268f || denseY < -12f || denseY > 268f) continue;
                    contacts.Add(new MprlContact(denseX, denseY, p.Z, entry.PolygonEdgeIndex == -1 || entry.InteriorMarker == 0x3FFF));
                }
                if (grid is not null || contacts.Count > 0) result[(tx, ty)] = new Pm4GuideData(grid, contacts);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException) { logErr.WriteLine($"Warning: failed to read guide PM4 '{fileName}': {ex.Message}"); }
        }
        return result;
    }

    // Step 2: Calibrate global height scale & collect target tiles

    private static (float Scale, int SampleCount) CalibrateHeightScale(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> predictedHeights, WdlSummary? wdl, float? explicitHeightScale)
    {
        if (explicitHeightScale.HasValue) return (explicitHeightScale.Value, 0);
        if (wdl is null || predictedHeights.Count == 0) return (1.0f, 0);

        List<float> ratios = [];
        const int outerCount = 17 * 17;
        Span<double> wVals = stackalloc double[outerCount], pVals = stackalloc double[outerCount];
        foreach (((int tx, int ty), float[,] pred) in predictedHeights)
        {
            if (!wdl.TryGetTile(tx, ty, out WdlTileSummary? wdlTile) || wdlTile is null) continue;
            double sumW = 0.0, sumP = 0.0; int idx = 0;
            for (int r = 0; r < 17; r++)
                for (int c = 0; c < 17; c++)
                {
                    double w = wdlTile.GetOuterHeight(c, r), p = float.IsFinite(pred[r * 16, c * 16]) ? pred[r * 16, c * 16] : 0.0;
                    wVals[idx] = w; pVals[idx++] = p; sumW += w; sumP += p;
                }
            double meanW = sumW / outerCount, meanP = sumP / outerCount, varW = 0.0, varP = 0.0, cov = 0.0;
            for (int i = 0; i < outerCount; i++) { double dw = wVals[i] - meanW, dp = pVals[i] - meanP; varW += dw * dw; varP += dp * dp; cov += dw * dp; }
            double stdW = Math.Sqrt(varW / outerCount), stdP = Math.Sqrt(varP / outerCount);
            if (stdW >= 10.0 && stdP >= 0.5 && (cov / Math.Sqrt(varW * varP)) >= 0.45) ratios.Add((float)(stdW / stdP));
        }
        return ratios.Count >= 5 ? (Math.Clamp(ComputeMedian(ratios), 0.75f, 2.5f), ratios.Count) : (1.0f, ratios.Count);
    }

    private static HashSet<(int TileX, int TileY)> CollectTargetTiles(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> predictedHeights,
        IReadOnlyDictionary<(int TileX, int TileY), float[,,]>? predictedNormals,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedDonorTile>? donorTiles,
        ReferenceGuides guides, GuidedFusionOptions options)
    {
        HashSet<(int TileX, int TileY)> coords = [.. predictedHeights.Keys];
        if (predictedNormals is not null) foreach ((int, int) c in predictedNormals.Keys) coords.Add(c);
        if (donorTiles is not null) foreach ((int, int) c in donorTiles.Keys) coords.Add(c);
        if (!options.IncludeGuideOnlyTiles) return coords;
        foreach ((int, int) c in guides.RealAdts.Keys) coords.Add(c);
        if (guides.Wdl is not null) foreach (WdlTileSummary t in guides.Wdl.Tiles) coords.Add((t.TileX, t.TileY));
        foreach (((int, int) c, Pm4GuideData pm4) in guides.Pm4s)
            if (pm4.Contacts.Count > 0 || pm4.Grid is { LiquidCellCount: > 0 }) coords.Add(c);
        foreach (((int, int) c, WlGuideData wl) in guides.Wls)
            if (wl.CoveredCount > 0) coords.Add(c);
        return coords;
    }

    // Step 3: Build per-tile target gradients, MPRR constraints, neighbor links & components

    private static TileSolverData[] BuildTileSolverInputs(
        List<(int TileX, int TileY)> orderedCoords,
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> predictedHeights,
        IReadOnlyDictionary<(int TileX, int TileY), float[,,]>? predictedNormals,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedDonorTile>? donorTiles,
        IReadOnlyDictionary<(int TileX, int TileY), float[,]>? predictedObjectMasks,
        ReferenceGuides guides, float appliedHeightScale, GuidedFusionOptions options,
        out int realAdtCount, out int donorAdtCount, out int wdlPlusMinimapCount, out int guideOnlyCount,
        out int pm4PlusMinimapCount, out int minimapOnlyCount, out int wlGroundedTileCount)
    {
        realAdtCount = donorAdtCount = wdlPlusMinimapCount = guideOnlyCount = pm4PlusMinimapCount = minimapOnlyCount = wlGroundedTileCount = 0;
        List<TileSolverData> list = new(orderedCoords.Count);

        foreach ((int tx, int ty) coord in orderedCoords)
        {
            predictedHeights.TryGetValue(coord, out float[,]? predH);
            float[,,]? predN = predictedNormals is not null && predictedNormals.TryGetValue(coord, out float[,,]? rawN)
                && rawN.GetLength(0) == DenseGridSize && rawN.GetLength(1) == DenseGridSize && rawN.GetLength(2) == 3 ? rawN : null;
            float[,]? predObj = predictedObjectMasks is not null && predictedObjectMasks.TryGetValue(coord, out float[,]? rawObj)
                && rawObj.GetLength(0) > 0 && rawObj.GetLength(1) > 0 ? rawObj : null;
            bool hasMinimap = predH is not null || predN is not null;
            float[,]? adtHeight = options.PreserveRealAdts && guides.RealAdts.TryGetValue(coord, out float[,]? adt) ? adt : null;
            GuidedDonorTile? donorTile = donorTiles is not null && donorTiles.TryGetValue(coord, out GuidedDonorTile? dt)
                && GuidedDonorGeometryBuilder.IsValidDonorTile(dt) ? dt : null;
            bool hasVerbatimDonor = false;
            bool hasDetailDonor = false;
            bool donorIsPartial = false;
            bool donorHasAnyAnchored = false;
            if (donorTile is not null)
            {
                GuidedDonorGeometryBuilder.InspectDonorCoverage(donorTile, out bool anyCovered, out bool allCovered, out donorHasAnyAnchored, out hasDetailDonor);
                hasVerbatimDonor = anyCovered;
                if (!hasVerbatimDonor && !hasDetailDonor)
                {
                    donorTile = null;
                }
                else if (hasVerbatimDonor)
                {
                    donorIsPartial = !allCovered;
                }
            }

            WdlTileSummary? wdlTile = null; guides.Wdl?.TryGetTile(coord.tx, coord.ty, out wdlTile);
            guides.Pm4s.TryGetValue(coord, out Pm4GuideData? pm4);
            WlGuideData? wl = guides.Wls.TryGetValue(coord, out WlGuideData? rawWl) && rawWl.CoveredCount > 0 ? rawWl : null;

            GuidedTileTier tier; bool anchored;
            if (options.PreserveRealAdts && adtHeight is not null) { tier = GuidedTileTier.RealAdt; anchored = true; realAdtCount++; }
            else if (hasVerbatimDonor)
            {
                tier = GuidedTileTier.DonorAdt;
                anchored = donorHasAnyAnchored || wdlTile is not null || wl is not null
                    || pm4 is { Contacts.Count: > 0 } || pm4?.Grid is { LiquidCellCount: > 0 };
                donorAdtCount++;
                if (wdlTile is null && wl is not null) wlGroundedTileCount++;
            }
            else if (wdlTile is not null && hasMinimap) { tier = GuidedTileTier.WdlPlusMinimap; anchored = true; wdlPlusMinimapCount++; }
            else if (!hasMinimap)
            {
                if (!options.IncludeGuideOnlyTiles || (wdlTile is null && wl is null && pm4 is not { Contacts.Count: > 0 } && pm4?.Grid is not { LiquidCellCount: > 0 })) continue;
                tier = GuidedTileTier.GuideOnly; anchored = true; guideOnlyCount++;
                if (wdlTile is null && wl is not null) wlGroundedTileCount++;
            }
            else if (pm4 is not null)
            {
                tier = GuidedTileTier.Pm4PlusMinimap;
                anchored = pm4.Contacts.Count > 0 || pm4.Grid is { LiquidCellCount: > 0 } || wl is not null;
                pm4PlusMinimapCount++;
                if (wdlTile is null && wl is not null) wlGroundedTileCount++;
            }
            else
            {
                tier = GuidedTileTier.MinimapOnly;
                anchored = wl is not null;
                minimapOnlyCount++;
                if (wl is not null) wlGroundedTileCount++;
            }

            bool isFlatOcean = false; float wdlMean = 0f;
            if (wdlTile is not null) { ComputeWdlStats(wdlTile, out float wMin, out float wMax, out wdlMean); isFlatOcean = (wMax - wMin) < 0.5f && wdlMean <= 0.5f; }

            List<PreparedAnchorContact> clampedContacts = [];
            if (pm4 is { Contacts.Count: > 0 } && tier != GuidedTileTier.RealAdt)
                foreach (MprlContact c in pm4.Contacts)
                {
                    if (c.DenseX < -2f || c.DenseX > 258f || c.DenseY < -2f || c.DenseY > 258f) continue;
                    float cx = Math.Clamp(c.DenseX, 0f, 256f), cy = Math.Clamp(c.DenseY, 0f, 256f), targetZ = c.WorldZ;
                    if (wdlTile is not null) { float wz = SampleWdlBarycentric(wdlTile, cx, cy); targetZ = wz + Math.Clamp(c.WorldZ - wz, MprlMinResidual, MprlMaxResidual); }
                    clampedContacts.Add(new PreparedAnchorContact(cx, cy, targetZ, c.IsInterior ? 2.0f : 0.7f));
                }

            list.Add(new TileSolverData(
                list.Count, coord.tx, coord.ty, tier, anchored, isFlatOcean, wdlMean,
                adtHeight, donorTile, hasVerbatimDonor, hasDetailDonor, donorIsPartial, donorHasAnyAnchored, wdlTile, pm4, wl, clampedContacts, predH, predN, predObj));
        }

        TileSolverData[] tiles = list.ToArray();
        Parallel.For(0, tiles.Length, i => BuildFineGradientsForTile(tiles[i], appliedHeightScale, options));
        return tiles;
    }

    private static void BuildFineGradientsForTile(TileSolverData tile, float appliedHeightScale, GuidedFusionOptions options)
    {
        float[] gxEdge = new float[OuterGridSize * OuterCells], gyEdge = new float[OuterCells * OuterGridSize];
        tile.GxEdgeFine = gxEdge; tile.GyEdgeFine = gyEdge;

        if (tile.Tier == GuidedTileTier.RealAdt)
        {
            float[,] adt = tile.RealAdtHeight!;
            for (int r = 0; r < OuterGridSize; r++) for (int c = 0; c < OuterCells; c++) gxEdge[(r * OuterCells) + c] = adt[r * 2, (c + 1) * 2] - adt[r * 2, c * 2];
            for (int r = 0; r < OuterCells; r++) for (int c = 0; c < OuterGridSize; c++) gyEdge[(r * OuterGridSize) + c] = adt[(r + 1) * 2, c * 2] - adt[r * 2, c * 2];
            return;
        }
        if (tile.Tier == GuidedTileTier.DonorAdt && tile.HasVerbatimDonor && tile.DonorTile is not null && !tile.DonorIsPartial)
        {
            if (tile.DonorTile.VerbatimGxEdge is not null && tile.DonorTile.VerbatimGyEdge is not null)
            {
                Array.Copy(tile.DonorTile.VerbatimGxEdge, gxEdge, gxEdge.Length);
                Array.Copy(tile.DonorTile.VerbatimGyEdge, gyEdge, gyEdge.Length);
            }
            else if (tile.DonorTile.Height257 is not null)
            {
                float[,] donor = tile.DonorTile.Height257;
                for (int r = 0; r < OuterGridSize; r++) for (int c = 0; c < OuterCells; c++) gxEdge[(r * OuterCells) + c] = donor[r * 2, (c + 1) * 2] - donor[r * 2, c * 2];
                for (int r = 0; r < OuterCells; r++) for (int c = 0; c < OuterGridSize; c++) gyEdge[(r * OuterGridSize) + c] = donor[(r + 1) * 2, c * 2] - donor[r * 2, c * 2];
            }
            return;
        }
        if ((tile.Tier == GuidedTileTier.GuideOnly && !tile.HasDetailDonor) ||
            (tile.IsFlatOcean && !tile.HasVerbatimDonor)) return;

        float gradScale = appliedHeightScale * (tile.WdlTile is not null ? options.DetailWeight : 1.0f);
        float objDamping = Math.Clamp(options.ObjectMaskDamping, 0f, 1f);
        MprrTerrainGrid? mprr = tile.Pm4?.Grid;
        float[,]? predObj = tile.PredObjMask256;
        if (tile.Tier != GuidedTileTier.GuideOnly && gradScale > 0f && !tile.IsFlatOcean)
        {
            if (tile.PredNormals257 is not null)
            {
                float[,,] n = tile.PredNormals257;
                float[] gxV = new float[OuterGridSize * OuterGridSize], gyV = new float[OuterGridSize * OuterGridSize];
                for (int r = 0; r < OuterGridSize; r++)
                {
                    int dy = r * 2, mprrY = Math.Min(511, r * 4);
                    for (int c = 0; c < OuterGridSize; c++)
                    {
                        int dx = c * 2;
                        float nx = n[dy, dx, 0], ny = n[dy, dx, 1], nz = n[dy, dx, 2];
                        if (!float.IsFinite(nx) || !float.IsFinite(ny) || !float.IsFinite(nz)) continue;
                        float invNz = 1f / MathF.Max(nz, MinNormalZ);
                        float gx = gradScale * ny * invNz * OuterCellSpacing, gy = gradScale * nx * invNz * OuterCellSpacing;
                        if (mprr is not null)
                        {
                            float sb = (objDamping > 0f && SampleObjectProb(mprr, predObj, dx, dy) > 0.1f) ? 0f : options.SteepBoost;
                            ApplyMprrSlopeConstraint(ref gx, ref gy, mprr[Math.Min(511, c * 4), mprrY], sb);
                        }
                        int idx = (r * OuterGridSize) + c;
                        gxV[idx] = gx; gyV[idx] = gy;
                    }
                }
                tile.GxVertFine = gxV; tile.GyVertFine = gyV;
                for (int r = 0; r < OuterGridSize; r++)
                    for (int c = 0; c < OuterCells; c++)
                        gxEdge[(r * OuterCells) + c] = 0.5f * (gxV[(r * OuterGridSize) + c] + gxV[(r * OuterGridSize) + c + 1]);
                for (int r = 0; r < OuterCells; r++)
                    for (int c = 0; c < OuterGridSize; c++)
                        gyEdge[(r * OuterGridSize) + c] = 0.5f * (gyV[(r * OuterGridSize) + c] + gyV[((r + 1) * OuterGridSize) + c]);
            }
            else if (tile.PredHeight257 is not null)
            {
                float[,] p = tile.PredHeight257;
                for (int r = 0; r < OuterGridSize; r++)
                    for (int c = 0; c < OuterCells; c++)
                    { float a = p[r * 2, c * 2], b = p[r * 2, (c + 1) * 2]; gxEdge[(r * OuterCells) + c] = (float.IsFinite(a) && float.IsFinite(b)) ? gradScale * (b - a) : 0f; }
                for (int r = 0; r < OuterCells; r++)
                    for (int c = 0; c < OuterGridSize; c++)
                    { float a = p[r * 2, c * 2], b = p[(r + 1) * 2, c * 2]; gyEdge[(r * OuterGridSize) + c] = (float.IsFinite(a) && float.IsFinite(b)) ? gradScale * (b - a) : 0f; }
                if (mprr is not null) ApplyMprrSlopeConstraintToEdges(gxEdge, gyEdge, mprr, options.SteepBoost, predObj, objDamping);
            }
        }

        // Example-Based Donor Micro-Relief Grafting: blend high-frequency donor brush outer gradients
        // onto non-verbatim edges (damped completely on flat ocean tiles).
        if (tile.HasDetailDonor && !tile.IsFlatOcean && tile.DonorTile is { DetailOnlyHeight257: { } detailH, DetailWeight257: { } detailW })
        {
            bool[]? vGxMask = tile.HasVerbatimDonor ? tile.DonorTile.VerbatimGxMask : null;
            bool[]? vGyMask = tile.HasVerbatimDonor ? tile.DonorTile.VerbatimGyMask : null;
            bool[,]? vMask = (tile.HasVerbatimDonor && vGxMask is null) ? tile.DonorTile.Mask257 : null;
            for (int r = 0; r < OuterGridSize; r++)
                for (int c = 0; c < OuterCells; c++)
                {
                    int edgeIdx = (r * OuterCells) + c;
                    int y = r * 2, x0 = c * 2, x1 = (c + 1) * 2;
                    if (vGxMask is not null ? vGxMask[edgeIdx] : (vMask is not null && vMask[y, x0] && vMask[y, x1])) continue;
                    float w = Math.Clamp(0.5f * (detailW[y, x0] + detailW[y, x1]), 0f, 1f);
                    if (w > 0f && float.IsFinite(detailH[y, x0]) && float.IsFinite(detailH[y, x1]))
                        gxEdge[edgeIdx] += (detailH[y, x1] - detailH[y, x0]) * w;
                }
            for (int r = 0; r < OuterCells; r++)
                for (int c = 0; c < OuterGridSize; c++)
                {
                    int edgeIdx = (r * OuterGridSize) + c;
                    int y0 = r * 2, y1 = (r + 1) * 2, x = c * 2;
                    if (vGyMask is not null ? vGyMask[edgeIdx] : (vMask is not null && vMask[y0, x] && vMask[y1, x])) continue;
                    float w = Math.Clamp(0.5f * (detailW[y0, x] + detailW[y1, x]), 0f, 1f);
                    if (w > 0f && float.IsFinite(detailH[y0, x]) && float.IsFinite(detailH[y1, x]))
                        gyEdge[edgeIdx] += (detailH[y1, x] - detailH[y0, x]) * w;
                }
        }

        // Harmonic terrain flattening under detected objects (MPRR IsObjectCovered / Stage 1 object mask).
        // Applied before verbatim donor overrides so verbatim donor edges stay 100% untouched.
        if (objDamping > 0f && (mprr is not null || predObj is not null))
        {
            for (int r = 0; r < OuterGridSize; r++)
                for (int c = 0; c < OuterCells; c++)
                { float p = SampleObjectProb(mprr, predObj, (c * 2) + 1, r * 2); if (p > 0.1f) gxEdge[(r * OuterCells) + c] *= 1f - (objDamping * p); }
            for (int r = 0; r < OuterCells; r++)
                for (int c = 0; c < OuterGridSize; c++)
                { float p = SampleObjectProb(mprr, predObj, c * 2, (r * 2) + 1); if (p > 0.1f) gyEdge[(r * OuterGridSize) + c] *= 1f - (objDamping * p); }
            if (tile.GxVertFine is not null && tile.GyVertFine is not null)
                for (int r = 0; r < OuterGridSize; r++)
                    for (int c = 0; c < OuterGridSize; c++)
                    { float p = SampleObjectProb(mprr, predObj, c * 2, r * 2); if (p > 0.1f) { float s = 1f - (objDamping * p); int vi = (r * OuterGridSize) + c; tile.GxVertFine[vi] *= s; tile.GyVertFine[vi] *= s; } }
        }

        if (tile.Tier == GuidedTileTier.DonorAdt && tile.HasVerbatimDonor && tile.DonorTile is not null && tile.DonorIsPartial)
        {
            if (tile.DonorTile.VerbatimGxEdge is not null && tile.DonorTile.VerbatimGyEdge is not null &&
                tile.DonorTile.VerbatimGxMask is not null && tile.DonorTile.VerbatimGyMask is not null)
            {
                float[] vGx = tile.DonorTile.VerbatimGxEdge, vGy = tile.DonorTile.VerbatimGyEdge;
                bool[] vGxM = tile.DonorTile.VerbatimGxMask, vGyM = tile.DonorTile.VerbatimGyMask;
                for (int i = 0; i < gxEdge.Length; i++) if (vGxM[i]) gxEdge[i] = vGx[i];
                for (int i = 0; i < gyEdge.Length; i++) if (vGyM[i]) gyEdge[i] = vGy[i];
            }
            else if (tile.DonorTile.Height257 is not null && tile.DonorTile.Mask257 is not null)
            {
                float[,] donor = tile.DonorTile.Height257;
                bool[,] mask = tile.DonorTile.Mask257;
                for (int r = 0; r < OuterGridSize; r++)
                {
                    int y = r * 2;
                    for (int c = 0; c < OuterCells; c++)
                    {
                        int x0 = c * 2, x1 = (c + 1) * 2;
                        if (mask[y, x0] && mask[y, x1])
                            gxEdge[(r * OuterCells) + c] = donor[y, x1] - donor[y, x0];
                    }
                }
                for (int r = 0; r < OuterCells; r++)
                {
                    int y0 = r * 2, y1 = (r + 1) * 2;
                    for (int c = 0; c < OuterGridSize; c++)
                    {
                        int x = c * 2;
                        if (mask[y0, x] && mask[y1, x])
                            gyEdge[(r * OuterGridSize) + c] = donor[y1, x] - donor[y0, x];
                    }
                }
            }
        }
    }

    private static void ApplyMprrSlopeConstraint(ref float gx, ref float gy, MprrTerrainCell cell, float steepBoost)
    {
        float mag = MathF.Sqrt((gx * gx) + (gy * gy));
        if (cell.IsSteep && steepBoost > 0f)
        {
            float minTrigger = MprrSteepMinTrigger * OuterCellSpacing, steepTarget = MprrSteepMinSlope * OuterCellSpacing;
            if (mag > minTrigger && mag < steepTarget)
            {
                float factor = MathF.Min(steepTarget, mag * (1f + steepBoost)) / mag;
                gx *= factor; gy *= factor;
            }
        }
        else if (cell.IsWalkable)
        {
            float maxWalkable = MprrWalkableMaxSlope * OuterCellSpacing;
            if (mag > maxWalkable) { float factor = maxWalkable / mag; gx *= factor; gy *= factor; }
        }
    }

    private static void ApplyMprrSlopeConstraintToEdges(float[] gxEdge, float[] gyEdge, MprrTerrainGrid mprr, float steepBoost, float[,]? predObj, float objDamping)
    {
        float[] gxOut = new float[gxEdge.Length], gyOut = new float[gyEdge.Length];
        for (int r = 0; r < OuterGridSize; r++)
            for (int c = 0; c < OuterCells; c++)
            {
                float gx = gxEdge[(r * OuterCells) + c], gy = 0f; int cnt = 0;
                if (r > 0) { gy += 0.5f * (gyEdge[((r - 1) * OuterGridSize) + c] + gyEdge[((r - 1) * OuterGridSize) + c + 1]); cnt++; }
                if (r < OuterCells) { gy += 0.5f * (gyEdge[(r * OuterGridSize) + c] + gyEdge[(r * OuterGridSize) + c + 1]); cnt++; }
                if (cnt > 0) gy /= cnt;
                float sb = (objDamping > 0f && SampleObjectProb(mprr, predObj, (c * 2) + 1, r * 2) > 0.1f) ? 0f : steepBoost;
                ApplyMprrSlopeConstraint(ref gx, ref gy, mprr[Math.Min(511, (c * 4) + 2), Math.Min(511, r * 4)], sb);
                gxOut[(r * OuterCells) + c] = gx;
            }
        for (int r = 0; r < OuterCells; r++)
            for (int c = 0; c < OuterGridSize; c++)
            {
                float gy = gyEdge[(r * OuterGridSize) + c], gx = 0f; int cnt = 0;
                if (c > 0) { gx += 0.5f * (gxEdge[(r * OuterCells) + c - 1] + gxEdge[((r + 1) * OuterCells) + c - 1]); cnt++; }
                if (c < OuterCells) { gx += 0.5f * (gxEdge[(r * OuterCells) + c] + gxEdge[((r + 1) * OuterCells) + c]); cnt++; }
                if (cnt > 0) gx /= cnt;
                float sb = (objDamping > 0f && SampleObjectProb(mprr, predObj, c * 2, (r * 2) + 1) > 0.1f) ? 0f : steepBoost;
                ApplyMprrSlopeConstraint(ref gx, ref gy, mprr[Math.Min(511, c * 4), Math.Min(511, (r * 4) + 2)], sb);
                gyOut[(r * OuterGridSize) + c] = gy;
            }
        Array.Copy(gxOut, gxEdge, gxEdge.Length);
        Array.Copy(gyOut, gyEdge, gyEdge.Length);
    }

    private static float SampleObjectProb(MprrTerrainGrid? mprr, float[,]? predObj, int denseX, int denseY)
    {
        float prob = (mprr is not null && mprr[Math.Clamp(denseX * 2, 0, 511), Math.Clamp(denseY * 2, 0, 511)].IsObjectCovered) ? 1f : 0f;
        if (predObj is not null)
        {
            int h = predObj.GetLength(0), w = predObj.GetLength(1);
            int py = h == 256 ? Math.Clamp(denseY, 0, 255) : Math.Clamp((denseY * h) / DenseGridSize, 0, h - 1);
            int px = w == 256 ? Math.Clamp(denseX, 0, 255) : Math.Clamp((denseX * w) / DenseGridSize, 0, w - 1);
            float v = predObj[py, px];
            if (float.IsFinite(v) && v > prob) prob = Math.Clamp(v, 0f, 1f);
        }
        return prob;
    }

    private static void LinkTileNeighbors(TileSolverData[] tiles)
    {
        Dictionary<(int, int), int> byCoord = new(tiles.Length);
        for (int i = 0; i < tiles.Length; i++) byCoord[(tiles[i].TileX, tiles[i].TileY)] = i;
        foreach (TileSolverData t in tiles)
        {
            t.Left = byCoord.GetValueOrDefault((t.TileX - 1, t.TileY), -1);
            t.Right = byCoord.GetValueOrDefault((t.TileX + 1, t.TileY), -1);
            t.Top = byCoord.GetValueOrDefault((t.TileX, t.TileY - 1), -1);
            t.Bottom = byCoord.GetValueOrDefault((t.TileX, t.TileY + 1), -1);
            t.TopLeft = byCoord.GetValueOrDefault((t.TileX - 1, t.TileY - 1), -1);
            t.TopRight = byCoord.GetValueOrDefault((t.TileX + 1, t.TileY - 1), -1);
            t.BottomLeft = byCoord.GetValueOrDefault((t.TileX - 1, t.TileY + 1), -1);
            t.BottomRight = byCoord.GetValueOrDefault((t.TileX + 1, t.TileY + 1), -1);
        }
    }

    private static void AverageCrossTileGradients(TileSolverData[] tiles)
    {
        foreach (TileSolverData t in tiles)
        {
            if (t.Right >= 0)
            {
                TileSolverData rt = tiles[t.Right];
                if (t.GxVertFine is not null && rt.GxVertFine is not null)
                {
                    for (int r = 0; r < OuterGridSize; r++)
                    {
                        int a = (r * OuterGridSize) + OuterCells, b = r * OuterGridSize;
                        t.GxVertFine[a] = rt.GxVertFine[b] = 0.5f * (t.GxVertFine[a] + rt.GxVertFine[b]);
                        t.GyVertFine![a] = rt.GyVertFine![b] = 0.5f * (t.GyVertFine[a] + rt.GyVertFine[b]);
                        t.GxEdgeFine![(r * OuterCells) + OuterCells - 1] = 0.5f * (t.GxVertFine[a - 1] + t.GxVertFine[a]);
                        rt.GxEdgeFine![r * OuterCells] = 0.5f * (rt.GxVertFine[b] + rt.GxVertFine[b + 1]);
                    }
                }
                for (int r = 0; r < OuterCells; r++)
                {
                    int a = (r * OuterGridSize) + OuterCells, b = r * OuterGridSize;
                    t.GyEdgeFine![a] = rt.GyEdgeFine![b] = 0.5f * (t.GyEdgeFine[a] + rt.GyEdgeFine[b]);
                }
            }
            if (t.Bottom >= 0)
            {
                TileSolverData bt = tiles[t.Bottom];
                if (t.GxVertFine is not null && bt.GxVertFine is not null)
                {
                    for (int c = 0; c < OuterGridSize; c++)
                    {
                        int a = (OuterCells * OuterGridSize) + c, b = c;
                        t.GxVertFine[a] = bt.GxVertFine[b] = 0.5f * (t.GxVertFine[a] + bt.GxVertFine[b]);
                        t.GyVertFine![a] = bt.GyVertFine![b] = 0.5f * (t.GyVertFine[a] + bt.GyVertFine[b]);
                        t.GyEdgeFine![((OuterCells - 1) * OuterGridSize) + c] = 0.5f * (t.GyVertFine[((OuterCells - 1) * OuterGridSize) + c] + t.GyVertFine[a]);
                        bt.GyEdgeFine![c] = 0.5f * (bt.GyVertFine[b] + bt.GyVertFine[OuterGridSize + c]);
                    }
                }
                for (int c = 0; c < OuterCells; c++)
                {
                    int a = (OuterCells * OuterCells) + c, b = c;
                    t.GxEdgeFine![a] = bt.GxEdgeFine![b] = 0.5f * (t.GxEdgeFine[a] + bt.GxEdgeFine[b]);
                }
            }
        }
    }

    private static List<TileComponent> FindConnectedComponents(TileSolverData[] tiles, out int anchoredCompTiles, out int isolatedCompTiles)
    {
        anchoredCompTiles = isolatedCompTiles = 0;
        bool[] visited = new bool[tiles.Length];
        List<TileComponent> components = [];
        Queue<int> queue = new();
        for (int i = 0; i < tiles.Length; i++)
        {
            if (visited[i]) continue;
            visited[i] = true; queue.Enqueue(i);
            List<int> members = []; bool hasAnchor = false;
            while (queue.Count > 0)
            {
                int cur = queue.Dequeue(); members.Add(cur);
                TileSolverData t = tiles[cur];
                if (t.Anchored) hasAnchor = true;
                foreach (int nb in (ReadOnlySpan<int>)[t.Left, t.Right, t.Top, t.Bottom])
                    if (nb >= 0 && !visited[nb]) { visited[nb] = true; queue.Enqueue(nb); }
            }
            if (hasAnchor) anchoredCompTiles += members.Count; else isolatedCompTiles += members.Count;
            components.Add(new TileComponent(members.ToArray(), hasAnchor));
        }
        return components;
    }

    private static SharedCorner[] CollectSharedCorners(TileSolverData[] tiles)
    {
        Dictionary<(int gx, int gy), List<(int TileIdx, int CornerSlot)>> map = new(tiles.Length * 2);
        static void Add(Dictionary<(int, int), List<(int, int)>> m, (int, int) k, int ti, int slot)
        { if (!m.TryGetValue(k, out var list)) m[k] = list = new(4); list.Add((ti, slot)); }

        for (int i = 0; i < tiles.Length; i++)
        {
            TileSolverData t = tiles[i];
            Add(map, (t.TileX, t.TileY), i, 0); Add(map, (t.TileX + 1, t.TileY), i, 1);
            Add(map, (t.TileX, t.TileY + 1), i, 2); Add(map, (t.TileX + 1, t.TileY + 1), i, 3);
        }
        return map.Values.Where(static g => g.Count >= 2).Select(static g => new SharedCorner(g.ToArray())).ToArray();
    }

    private static int ResolveCornerIndex(int slot, int n, int stride) => slot switch { 0 => 0, 1 => n, 2 => n * stride, _ => (n * stride) + n };
    private static (int Y, int X) ResolveDenseCornerCoords(int slot) => slot switch { 0 => (0, 0), 1 => (0, 256), 2 => (256, 0), _ => (256, 256) };

    // Step 4: Unified 5-Level Multigrid Screened Poisson Solver

    private static float[][] SolveUnifiedMultigrid(TileSolverData[] tiles, SharedCorner[] sharedCorners, List<TileComponent> components)
    {
        int tileCount = tiles.Length, levels = LevelCells.Length;
        float[][][] gxLevels = new float[levels][][], gyLevels = new float[levels][][];
        gxLevels[levels - 1] = tiles.Select(static t => t.GxEdgeFine!).ToArray();
        gyLevels[levels - 1] = tiles.Select(static t => t.GyEdgeFine!).ToArray();

        for (int lvl = levels - 2; lvl >= 0; lvl--)
        {
            int nCoarse = LevelCells[lvl];
            gxLevels[lvl] = new float[tileCount][]; gyLevels[lvl] = new float[tileCount][];
            float[][] gxFine = gxLevels[lvl + 1], gyFine = gyLevels[lvl + 1];
            Parallel.For(0, tileCount, i => { CoarsenTileGradients(tiles, i, nCoarse, gxFine, gyFine, out gxLevels[lvl][i], out gyLevels[lvl][i]); });
        }

        float[][][] wdlPriors = BuildSmoothWdlPriorPyramid(tiles, sharedCorners);
        float[][] currentH = InitializeLevel0Heights(tiles, components);

        for (int lvl = 0; lvl < levels; lvl++)
        {
            int n = LevelCells[lvl], stride = n + 1, verts = stride * stride;
            float[][] rhs = new float[tileCount][], invDiag = new float[tileCount][];
            float[][] anchorW = new float[tileCount][], anchorWZ = new float[tileCount][];
            bool[][] fixedMask = new bool[tileCount][];

            float[][] wdlPriorLvl = wdlPriors[lvl];
            Parallel.For(0, tileCount, i => BuildLocalAnchorsAtLevel(tiles[i], lvl, n, wdlPriorLvl[i], out anchorW[i], out anchorWZ[i], out fixedMask[i]));
            MergeSharedBorderAnchors(tiles, sharedCorners, n, anchorW, anchorWZ, fixedMask, currentH);
            wdlPriors[lvl] = [];

            float[][] gxLvl = gxLevels[lvl], gyLvl = gyLevels[lvl];
            Parallel.For(0, tileCount, i =>
            {
                rhs[i] = new float[verts]; invDiag[i] = new float[verts];
                BuildSystemAtLevel(tiles, i, n, gxLvl, gyLvl, anchorW[i], anchorWZ[i], fixedMask[i], rhs[i], invDiag[i]);
            });

            SyncSharedBorders(tiles, sharedCorners, currentH, n);
            float omega = LevelOmega[lvl];
            int maxIter = LevelIterations[lvl];
            for (int iter = 0; iter < maxIter; iter++)
            {
                float dRed = RunRedBlackHalfSweep(tiles, currentH, rhs, invDiag, n, omega, color: 0);
                SyncSharedBorders(tiles, sharedCorners, currentH, n);
                float dBlack = RunRedBlackHalfSweep(tiles, currentH, rhs, invDiag, n, omega, color: 1);
                SyncSharedBorders(tiles, sharedCorners, currentH, n);
                if (lvl == 0 && iter >= 20 && MathF.Max(dRed, dBlack) < 1e-4f) break;
            }

            if (lvl == 0 || lvl == levels - 1) PinIsolatedComponentsToZeroP05(components, currentH, n);
            gxLevels[lvl] = []; gyLevels[lvl] = [];

            if (lvl < levels - 1)
            {
                int nNext = LevelCells[lvl + 1];
                float[][] nextH = new float[tileCount][];
                Parallel.For(0, tileCount, i => nextH[i] = ProlongateCatmullRom(tiles, i, currentH, n, nNext));
                ApplyRealAdtDirichlet(tiles, nextH, nNext);
                SyncSharedBorders(tiles, sharedCorners, nextH, nNext);
                currentH = nextH;
            }
        }

        ApplyRealAdtDirichlet(tiles, currentH, OuterCells);
        SyncSharedBorders(tiles, sharedCorners, currentH, OuterCells);
        return currentH;
    }

    private static void CoarsenTileGradients(
        TileSolverData[] tiles, int tileIdx, int nCoarse, float[][] gxFineAll, float[][] gyFineAll,
        out float[] gxCoarse, out float[] gyCoarse)
    {
        TileSolverData t = tiles[tileIdx];
        int nFine = nCoarse * 2, fStride = nFine + 1, cStride = nCoarse + 1;
        gxCoarse = new float[cStride * nCoarse]; gyCoarse = new float[nCoarse * cStride];
        float[] gxF = gxFineAll[tileIdx], gyF = gyFineAll[tileIdx];
        float[]? gxTop = t.Top >= 0 ? gxFineAll[t.Top] : null, gxBot = t.Bottom >= 0 ? gxFineAll[t.Bottom] : null;
        float[]? gyL = t.Left >= 0 ? gyFineAll[t.Left] : null, gyR = t.Right >= 0 ? gyFineAll[t.Right] : null;

        for (int r = 0; r <= nCoarse; r++)
        {
            int fr = r * 2, cRow = r * nCoarse;
            for (int c = 0; c < nCoarse; c++)
            {
                int fc = c * 2;
                float mid = gxF[(fr * nFine) + fc] + gxF[(fr * nFine) + fc + 1];
                bool hasA = fr > 0 || gxTop is not null, hasB = fr < nFine || gxBot is not null;
                if (hasA && hasB)
                {
                    float a = fr > 0 ? gxF[((fr - 1) * nFine) + fc] + gxF[((fr - 1) * nFine) + fc + 1] : gxTop![((nFine - 1) * nFine) + fc] + gxTop[((nFine - 1) * nFine) + fc + 1];
                    float b = fr < nFine ? gxF[((fr + 1) * nFine) + fc] + gxF[((fr + 1) * nFine) + fc + 1] : gxBot![nFine + fc] + gxBot[nFine + fc + 1];
                    gxCoarse[cRow + c] = (0.25f * a) + (0.50f * mid) + (0.25f * b);
                }
                else gxCoarse[cRow + c] = mid;
            }
        }
        for (int r = 0; r < nCoarse; r++)
        {
            int fr = r * 2, cRow = r * cStride;
            for (int c = 0; c <= nCoarse; c++)
            {
                int fc = c * 2;
                float mid = gyF[(fr * fStride) + fc] + gyF[((fr + 1) * fStride) + fc];
                bool hasL = fc > 0 || gyL is not null, hasR = fc < nFine || gyR is not null;
                if (hasL && hasR)
                {
                    float l = fc > 0 ? gyF[(fr * fStride) + fc - 1] + gyF[((fr + 1) * fStride) + fc - 1] : gyL![(fr * fStride) + nFine - 1] + gyL[((fr + 1) * fStride) + nFine - 1];
                    float rv = fc < nFine ? gyF[(fr * fStride) + fc + 1] + gyF[((fr + 1) * fStride) + fc + 1] : gyR![(fr * fStride) + 1] + gyR[((fr + 1) * fStride) + 1];
                    gyCoarse[cRow + c] = (0.25f * l) + (0.50f * mid) + (0.25f * rv);
                }
                else gyCoarse[cRow + c] = mid;
            }
        }
    }

    private static float[][] InitializeLevel0Heights(TileSolverData[] tiles, List<TileComponent> components)
    {
        int n0 = LevelCells[0], stride = n0 + 1, verts = stride * stride;
        float[][] h0 = new float[tiles.Length][];
        float[] tileSeedZ = new float[tiles.Length];

        foreach (TileComponent comp in components)
        {
            double sum = 0.0; int cnt = 0;
            foreach (int idx in comp.Members)
            {
                TileSolverData t = tiles[idx];
                if (t.RealAdtHeight is not null) { sum += t.RealAdtHeight[128, 128]; cnt++; }
                else if (t.WdlTile is not null) { sum += t.WdlMean; cnt++; }
                else if (t.DonorTile is not null && t.DonorHasAnyAnchored) { sum += GuidedDonorGeometryBuilder.ComputeAnchoredDonorMeanZ(t.DonorTile); cnt++; }
                else if (t.ClampedContacts.Count > 0) { sum += ComputeWeightedMeanAnchorZ(t.ClampedContacts); cnt++; }
                else if (t.Wl is { CoveredCount: > 0 }) { sum += t.Wl.MeanSurfaceZ - WlBedDepthYards; cnt++; }
                else if (t.Pm4?.Grid is { LiquidCellCount: > 0 } g && TryComputeMedianLiquidBedZ(g) is float bz) { sum += bz; cnt++; }
            }
            float fallback = cnt > 0 ? (float)(sum / cnt) : 0f;
            foreach (int idx in comp.Members) tileSeedZ[idx] = fallback;
        }

        for (int i = 0; i < tiles.Length; i++)
        {
            TileSolverData t = tiles[i];
            float[] grid = new float[verts];
            if (t.Tier == GuidedTileTier.RealAdt && t.RealAdtHeight is not null)
                for (int r = 0; r <= n0; r++) for (int c = 0; c <= n0; c++) grid[(r * stride) + c] = t.RealAdtHeight[r * 32, c * 32];
            else if (t.WdlTile is not null)
                for (int r = 0; r <= n0; r++) for (int c = 0; c <= n0; c++) grid[(r * stride) + c] = t.WdlTile.GetOuterHeight(c * 2, r * 2);
            else
            {
                float seed = t.ClampedContacts.Count > 0
                    ? ComputeWeightedMeanAnchorZ(t.ClampedContacts)
                    : (t.Wl is { CoveredCount: > 0 }
                        ? t.Wl.MeanSurfaceZ - WlBedDepthYards
                        : (t.Pm4?.Grid is { LiquidCellCount: > 0 } g && TryComputeMedianLiquidBedZ(g) is float bz
                            ? bz
                            : tileSeedZ[i]));
                Array.Fill(grid, seed);
            }

            if (t.Tier == GuidedTileTier.DonorAdt && t.DonorTile is not null && t.DonorHasAnyAnchored && t.DonorTile.Height257 is not null)
            {
                float[,] dh = t.DonorTile.Height257;
                for (int r = 0; r <= n0; r++)
                    for (int c = 0; c <= n0; c++)
                        if (GuidedDonorGeometryBuilder.IsDonorAnchored(t.DonorTile, r * 32, c * 32))
                            grid[(r * stride) + c] = dh[r * 32, c * 32];
            }
            h0[i] = grid;
        }
        return h0;
    }

    /// <summary>
    /// Precomputes a continent-wide smooth WDL macro surface across all 5 multigrid levels (n = 8..128)
    /// from the true 4-triangle WDL diamond mesh (<see cref="OriginalWdlTerrain.Expand"/>) followed by
    /// cross-tile separable binomial smoothing. Respecting the true diamond topology avoids the axis-aligned
    /// outer-vs-inner checkerboard sawtooth ("vertical cliff fluting" / dimpling) while rounding off
    /// piecewise-linear chunk-edge creases cleanly with zero overshoot.
    /// </summary>
    private static float[][][] BuildSmoothWdlPriorPyramid(TileSolverData[] tiles, SharedCorner[] sharedCorners)
    {
        int tileCount = tiles.Length, levels = LevelCells.Length;
        float[][][] pyramid = new float[levels][][];
        bool[] hasMacroGuide = new bool[tileCount];
        for (int i = 0; i < tileCount; i++)
            hasMacroGuide[i] = tiles[i].WdlTile is not null || tiles[i].RealAdtHeight is not null;

        // Build Level 4 (n = 128, 129x129) directly from exact WDL 4-triangle diamond expansion
        // (and RealAdt outer heights for cross-tile boundary continuity), then apply 6 passes of
        // cross-tile [1, 2, 1]/4 separable binomial smoothing (sigma ≈ 2.45 outer cells ≈ 10 yd).
        // This preserves exact diamond geometry without outer-vs-inner fluting and smooths linear facets.
        float[][] fine = new float[tileCount][];
        Parallel.For(0, tileCount, i =>
        {
            if (!hasMacroGuide[i]) { fine[i] = []; return; }
            TileSolverData t = tiles[i];
            float[] g = new float[OuterGridSize * OuterGridSize];
            if (t.WdlTile is not null)
            {
                if (t.IsFlatOcean)
                {
                    Array.Fill(g, t.WdlMean);
                }
                else
                {
                    float[] expanded257 = OriginalWdlTerrain.Expand(t.WdlTile);
                    for (int r = 0; r <= OuterCells; r++)
                        for (int c = 0; c <= OuterCells; c++)
                            g[(r * OuterGridSize) + c] = expanded257[((r * 2) * DenseGridSize) + (c * 2)];
                }
            }
            else if (t.RealAdtHeight is not null)
            {
                for (int r = 0; r <= OuterCells; r++)
                    for (int c = 0; c <= OuterCells; c++)
                        g[(r * OuterGridSize) + c] = t.RealAdtHeight[r * 2, c * 2];
            }
            fine[i] = g;
        });

        SyncWdlPriorBorders(tiles, sharedCorners, fine, hasMacroGuide, OuterCells);

        // 6 separable cross-tile binomial [1, 2, 1]/4 passes (~Gaussian sigma = sqrt(6 * 0.5) ≈ 1.73 -> 10 passes = 2.24 cells ≈ 9.3 yd)
        float[][] scratch = new float[tileCount][];
        for (int i = 0; i < tileCount; i++)
            scratch[i] = hasMacroGuide[i] ? new float[OuterGridSize * OuterGridSize] : [];

        const int smoothPasses = 10;
        for (int pass = 0; pass < smoothPasses; pass++)
        {
            // Horizontal pass (cross-tile)
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i] || tiles[i].IsFlatOcean || tiles[i].Tier == GuidedTileTier.RealAdt)
                {
                    if (hasMacroGuide[i]) Array.Copy(fine[i], scratch[i], fine[i].Length);
                    return;
                }
                TileSolverData t = tiles[i];
                float[] src = fine[i], dst = scratch[i];
                float[]? srcL = (t.Left >= 0 && hasMacroGuide[t.Left]) ? fine[t.Left] : null;
                float[]? srcR = (t.Right >= 0 && hasMacroGuide[t.Right]) ? fine[t.Right] : null;
                for (int r = 0; r <= OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    for (int c = 0; c <= OuterCells; c++)
                    {
                        float center = src[rowOff + c];
                        float left = c > 0 ? src[rowOff + c - 1] : (srcL is not null ? srcL[rowOff + OuterCells - 1] : center);
                        float right = c < OuterCells ? src[rowOff + c + 1] : (srcR is not null ? srcR[rowOff + 1] : center);
                        dst[rowOff + c] = (0.25f * left) + (0.50f * center) + (0.25f * right);
                    }
                }
            });
            SyncWdlPriorBorders(tiles, sharedCorners, scratch, hasMacroGuide, OuterCells);

            // Vertical pass (cross-tile)
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i] || tiles[i].IsFlatOcean || tiles[i].Tier == GuidedTileTier.RealAdt)
                {
                    if (hasMacroGuide[i]) Array.Copy(scratch[i], fine[i], scratch[i].Length);
                    return;
                }
                TileSolverData t = tiles[i];
                float[] src = scratch[i], dst = fine[i];
                float[]? srcT = (t.Top >= 0 && hasMacroGuide[t.Top]) ? scratch[t.Top] : null;
                float[]? srcB = (t.Bottom >= 0 && hasMacroGuide[t.Bottom]) ? scratch[t.Bottom] : null;
                for (int r = 0; r <= OuterCells; r++)
                {
                    int rowOff = r * OuterGridSize;
                    for (int c = 0; c <= OuterCells; c++)
                    {
                        float center = src[rowOff + c];
                        float up = r > 0 ? src[((r - 1) * OuterGridSize) + c] : (srcT is not null ? srcT[((OuterCells - 1) * OuterGridSize) + c] : center);
                        float down = r < OuterCells ? src[((r + 1) * OuterGridSize) + c] : (srcB is not null ? srcB[OuterGridSize + c] : center);
                        dst[rowOff + c] = (0.25f * up) + (0.50f * center) + (0.25f * down);
                    }
                }
            });
            SyncWdlPriorBorders(tiles, sharedCorners, fine, hasMacroGuide, OuterCells);
        }

        pyramid[levels - 1] = fine;

        // Restrict fine smooth WDL prior down to coarser levels (n = 64, 32, 16, 8) by exact subsampling
        for (int lvl = levels - 2; lvl >= 0; lvl--)
        {
            int nCur = LevelCells[lvl], stride = nCur + 1, step = OuterCells / nCur;
            pyramid[lvl] = new float[tileCount][];
            Parallel.For(0, tileCount, i =>
            {
                if (!hasMacroGuide[i]) { pyramid[lvl][i] = []; return; }
                float[] g = new float[stride * stride], src = fine[i];
                for (int r = 0; r <= nCur; r++)
                    for (int c = 0; c <= nCur; c++)
                        g[(r * stride) + c] = src[((r * step) * OuterGridSize) + (c * step)];
                pyramid[lvl][i] = g;
            });
        }

        return pyramid;
    }

    private static void SyncWdlPriorBorders(TileSolverData[] tiles, SharedCorner[] sharedCorners, float[][] priorAll, bool[] hasGuide, int n)
    {
        int stride = n + 1;
        for (int i = 0; i < tiles.Length; i++)
        {
            if (!hasGuide[i]) continue;
            TileSolverData t = tiles[i];
            if (t.Right >= 0 && hasGuide[t.Right])
            {
                float[] ha = priorAll[i], hb = priorAll[t.Right];
                for (int r = 1; r < n; r++) ha[(r * stride) + n] = hb[r * stride] = 0.5f * (ha[(r * stride) + n] + hb[r * stride]);
            }
            if (t.Bottom >= 0 && hasGuide[t.Bottom])
            {
                float[] ha = priorAll[i], hb = priorAll[t.Bottom];
                for (int c = 1; c < n; c++) ha[(n * stride) + c] = hb[c] = 0.5f * (ha[(n * stride) + c] + hb[c]);
            }
        }
        foreach (SharedCorner corner in sharedCorners)
        {
            float sum = 0f; int cnt = 0;
            foreach ((int ti, int slot) in corner.Entries)
                if (hasGuide[ti]) { sum += priorAll[ti][ResolveCornerIndex(slot, n, stride)]; cnt++; }
            if (cnt < 2) continue;
            float avg = sum / cnt;
            foreach ((int ti, int slot) in corner.Entries)
                if (hasGuide[ti]) priorAll[ti][ResolveCornerIndex(slot, n, stride)] = avg;
        }
    }

    private static void BuildLocalAnchorsAtLevel(TileSolverData tile, int lvl, int n, float[] wdlPrior, out float[] w, out float[] wz, out bool[] fixedMask)
    {
        int stride = n + 1, verts = stride * stride;
        w = new float[verts]; wz = new float[verts]; fixedMask = new bool[verts];
        if (tile.Tier == GuidedTileTier.RealAdt) { Array.Fill(fixedMask, true); return; }

        GuidedDonorTile? anchoredDonor = (tile.Tier == GuidedTileTier.DonorAdt && tile.DonorHasAnyAnchored && tile.DonorTile is { Height257: not null })
            ? tile.DonorTile
            : null;
        int denseStep = 256 / n;

        if (tile.WdlTile is not null)
        {
            if (tile.IsFlatOcean)
            {
                float oceanW = lvl <= 2 ? 4.0f : 2.0f;
                for (int r = 0; r <= n; r++)
                    for (int c = 0; c <= n; c++)
                    {
                        if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, r * denseStep, c * denseStep)) continue;
                        int idx = (r * stride) + c;
                        w[idx] = oceanW; wz[idx] = oceanW * tile.WdlMean;
                    }
                if (anchoredDonor is null) return;
            }
            else if (wdlPrior.Length == verts)
            {
                float denseW = (tile.Tier == GuidedTileTier.GuideOnly && !tile.HasDetailDonor)
                    ? LevelGuideOnlyWdlWeight[lvl]
                    : LevelWdlWeight[lvl];
                for (int r = 0; r <= n; r++)
                    for (int c = 0; c <= n; c++)
                    {
                        if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, r * denseStep, c * denseStep)) continue;
                        int idx = (r * stride) + c;
                        w[idx] = denseW;
                        wz[idx] = denseW * wdlPrior[idx];
                    }
            }
        }

        if (tile.ClampedContacts.Count > 0)
        {
            // Splat MPRL ground contacts with a smooth raised-cosine kernel (~20 yd radius)
            // instead of 1-vertex point springs so building contacts never create Laplacian dimples.
            float scaleToLevel = n / 256f;
            float radiusCells = MathF.Max(1.0f, 20f / (TileSize / n));
            int radInt = (int)MathF.Ceiling(radiusCells);
            foreach (PreparedAnchorContact c in tile.ClampedContacts)
            {
                float cx = c.DenseX * scaleToLevel, cy = c.DenseY * scaleToLevel;
                int x0 = Math.Max(0, (int)MathF.Floor(cx) - radInt), x1 = Math.Min(n, (int)MathF.Ceiling(cx) + radInt);
                int y0 = Math.Max(0, (int)MathF.Floor(cy) - radInt), y1 = Math.Min(n, (int)MathF.Ceiling(cy) + radInt);
                float kSum = 0f;
                for (int gy = y0; gy <= y1; gy++)
                    for (int gx = x0; gx <= x1; gx++)
                    {
                        if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, gy * denseStep, gx * denseStep)) continue;
                        float d = MathF.Sqrt(((gx - cx) * (gx - cx)) + ((gy - cy) * (gy - cy)));
                        if (d < radiusCells) kSum += 0.5f * (1f + MathF.Cos(MathF.PI * (d / radiusCells)));
                    }
                if (kSum <= 1e-6f) continue;
                float normScale = c.Weight / kSum;
                for (int gy = y0; gy <= y1; gy++)
                    for (int gx = x0; gx <= x1; gx++)
                    {
                        if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, gy * denseStep, gx * denseStep)) continue;
                        float d = MathF.Sqrt(((gx - cx) * (gx - cx)) + ((gy - cy) * (gy - cy)));
                        if (d >= radiusCells) continue;
                        float kw = normScale * 0.5f * (1f + MathF.Cos(MathF.PI * (d / radiusCells)));
                        AddAnchor(w, wz, (gy * stride) + gx, kw, c.TargetZ);
                    }
            }
        }

        if (tile.WdlTile is null && tile.Wl is { CoveredCount: > 0 } wl)
        {
            ApplyWlAnchorsAtLevel(wl, lvl, n, stride, w, wz, anchoredDonor, denseStep);
        }

        if (tile.WdlTile is null && tile.ClampedContacts.Count == 0 && tile.Pm4?.Grid is { LiquidCellCount: > 0 } grid)
        {
            float liqW = lvl <= 1 ? 1.0f : 0.15f;
            for (int r = 0; r <= n; r++)
                for (int c = 0; c <= n; c++)
                {
                    if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, r * denseStep, c * denseStep)) continue;
                    if (grid[Math.Min(511, (c * 512) / n), Math.Min(511, (r * 512) / n)] is { HasLiquid: true } cell)
                        AddAnchor(w, wz, (r * stride) + c, liqW, cell.LiquidHeightYards - 3.0f);
                }
        }

        if (anchoredDonor is not null)
        {
            float donorW = LevelDonorWeight[lvl];
            float[,] dh = anchoredDonor.Height257!;
            for (int r = 0; r <= n; r++)
            {
                int dy = r * denseStep;
                for (int c = 0; c <= n; c++)
                {
                    int dx = c * denseStep;
                    if (!GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, dy, dx)) continue;
                    int idx = (r * stride) + c;
                    w[idx] = donorW;
                    wz[idx] = donorW * dh[dy, dx];
                }
            }
        }
    }

    private static void ApplyWlAnchorsAtLevel(
        WlGuideData wl, int lvl, int n, int stride, float[] w, float[] wz, GuidedDonorTile? anchoredDonor, int denseStep)
    {
        float wlW = LevelWlWeight[lvl];
        int wlStep = OuterCells / n;
        int hits = 0;
        for (int r = 0; r <= n; r++)
        {
            int wr = r * wlStep;
            for (int c = 0; c <= n; c++)
            {
                if (anchoredDonor is not null && GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, r * denseStep, c * denseStep)) continue;
                int wc = c * wlStep;
                if (!wl.Covered129[wr, wc]) continue;
                AddAnchor(w, wz, (r * stride) + c, wlW, wl.SurfaceZ129[wr, wc] - WlBedDepthYards);
                hits++;
            }
        }

        if (hits == 0)
        {
            int cr = Math.Clamp((int)MathF.Round(wl.CentroidY129 / wlStep), 0, n);
            int cc = Math.Clamp((int)MathF.Round(wl.CentroidX129 / wlStep), 0, n);
            if (anchoredDonor is null || !GuidedDonorGeometryBuilder.IsDonorAnchored(anchoredDonor, cr * denseStep, cc * denseStep))
                AddAnchor(w, wz, (cr * stride) + cc, wlW, wl.MeanSurfaceZ - WlBedDepthYards);
        }
    }

    private static void AddAnchor(float[] w, float[] wz, int idx, float addW, float targetZ)
    {
        if (w[idx] <= 0f) { w[idx] = addW; wz[idx] = addW * targetZ; return; }
        float combinedW = MathF.Min(6.0f, w[idx] + addW);
        float blendedZ = (wz[idx] + (addW * targetZ)) / (w[idx] + addW);
        w[idx] = combinedW; wz[idx] = combinedW * blendedZ;
    }

    private static void MergeSharedBorderAnchors(
        TileSolverData[] tiles, SharedCorner[] sharedCorners, int n,
        float[][] anchorW, float[][] anchorWZ, bool[][] fixedMask, float[][] currentH)
    {
        int stride = n + 1;
        for (int i = 0; i < tiles.Length; i++)
        {
            TileSolverData t = tiles[i];
            if (t.Right >= 0)
                for (int r = 1; r < n; r++)
                    MergeAnchorPair(anchorW[i], anchorWZ[i], fixedMask[i], currentH[i], (r * stride) + n,
                        anchorW[t.Right], anchorWZ[t.Right], fixedMask[t.Right], currentH[t.Right], r * stride);
            if (t.Bottom >= 0)
                for (int c = 1; c < n; c++)
                    MergeAnchorPair(anchorW[i], anchorWZ[i], fixedMask[i], currentH[i], (n * stride) + c,
                        anchorW[t.Bottom], anchorWZ[t.Bottom], fixedMask[t.Bottom], currentH[t.Bottom], c);
        }
        foreach (SharedCorner corner in sharedCorners)
        {
            bool anyFixed = false; float fixedSum = 0f, maxW = 0f, sumW = 0f, sumWZ = 0f; int fixedCnt = 0;
            foreach ((int ti, int slot) in corner.Entries)
            {
                int vi = ResolveCornerIndex(slot, n, stride);
                if (fixedMask[ti][vi]) { anyFixed = true; fixedSum += currentH[ti][vi]; fixedCnt++; }
                float wi = anchorW[ti][vi];
                if (wi > 0f) { if (wi > maxW) maxW = wi; sumW += wi; sumWZ += anchorWZ[ti][vi]; }
            }
            if (anyFixed)
            {
                float z = fixedSum / fixedCnt;
                foreach ((int ti, int slot) in corner.Entries) { int vi = ResolveCornerIndex(slot, n, stride); fixedMask[ti][vi] = true; anchorW[ti][vi] = anchorWZ[ti][vi] = 0f; currentH[ti][vi] = z; }
            }
            else if (sumW > 0f)
            {
                float avgZ = sumWZ / sumW;
                foreach ((int ti, int slot) in corner.Entries) { int vi = ResolveCornerIndex(slot, n, stride); anchorW[ti][vi] = maxW; anchorWZ[ti][vi] = maxW * avgZ; }
            }
        }
    }

    private static void MergeAnchorPair(float[] wA, float[] wzA, bool[] fxA, float[] hA, int idxA, float[] wB, float[] wzB, bool[] fxB, float[] hB, int idxB)
    {
        if (fxA[idxA] || fxB[idxB])
        {
            float z = (fxA[idxA] && fxB[idxB]) ? 0.5f * (hA[idxA] + hB[idxB]) : (fxA[idxA] ? hA[idxA] : hB[idxB]);
            fxA[idxA] = fxB[idxB] = true; wA[idxA] = wB[idxB] = wzA[idxA] = wzB[idxB] = 0f; hA[idxA] = hB[idxB] = z;
            return;
        }
        float wa = wA[idxA], wb = wB[idxB];
        if (wa <= 0f && wb <= 0f) return;
        float mergedW = MathF.Max(wa, wb), avgZ = (wzA[idxA] + wzB[idxB]) / (wa + wb);
        wA[idxA] = wB[idxB] = mergedW; wzA[idxA] = wzB[idxB] = mergedW * avgZ;
    }

    private static void BuildSystemAtLevel(
        TileSolverData[] tiles, int tileIdx, int n, float[][] gxAll, float[][] gyAll,
        float[] anchorW, float[] anchorWZ, bool[] fixedMask, float[] rhs, float[] invDiag)
    {
        TileSolverData t = tiles[tileIdx];
        int stride = n + 1;
        float[] gx = gxAll[tileIdx], gy = gyAll[tileIdx];
        float[]? gxL = t.Left >= 0 ? gxAll[t.Left] : null, gxR = t.Right >= 0 ? gxAll[t.Right] : null;
        float[]? gxTL = t.TopLeft >= 0 ? gxAll[t.TopLeft] : null, gxTR = t.TopRight >= 0 ? gxAll[t.TopRight] : null;
        float[]? gxBL = t.BottomLeft >= 0 ? gxAll[t.BottomLeft] : null, gxBR = t.BottomRight >= 0 ? gxAll[t.BottomRight] : null;
        float[]? gyT = t.Top >= 0 ? gyAll[t.Top] : null, gyB = t.Bottom >= 0 ? gyAll[t.Bottom] : null;
        float[]? gyTL = t.TopLeft >= 0 ? gyAll[t.TopLeft] : null, gyTR = t.TopRight >= 0 ? gyAll[t.TopRight] : null;
        float[]? gyBL = t.BottomLeft >= 0 ? gyAll[t.BottomLeft] : null, gyBR = t.BottomRight >= 0 ? gyAll[t.BottomRight] : null;

        for (int r = 0; r <= n; r++)
        {
            int rowOff = r * stride, gxRow = r * n;
            for (int c = 0; c <= n; c++)
            {
                int idx = rowOff + c;
                if (fixedMask[idx]) { invDiag[idx] = rhs[idx] = 0f; continue; }
                float div = 0f; int deg = 0;
                if (c > 0) { div += gx[gxRow + c - 1]; deg++; } else if (gxL is not null) { div += gxL[gxRow + n - 1]; deg++; } else if (r == 0 && gxTL is not null) { div += gxTL[(n * n) + n - 1]; deg++; } else if (r == n && gxBL is not null) { div += gxBL[n - 1]; deg++; }
                if (c < n) { div -= gx[gxRow + c]; deg++; } else if (gxR is not null) { div -= gxR[gxRow]; deg++; } else if (r == 0 && gxTR is not null) { div -= gxTR[n * n]; deg++; } else if (r == n && gxBR is not null) { div -= gxBR[0]; deg++; }
                if (r > 0) { div += gy[((r - 1) * stride) + c]; deg++; } else if (gyT is not null) { div += gyT[((n - 1) * stride) + c]; deg++; } else if (c == 0 && gyTL is not null) { div += gyTL[((n - 1) * stride) + n]; deg++; } else if (c == n && gyTR is not null) { div += gyTR[(n - 1) * stride]; deg++; }
                if (r < n) { div -= gy[rowOff + c]; deg++; } else if (gyB is not null) { div -= gyB[c]; deg++; } else if (c == 0 && gyBL is not null) { div -= gyBL[n]; deg++; } else if (c == n && gyBR is not null) { div -= gyBR[0]; deg++; }
                float denom = deg + anchorW[idx];
                invDiag[idx] = denom > 0f ? 1f / denom : 0f;
                rhs[idx] = div + anchorWZ[idx];
            }
        }
    }

    private static float RunRedBlackHalfSweep(TileSolverData[] tiles, float[][] hAll, float[][] rhsAll, float[][] invDiagAll, int n, float omega, int color)
    {
        int stride = n + 1;
        float[] perTileMax = new float[tiles.Length];

        Parallel.For(0, tiles.Length, i =>
        {
            TileSolverData t = tiles[i];
            if (t.Tier == GuidedTileTier.RealAdt) return;
            float[] h = hAll[i], rhs = rhsAll[i], invD = invDiagAll[i];
            float maxDelta = 0f;

            for (int r = 1; r < n; r++)
            {
                int rowOff = r * stride, cStart = 1 + (((r + 1) ^ color) & 1);
                for (int c = cStart; c < n; c += 2)
                {
                    int idx = rowOff + c; float id = invD[idx];
                    if (id <= 0f) continue;
                    float delta = omega * ((((h[idx - 1] + h[idx + 1] + h[idx - stride] + h[idx + stride]) + rhs[idx]) * id) - h[idx]);
                    h[idx] += delta;
                    float absD = MathF.Abs(delta); if (absD > maxDelta) maxDelta = absD;
                }
            }

            float[]? hL = t.Left >= 0 ? hAll[t.Left] : null, hR = t.Right >= 0 ? hAll[t.Right] : null;
            float[]? hT = t.Top >= 0 ? hAll[t.Top] : null, hB = t.Bottom >= 0 ? hAll[t.Bottom] : null;
            float[]? hTL = t.TopLeft >= 0 ? hAll[t.TopLeft] : null, hTR = t.TopRight >= 0 ? hAll[t.TopRight] : null;
            float[]? hBL = t.BottomLeft >= 0 ? hAll[t.BottomLeft] : null, hBR = t.BottomRight >= 0 ? hAll[t.BottomRight] : null;

            for (int rp = 0; rp < 2; rp++) { int r = rp == 0 ? 0 : n; for (int c = (r ^ color) & 1; c <= n; c += 2) UpdateBorderVertex(h, rhs, invD, r, c, n, stride, omega, hL, hR, hT, hB, hTL, hTR, hBL, hBR, ref maxDelta); }
            for (int cp = 0; cp < 2; cp++) { int c = cp == 0 ? 0 : n; for (int r = 1 + (((1 + c) ^ color) & 1); r < n; r += 2) UpdateBorderVertex(h, rhs, invD, r, c, n, stride, omega, hL, hR, hT, hB, hTL, hTR, hBL, hBR, ref maxDelta); }
            perTileMax[i] = maxDelta;
        });

        float globalMax = 0f;
        for (int i = 0; i < perTileMax.Length; i++) if (perTileMax[i] > globalMax) globalMax = perTileMax[i];
        return globalMax;
    }

    private static void UpdateBorderVertex(
        float[] h, float[] rhs, float[] invD, int r, int c, int n, int stride, float omega,
        float[]? hL, float[]? hR, float[]? hT, float[]? hB, float[]? hTL, float[]? hTR, float[]? hBL, float[]? hBR, ref float maxDelta)
    {
        int idx = (r * stride) + c; float id = invD[idx];
        if (id <= 0f) return;
        float sum = 0f;
        if (c > 0) sum += h[idx - 1]; else if (hL is not null) sum += hL[(r * stride) + n - 1]; else if (r == 0 && hTL is not null) sum += hTL[(n * stride) + n - 1]; else if (r == n && hBL is not null) sum += hBL[n - 1];
        if (c < n) sum += h[idx + 1]; else if (hR is not null) sum += hR[(r * stride) + 1]; else if (r == 0 && hTR is not null) sum += hTR[(n * stride) + 1]; else if (r == n && hBR is not null) sum += hBR[1];
        if (r > 0) sum += h[idx - stride]; else if (hT is not null) sum += hT[((n - 1) * stride) + c]; else if (c == 0 && hTL is not null) sum += hTL[((n - 1) * stride) + n]; else if (c == n && hTR is not null) sum += hTR[(n - 1) * stride];
        if (r < n) sum += h[idx + stride]; else if (hB is not null) sum += hB[stride + c]; else if (c == 0 && hBL is not null) sum += hBL[stride + n]; else if (c == n && hBR is not null) sum += hBR[stride];
        float delta = omega * (((sum + rhs[idx]) * id) - h[idx]);
        h[idx] += delta;
        float absD = MathF.Abs(delta); if (absD > maxDelta) maxDelta = absD;
    }

    private static void SyncSharedBorders(TileSolverData[] tiles, SharedCorner[] sharedCorners, float[][] hAll, int n)
    {
        int stride = n + 1;
        for (int i = 0; i < tiles.Length; i++)
        {
            TileSolverData t = tiles[i];
            if (t.Right >= 0)
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Right].Tier == GuidedTileTier.RealAdt;
                float[] ha = hAll[i], hb = hAll[t.Right];
                for (int r = 1; r < n; r++) { int ia = (r * stride) + n, ib = r * stride; ha[ia] = hb[ib] = aR != bR ? (aR ? ha[ia] : hb[ib]) : 0.5f * (ha[ia] + hb[ib]); }
            }
            if (t.Bottom >= 0)
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Bottom].Tier == GuidedTileTier.RealAdt;
                float[] ha = hAll[i], hb = hAll[t.Bottom];
                for (int c = 1; c < n; c++) { int ia = (n * stride) + c, ib = c; ha[ia] = hb[ib] = aR != bR ? (aR ? ha[ia] : hb[ib]) : 0.5f * (ha[ia] + hb[ib]); }
            }
        }
        foreach (SharedCorner corner in sharedCorners)
        {
            float realSum = 0f, allSum = 0f; int realCnt = 0, allCnt = 0;
            foreach ((int ti, int slot) in corner.Entries)
            {
                float v = hAll[ti][ResolveCornerIndex(slot, n, stride)];
                allSum += v; allCnt++;
                if (tiles[ti].Tier == GuidedTileTier.RealAdt) { realSum += v; realCnt++; }
            }
            float val = realCnt > 0 ? (realSum / realCnt) : (allSum / allCnt);
            foreach ((int ti, int slot) in corner.Entries) hAll[ti][ResolveCornerIndex(slot, n, stride)] = val;
        }
    }

    private static void ApplyRealAdtDirichlet(TileSolverData[] tiles, float[][] hAll, int n)
    {
        int stride = n + 1, denseStep = 256 / n;
        for (int i = 0; i < tiles.Length; i++)
        {
            if (tiles[i].Tier != GuidedTileTier.RealAdt || tiles[i].RealAdtHeight is null) continue;
            float[,] adt = tiles[i].RealAdtHeight!; float[] h = hAll[i];
            for (int r = 0; r <= n; r++) for (int c = 0; c <= n; c++) h[(r * stride) + c] = adt[r * denseStep, c * denseStep];
        }
    }

    private static void PinIsolatedComponentsToZeroP05(List<TileComponent> components, float[][] hAll, int n)
    {
        int stride = n + 1, step = n >= 64 ? 2 : 1, perAxis = (n / step) + 1;
        foreach (TileComponent comp in components)
        {
            if (comp.HasAnchor) continue;
            float[] samples = new float[comp.Members.Length * perAxis * perAxis]; int k = 0;
            foreach (int idx in comp.Members)
            {
                float[] h = hAll[idx];
                for (int r = 0; r <= n; r += step) for (int c = 0; c <= n; c += step) samples[k++] = h[(r * stride) + c];
            }
            Array.Sort(samples, 0, k);
            float p05 = samples[Math.Clamp((int)MathF.Floor(0.05f * (k - 1)), 0, k - 1)];
            if (MathF.Abs(p05) <= 1e-6f) continue;
            foreach (int idx in comp.Members) { float[] h = hAll[idx]; for (int j = 0; j < h.Length; j++) h[j] -= p05; }
        }
    }

    private static float[] ProlongateCatmullRom(TileSolverData[] tiles, int tileIdx, float[][] hCoarseAll, int nCoarse, int nFine)
    {
        TileSolverData t = tiles[tileIdx];
        int cStride = nCoarse + 1, fStride = nFine + 1, pStride = nCoarse + 3;
        float[] fine = new float[fStride * fStride], pad = new float[pStride * pStride], hSelf = hCoarseAll[tileIdx];

        for (int pr = -1; pr <= nCoarse + 1; pr++)
            for (int pc = -1; pc <= nCoarse + 1; pc++)
                pad[((pr + 1) * pStride) + pc + 1] = SampleCoarseExtended(t, hCoarseAll, hSelf, pr, pc, nCoarse, cStride);

        for (int r = 0; r <= nCoarse; r++)
            for (int c = 0; c <= nCoarse; c++)
                fine[((r * 2) * fStride) + (c * 2)] = pad[((r + 1) * pStride) + c + 1];

        float[] hMidPad = new float[pStride * nCoarse];
        for (int pr = -1; pr <= nCoarse + 1; pr++)
        {
            int pRow = (pr + 1) * pStride, mRow = (pr + 1) * nCoarse;
            for (int c = 0; c < nCoarse; c++)
            {
                int pc = c + 1;
                float val = ((-pad[pRow + pc - 1]) + (9f * pad[pRow + pc]) + (9f * pad[pRow + pc + 1]) - pad[pRow + pc + 2]) * 0.0625f;
                hMidPad[mRow + c] = val;
                if (pr >= 0 && pr <= nCoarse) fine[((pr * 2) * fStride) + (c * 2) + 1] = val;
            }
        }
        for (int r = 0; r < nCoarse; r++)
        {
            int fRow = ((r * 2) + 1) * fStride, pr = r + 1;
            int r0 = (pr - 1) * pStride, r1 = pr * pStride, r2 = (pr + 1) * pStride, r3 = (pr + 2) * pStride;
            for (int c = 0; c <= nCoarse; c++)
            {
                int pc = c + 1;
                fine[fRow + (c * 2)] = ((-pad[r0 + pc]) + (9f * pad[r1 + pc]) + (9f * pad[r2 + pc]) - pad[r3 + pc]) * 0.0625f;
            }
            int m0 = (pr - 1) * nCoarse, m1 = pr * nCoarse, m2 = (pr + 1) * nCoarse, m3 = (pr + 2) * nCoarse;
            for (int c = 0; c < nCoarse; c++)
                fine[fRow + (c * 2) + 1] = ((-hMidPad[m0 + c]) + (9f * hMidPad[m1 + c]) + (9f * hMidPad[m2 + c]) - hMidPad[m3 + c]) * 0.0625f;
        }
        return fine;
    }

    private static float SampleCoarseExtended(TileSolverData t, float[][] hAll, float[] hSelf, int r, int c, int n, int stride)
    {
        if (r >= 0 && r <= n && c >= 0 && c <= n) return hSelf[(r * stride) + c];
        if (r < 0 && c >= 0 && c <= n) return t.Top >= 0 ? hAll[t.Top][((n - 1) * stride) + c] : (2f * hSelf[c]) - hSelf[stride + c];
        if (r > n && c >= 0 && c <= n) return t.Bottom >= 0 ? hAll[t.Bottom][stride + c] : (2f * hSelf[(n * stride) + c]) - hSelf[((n - 1) * stride) + c];
        if (c < 0 && r >= 0 && r <= n) return t.Left >= 0 ? hAll[t.Left][(r * stride) + n - 1] : (2f * hSelf[r * stride]) - hSelf[(r * stride) + 1];
        if (c > n && r >= 0 && r <= n) return t.Right >= 0 ? hAll[t.Right][(r * stride) + 1] : (2f * hSelf[(r * stride) + n]) - hSelf[(r * stride) + n - 1];

        int cr = r < 0 ? 0 : n, cc = c < 0 ? 0 : n;
        int diag = (r < 0, c < 0) switch { (true, true) => t.TopLeft, (true, false) => t.TopRight, (false, true) => t.BottomLeft, _ => t.BottomRight };
        if (diag >= 0) return hAll[diag][((r < 0 ? n - 1 : 1) * stride) + (c < 0 ? n - 1 : 1)];
        return SampleCoarseExtended(t, hAll, hSelf, r, cc, n, stride) + SampleCoarseExtended(t, hAll, hSelf, cr, c, n, stride) - hSelf[(cr * stride) + cc];
    }

    // Step 5: Direct Gradient-Solved 128x128 Inner Diamond Vertices & Liquid Bed Depression

    private static Dictionary<(int TileX, int TileY), GuidedTileHeight> AssembleDenseGridsAndApplyLiquidBeds(
        TileSolverData[] tiles, SharedCorner[] sharedCorners, float[][] solvedOuter, float appliedHeightScale, GuidedFusionOptions options)
    {
        float[][,] denseByTile = new float[tiles.Length][,];
        const float halfStep = OuterCellSpacing * 0.5f, maxInnerDev = 1.5f * OuterCellSpacing, invDs = 1f / OuterCellSpacing;

        Parallel.For(0, tiles.Length, i =>
        {
            TileSolverData t = tiles[i];
            if (t.Tier == GuidedTileTier.RealAdt && t.RealAdtHeight is not null)
            {
                float[,] copy = new float[DenseGridSize, DenseGridSize];
                Array.Copy(t.RealAdtHeight, copy, t.RealAdtHeight.Length);
                denseByTile[i] = copy; return;
            }

            float[,] dense = new float[DenseGridSize, DenseGridSize];
            float[] outer = solvedOuter[i];
            for (int r = 0; r < OuterGridSize; r++) for (int c = 0; c < OuterGridSize; c++) dense[r * 2, c * 2] = outer[(r * OuterGridSize) + c];

            bool hasDonor = t.Tier == GuidedTileTier.DonorAdt && t.HasVerbatimDonor && t.DonorTile is not null;
            bool hasVerbatimInner = hasDonor && t.DonorTile!.VerbatimInnerDev128 is not null && t.DonorTile.VerbatimInnerMask128 is not null;
            bool[,]? donorMask = hasDonor ? t.DonorTile!.Mask257 : null;
            bool hasDetailDonor = t.HasDetailDonor && !t.IsFlatOcean && t.DonorTile is
                { DetailOnlyHeight257: not null, DetailWeight257: not null };
            float[,]? detailHeight = hasDetailDonor ? t.DonorTile!.DetailOnlyHeight257 : null;
            float[,]? detailWeight = hasDetailDonor ? t.DonorTile!.DetailWeight257 : null;
            float gradScale = appliedHeightScale * (t.WdlTile is not null ? options.DetailWeight : 1.0f);
            bool canUseStage2 = (!hasDonor || t.DonorIsPartial) && !t.IsFlatOcean && t.Tier != GuidedTileTier.GuideOnly && gradScale > 0f;
            bool useNormals = canUseStage2 && t.PredNormals257 is not null && t.GxVertFine is not null && t.GyVertFine is not null;
            bool usePredH = canUseStage2 && !useNormals && t.PredHeight257 is not null;
            MprrTerrainGrid? mprr = t.Pm4?.Grid;
            float[,]? predObj = t.PredObjMask256;
            float objDamping = Math.Clamp(options.ObjectMaskDamping, 0f, 1f);

            for (int r = 0; r < OuterCells; r++)
            {
                int r0 = r * OuterGridSize, r1 = (r + 1) * OuterGridSize, dy = (r * 2) + 1;
                for (int c = 0; c < OuterCells; c++)
                {
                    int dx = (c * 2) + 1;
                    float hTL = outer[r0 + c], hTR = outer[r0 + c + 1], hBL = outer[r1 + c], hBR = outer[r1 + c + 1];
                    float avg4 = 0.25f * (hTL + hTR + hBL + hBR), innerZ = avg4;

                    bool cellUseDonor = hasVerbatimInner
                        ? t.DonorTile!.VerbatimInnerMask128![r, c]
                        : (hasDonor && t.DonorTile!.Height257 is not null && (donorMask is null || donorMask[dy, dx]));
                    if (cellUseDonor)
                    {
                        if (hasVerbatimInner)
                        {
                            innerZ = avg4 + t.DonorTile!.VerbatimInnerDev128![r, c];
                        }
                        else
                        {
                            float[,] dh = t.DonorTile!.Height257!;
                            float dAvg4 = 0.25f * (dh[r * 2, c * 2] + dh[r * 2, (c + 1) * 2] + dh[(r + 1) * 2, c * 2] + dh[(r + 1) * 2, (c + 1) * 2]);
                            innerZ = avg4 + (dh[dy, dx] - dAvg4);
                        }
                    }
                    else
                    {
                        float objProb = (objDamping > 0f && (mprr is not null || predObj is not null)) ? SampleObjectProb(mprr, predObj, dx, dy) : 0f;
                        if (useNormals)
                        {
                            float[] gxV = t.GxVertFine!, gyV = t.GyVertFine!;
                            float sxTL = gxV[r0 + c] * invDs, syTL = gyV[r0 + c] * invDs;
                            float sxTR = gxV[r0 + c + 1] * invDs, syTR = gyV[r0 + c + 1] * invDs;
                            float sxBL = gxV[r1 + c] * invDs, syBL = gyV[r1 + c] * invDs;
                            float sxBR = gxV[r1 + c + 1] * invDs, syBR = gyV[r1 + c + 1] * invDs;
                            float[,,] nArr = t.PredNormals257!;
                            float ncx = nArr[dy, dx, 0], ncy = nArr[dy, dx, 1], ncz = nArr[dy, dx, 2];
                            float sxC = 0f, syC = 0f;
                            if (float.IsFinite(ncx) && float.IsFinite(ncy) && float.IsFinite(ncz))
                            { float invNz = 1f / MathF.Max(ncz, MinNormalZ); sxC = gradScale * ncy * invNz; syC = gradScale * ncx * invNz; }

                            float fromTL = hTL + (0.5f * ((sxTL + sxC) + (syTL + syC)) * halfStep);
                            float fromTR = hTR + (0.5f * (-(sxTR + sxC) + (syTR + syC)) * halfStep);
                            float fromBL = hBL + (0.5f * ((sxBL + sxC) - (syBL + syC)) * halfStep);
                            float fromBR = hBR + (0.5f * (-(sxBR + sxC) - (syBR + syC)) * halfStep);
                            innerZ = avg4 + Math.Clamp((0.25f * (fromTL + fromTR + fromBL + fromBR)) - avg4, -maxInnerDev, maxInnerDev);
                        }
                        else if (usePredH)
                        {
                            float[,] p = t.PredHeight257!;
                            float pTL = p[r * 2, c * 2], pTR = p[r * 2, (c + 1) * 2], pBL = p[(r + 1) * 2, c * 2], pBR = p[(r + 1) * 2, (c + 1) * 2], pC = p[dy, dx];
                            if (float.IsFinite(pC) && float.IsFinite(pTL) && float.IsFinite(pTR) && float.IsFinite(pBL) && float.IsFinite(pBR))
                            {
                                float dev = gradScale * (pC - (0.25f * (pTL + pTR + pBL + pBR)));
                                if (mprr is not null && options.SteepBoost > 0f && objProb <= 0.1f && mprr[Math.Min(511, (c * 4) + 2), Math.Min(511, (r * 4) + 2)].IsSteep) dev *= 1f + options.SteepBoost;
                                innerZ = avg4 + Math.Clamp(dev, -maxInnerDev, maxInnerDev);
                            }
                        }

                        if (hasDetailDonor && detailHeight is not null && detailWeight is not null)
                        {
                            float w = Math.Clamp(detailWeight[dy, dx], 0f, 1f);
                            if (w > 0f)
                            {
                                float dC = detailHeight[dy, dx], dTL = detailHeight[r * 2, c * 2], dTR = detailHeight[r * 2, (c + 1) * 2], dBL = detailHeight[(r + 1) * 2, c * 2], dBR = detailHeight[(r + 1) * 2, (c + 1) * 2];
                                if (float.IsFinite(dC) && float.IsFinite(dTL) && float.IsFinite(dTR) && float.IsFinite(dBL) && float.IsFinite(dBR))
                                    innerZ = avg4 + Math.Clamp((innerZ - avg4) + ((dC - (0.25f * (dTL + dTR + dBL + dBR))) * w), -maxInnerDev, maxInnerDev);
                            }
                        }

                        if (objProb > 0.1f) innerZ = avg4 + ((innerZ - avg4) * (1f - (objDamping * objProb)));
                    }
                    dense[dy, dx] = innerZ;
                }
            }

            if (mprr is { LiquidCellCount: > 0 })
                for (int y = 0; y < DenseGridSize; y++)
                    for (int x = 0; x < DenseGridSize; x++)
                        if (((y + x) & 1) == 0 && mprr[Math.Min(511, x * 2), Math.Min(511, y * 2)] is { HasLiquid: true } cell && dense[y, x] > cell.LiquidHeightYards - 1.0f)
                            dense[y, x] += 0.5f * ((cell.LiquidHeightYards - WlBedDepthYards) - dense[y, x]);

            if (t.WdlTile is null && t.Wl is { CoveredCount: > 0 } wl)
            {
                for (int y = 0; y < DenseGridSize; y++)
                {
                    for (int x = 0; x < DenseGridSize; x++)
                    {
                        if (((y + x) & 1) != 0) continue;
                        if (hasDonor && GuidedDonorGeometryBuilder.IsDenseVertexInVerbatimDonor(t.DonorTile!, y, x)) continue;
                        if (TrySampleWlSurfaceZ(wl, y, x, out float surfZ) && dense[y, x] > surfZ - 0.5f)
                            dense[y, x] += 0.5f * ((surfZ - WlBedDepthYards) - dense[y, x]);
                    }
                }
            }

            denseByTile[i] = dense;
        });

        // Re-sync outer border & corner vertices in case post-solve liquid bed touched a border vertex.
        for (int i = 0; i < tiles.Length; i++)
        {
            TileSolverData t = tiles[i];
            if (t.Right >= 0)
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Right].Tier == GuidedTileTier.RealAdt;
                float[,] da = denseByTile[i], db = denseByTile[t.Right];
                for (int r = 1; r < OuterCells; r++) { int y = r * 2; da[y, 256] = db[y, 0] = aR != bR ? (aR ? da[y, 256] : db[y, 0]) : 0.5f * (da[y, 256] + db[y, 0]); }
            }
            if (t.Bottom >= 0)
            {
                bool aR = t.Tier == GuidedTileTier.RealAdt, bR = tiles[t.Bottom].Tier == GuidedTileTier.RealAdt;
                float[,] da = denseByTile[i], db = denseByTile[t.Bottom];
                for (int c = 1; c < OuterCells; c++) { int x = c * 2; da[256, x] = db[0, x] = aR != bR ? (aR ? da[256, x] : db[0, x]) : 0.5f * (da[256, x] + db[0, x]); }
            }
        }
        foreach (SharedCorner corner in sharedCorners)
        {
            float realSum = 0f, allSum = 0f; int realCnt = 0, allCnt = 0;
            foreach ((int ti, int slot) in corner.Entries)
            {
                (int cy, int cx) = ResolveDenseCornerCoords(slot);
                float v = denseByTile[ti][cy, cx]; allSum += v; allCnt++;
                if (tiles[ti].Tier == GuidedTileTier.RealAdt) { realSum += v; realCnt++; }
            }
            float val = realCnt > 0 ? (realSum / realCnt) : (allSum / allCnt);
            foreach ((int ti, int slot) in corner.Entries) { (int cy, int cx) = ResolveDenseCornerCoords(slot); denseByTile[ti][cy, cx] = val; }
        }

        // Fill checkerboard non-MCVT entries ((y + x) odd) along exact outer ADT edges.
        Parallel.For(0, tiles.Length, i =>
        {
            if (tiles[i].Tier == GuidedTileTier.RealAdt) return;
            float[,] d = denseByTile[i];
            for (int y = 0; y < DenseGridSize; y++)
                if ((y & 1) == 0) for (int x = 1; x < DenseGridSize; x += 2) d[y, x] = 0.5f * (d[y, x - 1] + d[y, x + 1]);
                else for (int x = 0; x < DenseGridSize; x += 2) d[y, x] = 0.5f * (d[y - 1, x] + d[y + 1, x]);
        });

        Dictionary<(int TileX, int TileY), GuidedTileHeight> result = new(tiles.Length);
        for (int i = 0; i < tiles.Length; i++) result[(tiles[i].TileX, tiles[i].TileY)] = new GuidedTileHeight(tiles[i].TileX, tiles[i].TileY, denseByTile[i], tiles[i].Tier, tiles[i].Anchored);
        return result;
    }

    // Step 6: Real-Mesh Parity Diagnostics

    private static ParityMetrics MeasureSeamAndParityMetrics(IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> tiles)
    {
        float maxSeamErr = 0f;
        List<float> seamKinks = [], chunkCreases = [], innerDevRatios = [];

        foreach (((int tx, int ty), GuidedTileHeight tile) in tiles)
        {
            float[,] h = tile.Height257;
            if (tiles.TryGetValue((tx + 1, ty), out GuidedTileHeight? right))
            {
                float[,] hr = right.Height257;
                for (int y = 0; y < DenseGridSize; y++) maxSeamErr = MathF.Max(maxSeamErr, MathF.Abs(h[y, 256] - hr[y, 0]));
                double sumK = 0.0, sumS = 0.0;
                for (int r = 0; r < OuterGridSize; r++) { int y = r * 2; float sL = h[y, 256] - h[y, 254], sR = hr[y, 2] - hr[y, 0]; sumK += Math.Abs(sR - sL); sumS += 0.5 * (Math.Abs(sL) + Math.Abs(sR)); }
                if ((sumS / OuterGridSize) >= 0.05) seamKinks.Add((float)(sumK / sumS));
            }
            if (tiles.TryGetValue((tx, ty + 1), out GuidedTileHeight? bottom))
            {
                float[,] hb = bottom.Height257;
                for (int x = 0; x < DenseGridSize; x++) maxSeamErr = MathF.Max(maxSeamErr, MathF.Abs(h[256, x] - hb[0, x]));
                double sumK = 0.0, sumS = 0.0;
                for (int c = 0; c < OuterGridSize; c++) { int x = c * 2; float sT = h[256, x] - h[254, x], sB = hb[2, x] - hb[0, x]; sumK += Math.Abs(sB - sT); sumS += 0.5 * (Math.Abs(sT) + Math.Abs(sB)); }
                if ((sumS / OuterGridSize) >= 0.05) seamKinks.Add((float)(sumK / sumS));
            }
            if (tile.Tier != GuidedTileTier.RealAdt)
            {
                double bndD2 = 0.0, intD2 = 0.0; int bndCnt = 0, intCnt = 0;
                for (int r = 0; r < OuterGridSize; r++)
                    for (int c = 1; c < OuterCells; c++)
                    { double d2 = Math.Abs(h[r * 2, (c + 1) * 2] - (2.0 * h[r * 2, c * 2]) + h[r * 2, (c - 1) * 2]); if ((c & 7) == 0) { bndD2 += d2; bndCnt++; } else { intD2 += d2; intCnt++; } }
                for (int r = 1; r < OuterCells; r++)
                {
                    bool isBnd = (r & 7) == 0;
                    for (int c = 0; c < OuterGridSize; c++)
                    { double d2 = Math.Abs(h[(r + 1) * 2, c * 2] - (2.0 * h[r * 2, c * 2]) + h[(r - 1) * 2, c * 2]); if (isBnd) { bndD2 += d2; bndCnt++; } else { intD2 += d2; intCnt++; } }
                }
                if (intCnt > 0 && bndCnt > 0 && (intD2 / intCnt) >= 1e-4) chunkCreases.Add((float)((bndD2 / bndCnt) / (intD2 / intCnt)));

                double sumDev = 0.0, sumSlope = 0.0;
                for (int r = 0; r < OuterCells; r++)
                    for (int c = 0; c < OuterCells; c++)
                    {
                        int y0 = r * 2, x0 = c * 2;
                        float hTL = h[y0, x0], hTR = h[y0, x0 + 2], hBL = h[y0 + 2, x0], hBR = h[y0 + 2, x0 + 2];
                        sumDev += Math.Abs(h[y0 + 1, x0 + 1] - (0.25f * (hTL + hTR + hBL + hBR)));
                        sumSlope += 0.5 * (Math.Abs(hTR - hTL) + Math.Abs(hBL - hTL));
                    }
                if ((sumSlope / (OuterCells * OuterCells)) >= 0.05) innerDevRatios.Add((float)(sumDev / sumSlope));
            }
        }
        return new ParityMetrics(maxSeamErr, ComputeMedian(seamKinks), ComputeMedian(chunkCreases), ComputeMedian(innerDevRatios));
    }

    // Math & grid utilities

    private static float SampleWdlBarycentric(WdlTileSummary tile, float denseX, float denseY)
    {
        float fx = Math.Clamp(denseX, 0f, 256f), fy = Math.Clamp(denseY, 0f, 256f);
        int cx = Math.Min((int)(fx / 16f), 15), cy = Math.Min((int)(fy / 16f), 15);
        float dx = fx - (cx * 16f) - 8f, dy = fy - (cy * 16f) - 8f, absDx = MathF.Abs(dx), absDy = MathF.Abs(dy);
        bool horizontalEdge = absDy >= absDx;
        int ex = cx + (!horizontalEdge && dx > 0f ? 1 : 0), ey = cy + (horizontalEdge && dy > 0f ? 1 : 0);
        float a = tile.GetOuterHeight(ex, ey), b = horizontalEdge ? tile.GetOuterHeight(ex + 1, ey) : tile.GetOuterHeight(ex, ey + 1);
        float distance = horizontalEdge ? absDy : absDx, along = horizontalEdge ? dx : dy;
        return (((distance - along) * a) + ((distance + along) * b) + ((16f - (2f * distance)) * tile.GetInnerHeight(cx, cy))) / 16f;
    }

    private static void ComputeWdlStats(WdlTileSummary tile, out float min, out float max, out float mean)
    {
        min = float.PositiveInfinity; max = float.NegativeInfinity; double sum = 0.0;
        foreach (short v in tile.OuterHeights) { if (v < min) min = v; if (v > max) max = v; sum += v; }
        foreach (short v in tile.InnerHeights) { if (v < min) min = v; if (v > max) max = v; sum += v; }
        mean = (float)(sum / (tile.OuterHeights.Length + tile.InnerHeights.Length));
    }

    private static float ComputeMedian(List<float> values)
    {
        if (values.Count == 0) return 0f;
        values.Sort(); int n = values.Count;
        return (n & 1) == 1 ? values[n / 2] : 0.5f * (values[(n / 2) - 1] + values[n / 2]);
    }

    private static float ComputeWeightedMeanAnchorZ(IReadOnlyList<PreparedAnchorContact> contacts)
    {
        double sum = 0.0, wSum = 0.0;
        foreach (PreparedAnchorContact c in contacts) { sum += c.TargetZ * c.Weight; wSum += c.Weight; }
        return wSum > 0.0 ? (float)(sum / wSum) : 0f;
    }

    private static float? TryComputeMedianLiquidBedZ(MprrTerrainGrid grid)
    {
        List<float> beds = [];
        for (int y = 0; y < DenseGridSize; y += 2)
            for (int x = 0; x < DenseGridSize; x += 2)
                if (grid[Math.Min(511, x * 2), Math.Min(511, y * 2)] is { HasLiquid: true } cell) beds.Add(cell.LiquidHeightYards - 3.0f);
        return beds.Count > 0 ? ComputeMedian(beds) : null;
    }

    private static bool TrySampleWlSurfaceZ(WlGuideData wl, int denseY, int denseX, out float surfaceZ)
    {
        if ((denseY & 1) == 0 && (denseX & 1) == 0)
        {
            int wy = denseY >> 1, wx = denseX >> 1;
            if (wl.Covered129[wy, wx]) { surfaceZ = wl.SurfaceZ129[wy, wx]; return true; }
            surfaceZ = 0f; return false;
        }
        int r = denseY >> 1, c = denseX >> 1, cnt = 0;
        float sum = 0f;
        if (wl.Covered129[r, c]) { sum += wl.SurfaceZ129[r, c]; cnt++; }
        if (c + 1 < OuterGridSize && wl.Covered129[r, c + 1]) { sum += wl.SurfaceZ129[r, c + 1]; cnt++; }
        if (r + 1 < OuterGridSize && wl.Covered129[r + 1, c]) { sum += wl.SurfaceZ129[r + 1, c]; cnt++; }
        if (r + 1 < OuterGridSize && c + 1 < OuterGridSize && wl.Covered129[r + 1, c + 1]) { sum += wl.SurfaceZ129[r + 1, c + 1]; cnt++; }
        if (cnt >= 3) { surfaceZ = sum / cnt; return true; }
        surfaceZ = 0f; return false;
    }

    private static bool TryParseTilePair(string rawX, string rawY, out int tileX, out int tileY)
    {
        if (int.TryParse(rawX, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(rawY, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            tileX >= 0 && tileX <= MaxTileCoord && tileY >= 0 && tileY <= MaxTileCoord) return true;
        tileX = tileY = 0; return false;
    }

    private sealed record MprlContact(float DenseX, float DenseY, float WorldZ, bool IsInterior);
    private sealed record PreparedAnchorContact(float DenseX, float DenseY, float TargetZ, float Weight);
    private sealed record Pm4GuideData(MprrTerrainGrid? Grid, IReadOnlyList<MprlContact> Contacts);
    private sealed record WlGuideData(float[,] SurfaceZ129, bool[,] Covered129, float MeanSurfaceZ, int CoveredCount, float CentroidX129, float CentroidY129);
    private sealed record ReferenceGuides(
        WdlSummary? Wdl,
        Dictionary<(int TileX, int TileY), float[,]> RealAdts,
        Dictionary<(int TileX, int TileY), Pm4GuideData> Pm4s,
        Dictionary<(int TileX, int TileY), WlGuideData> Wls,
        int WlFileCount);
    private sealed record TileComponent(int[] Members, bool HasAnchor);
    private sealed record SharedCorner((int TileIdx, int CornerSlot)[] Entries);
    private sealed record ParityMetrics(float MaxPostStitchSeamError, float MedianTileSeamKink, float MedianChunkCreaseRatio, float MedianInnerDevRatio);

    private sealed class TileSolverData(
        int index, int tileX, int tileY, GuidedTileTier tier, bool anchored, bool isFlatOcean, float wdlMean,
        float[,]? realAdtHeight, GuidedDonorTile? donorTile, bool hasVerbatimDonor, bool hasDetailDonor, bool donorIsPartial, bool donorHasAnyAnchored,
        WdlTileSummary? wdlTile, Pm4GuideData? pm4, WlGuideData? wl,
        IReadOnlyList<PreparedAnchorContact> clampedContacts, float[,]? predHeight257, float[,,]? predNormals257, float[,]? predObjMask256)
    {
        public int Index { get; } = index;
        public int TileX { get; } = tileX;
        public int TileY { get; } = tileY;
        public GuidedTileTier Tier { get; } = tier;
        public bool Anchored { get; } = anchored;
        public bool IsFlatOcean { get; } = isFlatOcean;
        public float WdlMean { get; } = wdlMean;
        public float[,]? RealAdtHeight { get; } = realAdtHeight;
        public GuidedDonorTile? DonorTile { get; } = donorTile;
        public bool HasVerbatimDonor { get; } = hasVerbatimDonor;
        public bool HasDetailDonor { get; } = hasDetailDonor;
        public bool DonorIsPartial { get; } = donorIsPartial;
        public bool DonorHasAnyAnchored { get; } = donorHasAnyAnchored;
        public WdlTileSummary? WdlTile { get; } = wdlTile;
        public Pm4GuideData? Pm4 { get; } = pm4;
        public WlGuideData? Wl { get; } = wl;
        public IReadOnlyList<PreparedAnchorContact> ClampedContacts { get; } = clampedContacts;
        public float[,]? PredHeight257 { get; } = predHeight257;
        public float[,,]? PredNormals257 { get; } = predNormals257;
        public float[,]? PredObjMask256 { get; } = predObjMask256;
        public int Left = -1, Right = -1, Top = -1, Bottom = -1, TopLeft = -1, TopRight = -1, BottomLeft = -1, BottomRight = -1;
        public float[]? GxEdgeFine, GyEdgeFine, GxVertFine, GyVertFine;
    }
}
