using System.Numerics;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WoWViewer.Terrain.Pm4.Services;

/// <summary>
/// Owned PM4 Terrain layer: builds an MPRR classification grid for each loaded PM4 tile and draws
/// it as a coloured cell grid over the tile's terrain surface. No WorldScene/ViewerApp members.
/// </summary>
internal sealed class Pm4TerrainOverlayService
{
    private const float TileSize = 533.33333f;
    private const float MapOrigin = 17066.666f;
    private const int GridDivisions = 16;

    private readonly Dictionary<(int tileX, int tileY), TileTerrain> _tiles = new();

    // PM4 files with no MPRR leaves produce no TileTerrain, so without this set they would be
    // re-read and re-parsed on every frame (measured 350-440 ms "Overlay" hitches).
    private readonly HashSet<(int tileX, int tileY)> _attemptedTiles = new();

    public int LoadedTileCount => _tiles.Count;
    public int CellCount => _tiles.Values.Sum(static tile => tile.CoveredCellCount);

    /// <summary>Last update diagnostic, exposed for headless verification.</summary>
    public string LastDiagnostic { get; private set; } = "not updated";

    public void UpdateTiles(IEnumerable<string> pm4SourcePaths, Func<string, byte[]?> readFile)
        => UpdateTilesWithAdtHeights(pm4SourcePaths, readFile, null);

    /// <summary>
    /// Rebuilds the per-tile MPRR grid and terrain heightfield. When <paramref name="adtPaths"/>
    /// supplies a companion root ADT, its MCVT (plus chunk base height) is the Z source; otherwise
    /// the sparse MPRL ground contacts are used as a diagnostic fallback.
    /// </summary>
    public void UpdateTilesWithAdtHeights(
        IEnumerable<string> pm4SourcePaths,
        Func<string, byte[]?> readFile,
        IReadOnlyDictionary<(int tileX, int tileY), string>? adtPaths)
    {
        ArgumentNullException.ThrowIfNull(pm4SourcePaths);
        ArgumentNullException.ThrowIfNull(readFile);

        var wanted = new HashSet<(int tileX, int tileY)>();
        int parsed = 0, read = 0, withMprr = 0, withDonorZ = 0;
        foreach (string path in pm4SourcePaths)
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int tileX, out int tileY))
                continue;
            parsed++;
            wanted.Add((tileX, tileY));
            if (!_attemptedTiles.Add((tileX, tileY)))
                continue;

            byte[]? bytes = readFile(path);
            if (bytes is null)
                continue;
            read++;

            IReadOnlyList<MprrBlock16> blocks = ParseMprrBlocks(bytes);
            if (blocks.Count == 0)
                continue;
            withMprr++;

            var mprlWorld = Pm4ResearchReader.Read(bytes, path).KnownChunks.Mprl
                .Select(static point => Pm4CoordinateService.MprlToAdtPlacement(point.Position))
                .ToList();

            float[,] heights;
            string zSource = "mprl-fallback";
            if (adtPaths is not null
                && adtPaths.TryGetValue((tileX, tileY), out string? adtPath)
                && readFile(adtPath) is { Length: > 0 } adtBytes)
            {
                try
                {
                    HybridTerrainHeightResolver resolver =
                        HybridTerrainHeightResolver.FromDonorBytes(adtBytes, tileX, tileY);
                    heights = BuildHeightGridFromResolver(resolver);
                    zSource = "adt-mcvt";
                    withDonorZ++;
                }
                catch (InvalidDataException)
                {
                    heights = BuildHeightGrid(tileX, tileY, mprlWorld);
                }
            }
            else
            {
                heights = BuildHeightGrid(tileX, tileY, mprlWorld);
            }

            // The renderer samples only a 17x17 grid. Retaining the full 512x512 MPRR grid
            // (~3 MB/tile) just to read 289 cells was the dominant managed-memory cost.
            MprrTerrainGrid fullGrid = MprrTerrainGrid.Build(blocks);
            var sampledCells = new MprrTerrainCell[GridDivisions + 1, GridDivisions + 1];
            for (int gy = 0; gy <= GridDivisions; gy++)
            {
                for (int gx = 0; gx <= GridDivisions; gx++)
                    sampledCells[gy, gx] = fullGrid[gx * 2, gy * 2];
            }

            _tiles[(tileX, tileY)] = new TileTerrain(
                sampledCells, heights, zSource, fullGrid.CoveredCellCount);
        }

        foreach ((int tileX, int tileY) in _tiles.Keys.Where(k => !wanted.Contains(k)).ToArray())
            _tiles.Remove((tileX, tileY));
        foreach ((int tileX, int tileY) in _attemptedTiles.Where(k => !wanted.Contains(k)).ToArray())
            _attemptedTiles.Remove((tileX, tileY));

        LastDiagnostic = $"paths={pm4SourcePaths.Count()} parsed={parsed} read={read} withMprr={withMprr} donorZ={withDonorZ} tiles={_tiles.Count}";
    }

    public void Clear()
    {
        _tiles.Clear();
        _attemptedTiles.Clear();
    }

    /// <summary>
    /// Batches the reconstructed terrain surface as filled triangles. This is the full mesh
    /// reconstruction view (not just the classification grid) driven by the hybrid heightfield.
    /// </summary>
    public void RenderSurface(BoundingBoxRenderer bbRenderer)
    {
        foreach (((int tileX, int tileY), TileTerrain tile) in _tiles)
        {
            for (int gy = 0; gy < GridDivisions; gy++)
            {
                for (int gx = 0; gx < GridDivisions; gx++)
                {
                    Vector3 a = TilePoint(tileX, tileY, gx, gy, tile.Heights);
                    Vector3 b = TilePoint(tileX, tileY, gx + 1, gy, tile.Heights);
                    Vector3 c = TilePoint(tileX, tileY, gx + 1, gy + 1, tile.Heights);
                    Vector3 d = TilePoint(tileX, tileY, gx, gy + 1, tile.Heights);
                    Vector3 color = CellColor(tile.Cells[gx, gy]);
                    // World Y decreases as gy increases, so a->d->c is counter-clockwise from above.
                    bbRenderer.BatchTriangle(a, d, c, color, 0.55f);
                    bbRenderer.BatchTriangle(a, c, b, color, 0.55f);
                }
            }
        }
    }

    public void Render(BoundingBoxRenderer bbRenderer)
    {
        foreach (((int tileX, int tileY), TileTerrain tile) in _tiles)
        {
            float step = TileSize / GridDivisions;
            for (int y = 0; y <= GridDivisions; y++)
            {
                for (int x = 0; x < GridDivisions; x++)
                {
                    Vector3 a = TilePoint(tileX, tileY, x, y, tile.Heights);
                    Vector3 b = TilePoint(tileX, tileY, x + 1, y, tile.Heights);
                    bbRenderer.BatchLine(a, b, CellColor(tile.Cells[x, y]));
                }
            }

            for (int x = 0; x <= GridDivisions; x++)
            {
                for (int y = 0; y < GridDivisions; y++)
                {
                    Vector3 a = TilePoint(tileX, tileY, x, y, tile.Heights);
                    Vector3 b = TilePoint(tileX, tileY, x, y + 1, tile.Heights);
                    bbRenderer.BatchLine(a, b, CellColor(tile.Cells[x, y]));
                }
            }
        }
    }

    private static Vector3 TilePoint(int tileX, int tileY, int gx, int gy, float[,] heights)
    {
        float worldX = (tileX * TileSize) + (gx * TileSize / GridDivisions);
        float worldY = (MapOrigin - (tileY * TileSize)) - (gy * TileSize / GridDivisions);
        // Small lift keeps the reconstructed surface above the resident ADT terrain and avoids
        // z-fighting while preserving the real height differences between samples.
        return new Vector3(worldX, worldY, heights[gy, gx] + 0.12f);
    }

    private static Vector3 CellColor(MprrTerrainCell cell)
    {
        if (cell.HasLiquid)
            return new Vector3(0.20f, 0.55f, 1.00f);
        if (cell.IsSteep)
            return new Vector3(0.95f, 0.25f, 0.25f);
        if (cell.IsObjectCovered)
            return new Vector3(0.95f, 0.70f, 0.20f);
        if (cell.IsWalkable)
            return new Vector3(0.25f, 0.85f, 0.40f);
        return new Vector3(0.55f, 0.60f, 0.68f);
    }

    /// <summary>
    /// Samples the dense 257×257 donor heightfield at the 17×17 overlay grid nodes. The dense
    /// field carries absolute world Z (MCVT + chunk base height), so the reconstructed surface
    /// follows the real terrain instead of collapsing to the MPRL mean plane.
    /// </summary>
    private static float[,] BuildHeightGridFromResolver(HybridTerrainHeightResolver resolver)
    {
        var heights = new float[GridDivisions + 1, GridDivisions + 1];
        for (int gy = 0; gy <= GridDivisions; gy++)
        {
            for (int gx = 0; gx <= GridDivisions; gx++)
            {
                heights[gy, gx] = resolver.SampleDense(gx * 16, gy * 16);
            }
        }

        return heights;
    }

    private static float[,] BuildHeightGrid(int tileX, int tileY, IReadOnlyList<Vector3> mprlWorld)
    {
        var heights = new float[GridDivisions + 1, GridDivisions + 1];
        float mean = mprlWorld.Count > 0 ? mprlWorld.Average(static p => p.Z) : 0f;
        float step = TileSize / GridDivisions;

        for (int gy = 0; gy <= GridDivisions; gy++)
        {
            for (int gx = 0; gx <= GridDivisions; gx++)
            {
                float worldX = (tileX * TileSize) + (gx * step);
                float worldY = (MapOrigin - (tileY * TileSize)) - (gy * step);
                float weighted = 0f, weightSum = 0f;
                foreach (Vector3 contact in mprlWorld)
                {
                    float distance = Vector2.Distance(new Vector2(worldX, worldY), new Vector2(contact.X, contact.Y));
                    if (distance >= TileSize / 4f)
                        continue;
                    float weight = 1f - (distance / (TileSize / 4f));
                    weighted += contact.Z * weight;
                    weightSum += weight;
                }

                heights[gy, gx] = weightSum > 0f ? weighted / weightSum : mean;
            }
        }

        return heights;
    }

    private static IReadOnlyList<MprrBlock16> ParseMprrBlocks(byte[] bytes)
    {
        // Use the proven research reader for chunk framing (PM4 tags are byte-reversed on disk).
        Pm4ChunkRecord? chunk = Pm4ResearchReader.Read(bytes).Chunks
            .FirstOrDefault(static c => string.Equals(c.Signature, "MPRR", StringComparison.Ordinal));
        return chunk is null ? [] : Pm4MprrAnalyzer.ParseBlocks(chunk.Payload);
    }

    private sealed record TileTerrain(
        MprrTerrainCell[,] Cells,
        float[,] Heights,
        string ZSource,
        int CoveredCellCount);
}
