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

    public int LoadedTileCount => _tiles.Count;
    public int CellCount => _tiles.Values.Sum(static tile => tile.Grid.CoveredCellCount);

    public void UpdateTiles(IEnumerable<string> pm4SourcePaths, Func<string, byte[]?> readFile)
    {
        ArgumentNullException.ThrowIfNull(pm4SourcePaths);
        ArgumentNullException.ThrowIfNull(readFile);

        var wanted = new HashSet<(int tileX, int tileY)>();
        foreach (string path in pm4SourcePaths)
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int tileX, out int tileY))
                continue;
            wanted.Add((tileX, tileY));
            if (_tiles.ContainsKey((tileX, tileY)))
                continue;

            byte[]? bytes = readFile(path);
            if (bytes is null)
                continue;

            IReadOnlyList<MprrBlock16> blocks = ParseMprrBlocks(bytes);
            if (blocks.Count == 0)
                continue;

            var mprlWorld = Pm4ResearchReader.Read(bytes, path).KnownChunks.Mprl
                .Select(static point => Pm4CoordinateService.MprlToAdtPlacement(point.Position))
                .ToList();
            _tiles[(tileX, tileY)] = new TileTerrain(
                MprrTerrainGrid.Build(blocks),
                BuildHeightGrid(tileX, tileY, mprlWorld));
        }

        foreach ((int tileX, int tileY) in _tiles.Keys.Where(k => !wanted.Contains(k)).ToArray())
            _tiles.Remove((tileX, tileY));
    }

    public void Clear() => _tiles.Clear();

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
                    bbRenderer.BatchLine(a, b, CellColor(tile.Grid[x * 2, y * 2]));
                }
            }

            for (int x = 0; x <= GridDivisions; x++)
            {
                for (int y = 0; y < GridDivisions; y++)
                {
                    Vector3 a = TilePoint(tileX, tileY, x, y, tile.Heights);
                    Vector3 b = TilePoint(tileX, tileY, x, y + 1, tile.Heights);
                    bbRenderer.BatchLine(a, b, CellColor(tile.Grid[x * 2, y * 2]));
                }
            }
        }
    }

    private static Vector3 TilePoint(int tileX, int tileY, int gx, int gy, float[,] heights)
    {
        float worldX = (tileX * TileSize) + (gx * TileSize / GridDivisions);
        float worldY = (MapOrigin - (tileY * TileSize)) - (gy * TileSize / GridDivisions);
        return new Vector3(worldX, worldY, heights[gy, gx]);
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
        const uint signature = 0x5252504D; // "MPRR" little-endian
        for (int offset = 0; offset + 8 <= bytes.Length; offset++)
        {
            if (System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset, 4)) != signature)
                continue;

            int size = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset + 4, 4));
            if (size <= 0 || offset + 8 + size > bytes.Length)
                return [];
            return Pm4MprrAnalyzer.ParseBlocks(bytes.AsSpan(offset + 8, size));
        }

        return [];
    }

    private sealed record TileTerrain(MprrTerrainGrid Grid, float[,] Heights);
}
