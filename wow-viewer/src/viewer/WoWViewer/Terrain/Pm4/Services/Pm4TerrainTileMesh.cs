using System.Numerics;
using WoWViewer.Rendering;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WoWViewer.Terrain.Pm4.Services;

internal sealed record Pm4TerrainTileMesh(
    int TileX,
    int TileY,
    Vector3[] Vertices,
    ushort[] Indices,
    byte[] Classification,
    MprrTerrainGrid Grid,
    Pm4TerrainHeightStats HeightStats,
    Vector3[] MprlContacts)
{
    private const int ChunksPerAxis = TerrainVertexLattice.ChunksPerAxis;
    private const int SamplesPerChunk = TerrainVertexLattice.SamplesPerChunk;
    private const float ChunkWidth = WoWConstants.ChunkSize / ChunksPerAxis;
    private const float HalfStep = ChunkWidth / TerrainVertexLattice.HalfStepsPerChunk;

    public Vector3 Corner => GetCorner(TileX, TileY, 0, 0);

    public static Pm4TerrainTileMesh? FromDonor(
        int tileX, int tileY, MprrTerrainGrid grid, LkAdtData? donor, IReadOnlyList<Vector3>? contacts = null)
    {
        if (donor is null)
            return null;

        LkMcnkData[] chunks = donor.Chunks
            .Where(static chunk => chunk.Heights.Length == SamplesPerChunk
                && float.IsFinite(chunk.BaseHeight) && chunk.Heights.All(float.IsFinite))
            .ToArray();
        if (chunks.Length == 0)
            return null;

        int[,] topology = TerrainVertexLattice.ChunkTriangleIndices;
        var vertices = new Vector3[chunks.Length * SamplesPerChunk];
        var indices = new ushort[chunks.Length * topology.Length];
        for (int chunkIndex = 0; chunkIndex < chunks.Length; chunkIndex++)
        {
            LkMcnkData chunk = chunks[chunkIndex];
            Vector3 corner = GetCorner(tileX, tileY, chunk.IndexX, chunk.IndexY);
            int vertexBase = chunkIndex * SamplesPerChunk;
            for (int sample = 0; sample < SamplesPerChunk; sample++)
            {
                TerrainVertexLattice.ResolveLocalHalfStepCoordinates(sample, out int x, out int y);
                vertices[vertexBase + sample] = TerrainCoordinateTransform.FromChunkLocal(
                    new Vector3(x * HalfStep, y * HalfStep, chunk.BaseHeight + chunk.Heights[sample]), corner);
            }

            int index = chunkIndex * topology.Length;
            for (int triangle = 0; triangle < topology.GetLength(0); triangle++)
            {
                indices[index++] = (ushort)(vertexBase + topology[triangle, 0]);
                indices[index++] = (ushort)(vertexBase + topology[triangle, 1]);
                indices[index++] = (ushort)(vertexBase + topology[triangle, 2]);
            }
        }

        Vector3[] contactArray = contacts as Vector3[] ?? contacts?.ToArray() ?? [];
        Pm4TerrainHeightStats stats = Pm4TerrainWeakSignalAmplifier.ComputeHeightStats(vertices, grid, contactArray, isDonorBacked: true);
        return new Pm4TerrainTileMesh(tileX, tileY, vertices, indices, BuildClassification(grid), grid, stats, contactArray);
    }

    public static Pm4TerrainTileMesh FromFallback(
        int tileX, int tileY, MprrTerrainGrid grid, WdlTileSummary? wdl, IReadOnlyList<Vector3> contacts)
    {
        const int outer = WdlTileSummary.OuterGridSize;
        const int inner = WdlTileSummary.InnerGridSize;
        const int innerBase = WdlTileSummary.OuterHeightCount;
        const float cellWidth = WoWConstants.ChunkSize / inner;

        Vector3 corner = GetCorner(tileX, tileY, 0, 0);
        var vertices = new Vector3[innerBase + WdlTileSummary.InnerHeightCount];
        var indices = new ushort[inner * inner * 12];
        float mean = contacts.Count > 0 ? contacts.Average(static point => point.Z) : 0f;
        var corrections = new (Vector3 Point, float Residual)[contacts.Count];
        for (int i = 0; i < contacts.Count; i++)
        {
            Vector3 contact = contacts[i];
            float baseline = wdl is null ? mean : SampleWdl(
                wdl, (corner.Y - contact.Y) / cellWidth, (corner.X - contact.X) / cellWidth);
            corrections[i] = (contact, contact.Z - baseline);
        }

        for (int y = 0; y < outer; y++)
        {
            for (int x = 0; x < outer; x++)
                vertices[y * outer + x] = Point(x, y, wdl?.GetOuterHeight(x, y) ?? mean);
        }

        int index = 0;
        for (int y = 0; y < inner; y++)
        {
            for (int x = 0; x < inner; x++)
            {
                int center = innerBase + y * inner + x;
                vertices[center] = Point(x + 0.5f, y + 0.5f, wdl?.GetInnerHeight(x, y) ?? mean);
                int topLeft = y * outer + x;
                int topRight = topLeft + 1;
                int bottomLeft = topLeft + outer;
                int bottomRight = bottomLeft + 1;
                AddTriangle(center, topRight, topLeft);
                AddTriangle(center, bottomRight, topRight);
                AddTriangle(center, bottomLeft, bottomRight);
                AddTriangle(center, topLeft, bottomLeft);
            }
        }

        Vector3[] contactArray = contacts as Vector3[] ?? contacts.ToArray();
        Pm4TerrainHeightStats stats = Pm4TerrainWeakSignalAmplifier.ComputeHeightStats(vertices, grid, contactArray, isDonorBacked: false);
        return new Pm4TerrainTileMesh(tileX, tileY, vertices, indices, BuildClassification(grid), grid, stats, contactArray);

        Vector3 Point(float x, float y, float baseline)
        {
            const float radius = WoWConstants.ChunkSize / 4f;
            Vector3 point = TerrainCoordinateTransform.FromChunkLocal(
                new Vector3(x * cellWidth, y * cellWidth, baseline), corner);
            float weightedResidual = 0f;
            float totalWeight = 0f;
            foreach (var (contact, residual) in corrections)
            {
                float distance = Vector2.Distance(new Vector2(contact.X, contact.Y), new Vector2(point.X, point.Y));
                if (distance >= radius)
                    continue;
                float weight = 1f - distance / radius;
                weightedResidual += weight * residual;
                totalWeight += weight;
            }
            if (totalWeight > 0f)
                point.Z += weightedResidual / MathF.Max(1f, totalWeight);
            return point;
        }

        void AddTriangle(int a, int b, int c)
        {
            indices[index++] = (ushort)a;
            indices[index++] = (ushort)b;
            indices[index++] = (ushort)c;
        }
    }

    private static Vector3 GetCorner(int tileX, int tileY, int chunkX, int chunkY)
        => TerrainCoordinateTransform.ChunkCorner(
            tileX, tileY, chunkX, chunkY, WoWConstants.MapOrigin, WoWConstants.ChunkSize, ChunksPerAxis);

    private static float SampleWdl(WdlTileSummary wdl, float x, float y)
    {
        const int edge = WdlTileSummary.InnerGridSize;
        x = Math.Clamp(x, 0f, edge);
        y = Math.Clamp(y, 0f, edge);
        int x0 = Math.Min((int)x, edge - 1);
        int y0 = Math.Min((int)y, edge - 1);
        float t = x - x0;
        float top = float.Lerp(wdl.GetOuterHeight(x0, y0), wdl.GetOuterHeight(x0 + 1, y0), t);
        float bottom = float.Lerp(wdl.GetOuterHeight(x0, y0 + 1), wdl.GetOuterHeight(x0 + 1, y0 + 1), t);
        return float.Lerp(top, bottom, y - y0);
    }

    internal static byte[] BuildClassification(MprrTerrainGrid grid) =>
        Pm4SemanticLabels.BuildMprrTerrainClassification(grid);
}
