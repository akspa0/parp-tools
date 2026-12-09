using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

public enum TerrainHeightSource
{
    DonorMcvt,
    WdlMprl
}

/// <summary>Complete 145-vertex MCVT payload and 448-byte MCNR payload for one MCNK.</summary>
public sealed record TerrainChunkHeights(float[] Heights, byte[] Normals, TerrainHeightSource Source);

/// <summary>
/// Hybrid Z resolver for Amendment A1: prefer real donor ADT MCVT/MCNR, otherwise build a dense
/// heightfield from the WDL macro lattice refined by MPRL ground contacts. Never mutates inputs.
/// </summary>
public sealed class HybridTerrainHeightResolver
{
    private const int DenseSize = 257;
    private const int McvtCount = 145;
    private const int McnrByteCount = 448;
    private const float MprlInfluenceRadius = 24f;
    // Titi-provided: MPRL contacts are step-height samples within about -1.6..+1.5 yd of ground,
    // not arbitrary ground samples. Bound the residual so a contact cannot drag the whole field.
    private const float MprlMinResidual = -1.6f;
    private const float MprlMaxResidual = 1.5f;

    private readonly LkAdtData? _donor;
    private readonly float[,]? _dense;
    private readonly TerrainHeightSource _source;

    private HybridTerrainHeightResolver(LkAdtData? donor, float[,]? dense, TerrainHeightSource source)
    {
        _donor = donor;
        _dense = dense;
        _source = source;
    }

    public TerrainHeightSource Source => _source;

    /// <summary>Dense 257×257 height sample, exposed for diagnostics and tests.</summary>
    public float SampleDense(int x, int y)
        => _dense is not null && (uint)x < DenseSize && (uint)y < DenseSize ? _dense[y, x] : float.NaN;

    public static HybridTerrainHeightResolver FromDonor(string adtPath, int tileX, int tileY)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(adtPath);
        return FromDonorBytes(File.ReadAllBytes(adtPath), tileX, tileY);
    }

    /// <summary>
    /// Builds a donor resolver from already-loaded ADT bytes (viewer data-source path). In addition
    /// to the per-chunk payload used by <see cref="ResolveChunk"/>, this populates the dense
    /// 257×257 field with absolute world Z (MCVT + chunk <see cref="LkMcnkData.BaseHeight"/>) so
    /// callers can sample real terrain elevation at arbitrary tile-local XY. Frozen readers are
    /// untouched; this only consumes their output.
    /// </summary>
    public static HybridTerrainHeightResolver FromDonorBytes(byte[] adtBytes, int tileX, int tileY)
    {
        ArgumentNullException.ThrowIfNull(adtBytes);
        LkAdtData donor = LkAdtReader.Read(adtBytes, null, null, tileX, tileY);
        if (donor.Chunks.Count == 0)
            throw new InvalidDataException("Donor ADT has no MCNK chunks.");

        var dense = new float[DenseSize, DenseSize];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                LkMcnkData chunk = donor.Chunks[(cy * 16) + cx];
                for (int i = 0; i < McvtCount && i < chunk.Heights.Length; i++)
                {
                    (int dx, int dy) = McvtToDense(i);
                    dense[(cy * 16) + dy, (cx * 16) + dx] = chunk.BaseHeight + chunk.Heights[i];
                }
            }
        }

        return new HybridTerrainHeightResolver(donor, dense, TerrainHeightSource.DonorMcvt);
    }

    public static HybridTerrainHeightResolver FromFallback(
        WdlTileSummary? wdl,
        IReadOnlyList<Vector3> mprlWorld,
        int tileX,
        int tileY)
    {
        var dense = new float[DenseSize, DenseSize];
        var contacts = mprlWorld
            .Where(static p => float.IsFinite(p.X) && float.IsFinite(p.Y) && float.IsFinite(p.Z))
            .ToList();
        float fallbackBase = contacts.Count > 0 ? contacts.Average(static p => p.Z) : 0f;

        var contactGrid = new Dictionary<(int x, int y), List<Vector3>>();
        foreach (Vector3 contact in contacts)
        {
            var key = ((int)MathF.Floor(contact.X / MprlInfluenceRadius), (int)MathF.Floor(contact.Y / MprlInfluenceRadius));
            if (!contactGrid.TryGetValue(key, out List<Vector3>? bucket))
                contactGrid[key] = bucket = new List<Vector3>();
            bucket.Add(contact);
        }

        for (int y = 0; y < DenseSize; y++)
        {
            for (int x = 0; x < DenseSize; x++)
            {
                // ADT placement space, matching MprlToAdtPlacement: X runs down from MapOrigin with
                // the tile's SECOND index, Y with the FIRST. The old code mixed a raw 0..34133 band
                // for X with a MapOrigin-relative band for Y, so MPRL distances were meaningless.
                float placementX = (17066.666f - (tileY * 533.33333f)) - (y * 533.33333f / 256f);
                float placementY = (17066.666f - (tileX * 533.33333f)) - (x * 533.33333f / 256f);
                float baseZ = wdl is null ? fallbackBase : SampleWdl(wdl, x, y, fallbackBase);
                float weightedResidual = 0f, weightSum = 0f;

                int gx = (int)MathF.Floor(placementX / MprlInfluenceRadius);
                int gy = (int)MathF.Floor(placementY / MprlInfluenceRadius);
                for (int oy = -1; oy <= 1; oy++)
                {
                    for (int ox = -1; ox <= 1; ox++)
                    {
                        if (!contactGrid.TryGetValue((gx + ox, gy + oy), out List<Vector3>? bucket))
                            continue;
                        foreach (Vector3 contact in bucket)
                        {
                            float distance = Vector2.Distance(new Vector2(placementX, placementY), new Vector2(contact.X, contact.Y));
                            if (distance >= MprlInfluenceRadius)
                                continue;
                            float contactBase = wdl is null
                                ? fallbackBase
                                : SampleWdlAtWorld(wdl, contact.X, contact.Y, tileX, tileY, fallbackBase);
                            float weight = 1f - (distance / MprlInfluenceRadius);
                            float residual = Math.Clamp(contact.Z - contactBase, MprlMinResidual, MprlMaxResidual);
                            weightedResidual += residual * weight;
                            weightSum += weight;
                        }
                    }
                }

                dense[y, x] = baseZ + (weightSum > 0f ? weightedResidual / weightSum : 0f);
            }
        }

        return new HybridTerrainHeightResolver(null, dense, TerrainHeightSource.WdlMprl);
    }

    /// <summary>
    /// Refines the WDL+MPRL dense field with the MPRR grid (steep-cell relief) and returns a new
    /// resolver over the refined field. The WDL lattice supplies the initial Z; MPRR only adds a
    /// bounded local relief prior. No-op for a donor resolver (real MCVT wins).
    /// </summary>
    public HybridTerrainHeightResolver RefineWithMprr(MprrTerrainGrid grid)
    {
        ArgumentNullException.ThrowIfNull(grid);
        if (_dense is null) return this;

        float[,] refined = new MprrHeightRefiner(_dense, grid).Refine(); // 512x512
        var dense257 = new float[DenseSize, DenseSize];
        int last = MprrTerrainGrid.GridSize - 1;
        for (int y = 0; y < DenseSize; y++)
        {
            for (int x = 0; x < DenseSize; x++)
                dense257[y, x] = refined[Math.Min(last, y * 2), Math.Min(last, x * 2)];
        }

        return new HybridTerrainHeightResolver(null, dense257, TerrainHeightSource.WdlMprl);
    }

    public TerrainChunkHeights ResolveChunk(int chunkX, int chunkY)
    {
        if ((uint)chunkX >= 16u || (uint)chunkY >= 16u)
            throw new ArgumentOutOfRangeException(nameof(chunkX));

        if (_donor is not null)
        {
            LkMcnkData chunk = _donor.Chunks[(chunkY * 16) + chunkX];
            float[] heights = chunk.Heights.Length == McvtCount
                ? (float[])chunk.Heights.Clone()
                : new float[McvtCount];
            byte[] normals = chunk.Normals.Length == McnrByteCount
                ? (byte[])chunk.Normals.Clone()
                : EncodeUpNormals();
            return new TerrainChunkHeights(heights, normals, TerrainHeightSource.DonorMcvt);
        }

        float[,] dense = _dense ?? throw new InvalidOperationException("No height source is configured.");
        var result = new float[McvtCount];
        for (int i = 0; i < McvtCount; i++)
        {
            (int localX, int localY) = McvtToDense(i);
            int dx = (chunkX * 16) + localX;
            int dy = (chunkY * 16) + localY;
            result[i] = dense[dy, dx];
        }

        return new TerrainChunkHeights(result, EncodeUpNormals(), TerrainHeightSource.WdlMprl);
    }

    private static (int x, int y) McvtToDense(int index)
    {
        // LK MCVT is INTERLEAVED: even rows carry 9 outer vertices, odd rows 8 inner vertices.
        // The previous grouped mapping (81 outer then 64 inner) is the ALPHA order and shifts every
        // chunk's terrain by one cell when applied to LK data. This is the inverse of the writer's
        // interleaved order.
        int row = 0;
        int remaining = index;
        while (true)
        {
            int count = (row & 1) == 0 ? 9 : 8;
            if (remaining < count) break;
            remaining -= count;
            row++;
        }
        int x = (row & 1) == 0 ? remaining * 2 : (remaining * 2) + 1;
        return (x, row);
    }

    private static float SampleWdl(WdlTileSummary wdl, int denseX, int denseY, float fallback)
    {
        float gx = denseX / 8f;
        float gy = denseY / 8f;
        int x0 = Math.Clamp((int)MathF.Floor(gx), 0, 32);
        int y0 = Math.Clamp((int)MathF.Floor(gy), 0, 32);
        int x1 = Math.Min(x0 + 1, 32);
        int y1 = Math.Min(y0 + 1, 32);
        float tx = gx - x0;
        float ty = gy - y0;

        float h00 = WdlNode(wdl, x0, y0, fallback);
        float h10 = WdlNode(wdl, x1, y0, fallback);
        float h01 = WdlNode(wdl, x0, y1, fallback);
        float h11 = WdlNode(wdl, x1, y1, fallback);
        float top = h00 + ((h10 - h00) * tx);
        float bottom = h01 + ((h11 - h01) * tx);
        return top + ((bottom - top) * ty);
    }

    private static float SampleWdlAtWorld(WdlTileSummary wdl, float placementX, float placementY, int tileX, int tileY, float fallback)
    {
        // Inverse of the dense->placement mapping used in FromFallback.
        int denseY = Math.Clamp(
            (int)MathF.Round(((17066.666f - (tileY * 533.33333f)) - placementX) * 256f / 533.33333f), 0, 256);
        int denseX = Math.Clamp(
            (int)MathF.Round(((17066.666f - (tileX * 533.33333f)) - placementY) * 256f / 533.33333f), 0, 256);
        return SampleWdl(wdl, denseX, denseY, fallback);
    }

    private static float WdlNode(WdlTileSummary wdl, int gx, int gy, float fallback)
    {
        if ((gx & 1) == 0 && (gy & 1) == 0)
        {
            int ox = gx / 2, oy = gy / 2;
            return (uint)ox < WdlTileSummary.OuterGridSize && (uint)oy < WdlTileSummary.OuterGridSize
                ? wdl.GetOuterHeight(ox, oy)
                : fallback;
        }

        int ix = (gx - 1) / 2, iy = (gy - 1) / 2;
        return (uint)ix < WdlTileSummary.InnerGridSize && (uint)iy < WdlTileSummary.InnerGridSize
            ? wdl.GetInnerHeight(ix, iy)
            : fallback;
    }

    private static byte[] EncodeUpNormals()
    {
        var bytes = new byte[McnrByteCount];
        for (int i = 0; i < McvtCount; i++)
        {
            bytes[(i * 3) + 0] = 0;
            bytes[(i * 3) + 1] = 0;
            bytes[(i * 3) + 2] = 127;
        }

        return bytes; // remaining 13 bytes are MCNR padding
    }
}
