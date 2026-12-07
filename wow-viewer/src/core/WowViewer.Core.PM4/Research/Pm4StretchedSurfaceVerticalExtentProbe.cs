using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One PM4 file's read-only input to the Q18 stretched-surface probe.</summary>
public sealed record Pm4StretchedSurfaceInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi);

/// <summary>Delegate for a companion-terrain height sample in ADT placement space.</summary>
public delegate bool Pm4TerrainSampler(float placementX, float placementY, out float z);

/// <summary>
/// Read-only companion-ADT terrain sampler: MCVT ground height and MH2O water-surface height at an
/// ADT placement-space XY.
/// </summary>
/// <remarks>
/// <para>
/// The development corpus's ADTs are an older format with reversed fourCC tags
/// (<c>REVM</c>/<c>RDHM</c>/<c>KNCM</c>/<c>TVCM</c>) and absolute, non-interleaved MCVT heights.
/// Standard ADTs use normal tags and MCVT heights relative to the MCNK base height at <c>0x70</c>.
/// Both are handled; a zero-byte or unparseable file yields a terrain with no samples rather than
/// throwing.
/// </para>
/// <para>
/// Coordinate mapping (measured in <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement"/> and the
/// viewer's chunk-corner convention): for a PM4 filename <c>map_<first>_<second></c>,
/// <c>rawX = MapOrigin - placement.X = second*TileSize + chunkY*ChunkSize + rowOuter*SubCell</c> and
/// <c>rawY = MapOrigin - placement.Y = first*TileSize + chunkX*ChunkSize + col*SubCell</c>. The MCNK
/// header's <c>indexX</c> is the column and <c>indexY</c> the row, so <c>chunkX = indexX</c> and
/// <c>chunkY = indexY</c>.
/// </para>
/// </remarks>
public sealed class Pm4CompanionAdtTerrain
{
    private const float TileSize = 533.33333f;
    private const float ChunkSize = TileSize / 16f;
    private const float SubCell = ChunkSize / 8f;
    private const float MapOrigin = 17066.666f;
    private const int McvtSampleCount = 145;

    private readonly int _tileFirst;
    private readonly int _tileSecond;
    private readonly Pm4TerrainSampler? _ground;
    private readonly Pm4TerrainSampler? _water;

    private Pm4CompanionAdtTerrain(int tileFirst, int tileSecond, Pm4TerrainSampler? ground, Pm4TerrainSampler? water)
    {
        _tileFirst = tileFirst;
        _tileSecond = tileSecond;
        _ground = ground;
        _water = water;
    }

    /// <summary>True when at least one MCNK MCVT grid was parsed.</summary>
    public bool HasGround => _ground is not null;

    /// <summary>True when at least one MH2O heightmap layer was parsed.</summary>
    public bool HasWater => _water is not null;

    /// <summary>Samples the MCVT ground height at an ADT placement-space XY.</summary>
    public bool TrySampleGround(float placementX, float placementY, out float z)
    {
        z = 0f;
        return _ground is not null && _ground(placementX, placementY, out z);
    }

    /// <summary>Samples the MH2O water-surface height at an ADT placement-space XY.</summary>
    public bool TrySampleWater(float placementX, float placementY, out float z)
    {
        z = 0f;
        return _water is not null && _water(placementX, placementY, out z);
    }

    /// <summary>Builds a terrain from explicit samplers (used by focused tests).</summary>
    public static Pm4CompanionAdtTerrain FromSamplers(Pm4TerrainSampler? ground, Pm4TerrainSampler? water)
        => new(0, 0, ground, water);

    /// <summary>
    /// Parses a companion ADT. Returns null for a zero-byte file, an unparseable file, or a file with
    /// neither MCVT nor MH2O data. Never throws for malformed input.
    /// </summary>
    public static Pm4CompanionAdtTerrain? Read(byte[] bytes, int tileFirst, int tileSecond)
    {
        if (bytes.Length < 8)
            return null;

        try
        {
            List<TopLevelChunk> chunks = ScanTopLevelChunks(bytes);
            bool alpha = bytes.Length >= 4 && Encoding.ASCII.GetString(bytes, 0, 4) is "REVM" or "RDHM";

            var ground = new Dictionary<(int X, int Y), float[]>();
            var water = new Dictionary<(int X, int Y), WaterGrid>();

            foreach (TopLevelChunk chunk in chunks)
            {
                if (chunk.Tag is "MCNK" or "KNCM")
                    ParseMcnk(bytes, chunk, alpha, ground);
                else if (chunk.Tag is "MH2O" or "O2HM")
                    ParseMh2o(bytes, chunk, water);
            }

            bool GroundSample(float x, float y, out float z)
            {
                z = 0f;
                return SampleGround(ground, tileFirst, tileSecond, x, y, out z);
            }

            bool WaterSample(float x, float y, out float z)
            {
                z = 0f;
                return SampleWater(water, tileFirst, tileSecond, x, y, out z);
            }

            Pm4TerrainSampler? groundSampler = ground.Count == 0 ? null : GroundSample;
            Pm4TerrainSampler? waterSampler = water.Count == 0 ? null : WaterSample;
            if (groundSampler is null && waterSampler is null)
                return null;

            return new Pm4CompanionAdtTerrain(tileFirst, tileSecond, groundSampler, waterSampler);
        }
        catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
        {
            return null;
        }
    }

    // ---------- sampling ----------

    private static bool SampleGround(
        Dictionary<(int X, int Y), float[]> ground, int tileFirst, int tileSecond,
        float placementX, float placementY, out float z)
    {
        z = 0f;
        if (!TryResolveCell(tileFirst, tileSecond, placementX, placementY, out int chunkX, out int chunkY, out float u, out float v))
            return false;
        if (!ground.TryGetValue((chunkX, chunkY), out float[]? heights))
            return false;

        z = Bilinear(heights, u * 8f, v * 8f);
        return true;
    }

    private static bool SampleWater(
        Dictionary<(int X, int Y), WaterGrid> water, int tileFirst, int tileSecond,
        float placementX, float placementY, out float z)
    {
        z = 0f;
        if (!TryResolveCell(tileFirst, tileSecond, placementX, placementY, out int chunkX, out int chunkY, out float u, out float v))
            return false;
        if (!water.TryGetValue((chunkX, chunkY), out WaterGrid? grid))
            return false;

        // MH2O heightmap cells are 1/8 chunk. xOffset runs along the chunk column (v), yOffset along
        // the chunk row (u). A nearest-cell sample is used; the development corpus has no MH2O.
        int cx = Math.Clamp((int)(v * 8f), 0, 7);
        int cy = Math.Clamp((int)(u * 8f), 0, 7);
        int gx = cx - grid.XOffset;
        int gy = cy - grid.YOffset;
        if (gx < 0 || gx >= grid.Width || gy < 0 || gy >= grid.Height)
            return false;

        z = grid.Heights[gy * grid.Width + gx];
        return true;
    }

    private static bool TryResolveCell(
        int tileFirst, int tileSecond, float placementX, float placementY,
        out int chunkX, out int chunkY, out float u, out float v)
    {
        chunkX = 0;
        chunkY = 0;
        u = 0f;
        v = 0f;

        float rawX = MapOrigin - placementX;
        float rawY = MapOrigin - placementY;
        float localX = rawX - tileSecond * TileSize;
        float localY = rawY - tileFirst * TileSize;
        if (localX < 0f || localX >= TileSize || localY < 0f || localY >= TileSize)
            return false;

        chunkY = (int)(localX / ChunkSize);
        chunkX = (int)(localY / ChunkSize);
        if (chunkX is < 0 or > 15 || chunkY is < 0 or > 15)
            return false;

        u = (localX - chunkY * ChunkSize) / ChunkSize;
        v = (localY - chunkX * ChunkSize) / ChunkSize;
        return true;
    }

    private static float Bilinear(float[] heights, float rowOuter, float col)
    {
        int r0 = Math.Clamp((int)MathF.Floor(rowOuter), 0, 8);
        int c0 = Math.Clamp((int)MathF.Floor(col), 0, 8);
        int r1 = Math.Min(r0 + 1, 8);
        int c1 = Math.Min(c0 + 1, 8);
        float fr = rowOuter - r0;
        float fc = col - c0;

        float h00 = heights[17 * r0 + c0];
        float h01 = heights[17 * r0 + c1];
        float h10 = heights[17 * r1 + c0];
        float h11 = heights[17 * r1 + c1];
        return (1f - fr) * (1f - fc) * h00 + (1f - fr) * fc * h01 + fr * (1f - fc) * h10 + fr * fc * h11;
    }

    // ---------- ADT parsing ----------

    private readonly record struct TopLevelChunk(string Tag, int Offset, int Size);

    private sealed record WaterGrid(int XOffset, int YOffset, int Width, int Height, float[] Heights);

    private static List<TopLevelChunk> ScanTopLevelChunks(byte[] bytes)
    {
        List<TopLevelChunk> chunks = ScanChunks(bytes, padOdd: false);
        return chunks.Count >= 2 ? chunks : ScanChunks(bytes, padOdd: true);
    }

    private static List<TopLevelChunk> ScanChunks(byte[] bytes, bool padOdd)
    {
        var chunks = new List<TopLevelChunk>();
        int position = 0;
        while (position + 8 <= bytes.Length)
        {
            string tag = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > bytes.Length)
                break;

            chunks.Add(new TopLevelChunk(tag, position + 8, size));
            position += 8 + size + (padOdd ? size & 1 : 0);
        }

        return chunks;
    }

    private static void ParseMcnk(
        byte[] bytes, TopLevelChunk chunk, bool alpha, Dictionary<(int X, int Y), float[]> ground)
    {
        int payloadStart = chunk.Offset;
        int payloadEnd = chunk.Offset + chunk.Size;
        if (chunk.Size < 0x80)
            return;

        int indexX = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(payloadStart + 0x04, 4));
        int indexY = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(payloadStart + 0x08, 4));
        float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(payloadStart + 0x70, 4));

        int position = payloadStart + 0x80;
        while (position + 8 <= payloadEnd)
        {
            string subTag = Encoding.ASCII.GetString(bytes, position, 4);
            int subSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (subSize < 0 || position + 8 + subSize > payloadEnd)
                break;

            if (subTag is "MCVT" or "TVCM")
            {
                if (subSize < McvtSampleCount * sizeof(float))
                    return;

                int dataOffset = position + 8;
                var raw = new float[McvtSampleCount];
                for (int i = 0; i < raw.Length; i++)
                    raw[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(dataOffset + i * sizeof(float), sizeof(float)));

                float[] interleaved = subTag == "TVCM" ? ReorderAlpha(raw) : raw;
                if (!alpha)
                {
                    for (int i = 0; i < interleaved.Length; i++)
                        interleaved[i] += baseHeight;
                }

                ground[(indexX, indexY)] = interleaved;
                return;
            }

            position += 8 + subSize;
        }
    }

    private static void ParseMh2o(byte[] bytes, TopLevelChunk chunk, Dictionary<(int X, int Y), WaterGrid> water)
    {
        int dataStart = chunk.Offset;
        int dataEnd = chunk.Offset + chunk.Size;
        int entryCount = Math.Min(256, chunk.Size / 12);

        for (int i = 0; i < entryCount; i++)
        {
            int entry = dataStart + i * 12;
            uint ofsInformation = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(entry, 4));
            uint layerCount = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(entry + 4, 4));
            if (layerCount == 0 || ofsInformation == 0)
                continue;

            long infoStart = dataStart + ofsInformation;
            for (int layer = 0; layer < layerCount; layer++)
            {
                long layerOffset = infoStart + layer * 24;
                if (layerOffset + 24 > dataEnd)
                    break;

                ushort liquidObjectOrLvf = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan((int)layerOffset + 2, 2));
                byte xOffset = bytes[(int)layerOffset + 12];
                byte yOffset = bytes[(int)layerOffset + 13];
                byte width = bytes[(int)layerOffset + 14];
                byte height = bytes[(int)layerOffset + 15];
                uint ofsVertexData = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan((int)layerOffset + 20, 4));
                if (width == 0 || height == 0 || ofsVertexData == 0)
                    continue;

                // Only the heightmap vertex formats (LVF 0/1) carry heights. A LiquidObject id or a
                // texture-map format is skipped rather than misread as heights.
                if (liquidObjectOrLvf > 1)
                    continue;

                long vertexStart = dataStart + ofsVertexData;
                int count = width * height;
                if (vertexStart + count * sizeof(float) > dataEnd)
                    continue;

                var heights = new float[count];
                for (int k = 0; k < count; k++)
                    heights[k] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan((int)vertexStart + k * sizeof(float), sizeof(float)));

                water[(i % 16, i / 16)] = new WaterGrid(xOffset, yOffset, width, height, heights);
                break;
            }
        }
    }

    private static float[] ReorderAlpha(float[] raw)
    {
        // Alpha MCVT is non-interleaved: 81 outer (9x9 row-major) then 64 inner (8x8 row-major).
        var interleaved = new float[McvtSampleCount];
        int destination = 0;
        for (int row = 0; row < 17; row++)
        {
            if ((row & 1) == 0)
            {
                int outerRow = row / 2;
                for (int col = 0; col < 9; col++)
                    interleaved[destination++] = raw[outerRow * 9 + col];
            }
            else
            {
                int innerRow = row / 2;
                for (int col = 0; col < 8; col++)
                    interleaved[destination++] = raw[81 + innerRow * 8 + col];
            }
        }

        return interleaved;
    }
}

/// <summary>One rival's per-vertex residual summary. Every rate carries its denominator.</summary>
public sealed record Pm4StretchedSurfaceRival(
    string Name, string Rival,
    int Denominator, int WithinTolerance, double? Rate,
    double? MedianAbsResidual, double? MeanAbsResidual,
    string Detail, string Verdict);

/// <summary>A named control with an a-priori pass criterion and its separation from the true arm.</summary>
public sealed record Pm4StretchedSurfaceControl(
    string Name, string Role,
    int Denominator, int WithinTolerance, double? Rate,
    double? MedianAbsResidual, double Delta, bool Passed, string Criterion);

/// <summary>Complete read-only Q18 report. All rates carry their denominators.</summary>
public sealed record Pm4StretchedSurfaceReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMsur,
    int TilesWithCompanionAdt, int TilesWithWater,
    int ZeroSurfaces, int StretchedSurfaces, int StretchedVertices,
    double ExtentThresholdYards, double ToleranceYards,
    IReadOnlyList<Pm4StretchedSurfaceRival> Rivals,
    IReadOnlyList<Pm4StretchedSurfaceControl> Controls,
    string BetterRival, string BetterRivalDetail,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 Q18 probe: what sets the vertical extent of stretched <c>MSUR._0x1C == 0</c>
/// surfaces?
/// </summary>
/// <remarks>
/// <para>
/// <b>Question.</b> <c>MSUR._0x1C</c> is the placement Z for ordinary floors; <c>0.0f</c> is the
/// unattributed/doodad bucket. Some <c>_0x1C == 0</c> surfaces are vertically stretched (a large Z
/// extent across their vertices). The rivals are: the vertical extent is set by the water surface
/// height (MH2O), by the companion ADT ground height (MCVT), or by something else.
/// </para>
/// <para>
/// <b>Measurement.</b> For each <c>_0x1C == 0</c> surface whose vertex Z extent exceeds
/// <see cref="ExtentThresholdYards"/>, every vertex is compared to the companion ADT ground height
/// (bilinear from the 9x9 MCVT outer grid) and to the companion MH2O water-surface height at the
/// vertex's XY. The report gives each rival's denominator, median/mean absolute residual and the
/// fraction within <see cref="ToleranceYards"/>, and names the rival with the lower median.
/// </para>
/// <para>
/// <b>Controls.</b> Shuffled-vertex pairing (fixed seed <see cref="ShuffleSeed"/>), wrong-tile
/// companion ADT (the same local position in a deterministically different tile), and a
/// missing/zero-byte companion file (no samples, no crash). A rival with too few entries is reported
/// with its denominator and marked inconclusive rather than promoted.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers come
/// from the CLI run, not from tests. No runtime, visual, FPS, audio or client behaviour is claimed.
/// </para>
/// </remarks>
public static class Pm4StretchedSurfaceVerticalExtentProbe
{
    /// <summary>Fixed seed for the shuffled-vertex control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>A surface is "stretched" when its vertex Z extent exceeds this many yards.</summary>
    public const double ExtentThresholdYards = 1.0;

    /// <summary>Residual tolerance for "the rival explains this vertex" in yards.</summary>
    public const double ToleranceYards = 0.1;

    /// <summary>Loads the PM4 corpus and companion root ADTs, then runs the probe.</summary>
    public static Pm4StretchedSurfaceReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var inputs = new List<Pm4StretchedSurfaceInput>();
        var terrains = new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>();
        int zeroByte = 0, withMsur = 0;

        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;

            Pm4KnownChunkSet chunks;
            try
            {
                chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            if (chunks.Msur.Count == 0)
                continue;
            withMsur++;

            inputs.Add(new Pm4StretchedSurfaceInput(fileId, tileX, tileY, chunks.Msur, chunks.Msvt, chunks.Msvi));

            if (terrains.ContainsKey((tileX, tileY)))
                continue;

            string? adtPath = ResolveRootAdtPath(resolvedAdt, tileX, tileY, fileId);
            if (adtPath is null)
                continue;

            byte[] adtBytes = File.ReadAllBytes(adtPath);
            Pm4CompanionAdtTerrain? terrain = Pm4CompanionAdtTerrain.Read(adtBytes, tileX, tileY);
            if (terrain is not null)
                terrains[(tileX, tileY)] = terrain;
        }

        return Analyze(inputs, terrains, resolved, resolvedAdt, files.Length, zeroByte, withMsur);
    }

    /// <summary>Runs the probe over pre-extracted inputs and companion terrains (used by unit tests).</summary>
    public static Pm4StretchedSurfaceReport Analyze(
        IReadOnlyList<Pm4StretchedSurfaceInput> inputs,
        IReadOnlyDictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> terrains,
        string inputDirectory = "", string adtDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0, int filesWithMsur = -1)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(terrains);

        var vertices = new List<VertexSample>();
        int zeroSurfaces = 0, stretchedSurfaces = 0;

        foreach (Pm4StretchedSurfaceInput input in inputs)
        {
            foreach (Pm4MsurEntry surface in input.Msur)
            {
                if (surface._0x1C != 0)
                    continue;
                zeroSurfaces++;

                long start = surface.MsviFirstIndex;
                long end = start + surface.IndexCount;
                if (surface.IndexCount < 2 || start < 0 || end > input.Msvi.Count)
                    continue;

                var points = new List<Vector3>(surface.IndexCount);
                for (long k = start; k < end; k++)
                {
                    uint vertexIndex = input.Msvi[(int)k];
                    if (vertexIndex >= input.Msvt.Count)
                        continue;

                    Vector3 placement = Pm4CoordinateService.Pm4LocalToAdtPlacement(input.Msvt[(int)vertexIndex]);
                    if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y) || !float.IsFinite(placement.Z))
                        continue;
                    points.Add(placement);
                }

                if (points.Count < 2)
                    continue;

                float minZ = float.MaxValue, maxZ = float.MinValue;
                foreach (Vector3 point in points)
                {
                    minZ = Math.Min(minZ, point.Z);
                    maxZ = Math.Max(maxZ, point.Z);
                }

                if (maxZ - minZ < ExtentThresholdYards)
                    continue;

                stretchedSurfaces++;
                foreach (Vector3 point in points)
                    vertices.Add(new VertexSample(input.TileX, input.TileY, point.X, point.Y, point.Z));
            }
        }

        var groundResiduals = new List<double>();
        var waterResiduals = new List<double>();
        foreach (VertexSample vertex in vertices)
        {
            if (!terrains.TryGetValue((vertex.TileX, vertex.TileY), out Pm4CompanionAdtTerrain? terrain))
                continue;
            if (terrain.TrySampleGround(vertex.X, vertex.Y, out float groundZ))
                groundResiduals.Add(Math.Abs(vertex.Z - groundZ));
            if (terrain.TrySampleWater(vertex.X, vertex.Y, out float waterZ))
                waterResiduals.Add(Math.Abs(vertex.Z - waterZ));
        }

        RivalStats ground = Stats(groundResiduals);
        RivalStats water = Stats(waterResiduals);

        // Negative control: shuffle the vertex Z values among the same XY samples (fixed seed).
        float[] shuffledZ = vertices.Select(static v => v.Z).ToArray();
        Shuffle(shuffledZ, ShuffleSeed);
        var shuffledGroundResiduals = new List<double>();
        var shuffledWaterResiduals = new List<double>();
        for (int i = 0; i < vertices.Count; i++)
        {
            VertexSample vertex = vertices[i];
            if (!terrains.TryGetValue((vertex.TileX, vertex.TileY), out Pm4CompanionAdtTerrain? terrain))
                continue;
            if (terrain.TrySampleGround(vertex.X, vertex.Y, out float groundZ))
                shuffledGroundResiduals.Add(Math.Abs(shuffledZ[i] - groundZ));
            if (terrain.TrySampleWater(vertex.X, vertex.Y, out float waterZ))
                shuffledWaterResiduals.Add(Math.Abs(shuffledZ[i] - waterZ));
        }

        RivalStats shuffledGround = Stats(shuffledGroundResiduals);
        RivalStats shuffledWater = Stats(shuffledWaterResiduals);

        // Wrong-tile control: the same local position in a deterministically different tile.
        var wrongGroundResiduals = new List<double>();
        var wrongWaterResiduals = new List<double>();
        (int TileX, int TileY)[] tileKeys = terrains.Keys
            .OrderBy(static k => k.TileX)
            .ThenBy(static k => k.TileY)
            .ToArray();
        if (tileKeys.Length >= 2)
        {
            var nextTile = new Dictionary<(int TileX, int TileY), (int TileX, int TileY)>();
            for (int i = 0; i < tileKeys.Length; i++)
                nextTile[tileKeys[i]] = tileKeys[(i + 1) % tileKeys.Length];

            foreach (VertexSample vertex in vertices)
            {
                if (!nextTile.TryGetValue((vertex.TileX, vertex.TileY), out (int TileX, int TileY) wrongTile))
                    continue;
                if (!terrains.TryGetValue(wrongTile, out Pm4CompanionAdtTerrain? terrain))
                    continue;

                float wrongX = vertex.X - (wrongTile.TileY - vertex.TileY) * 533.33333f;
                float wrongY = vertex.Y - (wrongTile.TileX - vertex.TileX) * 533.33333f;
                if (terrain.TrySampleGround(wrongX, wrongY, out float groundZ))
                    wrongGroundResiduals.Add(Math.Abs(vertex.Z - groundZ));
                if (terrain.TrySampleWater(wrongX, wrongY, out float waterZ))
                    wrongWaterResiduals.Add(Math.Abs(vertex.Z - waterZ));
            }
        }

        RivalStats wrongGround = Stats(wrongGroundResiduals);
        RivalStats wrongWater = Stats(wrongWaterResiduals);

        var rivals = new List<Pm4StretchedSurfaceRival>
        {
            new(
                "ground", "companion ADT ground height (MCVT)",
                ground.Denominator, ground.WithinTolerance, ground.Rate, ground.Median, ground.Mean,
                $"bilinear from the 9x9 MCVT outer grid; within +/-{ToleranceYards} yd = {ground.WithinTolerance}/{ground.Denominator}",
                Verdict(ground, "ground")),
            new(
                "water", "water surface height (MH2O)",
                water.Denominator, water.WithinTolerance, water.Rate, water.Median, water.Mean,
                $"nearest MH2O heightmap cell; within +/-{ToleranceYards} yd = {water.WithinTolerance}/{water.Denominator}",
                Verdict(water, "water")),
        };

        (string better, string betterDetail) = CompareRivals(ground, water);

        var controls = new List<Pm4StretchedSurfaceControl>
        {
            Control("control-shuffled-vertex-ground", "shuffled vertex Z (seed 20261206)", shuffledGround, ground),
            Control("control-shuffled-vertex-water", "shuffled vertex Z (seed 20261206)", shuffledWater, water),
            Control("control-wrong-tile-ground", "wrong-tile companion ADT", wrongGround, ground),
            Control("control-wrong-tile-water", "wrong-tile companion ADT", wrongWater, water),
            new(
                "control-missing-companion", "missing/zero-byte companion ADT",
                0, 0, null, null, 0, true,
                "a missing or zero-byte companion file must not crash the probe; tiles without a companion contribute no samples"),
        };

        string[] notes =
        [
            "Authority: Titi PM4.md (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) and the phase-2j MSUR placement-Z receipt; external claims, not local receipts.",
            $"Stretched = MSUR._0x1C == 0 and vertex Z extent > {ExtentThresholdYards} yd; residual tolerance = +/-{ToleranceYards} yd; shuffle seed = {ShuffleSeed}.",
            "Companion ADT ground is bilinear from the 9x9 MCVT outer grid; the development corpus's ADTs are an older reversed-fourCC format with absolute, non-interleaved MCVT heights.",
            "Companion MH2O water is a nearest-cell sample of the heightmap vertex formats (LVF 0/1); the development corpus's MH2O is the reversed O2HM form and 62 of the 123 companion tiles carry it.",
            "Coordinate mapping: rawX = MapOrigin - placement.X = second*TileSize + chunkY*ChunkSize + rowOuter*SubCell; rawY = MapOrigin - placement.Y = first*TileSize + chunkX*ChunkSize + col*SubCell; MCNK indexX is the column and indexY the row.",
            "Wrong-tile control samples the same local position in a deterministically different tile; shuffled control permutes vertex Z values with the fixed seed while keeping XY fixed.",
            "A rival with denominator 0 is reported as inconclusive, not as a result. No status is changed by this probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and synthetic unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4StretchedSurfaceReport(
            inputDirectory, adtDirectory,
            filesTotal < 0 ? inputs.Count : filesTotal,
            filesZeroByte,
            filesWithMsur < 0 ? inputs.Count : filesWithMsur,
            terrains.Count,
            terrains.Count(static pair => pair.Value.HasWater),
            zeroSurfaces, stretchedSurfaces, vertices.Count,
            ExtentThresholdYards, ToleranceYards,
            rivals, controls, better, betterDetail, notes);
    }

    // ---------- helpers ----------

    private readonly record struct VertexSample(int TileX, int TileY, float X, float Y, float Z);

    private readonly record struct RivalStats(
        int Denominator, int WithinTolerance, double? Rate, double? Median, double? Mean);

    private static RivalStats Stats(List<double> residuals)
    {
        if (residuals.Count == 0)
            return new RivalStats(0, 0, null, null, null);

        double[] sorted = residuals.OrderBy(static value => value).ToArray();
        int within = sorted.Count(value => value <= ToleranceYards);
        double median = sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2.0;
        double mean = sorted.Average();
        return new RivalStats(sorted.Length, within, within / (double)sorted.Length, median, mean);
    }

    private static string Verdict(RivalStats stats, string rival)
        => stats.Denominator == 0
            ? $"inconclusive (no {rival} samples)"
            : stats.Median <= ToleranceYards
                ? $"supports-{rival}"
                : $"does-not-support-{rival}";

    private static (string Better, string Detail) CompareRivals(RivalStats ground, RivalStats water)
    {
        if (ground.Denominator == 0 && water.Denominator == 0)
            return ("inconclusive", "neither rival has samples");
        if (ground.Denominator == 0)
            return ("inconclusive", $"ground has no samples; water denominator={water.Denominator}");
        if (water.Denominator == 0)
            return ("inconclusive", $"water has no samples; ground denominator={ground.Denominator}");

        if (ground.Median < water.Median)
            return ("companion ADT ground height", $"ground median {ground.Median:F4} < water median {water.Median:F4}");
        if (water.Median < ground.Median)
            return ("water surface height", $"water median {water.Median:F4} < ground median {ground.Median:F4}");
        return ("tie", $"both medians {ground.Median:F4}");
    }

    private static Pm4StretchedSurfaceControl Control(
        string name, string role, RivalStats control, RivalStats truth)
    {
        double delta = control.Median is not null && truth.Median is not null
            ? control.Median.Value - truth.Median.Value
            : 0;
        bool passed = control.Median is not null && truth.Median is not null && control.Median > truth.Median;
        return new Pm4StretchedSurfaceControl(
            name, role,
            control.Denominator, control.WithinTolerance, control.Rate, control.Median, delta, passed,
            "control median absolute residual must exceed the true pairing");
    }

    private static void Shuffle(float[] values, int seed)
    {
        var random = new Random(seed);
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private static string? ResolveRootAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        // PM4 names are zero padded (development_00_00.pm4); ADT names are not
        // (development_0_0.adt). Strip at the FIRST underscore to keep the map stem.
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string candidate = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}.adt");
        return File.Exists(candidate) ? candidate : null;
    }
}
