using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

public sealed record MuseumPm4MergeResult(
    string OutputDirectory,
    int MuseumTiles,
    int Pm4Tiles,
    int TilesMuseumOnly,
    int TilesPm4Only,
    int TilesTerrainRefined,
    int ChunksTerrainReplaced,
    int ChunksKeptFromMuseum,
    int Pm4FilesCopied,
    int WdtUnionTiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Merges a Museum map folder with PM4 terrain, using the Museum as the BASE and the PM4 MPRR
/// data as the terrain authority.
///
/// The Museum's terrain was regenerated from the low-resolution WDL macro lattice, not from the
/// PM4 MPRR classification. So this merger keeps every Museum-owned field (textures, MMDX/MMID,
/// MWMO/MWID, MDDF/MODF objects, MCLY/MCAL layers, MCSH shadow, MH2O liquid, holes, area ids)
/// and replaces only the terrain geometry (MCVT heights) with a field built from
/// WDL + MPRL ground contacts refined by the MPRR quadtree.
///
/// Museum tiles with no PM4 counterpart are copied verbatim.
/// </summary>
public sealed class MuseumPm4MapMerger
{
    private const int TileCount = 256;
    private const int TilesPerAxis = 64;
    private const int MainEntrySize = 8;
    private const int McvtFloatCount = 145;
    private const int McnrByteCount = 448;
    private const int DenseSize = 257;
    private const int MprrSize = 512;
    private const float MaxMprrRelief = 1.5f;

    public MuseumPm4MergeResult Merge(
        string museumDirectory,
        string pm4SourceDirectory,
        string? wdlPath,
        string outputDirectory,
        string mapName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(museumDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4SourceDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);

        if (Directory.Exists(outputDirectory))
            Directory.Delete(outputDirectory, recursive: true);
        Directory.CreateDirectory(outputDirectory);

        var warnings = new List<string>();
        var museumTiles = IndexByTile(museumDirectory, "*.adt", warnings);
        var pm4Tiles = IndexByTile(pm4SourceDirectory, "*.pm4", warnings);

        WdlSummary? wdl = null;
        if (!string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
            wdl = WdlSummaryReader.Read(wdlPath);
        else
            warnings.Add("no WDL supplied; MPRL-only fallback base");

        // 1. Copy every Museum file except the WDT (merged below).
        foreach (string src in Directory.EnumerateFiles(museumDirectory))
        {
            string name = Path.GetFileName(src);
            if (string.Equals(name, $"{mapName}.wdt", StringComparison.OrdinalIgnoreCase))
                continue;
            File.Copy(src, Path.Combine(outputDirectory, name), overwrite: true);
        }

        int museumOnly = 0, pm4Only = 0, refined = 0, replacedChunks = 0, keptChunks = 0;

        // 2. Museum tiles: copy verbatim, or replace terrain with the PM4 MPRR-refined field.
        foreach (var ((tileX, tileY), museumPath) in museumTiles)
        {
            string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
            if (!pm4Tiles.TryGetValue((tileX, tileY), out string? pm4Path))
            {
                File.Copy(museumPath, outPath, overwrite: true);
                museumOnly++;
                continue;
            }

            (int replaced, int kept) = RefineTileTerrain(
                museumPath, pm4Path, outPath, tileX, tileY, wdl, warnings);
            replacedChunks += replaced;
            keptChunks += kept;
            refined++;
        }

        // 3. PM4-only tiles: build a full ADT from PM4 terrain.
        foreach (var ((tileX, tileY), pm4Path) in pm4Tiles)
        {
            if (museumTiles.ContainsKey((tileX, tileY)))
                continue;
            var exporter = new Pm4AdtTerrainExporter();
            exporter.Export(pm4Path, outputDirectory, mapName, tileX, tileY, null, wdlPath);
            pm4Only++;
        }

        // 4. Copy the PM4 files so the result is inspectable with PM4s intact.
        int pm4Files = 0;
        foreach (string src in Directory.EnumerateFiles(pm4SourceDirectory, "*.pm4"))
        {
            File.Copy(src, Path.Combine(outputDirectory, Path.GetFileName(src)), overwrite: true);
            pm4Files++;
        }

        // 5. Merge the WDTs (union of tiles, Museum MPHD/MWMO/MODF preserved).
        int unionTiles = 0;
        string museumWdt = Path.Combine(museumDirectory, $"{mapName}.wdt");
        string pm4Wdt = Path.Combine(pm4SourceDirectory, $"{mapName}.wdt");
        if (File.Exists(museumWdt) && File.Exists(pm4Wdt))
            unionTiles = MergeWdt(museumWdt, pm4Wdt, Path.Combine(outputDirectory, $"{mapName}.wdt"));
        else if (File.Exists(museumWdt))
            File.Copy(museumWdt, Path.Combine(outputDirectory, $"{mapName}.wdt"), overwrite: true);

        // 6. Copy the WDL when the Museum has none.
        string museumWdl = Path.Combine(museumDirectory, $"{mapName}.wdl");
        if (!File.Exists(museumWdl) && !string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
            File.Copy(wdlPath, Path.Combine(outputDirectory, $"{mapName}.wdl"), overwrite: true);

        return new MuseumPm4MergeResult(
            outputDirectory,
            museumTiles.Count,
            pm4Tiles.Count,
            museumOnly,
            pm4Only,
            refined,
            replacedChunks,
            keptChunks,
            pm4Files,
            unionTiles,
            warnings);
    }

    private static (int Replaced, int Kept) RefineTileTerrain(
        string museumPath,
        string pm4Path,
        string outPath,
        int tileX,
        int tileY,
        WdlSummary? wdl,
        List<string> warnings)
    {
        byte[] museumBytes = File.ReadAllBytes(museumPath);
        LkAdtData museum = LkAdtReader.Read(museumBytes, null, null, tileX, tileY);

        // Coarse base: the Museum's own WDL-regenerated terrain. MPRR then refines it, so the
        // result stays aligned with the Museum and only gains relief where MPRR classifies steep.
        HybridTerrainHeightResolver baseResolver =
            HybridTerrainHeightResolver.FromDonorBytes(museumBytes, tileX, tileY);

        var coarse = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                coarse[y, x] = baseResolver.SampleDense(x, y);

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
        float[,] refinedField = new MprrHeightRefiner(coarse, grid).Refine();

        var chunks = new List<LkMcnkData>(TileCount);
        int replaced = 0, kept = 0;
        for (int i = 0; i < TileCount; i++)
        {
            LkMcnkData? m = i < museum.Chunks.Count ? museum.Chunks[i] : null;
            if (m is null)
            {
                kept++;
                continue;
            }

            var heights = new float[McvtFloatCount];
            for (int v = 0; v < McvtFloatCount; v++)
            {
                (int dx, int dy) = McvtToDense(v);
                // Average the 2x2 MPRR block under this MCVT vertex so a 1x1 steep leaf at an
                // odd coordinate is not skipped by the 257->512 upsampling.
                int rx = Math.Min(MprrSize - 2, dx * 2);
                int ry = Math.Min(MprrSize - 2, dy * 2);
                float sum = refinedField[ry, rx] + refinedField[ry, rx + 1]
                    + refinedField[ry + 1, rx] + refinedField[ry + 1, rx + 1];
                float refinedZ = sum * 0.25f;
                // The baseline refiner's relief gain amplifies chunk seams (up to ~245 yd on the
                // corpus). Bound the MPRR contribution to the same step-height band the MPRL
                // contacts use, so this stays a refinement of the Museum terrain, not a rewrite.
                float delta = Math.Clamp(refinedZ - coarse[dy, dx], -MaxMprrRelief, MaxMprrRelief);
                heights[v] = (coarse[dy, dx] + delta) - m.BaseHeight;
            }

            chunks.Add(SubstituteTerrain(m, heights));
            replaced++;
        }

        if (replaced == 0)
        {
            File.Copy(museumPath, outPath, overwrite: true);
            return (0, kept);
        }

        var merged = new LkAdtData
        {
            MapName = museum.MapName,
            TileX = museum.TileX,
            TileY = museum.TileY,
            TextureNames = museum.TextureNames,
            ModelNames = museum.ModelNames,
            WorldModelNames = museum.WorldModelNames,
            ModelPlacements = museum.ModelPlacements,
            WorldModelPlacements = museum.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = museum.MhdrFlags,
            MfboFlightBounds = museum.MfboFlightBounds,
        };

        LkAdtWriter.Write(outPath, merged);
        return (replaced, kept);
    }

    /// <summary>
    /// Keeps every Museum-owned field (textures, layers, alpha, shadow, liquid, refs, flags,
    /// area, holes, base height) and takes only the refined MCVT heights from PM4.
    /// Normals are written flat-up because the refined field has no authored normal data.
    /// </summary>
    private static LkMcnkData SubstituteTerrain(LkMcnkData museum, float[] heights) => new()
    {
        IndexX = museum.IndexX,
        IndexY = museum.IndexY,
        Flags = museum.Flags,
        AreaId = museum.AreaId,
        NLayers = museum.NLayers,
        HoleMask = museum.HoleMask,
        BaseHeight = museum.BaseHeight,
        Heights = heights,
        Normals = EncodeUpNormals(),
        ShadowMap = museum.ShadowMap,
        AlphaMapData = museum.AlphaMapData,
        AlphaMapSize = museum.AlphaMapSize,
        Layers = museum.Layers,
        DoodadRefs = museum.DoodadRefs,
        WorldModelRefs = museum.WorldModelRefs,
        LiquidData = museum.LiquidData,
        MccvColors = museum.MccvColors,
        MclvLighting = museum.MclvLighting,
        PosX = museum.PosX,
        PosY = museum.PosY,
        PosZ = museum.BaseHeight,
    };

    private static byte[] EncodeUpNormals()
    {
        var normals = new byte[McnrByteCount];
        for (int i = 0; i < McvtFloatCount; i++)
        {
            normals[i * 3] = 0;
            normals[(i * 3) + 1] = 0;
            normals[(i * 3) + 2] = 127;
        }
        return normals;
    }

    private static (int X, int Y) McvtToDense(int index)
    {
        if (index < 81)
            return (index % 9 * 2, index / 9 * 2);
        int inner = index - 81;
        return ((inner % 8 * 2) + 1, (inner / 8 * 2) + 1);
    }

    private static Dictionary<(int X, int Y), string> IndexByTile(
        string directory, string pattern, List<string> warnings)
    {
        var map = new Dictionary<(int, int), string>();
        if (!Directory.Exists(directory))
        {
            warnings.Add($"missing directory: {directory}");
            return map;
        }

        foreach (string path in Directory.EnumerateFiles(directory, pattern))
        {
            if (!TryParseTile(Path.GetFileNameWithoutExtension(path), out int x, out int y))
            {
                warnings.Add($"unparsed tile name: {Path.GetFileName(path)}");
                continue;
            }
            map[(x, y)] = path;
        }
        return map;
    }

    private static bool TryParseTile(string stem, out int x, out int y)
    {
        x = y = 0;
        int last = stem.LastIndexOf('_');
        if (last <= 0) return false;
        int prev = stem.LastIndexOf('_', last - 1);
        if (prev < 0) return false;
        return int.TryParse(stem.AsSpan(prev + 1, last - prev - 1), out x)
            && int.TryParse(stem.AsSpan(last + 1), out y);
    }

    private static int MergeWdt(string museumWdt, string pm4Wdt, string outWdt)
    {
        var m = ReadChunks(File.ReadAllBytes(museumWdt));
        var p = ReadChunks(File.ReadAllBytes(pm4Wdt));
        byte[] mainM = m.TryGetValue("MAIN", out byte[]? a) ? a : [];
        byte[] mainP = p.TryGetValue("MAIN", out byte[]? b) ? b : [];

        var main = new byte[TilesPerAxis * TilesPerAxis * MainEntrySize];
        int union = 0;
        for (int i = 0; i < TilesPerAxis * TilesPerAxis; i++)
        {
            uint fm = i * MainEntrySize + 4 <= mainM.Length
                ? BinaryPrimitives.ReadUInt32LittleEndian(mainM.AsSpan(i * MainEntrySize)) : 0u;
            uint fp = i * MainEntrySize + 4 <= mainP.Length
                ? BinaryPrimitives.ReadUInt32LittleEndian(mainP.AsSpan(i * MainEntrySize)) : 0u;
            uint merged = fm | fp;
            BinaryPrimitives.WriteUInt32LittleEndian(main.AsSpan(i * MainEntrySize), merged);
            if ((merged & 1u) != 0) union++;
        }

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);
        WriteChunk(bw, "MVER", m.TryGetValue("MVER", out byte[]? mver) ? mver : BitConverter.GetBytes(18));
        WriteChunk(bw, "MPHD", m.TryGetValue("MPHD", out byte[]? mphd) ? mphd : new byte[32]);
        WriteChunk(bw, "MAIN", main);
        WriteChunk(bw, "MWMO", m.TryGetValue("MWMO", out byte[]? mwmo) ? mwmo : []);
        WriteChunk(bw, "MODF", m.TryGetValue("MODF", out byte[]? modf) ? modf : []);
        File.WriteAllBytes(outWdt, ms.ToArray());
        return union;
    }

    private static Dictionary<string, byte[]> ReadChunks(byte[] data)
    {
        var chunks = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string magic = Encoding.ASCII.GetString(data, pos, 4).Reverse().Aggregate("", (s, c) => s + c);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4));
            if (size < 0 || pos + 8 + size > data.Length) break;
            chunks[magic] = data.AsSpan(pos + 8, size).ToArray();
            pos += 8 + size;
        }
        return chunks;
    }

    private static void WriteChunk(BinaryWriter bw, string tag, byte[] payload)
    {
        bw.Write(FourCC.FromString(tag).ToFileBytes());
        bw.Write(payload.Length);
        bw.Write(payload);
    }
}
