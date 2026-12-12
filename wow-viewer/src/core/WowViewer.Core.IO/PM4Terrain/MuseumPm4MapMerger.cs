using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.Chunks;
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
    int GhostTilesWritten,
    int GhostTilesWithoutGeometry,
    int Pm4FilesCopied,
    int WdtUnionTiles,
    IReadOnlyList<string> Warnings);

/// <summary>Result of a clean rebuild that takes terrain from the real development ADTs.</summary>
public sealed record CleanDevelopmentMapResult(
    string OutputDirectory,
    int MuseumTiles,
    int DevelopmentTiles,
    int TilesDevelopmentPatched,
    int TilesMuseumOnly,
    int ChunksTerrainReplaced,
    int ChunksKept,
    int GhostTilesWritten,
    int GhostTilesWithoutGeometry,
    int Pm4FilesCopied,
    int WdtTiles,
    IReadOnlyList<string> Warnings,
    WlTerrainPriorManifest WlTerrainPrior);

/// <summary>
/// Merges a Museum map folder with PM4 terrain, using the Museum as the BASE and the PM4 data as
/// the terrain authority.
///
/// The merge is a BYTE-LEVEL patch, not a re-serialisation. The Museum ADT is copied verbatim and
/// only the 145 MCVT floats and 448 MCNR bytes inside each MCNK are overwritten in place. Every
/// other byte — MH2O, MFBO, MCCV, MCLV, MCSE, MCLQ, MCLY/MCAL, MCSH, MCRF, MTEX, MMDX/MMID,
/// MWMO/MWID, MDDF/MODF, MCIN and MHDR offsets — is preserved exactly. A full read/write round-trip
/// through the ADT model drops MH2O/MFBO and can reorder chunks, which is why this does not use it.
///
///   * tiles with a PM4 file  -> Museum terrain refined by the MPRR quadtree, bounded to +/-1.5 yd;
///   * absent ("ghost") tiles -> a boundary-constrained surface built from the portal quads that
///                               neighbouring PM4 files link to them (MSPI/MSPV);
///   * Museum-only tiles      -> copied verbatim.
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
    // MPRR carries no ground Z. The baseline refiner's relief is a per-vertex step at every
    // steep/non-steep leaf boundary, which shows up as a diagonal ridge across the tile. It is not
    // a real improvement, so the terrain is left exactly as the Museum has it and MPRR is used only
    // for classification and liquid, not for height.
    private const float MaxMprrRelief = 0f;
    private const float TileSize = 533.33333f;
    private const float MapOrigin = 17066.666f;
    private const float MaxIdwDistance = 2f * TileSize;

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

        // 1. Copy every Museum file except the WDT (merged below). ADTs are copied with any
        //    trailing zero padding after the last real chunk stripped, because 22 Museum files
        //    carry 16..~400 zero bytes there and a strict chunk walk reads them as bogus chunks.
        foreach (string src in Directory.EnumerateFiles(museumDirectory))
        {
            string name = Path.GetFileName(src);
            if (string.Equals(name, $"{mapName}.wdt", StringComparison.OrdinalIgnoreCase))
                continue;
            if (name.EndsWith(".adt", StringComparison.OrdinalIgnoreCase))
                File.WriteAllBytes(Path.Combine(outputDirectory, name),
                    TrimTrailingZeros(File.ReadAllBytes(src)));
            else
                File.Copy(src, Path.Combine(outputDirectory, name), overwrite: true);
        }

        int museumOnly = 0, pm4Only = 0, refined = 0, replacedChunks = 0, keptChunks = 0;

        // 2. Museum tiles: copy verbatim, or patch MCVT/MCNR with the MPRR-refined field.
        foreach (var ((tileX, tileY), museumPath) in museumTiles)
        {
            string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
            if (!pm4Tiles.TryGetValue((tileX, tileY), out string? pm4Path))
            {
                File.Copy(museumPath, outPath, overwrite: true);
                museumOnly++;
                continue;
            }

            (int replaced, int kept) = RefineTileTerrain(museumPath, pm4Path, outPath, warnings);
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

        // 4. Ghost tiles: patch terrain from the portal quads that neighbouring PM4 files link to.
        var present = pm4Tiles.Keys.ToHashSet();
        (Dictionary<(int X, int Y), List<(float X, float Y, float Z)>> ghostSamples,
         HashSet<(int X, int Y)> referencedAbsent) =
            CollectGhostSamples(pm4SourceDirectory, present, warnings);
        Dictionary<(int X, int Y), float> wlLiquid = LoadWlLiquid(pm4SourceDirectory, out _);
        int ghostWritten = 0;
        foreach (var ((tileX, tileY), samples) in ghostSamples)
        {
            if (samples.Count == 0) continue;
            if (!museumTiles.TryGetValue((tileX, tileY), out string? museumPath))
                continue;
            string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
            wlLiquid.TryGetValue((tileX, tileY), out float wlZ);
            float[,] neighbourField = BuildNeighbourField(museumTiles, tileX, tileY);
            if (WriteGhostTile(museumPath, outPath, tileX, tileY, samples, wlZ, neighbourField, warnings))
                ghostWritten++;
        }
        int ghostWithoutGeometry = referencedAbsent.Count - ghostWritten;

        // 5. Copy the PM4 files so the result is inspectable with PM4s intact.
        int pm4Files = 0;
        foreach (string src in Directory.EnumerateFiles(pm4SourceDirectory, "*.pm4"))
        {
            File.Copy(src, Path.Combine(outputDirectory, Path.GetFileName(src)), overwrite: true);
            pm4Files++;
        }

        // 6. Merge the WDTs (union of tiles, Museum MPHD/MWMO/MODF preserved).
        int unionTiles = 0;
        string museumWdt = Path.Combine(museumDirectory, $"{mapName}.wdt");
        string pm4Wdt = Path.Combine(pm4SourceDirectory, $"{mapName}.wdt");
        if (File.Exists(museumWdt) && File.Exists(pm4Wdt))
            unionTiles = MergeWdt(museumWdt, pm4Wdt, Path.Combine(outputDirectory, $"{mapName}.wdt"));
        else if (File.Exists(museumWdt))
            File.Copy(museumWdt, Path.Combine(outputDirectory, $"{mapName}.wdt"), overwrite: true);

        // 7. Copy the WDL when the Museum has none.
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
            ghostWritten,
            ghostWithoutGeometry,
            pm4Files,
            unionTiles,
            warnings);
    }

    /// <summary>
    /// Clean rebuild: the Museum is the structural base, but terrain comes from the REAL development
    /// ADTs wherever they exist. For every tile with a development root ADT the 145 MCVT floats and
    /// 448 MCNR bytes are overwritten in place with the development heights (converted from the
    /// alpha grouped order to the LK interleaved order and rebased on the Museum's own base height).
    /// Every other byte is preserved. Tiles without a development ADT are copied verbatim; ghost
    /// tiles without a development ADT are rebuilt from PM4 portal links; missing MH2O is filled
    /// from the grounded MPRR liquid height; trailing zero padding is stripped.
    ///
    /// <para>Terrain precedence, highest first (Spec 308 FR-009..FR-011):</para>
    /// <list type="number">
    ///   <item>real development ADT terrain (non-empty file with MCVT);</item>
    ///   <item>ghost-rebuilt terrain from PM4 portal links;</item>
    ///   <item>existing Museum terrain;</item>
    ///   <item><c>WL*</c> prior-only flat plane.</item>
    /// </list>
    /// <para>A tile with any real terrain signal is never marked prior-only. The prior is an input
    /// for the future minimap-based model, not a claim of real terrain, and is recorded in
    /// <c>wl_terrain_prior_manifest.json</c> under the output directory.</para>
    /// </summary>
    public CleanDevelopmentMapResult MergeWithDevelopmentTerrain(
        string museumDirectory,
        string developmentAdtDirectory,
        string pm4SourceDirectory,
        string? wdlPath,
        string outputDirectory,
        string mapName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(museumDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(developmentAdtDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4SourceDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);

        if (Directory.Exists(outputDirectory))
            Directory.Delete(outputDirectory, recursive: true);
        Directory.CreateDirectory(outputDirectory);

        var warnings = new List<string>();
        var museumTiles = IndexByTile(museumDirectory, "*.adt", warnings);
        var developmentTiles = IndexByTile(developmentAdtDirectory, "*.adt", warnings,
            name => !name.Contains("_obj0", StringComparison.OrdinalIgnoreCase)
                 && !name.Contains("_tex0", StringComparison.OrdinalIgnoreCase));
        var pm4Tiles = IndexByTile(pm4SourceDirectory, "*.pm4", warnings);

        // 1. Copy every Museum file except the WDT; trim trailing zero padding from ADTs.
        foreach (string src in Directory.EnumerateFiles(museumDirectory))
        {
            string name = Path.GetFileName(src);
            if (string.Equals(name, $"{mapName}.wdt", StringComparison.OrdinalIgnoreCase))
                continue;
            if (name.EndsWith(".adt", StringComparison.OrdinalIgnoreCase))
                File.WriteAllBytes(Path.Combine(outputDirectory, name),
                    TrimTrailingZeros(File.ReadAllBytes(src)));
            else
                File.Copy(src, Path.Combine(outputDirectory, name), overwrite: true);
        }

        int museumOnly = 0, patched = 0, replacedChunks = 0, keptChunks = 0;
        var realTerrainTiles = new HashSet<(int X, int Y)>();

        // 2. Museum tiles: patch terrain from the development ADT when one exists, else copy verbatim.
        foreach (var ((tileX, tileY), museumPath) in museumTiles)
        {
            string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
            if (!developmentTiles.TryGetValue((tileX, tileY), out string? developmentPath))
            {
                // Write the TRIMMED bytes, not File.Copy: step 1 already trimmed the copy, and a raw
                // copy here would put the trailing zero padding back (the 22 invalid Museum ADTs).
                File.WriteAllBytes(outPath, TrimTrailingZeros(File.ReadAllBytes(museumPath)));
                museumOnly++;
                continue;
            }

            pm4Tiles.TryGetValue((tileX, tileY), out string? pm4Path);
            (int replaced, int kept, bool hadTerrain) = PatchTerrainFromDevelopment(
                museumPath, developmentPath, pm4Path, outPath, warnings);
            replacedChunks += replaced;
            keptChunks += kept;
            patched++;
            if (hadTerrain)
                realTerrainTiles.Add((tileX, tileY));
        }

        // 3. Ghost tiles: only those WITHOUT a development ADT (a real ADT already has terrain).
        var present = pm4Tiles.Keys.ToHashSet();
        (Dictionary<(int X, int Y), List<(float X, float Y, float Z)>> ghostSamples,
         HashSet<(int X, int Y)> referencedAbsent) =
            CollectGhostSamples(pm4SourceDirectory, present, warnings);
        Dictionary<(int X, int Y), float> wlLiquid = LoadWlLiquid(pm4SourceDirectory, out int wlFileCount);
        int ghostWritten = 0;
        var ghostTilesWritten = new HashSet<(int X, int Y)>();
        foreach (var ((tileX, tileY), samples) in ghostSamples)
        {
            if (samples.Count == 0) continue;
            if (developmentTiles.ContainsKey((tileX, tileY))) continue;
            if (!museumTiles.TryGetValue((tileX, tileY), out string? museumPath))
                continue;
            string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
            wlLiquid.TryGetValue((tileX, tileY), out float wlZ);
            float[,] neighbourField = BuildNeighbourField(museumTiles, tileX, tileY);
            if (WriteGhostTile(museumPath, outPath, tileX, tileY, samples, wlZ, neighbourField, warnings))
            {
                ghostWritten++;
                ghostTilesWritten.Add((tileX, tileY));
            }
        }
        int ghostWithoutGeometry = referencedAbsent.Count - ghostWritten;

        // 3b. WL* terrain prior (FR-009..FR-011). Precedence, highest first:
        //     real development terrain > ghost-rebuilt terrain > existing Museum terrain > WL* prior.
        //     A tile with any real terrain signal is never prior-only.
        WlTerrainPriorManifest wlPrior = ApplyWlTerrainPriors(
            wlLiquid, wlFileCount, realTerrainTiles, ghostTilesWritten, museumTiles,
            developmentTiles, outputDirectory, warnings);

        // 4. Copy the PM4 files so the result is inspectable with PM4s intact.
        int pm4Files = 0;
        foreach (string src in Directory.EnumerateFiles(pm4SourceDirectory, "*.pm4"))
        {
            File.Copy(src, Path.Combine(outputDirectory, Path.GetFileName(src)), overwrite: true);
            pm4Files++;
        }

        // 5. WDT: the Museum WDT already marks the 1,496 development tiles.
        int wdtTiles = 0;
        string museumWdt = Path.Combine(museumDirectory, $"{mapName}.wdt");
        if (File.Exists(museumWdt))
        {
            File.Copy(museumWdt, Path.Combine(outputDirectory, $"{mapName}.wdt"), overwrite: true);
            wdtTiles = CountWdtTiles(museumWdt);
        }

        // 6. WDL: keep the Museum's, or copy the supplied development WDL when the Museum has none.
        string museumWdl = Path.Combine(museumDirectory, $"{mapName}.wdl");
        if (!File.Exists(museumWdl) && !string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
            File.Copy(wdlPath, Path.Combine(outputDirectory, $"{mapName}.wdl"), overwrite: true);

        return new CleanDevelopmentMapResult(
            outputDirectory,
            museumTiles.Count,
            developmentTiles.Count,
            patched,
            museumOnly,
            replacedChunks,
            keptChunks,
            ghostWritten,
            ghostWithoutGeometry,
            pm4Files,
            wdtTiles,
            warnings,
            wlPrior);
    }

    /// <summary>
    /// Replaces only MCVT/MCNR in the Museum ADT with the development ADT's absolute heights.
    /// The development alpha MCVT is grouped (81 outer then 64 inner) and absolute; the Museum LK
    /// MCVT is interleaved and relative to the MCNK base height. Every other byte is preserved.
    /// </summary>
    private static (int Replaced, int Kept, bool HadTerrain) PatchTerrainFromDevelopment(
        string museumPath, string developmentPath, string? pm4Path, string outPath, List<string> warnings)
    {
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(museumPath));
        int mcin = FindChunkData(adt, "MCIN");
        if (mcin < 0)
        {
            warnings.Add($"{Path.GetFileName(museumPath)}: no MCIN, copied verbatim");
            File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
            return (0, 0, false);
        }

        Dictionary<(int X, int Y), float[]> developmentHeights = ReadDevelopmentAdtHeights(developmentPath);
        if (developmentHeights.Count == 0)
        {
            warnings.Add($"{Path.GetFileName(developmentPath)}: no MCVT, Museum terrain kept");
            File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
            return (0, 0, false);
        }

        int replaced = 0, kept = 0;
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) { kept++; continue; }
            int cx = ReadI32(adt, mcnk + 8 + 0x04);
            int cy = ReadI32(adt, mcnk + 8 + 0x08);
            int ofsHeight = ReadI32(adt, mcnk + 8 + 0x14);
            int ofsNormal = ReadI32(adt, mcnk + 8 + 0x18);
            float baseHeight = ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0 || (uint)cx >= 16u || (uint)cy >= 16u) { kept++; continue; }
            if (!developmentHeights.TryGetValue((cx, cy), out float[]? development)) { kept++; continue; }

            int mcvt = mcnk + ofsHeight;
            var heights = new float[McvtFloatCount];
            bool changed = false;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                float relative = development[v] - baseHeight;
                heights[v] = relative;
                if (Math.Abs(relative - ReadF32(adt, mcvt + 8 + (v * 4))) > 1e-4f)
                    changed = true;
            }

            if (changed)
            {
                WriteTerrain(adt, mcnk, ofsHeight, ofsNormal, heights);
                replaced++;
            }
            else
            {
                kept++;
            }
        }

        // Fill a missing MH2O from the grounded MPRR liquid height when the tile has liquid leaves.
        if (FindChunkData(adt, "MH2O") < 0 && !string.IsNullOrWhiteSpace(pm4Path) && File.Exists(pm4Path))
        {
            byte[]? mh2o = BuildMh2oFromMprr(pm4Path);
            if (mh2o is not null)
                adt = AppendMh2o(adt, mh2o);
        }

        File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
        return (replaced, kept, true);
    }

    /// <summary>
    /// Reads a development root ADT's 145 MCVT heights per chunk as ABSOLUTE yards.
    ///
    /// The development root ADT uses reversed fourCC tags (<c>TVCM</c> for MCVT) but its MCVT is
    /// the SAME interleaved order as LK and is stored RELATIVE to the MCNK base height at
    /// <c>+0x70</c>. It is not the grouped/absolute alpha layout: measured on tile 0_0,
    /// <c>raw + base</c> equals the Museum's absolute height exactly, while a grouped reorder
    /// scrambles it. So: read the 145 floats in place, add the chunk's own base height, no reorder.
    /// </summary>
    private static Dictionary<(int X, int Y), float[]> ReadDevelopmentAdtHeights(string path)
    {
        byte[] d = File.ReadAllBytes(path);
        var result = new Dictionary<(int X, int Y), float[]>();
        int pos = 0;
        while (pos + 8 <= d.Length)
        {
            string tag = Encoding.ASCII.GetString(d, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > d.Length) break;

            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int off = pos + 8;
                int cx = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(off + 0x04, 4));
                int cy = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(off + 0x08, 4));
                float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(d.AsSpan(off + 0x70, 4));
                // Use the MCNK header's own MCVT offset, not a subchunk walk: the walk desyncs on
                // chunks whose MCNR size field is short of its padded region.
                int ofsHeight = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(off + 0x14, 4));
                // ofsHeight is relative to the MCNK PAYLOAD and already points at the MCVT data
                // (payload + 136 on both the development and Museum files), so no +8 here.
                if (ofsHeight > 0 && off + ofsHeight + (McvtFloatCount * 4) <= off + size)
                {
                    var heights = new float[McvtFloatCount];
                    for (int v = 0; v < McvtFloatCount; v++)
                        heights[v] = BinaryPrimitives.ReadSingleLittleEndian(
                            d.AsSpan(off + ofsHeight + (v * 4), 4)) + baseHeight;
                    result[(cx, cy)] = heights;
                }
            }

            pos += 8 + size;
        }
        return result;
    }

    /// <summary>
    /// Builds a <c>257x257</c> absolute-Z lattice from a development root ADT's 256 MCNK chunks
    /// (Spec 307 T021). Same-parity nodes are the authentic MCVT vertices; mixed-parity nodes are
    /// linearly averaged along their owning outer edge so the lattice has no zero holes. The
    /// <see cref="DonorSamplingKernel.AdtTriangles"/> kernel never reads the mixed-parity nodes.
    /// </summary>
    public static float[,] ReadDevelopmentAdtHeight257(string path)
    {
        Dictionary<(int X, int Y), float[]> heights = ReadDevelopmentAdtHeights(path);
        var dense = new float[DenseSize, DenseSize];
        foreach (var ((cx, cy), chunkHeights) in heights)
        {
            if ((uint)cx >= 16u || (uint)cy >= 16u) continue;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
                dense[(cy * 16) + ly, (cx * 16) + lx] = chunkHeights[v];
            }
        }

        for (int y = 0; y < DenseSize; y += 2)
            for (int x = 1; x < DenseSize; x += 2)
                dense[y, x] = 0.5f * (dense[y, x - 1] + dense[y, x + 1]);
        for (int y = 1; y < DenseSize; y += 2)
            for (int x = 0; x < DenseSize; x += 2)
                dense[y, x] = 0.5f * (dense[y - 1, x] + dense[y + 1, x]);

        return dense;
    }

    /// <summary>
    /// Patches only MCVT/MCNR in a development root ADT from a donor <c>257x257</c> lattice
    /// (Spec 307 T021). The donor lattice is sampled into the source tile's 145 MCVT positions per
    /// chunk via <see cref="DonorHeight257Sampler.SampleTile"/>; each chunk keeps its own MCNK base
    /// height, so the header and every non-mesh byte stay identical. Trailing zero padding is
    /// trimmed. Development root ADTs carry no MCIN, so the MCNK chunks are walked directly.
    /// </summary>
    public static (int Replaced, int Kept) PatchTileTerrainFromHeight257(
        string sourceAdtPath, float[,] donorHeight257, string outPath, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(warnings);
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(sourceAdtPath));

        var chunks = new List<(int Mcnk, int Cx, int Cy, int OfsHeight, int OfsNormal, float BaseHeight)>();
        int pos = 0;
        while (pos + 8 <= adt.Length)
        {
            string tag = Encoding.ASCII.GetString(adt, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > adt.Length) break;
            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int off = pos + 8;
                int cx = ReadI32(adt, off + 0x04);
                int cy = ReadI32(adt, off + 0x08);
                int ofsHeight = ReadI32(adt, off + 0x14);
                int ofsNormal = ReadI32(adt, off + 0x18);
                float baseHeight = ReadF32(adt, off + 0x70);
                if (ofsHeight > 0 && (uint)cx < 16u && (uint)cy < 16u)
                    chunks.Add((pos, cx, cy, ofsHeight, ofsNormal, baseHeight));
            }
            pos += 8 + size;
        }

        if (chunks.Count == 0)
        {
            warnings.Add($"{Path.GetFileName(sourceAdtPath)}: no MCNK chunks, copied verbatim");
            File.WriteAllBytes(outPath, adt);
            return (0, 0);
        }

        // Preserve each chunk's own base height so the MCNK header stays byte-identical; the sampler
        // then writes donorAbsolute - sourceBase into MCVT.
        var baseHeights = new float[DonorHeight257Sampler.ChunkCount];
        foreach (var c in chunks)
            baseHeights[(c.Cy * 16) + c.Cx] = c.BaseHeight;

        DonorSampledTile sampled = DonorHeight257Sampler.SampleTile(
            donorHeight257, existingChunkBaseHeights: baseHeights);

        // Normals come from the continuous dense lattice so adjacent chunks agree at their shared
        // edge (the per-chunk EncodeNormals one-sided border difference is what drew the grid lines).
        byte[][] tileNormals = EncodeTileNormals(donorHeight257);

        int replaced = 0, kept = 0;
        foreach (var c in chunks)
        {
            DonorSampledChunk chunk = sampled.Chunks[(c.Cy * 16) + c.Cx];
            int mcvt = c.Mcnk + c.OfsHeight;
            bool changed = false;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                if (Math.Abs(chunk.RelativeHeights[v] - ReadF32(adt, mcvt + 8 + (v * 4))) > 1e-4f)
                {
                    changed = true;
                    break;
                }
            }

            if (changed)
            {
                WriteTerrain(adt, c.Mcnk, c.OfsHeight, c.OfsNormal, chunk.RelativeHeights,
                    tileNormals[(c.Cy * 16) + c.Cx]);
                replaced++;
            }
            else
            {
                kept++;
            }
        }

        File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
        return (replaced, kept);
    }

    /// <summary>
    /// Epic 311 T047 mixed-signal base: transplants TERRAIN ONLY from a donor (Museum) ADT into a
    /// target frame, per MCNK, byte-level and in place. For every (cx,cy) MCNK the donor carries,
    /// the target's MCVT floats (145), MCNR bytes (448) and MCNK BaseHeight (header 0x70) are
    /// overwritten with the donor's values, so the absolute terrain surface becomes the donor's
    /// exactly. Nothing else changes: objects, textures, MCCV, liquid, MCNK flags, area ids, hole
    /// masks and every structural byte of the target frame are preserved, and no donor byte outside
    /// those three per-chunk fields is ever copied (operator rule: Museum is a detail reference,
    /// never a source of objects/textures/MCCV/liquid). Returns the number of chunks transplanted.
    /// </summary>
    public static int TransplantTerrainOnly(
        string donorAdtPath, string targetPath, string outPath, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(warnings);
        byte[] donor = File.ReadAllBytes(donorAdtPath);
        byte[] target = File.ReadAllBytes(targetPath);

        // Donor terrain per chunk index: 145 relative heights, 448 raw MCNR bytes, base height.
        // Chunk INDEX comes from MCIN when present, else from file order. NEVER from the MCNK
        // header's IndexX/IndexY: some Museum 3.3.5-dev tiles declare only 16 distinct (cx,cy)
        // pairs across 256 MCNKs (IndexY is always 0 there), so header indexing scrambles the
        // grid and transplants flat or misplaced terrain (observed on 40_42/41_43/42_43/39_40).
        var terrain = new Dictionary<int, (float[] Heights, byte[] Normals, float BaseHeight)>();
        IReadOnlyList<int> donorChunks = CollectMcnkPositions(donor);
        for (int index = 0; index < donorChunks.Count; index++)
        {
            // MCNK header fields are read from the header (pos + 8); the header's subchunk
            // offsets are relative to the MCNK CHUNK START (pos), so a subchunk payload lives
            // at pos + ofs + 8 (its own 8-byte FourCC/size header included in the offset
            // target). Verified 2026-12-11: 'TVCM' sits at mcnk+ofsMcvt in both the alpha
            // originals, the Museum files and LkAdtWriter output.
            int pos = donorChunks[index];
            int off = pos + 8;
            int size = BinaryPrimitives.ReadInt32LittleEndian(donor.AsSpan(pos + 4, 4));
            int ofsHeight = ReadI32(donor, off + 0x14);
            int ofsNormal = ReadI32(donor, off + 0x18);
            float baseHeight = ReadF32(donor, off + 0x70);
            if (ofsHeight > 0 && ofsNormal > 0
                && ofsHeight + 8 + (McvtFloatCount * 4) <= size
                && ofsNormal + 8 + McnrByteCount <= size)
            {
                var heights = new float[McvtFloatCount];
                for (int v = 0; v < McvtFloatCount; v++)
                    heights[v] = ReadF32(donor, pos + ofsHeight + 8 + (v * 4));
                var normals = new byte[McnrByteCount];
                Array.Copy(donor, pos + ofsNormal + 8, normals, 0, McnrByteCount);
                terrain[index] = (heights, normals, baseHeight);
            }
        }

        if (terrain.Count == 0)
        {
            warnings.Add($"{Path.GetFileName(donorAdtPath)}: no readable donor MCNK terrain; nothing transplanted");
            File.WriteAllBytes(outPath, target);
            return 0;
        }

        IReadOnlyList<int> targetChunks = CollectMcnkPositions(target);
        int transplanted = 0;
        for (int index = 0; index < targetChunks.Count; index++)
        {
            if (!terrain.TryGetValue(index, out (float[] Heights, byte[] Normals, float BaseHeight) chunk))
                continue;
            int pos = targetChunks[index];
            int off = pos + 8;
            int size = BinaryPrimitives.ReadInt32LittleEndian(target.AsSpan(pos + 4, 4));
            int ofsHeight = ReadI32(target, off + 0x14);
            int ofsNormal = ReadI32(target, off + 0x18);
            if (ofsHeight > 0 && ofsNormal > 0
                && ofsHeight + 8 + (McvtFloatCount * 4) <= size
                && ofsNormal + 8 + McnrByteCount <= size)
            {
                BinaryPrimitives.WriteSingleLittleEndian(target.AsSpan(off + 0x70), chunk.BaseHeight);
                for (int v = 0; v < McvtFloatCount; v++)
                    BinaryPrimitives.WriteSingleLittleEndian(
                        target.AsSpan(pos + ofsHeight + 8 + (v * 4)), chunk.Heights[v]);
                Array.Copy(chunk.Normals, 0, target, pos + ofsNormal + 8, McnrByteCount);
                transplanted++;
            }
        }

        File.WriteAllBytes(outPath, target);
        return transplanted;
    }

    /// <summary>
    /// MCNK chunk positions keyed by chunk index (row-major cy*16+cx). MCIN is the authority when
    /// it lists 256 real chunks; otherwise file order is used (LK writer output and the Museum
    /// files store MCNKs in index order). Header IndexX/IndexY are never trusted for indexing.
    /// </summary>
    private static IReadOnlyList<int> CollectMcnkPositions(byte[] data)
    {
        var sequential = new List<int>();
        int? mcinData = null;
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length)
                break;
            if (tag is "MCIN" or "NICM" && size >= 256 * 16)
                mcinData = pos + 8;
            else if (tag is "MCNK" or "KNCM" && size >= 0x80)
                sequential.Add(pos);
            pos = AdvanceChunkPosition(data, pos, size);
        }

        if (mcinData is int mcin)
        {
            var byMcin = new List<int>(256);
            bool allValid = true;
            for (int i = 0; i < 256; i++)
            {
                int offset = ReadI32(data, mcin + (i * 16));
                if (offset <= 0 || offset + 8 > data.Length || !sequential.Contains(offset - 8))
                {
                    allValid = false;
                    break;
                }
                byMcin.Add(offset - 8);
            }

            if (allValid)
                return byMcin;
        }

        return sequential;
    }

    /// <summary>
    /// Next top-level chunk position after a chunk of <paramref name="size"/> bytes. Real ADT
    /// corpora contain odd-sized top-level chunks (the Museum 3.3.5-dev files and the alpha
    /// originals both do — e.g. an XDMM of 1,303 bytes), so the walk must recover when the next
    /// position does not look like a chunk header: try +1..+3 padding bytes before giving up.
    /// Without this the walk desyncs, later "MCNK" matches are false, and the transplant writes
    /// garbage terrain (observed: 4 Museum tiles transplanted flat).
    /// </summary>
    private static int AdvanceChunkPosition(byte[] data, int chunkStart, int size)
    {
        int next = chunkStart + 8 + size;
        if (next <= chunkStart || next > data.Length)
            return int.MaxValue; // terminate the walk
        if (LooksLikeChunkHeader(data, next))
            return next;
        for (int pad = 1; pad <= 3; pad++)
        {
            if (next + pad <= data.Length && LooksLikeChunkHeader(data, next + pad))
                return next + pad;
        }
        return next; // best effort: keep the strict position
    }

    private static bool LooksLikeChunkHeader(byte[] data, int offset)
    {
        if (offset < 0 || offset + 8 > data.Length)
            return false;
        for (int i = 0; i < 4; i++)
        {
            byte value = data[offset + i];
            bool isUppercase = value >= (byte)'A' && value <= (byte)'Z';
            bool isDigit = value >= (byte)'0' && value <= (byte)'9';
            if (!isUppercase && !isDigit && value != (byte)'_')
                return false;
        }
        return offset + 8 + BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset + 4, 4)) <= data.Length;
    }

    /// <summary>Counts the non-zero MAIN entries in a WDT (the tiles the map declares).</summary>
    private static int CountWdtTiles(string wdtPath)
    {
        byte[] d = File.ReadAllBytes(wdtPath);
        int pos = 0;
        while (pos + 8 <= d.Length)
        {
            string tag = Encoding.ASCII.GetString(d, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > d.Length) break;
            if (tag is "MAIN" or "NIAM")
            {
                int count = 0;
                int data = pos + 8;
                for (int i = 0; i < 64 * 64 && data + (i * 8) + 4 <= pos + 8 + size; i++)
                {
                    if (BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(data + (i * 8), 4)) > 0)
                        count++;
                }
                return count;
            }
            pos += 8 + size;
        }
        return 0;
    }

    private static (int Replaced, int Kept) RefineTileTerrain(
        string museumPath, string pm4Path, string outPath, List<string> warnings)
    {
        // Trim first: any trailing zero padding must be gone before MH2O is appended after it.
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(museumPath));
        int mcin = FindChunkData(adt, "MCIN");
        if (mcin < 0)
        {
            warnings.Add($"{Path.GetFileName(museumPath)}: no MCIN, copied verbatim");
            File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
            return (0, 0);
        }

        float[,] coarse = BuildCoarseField(adt, mcin);
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
        float[,] refinedField = new MprrHeightRefiner(coarse, grid).Refine();

        int replaced = 0, kept = 0;
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) { kept++; continue; }
            int cx = ReadI32(adt, mcnk + 8 + 0x04);
            int cy = ReadI32(adt, mcnk + 8 + 0x08);
            int ofsHeight = ReadI32(adt, mcnk + 8 + 0x14);
            int ofsNormal = ReadI32(adt, mcnk + 8 + 0x18);
            float baseHeight = ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0 || (uint)cx >= 16u || (uint)cy >= 16u) { kept++; continue; }

            // Base on the Museum's own MCVT, not the coarse field: the output is then provably the
            // Museum terrain plus at most MaxMprrRelief, even if the coarse field has holes.
            int mcvt = mcnk + ofsHeight;
            var heights = new float[McvtFloatCount];
            bool changed = false;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                float museumRelative = ReadF32(adt, mcvt + 8 + (v * 4));
                float absolute = baseHeight + museumRelative;
                (int dx, int dy) = McvtToDense(v);
                int rx = Math.Min(MprrSize - 2, dx * 2);
                int ry = Math.Min(MprrSize - 2, dy * 2);
                float refinedZ = (refinedField[ry, rx] + refinedField[ry, rx + 1]
                    + refinedField[ry + 1, rx] + refinedField[ry + 1, rx + 1]) * 0.25f;
                float delta = Math.Clamp(refinedZ - absolute, -MaxMprrRelief, MaxMprrRelief);
                if (delta != 0f) changed = true;
                heights[v] = museumRelative + delta;
            }

            if (changed)
            {
                WriteTerrain(adt, mcnk, ofsHeight, ofsNormal, heights);
                replaced++;
            }
            else
            {
                kept++;
            }
        }

        // Fill missing MH2O from the MPRR liquid leaves. The MPRR liquid height is grounded
        // (98.7% within 0.25 yd of MH2O), so a tile with liquid leaves and no MH2O can get one.
        if (FindChunkData(adt, "MH2O") < 0)
        {
            byte[]? mh2o = BuildMh2oFromMprr(pm4Path);
            if (mh2o is not null)
                adt = AppendMh2o(adt, mh2o);
        }

        File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
        return (replaced, kept);
    }

    /// <summary>
    /// Builds an MH2O payload from the MPRR liquid leaves: one flat full-chunk layer per chunk that
    /// carries liquid, at the mean leaf height. Returns null when the tile has no liquid leaves.
    /// </summary>
    private static byte[]? BuildMh2oFromMprr(string pm4Path)
    {
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        var chunkHeights = new Dictionary<(int X, int Y), List<float>>();
        foreach (MprrBlock16 block in blocks)
        {
            if (!block.IsLeaf || (block.HighFlags & 0x08) == 0) continue;
            short raw = block.LiquidHeightQuarterYards;
            if (raw == -1) continue;
            int cx = block.MinX / 32, cy = block.MinY / 32;
            if ((uint)cx >= 16u || (uint)cy >= 16u) continue;
            if (!chunkHeights.TryGetValue((cx, cy), out List<float>? list))
                chunkHeights[(cx, cy)] = list = [];
            list.Add(raw / 4f);
        }
        if (chunkHeights.Count == 0) return null;

        var headers = new byte[TileCount * 12];
        using var ms = new MemoryStream();
        ms.Write(headers);
        foreach (var ((cx, cy), heights) in chunkHeights)
        {
            float z = heights.Average();
            int index = (cy * 16) + cx;
            int ofsData = (int)ms.Position;
            var info = new byte[24];
            BinaryPrimitives.WriteUInt16LittleEndian(info.AsSpan(0), 14); // HeightDepth
            BinaryPrimitives.WriteUInt16LittleEndian(info.AsSpan(2), 0);  // flat heightLevel
            BinaryPrimitives.WriteSingleLittleEndian(info.AsSpan(4), z);
            BinaryPrimitives.WriteSingleLittleEndian(info.AsSpan(8), z);
            BinaryPrimitives.WriteSingleLittleEndian(info.AsSpan(12), z);
            info[16] = 0; info[17] = 0; info[18] = 8; info[19] = 8;
            BinaryPrimitives.WriteUInt32LittleEndian(info.AsSpan(20), 0);
            ms.Write(info);

            BinaryPrimitives.WriteUInt32LittleEndian(headers.AsSpan(index * 12), (uint)ofsData);
            BinaryPrimitives.WriteUInt32LittleEndian(headers.AsSpan((index * 12) + 4), 1);
            BinaryPrimitives.WriteUInt32LittleEndian(headers.AsSpan((index * 12) + 8), 0);
        }

        byte[] payload = ms.ToArray();
        Array.Copy(headers, 0, payload, 0, headers.Length);
        return payload;
    }

    /// <summary>Appends an MH2O chunk and points MHDR.ofsMH2O at it.</summary>
    private static byte[] AppendMh2o(byte[] adt, byte[] payload)
    {
        int mhdr = FindChunkData(adt, "MHDR");
        if (mhdr < 0) return adt;

        byte[] tag = FourCC.FromString("MH2O").ToFileBytes();
        var result = new byte[adt.Length + 8 + payload.Length];
        Array.Copy(adt, result, adt.Length);
        int start = adt.Length;
        Array.Copy(tag, 0, result, start, 4);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(start + 4), payload.Length);
        Array.Copy(payload, 0, result, start + 8, payload.Length);

        // MHDR.ofsMH2O is at dataStart + 40, relative to the MHDR data start.
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(mhdr + 40), start - mhdr);
        return result;
    }

    /// <summary>
    /// Epic 311 E-05: fills a missing MH2O from PM4 MPRR liquid leaves using the same byte-level
    /// helpers as the existing merge path. No terrain byte is touched; when the ADT already has
    /// MH2O the source is copied verbatim and false is returned.
    /// </summary>
    public static bool FillMissingMh2oFromPm4(
        string sourceAdtPath, string pm4Path, string outPath, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(warnings);
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(sourceAdtPath));
        if (FindChunkData(adt, "MH2O") >= 0)
        {
            warnings.Add($"{Path.GetFileName(sourceAdtPath)}: MH2O already present, copied verbatim");
            File.WriteAllBytes(outPath, adt);
            return false;
        }

        byte[]? mh2o = BuildMh2oFromMprr(pm4Path);
        if (mh2o is null)
        {
            warnings.Add($"{Path.GetFileName(pm4Path)}: no grounded MPRR liquid, MH2O not filled");
            File.WriteAllBytes(outPath, adt);
            return false;
        }

        adt = AppendMh2o(adt, mh2o);
        File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
        return true;
    }

    private static bool WriteGhostTile(
        string museumPath, string outPath, int tileX, int tileY,
        List<(float X, float Y, float Z)> samples, float wlLiquidZ,
        float[,] neighbourField, List<string> warnings)
    {
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(museumPath));
        int mcin = FindChunkData(adt, "MCIN");
        if (mcin < 0)
        {
            warnings.Add($"ghost {tileX}_{tileY}: no MCIN");
            return false;
        }

        float[,] field = BuildIdwField(samples, tileX, tileY);
        Dictionary<(int X, int Y), float> liquid = ReadMh2oLayers(adt);
        int replaced = 0;
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) continue;
            int cx = ReadI32(adt, mcnk + 8 + 0x04);
            int cy = ReadI32(adt, mcnk + 8 + 0x08);
            int ofsHeight = ReadI32(adt, mcnk + 8 + 0x14);
            int ofsNormal = ReadI32(adt, mcnk + 8 + 0x18);
            float baseHeight = ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0 || (uint)cx >= 16u || (uint)cy >= 16u) continue;

            // Priority: the four neighbours' shared edges (Coons patch) give a seamless surface;
            // then the tile's own MH2O liquid surface (terrain sits within ~2.7 yd of it); then a
            // WL* body; then the portal IDW.
            float liquidAnchor = liquid.TryGetValue((cx, cy), out float liquidZ)
                ? liquidZ - 0.5f
                : (wlLiquidZ != 0f ? wlLiquidZ - 0.5f : float.NaN);

            int mcvt = mcnk + ofsHeight;
            var heights = new float[McvtFloatCount];
            bool changed = false;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                (int dx, int dy) = McvtToDense(v);
                int gx = (cx * 16) + dx;
                int gy = (cy * 16) + dy;
                float target = neighbourField[gy, gx];
                if (float.IsNaN(target))
                    target = float.IsNaN(liquidAnchor) ? field[gy, gx] : liquidAnchor;
                heights[v] = target - baseHeight;
                if (Math.Abs(heights[v] - ReadF32(adt, mcvt + 8 + (v * 4))) > 1e-4f)
                    changed = true;
            }
            if (changed)
            {
                WriteTerrain(adt, mcnk, ofsHeight, ofsNormal, heights);
                replaced++;
            }
        }

        if (replaced == 0) return false;
        File.WriteAllBytes(outPath, TrimTrailingZeros(adt));
        return true;
    }

    private enum Edge { Row0, Row256, Col0, Col256 }

    /// <summary>
    /// Builds a 257x257 field for a ghost tile from its four neighbours' shared edges. Boundaries
    /// are copied exactly from the neighbour so the tile is seamless; the interior is a weighted
    /// blend of the available edges. NaN where no neighbour supplies a value.
    /// </summary>
    internal static float[,] BuildNeighbourField(
        Dictionary<(int X, int Y), string> museumTiles, int tileX, int tileY)
    {
        var field = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                field[y, x] = float.NaN;

        // Ghost row 0 = north neighbour (tileY-1) row 256; row 256 = south (tileY+1) row 0;
        // col 0 = west (tileX-1) col 256; col 256 = east (tileX+1) col 0.
        float[]? north = EdgeOf(museumTiles, tileX, tileY - 1, Edge.Row256);
        float[]? south = EdgeOf(museumTiles, tileX, tileY + 1, Edge.Row0);
        float[]? west = EdgeOf(museumTiles, tileX - 1, tileY, Edge.Col256);
        float[]? east = EdgeOf(museumTiles, tileX + 1, tileY, Edge.Col0);

        if (north is not null) for (int x = 0; x < DenseSize; x++) field[0, x] = north[x];
        if (south is not null) for (int x = 0; x < DenseSize; x++) field[256, x] = south[x];
        if (west is not null) for (int y = 0; y < DenseSize; y++) field[y, 0] = west[y];
        if (east is not null) for (int y = 0; y < DenseSize; y++) field[y, 256] = east[y];

        for (int y = 1; y < DenseSize - 1; y++)
        {
            float v = y / 256f;
            for (int x = 1; x < DenseSize - 1; x++)
            {
                float u = x / 256f;
                float sum = 0f, wsum = 0f;
                if (north is not null) { sum += (1f - v) * north[x]; wsum += 1f - v; }
                if (south is not null) { sum += v * south[x]; wsum += v; }
                if (west is not null) { sum += (1f - u) * west[y]; wsum += 1f - u; }
                if (east is not null) { sum += u * east[y]; wsum += u; }
                field[y, x] = wsum > 0f ? sum / wsum : float.NaN;
            }
        }
        return field;
    }

    private static float[]? EdgeOf(
        Dictionary<(int X, int Y), string> museumTiles, int tileX, int tileY, Edge edge)
    {
        if (!museumTiles.TryGetValue((tileX, tileY), out string? path)) return null;
        byte[] adt = File.ReadAllBytes(path);
        int mcin = FindChunkData(adt, "MCIN");
        if (mcin < 0) return null;
        // NaN-initialised vertex field: unwritten (missing-chunk) cells must be UNKNOWN, never 0.
        // BuildCoarseField keeps zero-init because the MPRR refinement path treats 0 as a real value.
        float[,] coarse = BuildCoarseField(adt, mcin, nanUnwritten: true);
        var values = new float[DenseSize];
        for (int i = 0; i < DenseSize; i++)
        {
            values[i] = edge switch
            {
                Edge.Row0 => coarse[0, i],
                Edge.Row256 => coarse[256, i],
                Edge.Col0 => coarse[i, 0],
                Edge.Col256 => coarse[i, 256],
                _ => float.NaN,
            };
        }

        // MCVT vertices exist only at even/even (outer) and odd/odd (inner) dense cells, so the
        // mixed-parity edge samples (odd x on row edges, odd y on column edges) were never written.
        // Reading them raw yielded the array default and the Coons blend then wrote exact 0 into
        // every inner-layer MCVT vertex of the ghost tile (the "spike terrain" defect, 2026-12-12).
        FillMixedParityEdgeSamples(values);
        return values;
    }

    /// <summary>Fills odd-index edge samples with the average of their even-index neighbours.</summary>
    private static void FillMixedParityEdgeSamples(float[] values)
    {
        for (int i = 1; i < DenseSize - 1; i += 2)
        {
            if (!float.IsNaN(values[i])) continue;
            float a = values[i - 1], b = values[i + 1];
            values[i] = (a, b) switch
            {
                (float.NaN, float.NaN) => float.NaN,
                (float.NaN, _) => b,
                (_, float.NaN) => a,
                _ => (a + b) * 0.5f,
            };
        }
    }

    /// <summary>Reads each chunk's MH2O liquid surface height (flat heightLevel).</summary>
    private static Dictionary<(int X, int Y), float> ReadMh2oLayers(byte[] adt)
    {
        var result = new Dictionary<(int, int), float>();
        int mh2o = FindChunkData(adt, "MH2O");
        if (mh2o < 0) return result;
        int size = ReadI32(adt, mh2o - 4);
        for (int i = 0; i < TileCount; i++)
        {
            int h = mh2o + (i * 12);
            if (h + 12 > mh2o + size) break;
            int ofsData = ReadI32(adt, h);
            int layerCount = ReadI32(adt, h + 4);
            if (ofsData == 0 || layerCount == 0) continue;
            int info = mh2o + ofsData;
            if (info + 24 > mh2o + size) continue;
            float heightLevel = ReadF32(adt, info + 4);
            result[(i % 16, i / 16)] = heightLevel;
        }
        return result;
    }

    /// <summary>
    /// Mean WL* liquid plane Z per tile, from the map folder's WLW/WLM/WLL files.
    ///
    /// Each 360-byte block is one body of 16 vertices. The block's plane is the mean Z of its
    /// in-world vertices (|x|,|y| < 20000), and the block is assigned to the tile of its centroid.
    /// This matches <c>data-harvester/scripts/wl_terrain_prior_probe.py</c>, so the builder and the
    /// probe report the same 76 tiles / 15 prior-only tiles.
    /// </summary>
    private static Dictionary<(int X, int Y), float> LoadWlLiquid(string mapDirectory, out int fileCount)
    {
        var planes = new Dictionary<(int, int), List<float>>();
        fileCount = 0;
        foreach (string path in Directory.EnumerateFiles(mapDirectory))
        {
            string ext = Path.GetExtension(path).ToLowerInvariant();
            if (ext is not (".wlw" or ".wlm" or ".wll")) continue;
            fileCount++;
            byte[] d = File.ReadAllBytes(path);
            if (d.Length < 16) continue;
            int blockCount = ReadI32(d, 12);
            for (int b = 0; b < blockCount; b++)
            {
                int baseOffset = 16 + (b * 360);
                if (baseOffset + 360 > d.Length) break;

                double xSum = 0, ySum = 0, zSum = 0;
                int zCount = 0;
                for (int v = 0; v < 16; v++)
                {
                    float x = ReadF32(d, baseOffset + (v * 12));
                    float y = ReadF32(d, baseOffset + (v * 12) + 4);
                    float z = ReadF32(d, baseOffset + (v * 12) + 8);
                    xSum += x;
                    ySum += y;
                    if (Math.Abs(x) < 20000f && Math.Abs(y) < 20000f)
                    {
                        zSum += z;
                        zCount++;
                    }
                }
                if (zCount == 0) continue;

                float cx = (float)(xSum / 16.0);
                float cy = (float)(ySum / 16.0);
                int tx = (int)MathF.Floor((MapOrigin - cy) / TileSize);
                int ty = (int)MathF.Floor((MapOrigin - cx) / TileSize);
                if ((uint)tx >= 64u || (uint)ty >= 64u) continue;

                if (!planes.TryGetValue((tx, ty), out List<float>? list))
                    planes[(tx, ty)] = list = [];
                list.Add((float)(zSum / zCount));
            }
        }

        var result = new Dictionary<(int, int), float>();
        foreach (var (key, list) in planes)
            result[key] = list.Average();
        return result;
    }

    /// <summary>
    /// Records every tile with a <c>WL*</c> body and writes the flat prior where the tile has no real
    /// terrain signal. Precedence, highest first: real development terrain > ghost-rebuilt terrain
    /// > existing Museum terrain > <c>WL*</c> prior-only. A tile with any real terrain signal is
    /// never prior-only. The manifest is written under the output directory.
    /// </summary>
    private static WlTerrainPriorManifest ApplyWlTerrainPriors(
        Dictionary<(int X, int Y), float> wlPlanes,
        int wlFileCount,
        HashSet<(int X, int Y)> realTerrainTiles,
        HashSet<(int X, int Y)> ghostTiles,
        Dictionary<(int X, int Y), string> museumTiles,
        Dictionary<(int X, int Y), string> developmentTiles,
        string outputDirectory,
        List<string> warnings)
    {
        var tiles = new List<WlTerrainPriorTile>(wlPlanes.Count);
        int realTerrain = 0, ghost = 0, priorOnly = 0, priorWritten = 0;

        foreach (var ((tileX, tileY), planeZ) in
                 wlPlanes.OrderBy(static k => k.Key.X).ThenBy(static k => k.Key.Y))
        {
            string source;
            bool isPriorOnly = false;
            bool written = false;

            if (realTerrainTiles.Contains((tileX, tileY))
                || (developmentTiles.TryGetValue((tileX, tileY), out string? developmentPath)
                    && HasDevelopmentTerrainSignal(developmentPath)))
            {
                source = "development";
                realTerrain++;
            }
            else if (ghostTiles.Contains((tileX, tileY)))
            {
                source = "ghost";
                ghost++;
            }
            else
            {
                source = "wl-prior";
                isPriorOnly = true;
                priorOnly++;
                if (museumTiles.TryGetValue((tileX, tileY), out string? museumPath))
                {
                    string outPath = Path.Combine(outputDirectory, Path.GetFileName(museumPath));
                    written = WriteFlatTerrainPrior(outPath, planeZ, warnings);
                    if (written) priorWritten++;
                }
                else
                {
                    warnings.Add($"WL* prior {tileX}_{tileY}: no Museum ADT to patch; prior not written");
                }
            }

            tiles.Add(new WlTerrainPriorTile(
                tileX,
                tileY,
                planeZ,
                planeZ - WlTerrainPriorManifest.BandYd,
                planeZ + WlTerrainPriorManifest.BandYd,
                source,
                isPriorOnly,
                written));
        }

        var manifest = new WlTerrainPriorManifest(
            WlTerrainPriorManifest.BandYd,
            wlFileCount,
            tiles.Count,
            realTerrain,
            ghost,
            priorOnly,
            priorWritten,
            tiles);
        WlTerrainPriorManifestFile.Write(outputDirectory, manifest);
        return manifest;
    }

    /// <summary>
    /// True when a development root ADT is non-empty and carries at least one MCVT chunk. Used for
    /// the rare dev-only tile (a real terrain signal with no Museum ADT) so it is never prior-only.
    /// </summary>
    private static bool HasDevelopmentTerrainSignal(string path)
    {
        byte[] d = File.ReadAllBytes(path);
        if (d.Length == 0) return false;
        int pos = 0;
        while (pos + 8 <= d.Length)
        {
            string tag = Encoding.ASCII.GetString(d, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > d.Length) break;
            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int off = pos + 8;
                int ofsHeight = BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(off + 0x14, 4));
                if (ofsHeight > 0 && off + ofsHeight + (McvtFloatCount * 4) <= off + size)
                    return true;
            }
            pos += 8 + size;
        }
        return false;
    }

    /// <summary>
    /// Writes a flat MCVT prior at <paramref name="planeZ"/> into an existing Museum ADT, in place.
    /// Only MCVT/MCNR change; MH2O, MFBO and every other byte are preserved. Returns false when the
    /// ADT has no MCIN or no writable MCNK.
    /// </summary>
    private static bool WriteFlatTerrainPrior(string adtPath, float planeZ, List<string> warnings)
    {
        byte[] adt = TrimTrailingZeros(File.ReadAllBytes(adtPath));
        int mcin = FindChunkData(adt, "MCIN");
        if (mcin < 0)
        {
            warnings.Add($"{Path.GetFileName(adtPath)}: no MCIN, WL* prior not written");
            return false;
        }

        int written = 0;
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) continue;
            int cx = ReadI32(adt, mcnk + 8 + 0x04);
            int cy = ReadI32(adt, mcnk + 8 + 0x08);
            int ofsHeight = ReadI32(adt, mcnk + 8 + 0x14);
            int ofsNormal = ReadI32(adt, mcnk + 8 + 0x18);
            float baseHeight = ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0 || (uint)cx >= 16u || (uint)cy >= 16u) continue;

            var heights = new float[McvtFloatCount];
            Array.Fill(heights, planeZ - baseHeight);
            WriteTerrain(adt, mcnk, ofsHeight, ofsNormal, heights);
            written++;
        }

        if (written == 0)
        {
            warnings.Add($"{Path.GetFileName(adtPath)}: no writable MCNK, WL* prior not written");
            return false;
        }

        File.WriteAllBytes(adtPath, TrimTrailingZeros(adt));
        return true;
    }

    /// <summary>Overwrites the MCVT floats and MCNR bytes in place; nothing else changes.</summary>
    private static void WriteTerrain(
        byte[] adt, int mcnk, int ofsHeight, int ofsNormal, float[] heights, byte[]? normals = null)
    {
        int mcvt = mcnk + ofsHeight;
        if (mcvt + 8 + (McvtFloatCount * 4) <= adt.Length)
        {
            for (int v = 0; v < McvtFloatCount; v++)
                BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(mcvt + 8 + (v * 4)), heights[v]);
        }

        if (ofsNormal > 0)
        {
            int mcnr = mcnk + ofsNormal;
            if (mcnr + 8 + McnrByteCount <= adt.Length)
            {
                byte[] encoded = normals ?? EncodeNormals(heights);
                Array.Copy(encoded, 0, adt, mcnr + 8, McnrByteCount);
            }
        }
    }

    /// <summary>
    /// Encodes per-chunk MCNR normals from the CONTINUOUS 257x257 lattice, not from each chunk's
    /// isolated 17x17 grid. The per-chunk <see cref="EncodeNormals"/> uses one-sided differences at
    /// the chunk border, so two adjacent chunks disagree at their shared edge and the renderer shows
    /// a dark grid line on every chunk boundary. Sampling the gradient from the shared dense lattice
    /// makes the normal identical on both sides of every seam.
    /// </summary>
    private static byte[][] EncodeTileNormals(float[,] dense)
    {
        var result = new byte[256][];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                var normals = new byte[McnrByteCount];
                for (int v = 0; v < McvtFloatCount; v++)
                {
                    (int lx, int ly) = McvtToDense(v);
                    int gx = (cx * 16) + lx;
                    int gy = (cy * 16) + ly;
                    int x0 = Math.Max(0, gx - 1), x1 = Math.Min(DenseSize - 1, gx + 1);
                    int y0 = Math.Max(0, gy - 1), y1 = Math.Min(DenseSize - 1, gy + 1);
                    float dzdr = (dense[y1, gx] - dense[y0, gx]) / Math.Max(1, y1 - y0);
                    float dzdc = (dense[gy, x1] - dense[gy, x0]) / Math.Max(1, x1 - x0);
                    var n = Vector3.Normalize(new Vector3(dzdr, dzdc, 1f));
                    normals[v * 3] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127);
                    normals[(v * 3) + 1] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127);
                    normals[(v * 3) + 2] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127);
                }
                result[(cy * 16) + cx] = normals;
            }
        }
        return result;
    }

    /// <summary>Builds the 257x257 absolute-Z field from the ADT's own MCVT + base heights.</summary>
    /// <para>
    /// MCVT vertices occupy only even/even (outer) and odd/odd (inner) dense cells; mixed-parity
    /// cells and chunks absent from MCIN are left at the initial value. Callers that must
    /// distinguish "no vertex here" from a real height of 0 pass <paramref name="nanUnwritten"/>.
    /// </para>
    private static float[,] BuildCoarseField(byte[] adt, int mcin, bool nanUnwritten = false)
    {
        var coarse = new float[DenseSize, DenseSize];
        if (nanUnwritten)
        {
            for (int y = 0; y < DenseSize; y++)
                for (int x = 0; x < DenseSize; x++)
                    coarse[y, x] = float.NaN;
        }
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) continue;
            int cx = ReadI32(adt, mcnk + 8 + 0x04);
            int cy = ReadI32(adt, mcnk + 8 + 0x08);
            int ofsHeight = ReadI32(adt, mcnk + 8 + 0x14);
            float baseHeight = ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0 || (uint)cx >= 16u || (uint)cy >= 16u) continue;
            int mcvt = mcnk + ofsHeight;
            if (mcvt + 8 + (McvtFloatCount * 4) > adt.Length) continue;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                (int dx, int dy) = McvtToDense(v);
                coarse[(cy * 16) + dy, (cx * 16) + dx] =
                    baseHeight + ReadF32(adt, mcvt + 8 + (v * 4));
            }
        }
        return coarse;
    }

    /// <summary>
    /// Encodes MCNR normals from the 145 MCVT heights. The lattice is 17x17 with the outer 9x9 at
    /// even rows/cols and the inner 8x8 at odd rows/cols. ADT X decreases with row and Y with col,
    /// so the surface normal is normalize(dZ/drow, dZ/dcol, 1).
    /// </summary>
    private static byte[] EncodeNormals(float[] heights)
    {
        // heights is the on-disk INTERLEAVED MCVT order; McvtIndex maps (row, col) to that order.
        var g = new float[17, 17];
        for (int r = 0; r < 17; r++)
            for (int c = 0; c < 17; c++)
            {
                int index = McvtIndex(r, c);
                if (index >= 0)
                    g[r, c] = heights[index];
            }

        var normals = new byte[McnrByteCount];
        for (int r = 0; r < 17; r++)
        {
            for (int c = 0; c < 17; c++)
            {
                int index = McvtIndex(r, c);
                if (index < 0) continue;

                int r0 = Math.Max(0, r - 1), r1 = Math.Min(16, r + 1);
                int c0 = Math.Max(0, c - 1), c1 = Math.Min(16, c + 1);
                float dzdr = (g[r1, c] - g[r0, c]) / Math.Max(1, r1 - r0);
                float dzdc = (g[r, c1] - g[r, c0]) / Math.Max(1, c1 - c0);

                var n = Vector3.Normalize(new Vector3(dzdr, dzdc, 1f));
                normals[index * 3] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127);
                normals[(index * 3) + 1] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127);
                normals[(index * 3) + 2] = (byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127);
            }
        }
        return normals;
    }

    private static int McvtIndex(int r, int c)
    {
        if ((r & 1) == 0 && (c & 1) == 0) return (r / 2) * 9 + (c / 2);
        if ((r & 1) == 1 && (c & 1) == 1) return 81 + (r / 2) * 8 + (c / 2);
        return -1;
    }

    /// <summary>
    /// Maps an on-disk MCVT float index to its (x, y) position in the 17x17 dense lattice.
    /// LK MCVT is INTERLEAVED: even rows carry 9 outer vertices, odd rows 8 inner vertices.
    /// The earlier grouped (81 outer then 64 inner) mapping is the ALPHA order and is wrong for
    /// the Museum/LK files this merger writes.
    /// </summary>
    private static (int X, int Y) McvtToDense(int index)
    {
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

    /// <summary>
    /// Inverse-distance-weighted surface from the recovered portal ground samples. Each sample is
    /// one portal polygon's centroid XY and its minimum Z (the ground contact of the wall).
    /// </summary>
    private static float[,] BuildIdwField(
        List<(float X, float Y, float Z)> samples, int tileX, int tileY)
    {
        var field = new float[DenseSize, DenseSize];
        float meanZ = samples.Average(static s => s.Z);
        for (int y = 0; y < DenseSize; y++)
        {
            float px = (MapOrigin - (tileY * TileSize)) - (y * TileSize / 256f);
            for (int x = 0; x < DenseSize; x++)
            {
                float py = (MapOrigin - (tileX * TileSize)) - (x * TileSize / 256f);
                float wsum = 0f, zsum = 0f;
                foreach ((float sx, float sy, float sz) in samples)
                {
                    float dx = px - sx, dy = py - sy;
                    float d2 = (dx * dx) + (dy * dy);
                    if (d2 > MaxIdwDistance * MaxIdwDistance) continue;
                    float w = 1f / (d2 + 1f);
                    wsum += w;
                    zsum += w * sz;
                }
                field[y, x] = wsum > 0f ? zsum / wsum : meanZ;
            }
        }
        return field;
    }

    /// <summary>
    /// Collects, per absent tile, one ground sample per portal polygon that a neighbouring PM4
    /// file links to it. The link's MspiFirstIndex/MspiIndexCount window selects MSPI indices into
    /// MSPV; those vertices are the portal wall in the source tile.
    /// </summary>
    internal static (Dictionary<(int X, int Y), List<(float X, float Y, float Z)>> Samples,
        HashSet<(int X, int Y)> ReferencedAbsent) CollectGhostSamples(
        string pm4Directory, HashSet<(int X, int Y)> present, List<string> warnings)
    {
        var result = new Dictionary<(int, int), List<(float, float, float)>>();
        var referenced = new HashSet<(int, int)>();
        foreach (string path in Directory.EnumerateFiles(pm4Directory, "*.pm4"))
        {
            if (!TryParseTile(Path.GetFileNameWithoutExtension(path), out int sx, out int sy))
                continue;

            byte[] data = File.ReadAllBytes(path);
            var chunks = ReadChunks(data);
            if (!chunks.TryGetValue("MSLK", out byte[]? mslk)
                || !chunks.TryGetValue("MSPI", out byte[]? mspi)
                || !chunks.TryGetValue("MSPV", out byte[]? mspv))
                continue;

            int linkCount = mslk.Length / 20;
            for (int i = 0; i < linkCount; i++)
            {
                int b = i * 20;
                uint linkId = BinaryPrimitives.ReadUInt32LittleEndian(mslk.AsSpan(b + 0x0C));
                if (((linkId >> 16) & 0xFFFF) != 0xFFFF) continue;
                int tx = (int)(linkId & 0xFF);
                int ty = (int)((linkId >> 8) & 0xFF);
                if ((tx, ty) == (sx, sy) || present.Contains((tx, ty))) continue;
                referenced.Add((tx, ty));

                int first = ReadInt24(mslk, b + 0x08);
                int count = mslk[b + 0x0B];
                if (first < 0 || count < 2) continue;
                if ((first + count) * 4 > mspi.Length) continue;

                float minZ = float.MaxValue, cx = 0f, cy = 0f;
                int n = 0;
                bool ok = true;
                for (int j = 0; j < count; j++)
                {
                    uint vi = BinaryPrimitives.ReadUInt32LittleEndian(mspi.AsSpan((first + j) * 4));
                    if ((vi + 1) * 12 > mspv.Length) { ok = false; break; }
                    var v = new Vector3(
                        BinaryPrimitives.ReadSingleLittleEndian(mspv.AsSpan((int)vi * 12)),
                        BinaryPrimitives.ReadSingleLittleEndian(mspv.AsSpan(((int)vi * 12) + 4)),
                        BinaryPrimitives.ReadSingleLittleEndian(mspv.AsSpan(((int)vi * 12) + 8)));
                    Vector3 p = Pm4CoordinateService.Pm4LocalToAdtPlacement(v);
                    cx += p.X;
                    cy += p.Y;
                    minZ = Math.Min(minZ, p.Z);
                    n++;
                }
                if (!ok || n == 0) continue;

                if (!result.TryGetValue((tx, ty), out List<(float, float, float)>? list))
                    result[(tx, ty)] = list = [];
                list.Add((cx / n, cy / n, minZ));
            }
        }
        return (result, referenced);
    }

    private static int ReadInt24(byte[] data, int offset)
    {
        int v = data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16);
        if ((v & 0x800000) != 0) v -= 0x1000000;
        return v;
    }

    /// <summary>
    /// Truncates trailing zero bytes after the last real chunk. 22 Museum ADTs carry 16..~400 zero
    /// bytes there; the data itself is complete, only the padding makes a strict walk desync.
    /// </summary>
    private static byte[] TrimTrailingZeros(byte[] adt)
    {
        int pos = 0, lastEnd = 0;
        while (pos + 8 <= adt.Length)
        {
            if (adt[pos] == 0 && adt[pos + 1] == 0 && adt[pos + 2] == 0 && adt[pos + 3] == 0)
                break;
            int size = ReadI32(adt, pos + 4);
            if (size < 0 || pos + 8 + size > adt.Length) break;
            lastEnd = pos + 8 + size;
            pos = lastEnd;
        }
        if (lastEnd == 0 || lastEnd >= adt.Length) return adt;
        var trimmed = new byte[lastEnd];
        Array.Copy(adt, trimmed, lastEnd);
        return trimmed;
    }

    internal static int FindChunkData(byte[] data, string tag)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string magic = Encoding.ASCII.GetString(data, pos, 4).Reverse().Aggregate("", (s, c) => s + c);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4));
            if (size < 0 || pos + 8 + size > data.Length) return -1;
            if (magic == tag) return pos + 8;
            pos += 8 + size;
        }
        return -1;
    }

    internal static int ReadI32(byte[] data, int offset)
        => offset >= 0 && offset + 4 <= data.Length
            ? BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset))
            : 0;

    internal static float ReadF32(byte[] data, int offset)
        => offset >= 0 && offset + 4 <= data.Length
            ? BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(offset))
            : 0f;

    private static Dictionary<(int X, int Y), string> IndexByTile(
        string directory, string pattern, List<string> warnings, Func<string, bool>? filter = null)
    {
        var map = new Dictionary<(int, int), string>();
        if (!Directory.Exists(directory))
        {
            warnings.Add($"missing directory: {directory}");
            return map;
        }

        foreach (string path in Directory.EnumerateFiles(directory, pattern))
        {
            if (filter is not null && !filter(Path.GetFileName(path)))
                continue;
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
