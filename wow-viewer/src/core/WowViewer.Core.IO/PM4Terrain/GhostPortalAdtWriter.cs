using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Per-tile provenance for one rebuilt ghost ADT.</summary>
/// <param name="Tile">Tile id in "x_y" form (the id the stitcher/verifier consume).</param>
/// <param name="TileX">Tile X.</param>
/// <param name="TileY">Tile Y.</param>
/// <param name="AdtFile">ADT file name in the output folder.</param>
/// <param name="PortalSamples">Number of PM4 portal polygons that supplied a ground sample.</param>
/// <param name="Rebuilt">True when the shipped Spec 306 ghost writer produced a changed ADT.</param>
/// <param name="NonMeshIdentity">True when every byte outside MCVT/MCNR matches the base template.</param>
/// <param name="Sha256">SHA-256 of the output ADT.</param>
/// <param name="Problem">Null when the tile is clean; otherwise a diagnostic string.</param>
public sealed record GhostPortalAdtTile(
    string Tile,
    int TileX,
    int TileY,
    string AdtFile,
    int PortalSamples,
    bool Rebuilt,
    bool NonMeshIdentity,
    string Sha256,
    string? Problem);

/// <summary>Aggregate outcome of a ghost-portal ADT rebuild.</summary>
public sealed record GhostPortalAdtResult(
    string OutputDirectory,
    string ManifestPath,
    string WdtPath,
    string? WdlPath,
    int ReferencedAbsentTiles,
    int RebuiltTiles,
    int NoGeometryTiles,
    int ProblemTiles,
    int ContextTiles,
    int Pm4Tiles,
    IReadOnlyList<GhostPortalAdtTile> Tiles,
    IReadOnlyList<string> NoGeometryTileIds,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Slice G: turns the 44 absent ("ghost") tiles' PM4 portal geometry into real ADT terrain in a
/// focused output folder. This class is an ORCHESTRATOR, not a writer fork: it stages a minimal
/// byte-template base, calls the already-shipped <see cref="MuseumPm4MapMerger.Merge"/> unchanged
/// (the Spec 306 path: CollectGhostSamples → IDW → neighbour Coons edges → WriteGhostTile →
/// byte-level WriteTerrain), then extracts only the rebuilt ghost ADTs plus their authored
/// neighbour anchors.
///
/// The Museum folder is a BYTE TEMPLATE for MCCV/texture/ghost/object and for neighbour seam
/// constraints. It is NEVER a height source for the ghost tile itself: the ghost terrain comes
/// from PM4 MSLK→MSPI→MSPV portal samples and the shared edges of adjacent tiles.
///
/// No LkAdtReader→LkAdtWriter round-trip is used; only MCVT/MCNR bytes change.
/// </summary>
public static class GhostPortalAdtWriter
{
    public const string ManifestFileName = "ghost-portal-coverage.json";
    private const int TileCount = 256;
    private const int McvtFloatCount = 145;
    private const int McnrByteCount = 448;

    /// <summary>
    /// Rebuilds every ghost tile that has portal geometry and a byte-template ADT in
    /// <paramref name="baseDirectory"/>.
    /// </summary>
    public static GhostPortalAdtResult Run(
        string baseDirectory,
        string pm4Directory,
        string? wdlPath,
        string outputDirectory,
        string mapName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        if (!Directory.Exists(baseDirectory)) throw new DirectoryNotFoundException(baseDirectory);
        if (!Directory.Exists(pm4Directory)) throw new DirectoryNotFoundException(pm4Directory);

        var warnings = new List<string>();

        // 1. Present PM4 tiles and the authoritative ghost samples (shipped internal API).
        var present = new HashSet<(int X, int Y)>();
        foreach (string path in Directory.EnumerateFiles(pm4Directory, "*.pm4"))
        {
            if (TryParseTile(Path.GetFileNameWithoutExtension(path), out int x, out int y))
                present.Add((x, y));
        }
        var (samples, referenced) = MuseumPm4MapMerger.CollectGhostSamples(pm4Directory, present, warnings);

        // 2. Index the byte-template base ADTs (root tiles only; no _tex0/_obj0 split files).
        var baseTiles = new Dictionary<(int X, int Y), string>();
        foreach (string path in Directory.EnumerateFiles(baseDirectory, "*.adt"))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            if (stem.Contains("_tex0", StringComparison.OrdinalIgnoreCase) ||
                stem.Contains("_obj0", StringComparison.OrdinalIgnoreCase))
                continue;
            if (TryParseTile(stem, out int x, out int y))
                baseTiles[(x, y)] = path;
        }

        var ghostTiles = samples
            .Where(kv => kv.Value.Count > 0 && baseTiles.ContainsKey(kv.Key))
            .OrderBy(kv => kv.Key)
            .ToList();

        // 3. Authored neighbour anchors: all 8-neighbours of a rebuilt ghost tile that exist in
        //    the base. They are copied verbatim so the stitcher/verifier can prove real seams.
        var context = new HashSet<(int X, int Y)>();
        foreach ((int gx, int gy) in ghostTiles.Select(static g => g.Key))
        {
            for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
            {
                var neighbour = (gx + dx, gy + dy);
                if (neighbour != (gx, gy) && baseTiles.ContainsKey(neighbour))
                    context.Add(neighbour);
            }
        }

        // 4. Stage a minimal base and invoke the shipped merger unchanged. The staged base holds
        //    the ghost templates + their neighbours, so BuildNeighbourField sees real shared edges.
        string stageRoot = StageRootFor(outputDirectory);
        string stageBase = Path.Combine(stageRoot, "base");
        string stageOut = Path.Combine(stageRoot, "out");
        if (Directory.Exists(stageRoot)) Directory.Delete(stageRoot, recursive: true);
        Directory.CreateDirectory(stageBase);
        foreach ((int x, int y) in ghostTiles.Select(static g => g.Key).Concat(context))
        {
            string source = baseTiles[(x, y)];
            File.Copy(source, Path.Combine(stageBase, Path.GetFileName(source)), overwrite: true);
        }
        string baseWdt = Path.Combine(baseDirectory, mapName + ".wdt");
        if (File.Exists(baseWdt))
            File.Copy(baseWdt, Path.Combine(stageBase, mapName + ".wdt"), overwrite: true);

        MuseumPm4MergeResult merge = new MuseumPm4MapMerger().Merge(
            stageBase, pm4Directory, wdlPath, stageOut, mapName);
        if (merge.GhostTilesWritten != ghostTiles.Count)
        {
            warnings.Add($"shipped merger rebuilt {merge.GhostTilesWritten} ghost tiles; " +
                         $"expected {ghostTiles.Count}");
        }

        // 5. Materialise the focused output: rebuilt ghost ADTs + authored neighbour anchors.
        if (Directory.Exists(outputDirectory)) Directory.Delete(outputDirectory, recursive: true);
        Directory.CreateDirectory(outputDirectory);

        var tiles = new List<GhostPortalAdtTile>();
        int problems = 0;
        foreach (var ((tx, ty), sampleList) in ghostTiles)
        {
            string basePath = baseTiles[(tx, ty)];
            string fileName = Path.GetFileName(basePath);
            string rebuiltPath = Path.Combine(stageOut, fileName);
            string outPath = Path.Combine(outputDirectory, fileName);
            string? problem = null;
            bool identity = false;
            string hash = "";
            if (!File.Exists(rebuiltPath))
            {
                problem = "shipped merger produced no output ADT";
            }
            else
            {
                byte[] rebuilt = File.ReadAllBytes(rebuiltPath);
                byte[] template = File.ReadAllBytes(basePath);
                identity = ComputeNonMeshHash(rebuilt) == ComputeNonMeshHash(template);
                if (!identity) problem = "non-mesh bytes differ from base template";
                File.WriteAllBytes(outPath, SanitizeTail(rebuilt));
                hash = Convert.ToHexString(SHA256.HashData(rebuilt)).ToLowerInvariant();
            }
            if (problem is not null) problems++;
            tiles.Add(new GhostPortalAdtTile(
                $"{tx}_{ty}", tx, ty, fileName, sampleList.Count,
                problem is null, identity, hash, problem));
        }

        foreach ((int x, int y) in context.OrderBy(static t => t.Y).ThenBy(static t => t.X))
        {
            string source = baseTiles[(x, y)];
            File.WriteAllBytes(Path.Combine(outputDirectory, Path.GetFileName(source)),
                SanitizeTail(File.ReadAllBytes(source)));
        }

        string wdtOut = Path.Combine(outputDirectory, mapName + ".wdt");
        if (File.Exists(stageOutWdt(stageOut, mapName)))
            File.Copy(stageOutWdt(stageOut, mapName), wdtOut, overwrite: true);
        else if (File.Exists(baseWdt))
            File.Copy(baseWdt, wdtOut, overwrite: true);

        string? wdlOut = null;
        string? wdlSource = !string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath!)
            ? wdlPath
            : Path.Combine(baseDirectory, mapName + ".wdl");
        if (File.Exists(wdlSource))
        {
            wdlOut = Path.Combine(outputDirectory, mapName + ".wdl");
            File.Copy(wdlSource, wdlOut, overwrite: true);
        }

        var noGeometry = referenced
            .Where(t => !samples.TryGetValue(t, out List<(float X, float Y, float Z)>? list) || list.Count == 0)
            .OrderBy(static t => t.Y).ThenBy(static t => t.X)
            .Select(static t => $"{t.X}_{t.Y}")
            .ToList();

        var result = new GhostPortalAdtResult(
            outputDirectory,
            Path.Combine(outputDirectory, ManifestFileName),
            wdtOut,
            wdlOut,
            referenced.Count,
            tiles.Count(static t => t.Rebuilt),
            noGeometry.Count,
            problems,
            context.Count,
            present.Count,
            tiles,
            noGeometry,
            warnings.Concat(merge.Warnings).ToList());

        WriteManifest(result, mapName, baseDirectory, pm4Directory, wdlPath);
        return result;
    }

    private static string StageRootFor(string outputDirectory)
    {
        string full = Path.GetFullPath(outputDirectory);
        string? exports = Path.GetDirectoryName(full);
        string? output = exports is null ? null : Path.GetDirectoryName(exports);
        return output is null
            ? Path.Combine(full, "..", "tmp", "ghost-portal-adt-stage")
            : Path.Combine(output, "tmp", "ghost-portal-adt-stage");
    }

    private static string stageOutWdt(string stageOut, string mapName)
        => Path.Combine(stageOut, mapName + ".wdt");

    public static void WriteManifest(
        GhostPortalAdtResult result,
        string mapName,
        string baseDirectory,
        string pm4Directory,
        string? wdlPath)
    {
        using var stream = File.Create(result.ManifestPath);
        using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true });
        writer.WriteStartObject();
        writer.WriteString("spec", "311-G");
        writer.WriteString("mapName", mapName);
        writer.WriteString("baseAdtDirectory", baseDirectory);
        writer.WriteString("pm4Directory", pm4Directory);
        writer.WriteString("wdlPath", wdlPath);
        writer.WriteString("heightSource",
            "PM4 MSLK->MSPI->MSPV portal ground samples + adjacent-tile shared edges; " +
            "Museum is a byte template only, never a height source");
        writer.WriteString("method",
            "MuseumPm4MapMerger.Merge (Spec 306): CollectGhostSamples, IDW 257x257, " +
            "neighbour Coons field, WriteGhostTile precedence, byte-level WriteTerrain");
        writer.WriteNumber("pm4Tiles", result.Pm4Tiles);
        writer.WriteNumber("referencedAbsentTiles", result.ReferencedAbsentTiles);
        writer.WriteNumber("rebuiltTiles", result.RebuiltTiles);
        writer.WriteNumber("noGeometryTiles", result.NoGeometryTiles);
        writer.WriteNumber("problemTiles", result.ProblemTiles);
        writer.WriteNumber("contextAnchorTiles", result.ContextTiles);
        writer.WriteString("wdt", Path.GetFileName(result.WdtPath));
        writer.WriteString("wdl", result.WdlPath is null ? null : Path.GetFileName(result.WdlPath));

        writer.WriteStartArray("noGeometryTileIds");
        foreach (string id in result.NoGeometryTileIds) writer.WriteStringValue(id);
        writer.WriteEndArray();

        writer.WriteStartArray("tiles");
        foreach (GhostPortalAdtTile tile in result.Tiles)
        {
            writer.WriteStartObject();
            writer.WriteString("Tile", tile.Tile);
            writer.WriteNumber("TileX", tile.TileX);
            writer.WriteNumber("TileY", tile.TileY);
            writer.WriteString("AdtFile", tile.AdtFile);
            writer.WriteNumber("PortalSamples", tile.PortalSamples);
            writer.WriteBoolean("Rebuilt", tile.Rebuilt);
            writer.WriteBoolean("NonMeshIdentity", tile.NonMeshIdentity);
            writer.WriteString("Sha256", tile.Sha256);
            if (tile.Problem is not null) writer.WriteString("Problem", tile.Problem);
            writer.WriteEndObject();
        }
        writer.WriteEndArray();

        writer.WriteStartArray("warnings");
        foreach (string warning in result.Warnings) writer.WriteStringValue(warning);
        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    /// <summary>
    /// SHA-256 of the ADT with every MCNK's 145 MCVT floats and 448 MCNR bytes zeroed. Two ADTs
    /// that differ only in terrain hash identically; any other byte difference is detected.
    /// </summary>
    /// <summary>
    /// Re-checks non-mesh identity on the FINAL output bytes (after stitching). Returns one string
    /// per failing tile; an empty list means every rebuilt tile differs from its byte template only
    /// inside MCVT/MCNR.
    /// </summary>
    public static IReadOnlyList<string> VerifyNonMeshIdentity(
        string outputDirectory, string baseDirectory, string manifestPath)
    {
        var failures = new List<string>();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        foreach (JsonElement tile in doc.RootElement.GetProperty("tiles").EnumerateArray())
        {
            string file = tile.GetProperty("AdtFile").GetString()!;
            string outPath = Path.Combine(outputDirectory, file);
            string basePath = Path.Combine(baseDirectory, file);
            if (!File.Exists(outPath) || !File.Exists(basePath))
            {
                failures.Add($"{file}: missing output or base ADT");
                continue;
            }
            string outputHash = ComputeNonMeshHash(File.ReadAllBytes(outPath));
            string baseHash = ComputeNonMeshHash(File.ReadAllBytes(basePath));
            if (outputHash != baseHash)
                failures.Add($"{file}: non-mesh hash {outputHash} != base {baseHash}");
        }
        return failures;
    }

    public static string ComputeNonMeshHash(byte[] adt)
    {
        byte[] copy = SanitizeTail(adt);
        int mcin = MuseumPm4MapMerger.FindChunkData(copy, "MCIN");
        if (mcin >= 0)
        {
            for (int i = 0; i < TileCount; i++)
            {
                int mcnk = MuseumPm4MapMerger.ReadI32(copy, mcin + (i * 16));
                if (mcnk <= 0 || mcnk + 8 > copy.Length) continue;
                int ofsHeight = MuseumPm4MapMerger.ReadI32(copy, mcnk + 8 + 0x14);
                int ofsNormal = MuseumPm4MapMerger.ReadI32(copy, mcnk + 8 + 0x18);
                if (ofsHeight > 0)
                {
                    int start = mcnk + ofsHeight + 8;
                    if (start >= 0 && start + (McvtFloatCount * 4) <= copy.Length)
                        Array.Clear(copy, start, McvtFloatCount * 4);
                }
                if (ofsNormal > 0)
                {
                    int start = mcnk + ofsNormal + 8;
                    if (start >= 0 && start + McnrByteCount <= copy.Length)
                        Array.Clear(copy, start, McnrByteCount);
                }
            }
        }
        return Convert.ToHexString(SHA256.HashData(copy)).ToLowerInvariant();
    }

    /// <summary>
    /// Byte-level strict chunk walk matching <c>adt validate</c>: truncate at the first tag that is
    /// not uppercase ASCII/digit/space or a size that runs past EOF. The Museum base has a handful
    /// of tiles with corrupt trailing padding; truncating it is a byte operation, not a reader/
    /// writer round-trip, and leaves every real chunk (including all 256 MCNKs) untouched.
    /// </summary>
    private static byte[] SanitizeTail(byte[] adt)
    {
        int offset = 0;
        while (offset + 8 <= adt.Length)
        {
            for (int i = 0; i < 4; i++)
            {
                char ch = (char)adt[offset + i];
                if (!((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == ' '))
                    return Truncate(adt, offset);
            }
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(adt.AsSpan(offset + 4));
            if (size > int.MaxValue || offset + 8L + size > adt.Length)
                return Truncate(adt, offset);
            offset += 8 + (int)size;
        }
        return offset == adt.Length ? (byte[])adt.Clone() : Truncate(adt, offset);
    }

    private static byte[] Truncate(byte[] adt, int length)
    {
        if (length <= 0 || length >= adt.Length) return (byte[])adt.Clone();
        var result = new byte[length];
        Array.Copy(adt, result, length);
        return result;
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
}
