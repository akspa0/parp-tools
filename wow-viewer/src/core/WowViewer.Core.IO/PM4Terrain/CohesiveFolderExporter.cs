using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Options for one cohesive viewer-openable folder export. Every path is a runtime argument; there
/// are no source defaults for client roots or output locations.
/// </summary>
public sealed record CohesiveFolderExportOptions(
    string MergedDirectory,
    string BaseDirectory,
    string OutputDirectory,
    string Map,
    string? WdlPath,
    string? WdtPath,
    string? AssetsDirectory,
    IReadOnlyList<string>? TileFilter);

/// <summary>One byte-copied ADT and its provenance.</summary>
public sealed record CohesiveFolderTile(
    string Tile,
    string AdtFile,
    int TileX,
    int TileY,
    string Sha256,
    bool HasMccv);

/// <summary>Summary of one cohesive folder export.</summary>
public sealed record CohesiveFolderExportResult(
    string OutputDirectory,
    string Map,
    int AdtCount,
    int WdtTileCount,
    bool WdlCopied,
    string? WdlSha256,
    string? WdtSha256,
    int AssetCount,
    string WdtPath,
    string? WdlPath,
    string ManifestPath,
    IReadOnlyList<CohesiveFolderTile> Tiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 T028: assembles a cohesive, viewer-openable map folder for the WHOLE development map.
/// The full base map (every <c><map>_*.adt</c> under <c>--base</c>) is byte-copied verbatim,
/// then any merged/regenerated ADTs under <c>--merged</c> are overlaid on top (replacing the base
/// version of those tiles). WDT and WDL are copied verbatim or generated with the existing
/// <see cref="LkWdtWriter"/>. ADTs and WDL are byte-copied (no reader/writer round-trip). Terrain
/// BLPs are resolved from the client archive by the viewer, so no assets are fabricated when
/// <c>--assets</c> is absent. All writes stay under <c>--out</c>.
/// </summary>
public sealed class CohesiveFolderExporter
{
    private static readonly string[] AssetExtensions = [".blp", ".m2", ".mdx", ".wmo"];

    public CohesiveFolderExportResult Export(CohesiveFolderExportOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.MergedDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.BaseDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.Map);
        if (options.Map.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ArgumentException($"map name is not a valid file name: {options.Map}", nameof(options));
        if (!Directory.Exists(options.MergedDirectory))
            throw new DirectoryNotFoundException($"--merged: {options.MergedDirectory}");

        string map = options.Map;
        string mergedMapDir = Path.Combine(options.MergedDirectory, "World", "Maps", map);
        if (!Directory.Exists(mergedMapDir))
            throw new DirectoryNotFoundException($"merged map folder: {mergedMapDir}");

        string outputMapDir = Path.Combine(options.OutputDirectory, "World", "Maps", map);
        Directory.CreateDirectory(outputMapDir);

        var warnings = new List<string>();
        HashSet<string>? wanted = options.TileFilter is { Count: > 0 }
            ? new HashSet<string>(options.TileFilter, StringComparer.Ordinal)
            : null;

        // Resolve and validate the WDL before writing anything: a missing WDL is a hard failure.
        string wdlSource = options.WdlPath ?? Path.Combine(options.BaseDirectory, "World", "Maps", map, $"{map}.wdl");
        if (!File.Exists(wdlSource))
            throw new FileNotFoundException($"WDL not found: {wdlSource}");
        byte[] wdlBytes = File.ReadAllBytes(wdlSource);
        string wdlSha256 = Sha256(wdlBytes);

        byte[]? suppliedWdt = null;
        if (options.WdtPath is not null)
        {
            if (!File.Exists(options.WdtPath))
                throw new FileNotFoundException($"--wdt: {options.WdtPath}");
            suppliedWdt = File.ReadAllBytes(options.WdtPath);
        }

        // ADTs: byte-level copy only. No LkAdtReader -> LkAdtWriter round-trip on existing tiles.
        // The cohesive folder is the WHOLE map: copy every base ADT, then overlay merged ADTs.
        string baseMapDir = Path.Combine(options.BaseDirectory, "World", "Maps", map);
        if (!Directory.Exists(baseMapDir))
            throw new DirectoryNotFoundException($"base map folder: {baseMapDir}");

        var tiles = new List<CohesiveFolderTile>();
        var union = new HashSet<(int X, int Y)>();

        // 1. Full base map. Split _obj0/_tex0/_obj1 files are Cataclysm-style and excluded by the
        // plan (output stays one LK root ADT set); they are skipped silently, not warned.
        foreach (string source in Directory.EnumerateFiles(baseMapDir, $"{map}_*.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.Ordinal))
        {
            string fileName = Path.GetFileName(source);
            if (IsSplitFile(fileName))
                continue;
            if (!TryParseTile(fileName, map, out int x, out int y, out string tileId))
            {
                warnings.Add($"skipped base ADT with unparseable tile coordinates: {fileName}");
                continue;
            }
            if (wanted is not null && !wanted.Contains(tileId))
                continue;

            byte[] bytes = File.ReadAllBytes(source);
            File.Copy(source, Path.Combine(outputMapDir, fileName), overwrite: true);
            tiles.Add(new CohesiveFolderTile(tileId, fileName, x, y, Sha256(bytes), ContainsAsciiTag(bytes, "MCCV")));
            union.Add((x, y));
        }

        // 2. Overlay merged/regenerated ADTs (replace the base version of those tiles).
        foreach (string source in Directory.EnumerateFiles(mergedMapDir, $"{map}_*.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.Ordinal))
        {
            string fileName = Path.GetFileName(source);
            if (IsSplitFile(fileName))
                continue;
            if (!TryParseTile(fileName, map, out int x, out int y, out string tileId))
            {
                warnings.Add($"skipped merged ADT with unparseable tile coordinates: {fileName}");
                continue;
            }
            if (wanted is not null && !wanted.Contains(tileId))
                continue;

            byte[] bytes = File.ReadAllBytes(source);
            File.Copy(source, Path.Combine(outputMapDir, fileName), overwrite: true);
            tiles.RemoveAll(t => t.Tile == tileId);
            tiles.Add(new CohesiveFolderTile(tileId, fileName, x, y, Sha256(bytes), ContainsAsciiTag(bytes, "MCCV")));
            union.Add((x, y));
        }

        if (wanted is not null)
        {
            var found = tiles.Select(static t => t.Tile).ToHashSet(StringComparer.Ordinal);
            foreach (string missing in wanted.Where(w => !found.Contains(w)).OrderBy(static w => w, StringComparer.Ordinal))
                warnings.Add($"--tile {missing} has no matching ADT in {baseMapDir} or {mergedMapDir}");
        }

        tiles = tiles.OrderBy(static t => t.TileX).ThenBy(static t => t.TileY)
            .ThenBy(static t => t.Tile, StringComparer.Ordinal).ToList();

        // WDT: verbatim copy when supplied; otherwise reuse LkWdtWriter with the ADT coordinate union.
        string wdtDestination = Path.Combine(outputMapDir, $"{map}.wdt");
        if (suppliedWdt is not null)
            File.WriteAllBytes(wdtDestination, suppliedWdt);
        else
            LkWdtWriter.Write(wdtDestination, union, new LkWdtWriteOptions
            {
                HasMccv = tiles.Any(static t => t.HasMccv),
            });

        int wdtTileCount = WdtTileIndexReader.ReadOccupiedTiles(wdtDestination).Count;
        if (wdtTileCount != tiles.Count)
            throw new InvalidDataException(
                $"WDT declares {wdtTileCount} tiles but {tiles.Count} ADTs were copied; refusing to emit a non-cohesive folder.");
        string wdtSha256 = Sha256(File.ReadAllBytes(wdtDestination));

        // WDL: byte-identical copy into the map folder.
        string wdlDestination = Path.Combine(outputMapDir, $"{map}.wdl");
        File.Copy(wdlSource, wdlDestination, overwrite: true);

        // Optional loose assets. Preserve relative paths; copy nothing when --assets is absent.
        int assetCount = 0;
        if (options.AssetsDirectory is not null)
        {
            if (!Directory.Exists(options.AssetsDirectory))
                throw new DirectoryNotFoundException($"--assets: {options.AssetsDirectory}");
            string assetsRoot = Path.GetFullPath(options.AssetsDirectory);
            string outputRoot = Path.GetFullPath(outputMapDir) + Path.DirectorySeparatorChar;
            foreach (string asset in Directory.EnumerateFiles(assetsRoot, "*", SearchOption.AllDirectories)
                         .Where(p => AssetExtensions.Contains(Path.GetExtension(p), StringComparer.OrdinalIgnoreCase))
                         .OrderBy(static p => p, StringComparer.Ordinal))
            {
                string relative = Path.GetRelativePath(assetsRoot, asset);
                string destination = Path.GetFullPath(Path.Combine(outputMapDir, relative));
                if (!destination.StartsWith(outputRoot, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"asset path escapes --out: {relative}");
                Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
                File.Copy(asset, destination, overwrite: true);
                assetCount++;
            }
        }

        // Manifest: deterministic tile ordering and explicit provenance for the primary agent's receipt.
        string manifestPath = Path.Combine(options.OutputDirectory, "cohesive-folder-manifest.json");
        var manifest = new
        {
            spec = "311-T028",
            map,
            adtFiles = tiles.Count,
            wdtTileCount,
            wdlCopied = true,
            wdlSha256,
            wdtSha256,
            assetFiles = assetCount,
            tiles = tiles.Select(static t => new
            {
                tile = t.Tile,
                adtFile = t.AdtFile,
                tileX = t.TileX,
                tileY = t.TileY,
                sha256 = t.Sha256,
                hasMccv = t.HasMccv,
            }).ToArray(),
            warnings = warnings.ToArray(),
        };
        File.WriteAllText(
            manifestPath,
            JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

        return new CohesiveFolderExportResult(
            options.OutputDirectory, map, tiles.Count, wdtTileCount, true, wdlSha256, wdtSha256,
            assetCount, wdtDestination, wdlDestination, manifestPath, tiles, warnings);
    }

    private static bool TryParseTile(string fileName, string map, out int x, out int y, out string tileId)
    {
        x = -1;
        y = -1;
        tileId = string.Empty;
        string stem = Path.GetFileNameWithoutExtension(fileName);
        string prefix = map + "_";
        if (!stem.StartsWith(prefix, StringComparison.Ordinal))
            return false;
        string[] parts = stem[prefix.Length..].Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out x) || !int.TryParse(parts[1], out y))
            return false;
        tileId = $"{x}_{y}";
        return true;
    }

    /// <summary>True for Cataclysm-style split ADTs (<c>_obj0</c>/<c>_tex0</c>/<c>_obj1</c>), which the
    /// plan excludes from the output (one LK root ADT set).</summary>
    private static bool IsSplitFile(string fileName)
    {
        string stem = Path.GetFileNameWithoutExtension(fileName);
        return stem.EndsWith("_obj0", StringComparison.Ordinal)
            || stem.EndsWith("_tex0", StringComparison.Ordinal)
            || stem.EndsWith("_obj1", StringComparison.Ordinal);
    }

    private static string Sha256(byte[] bytes)
        => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private static bool ContainsAsciiTag(byte[] bytes, string tag)
    {
        if (bytes.Length < tag.Length)
            return false;
        for (int i = 0; i <= bytes.Length - tag.Length; i++)
        {
            bool match = true;
            for (int j = 0; j < tag.Length; j++)
            {
                if (bytes[i + j] != (byte)tag[j])
                {
                    match = false;
                    break;
                }
            }
            if (match)
                return true;
        }
        return false;
    }
}
