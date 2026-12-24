using System.Globalization;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Pure path parsing and candidate enumeration helpers for map, ADT, and minimap discovery.
/// </summary>
public static partial class MapDiscoveryHelpers
{
    public static IReadOnlyList<string> ExtractMapDirectoriesFromMd5Index(Md5TranslateIndex index)
    {
        ArgumentNullException.ThrowIfNull(index);

        HashSet<string> directories = new(StringComparer.OrdinalIgnoreCase);
        foreach (string rawKey in index.PlainToHash.Keys)
        {
            if (string.IsNullOrWhiteSpace(rawKey))
                continue;

            string normalized = rawKey.Replace('\\', '/').Trim().TrimStart('/');
            if (normalized.StartsWith("textures/minimaps/", StringComparison.OrdinalIgnoreCase))
                continue;

            if (normalized.StartsWith("world/textures/minimap/", StringComparison.OrdinalIgnoreCase))
                normalized = normalized["world/textures/minimap/".Length..];
            else if (normalized.StartsWith("textures/minimap/", StringComparison.OrdinalIgnoreCase))
                normalized = normalized["textures/minimap/".Length..];

            string[] segments = normalized.Split('/', StringSplitOptions.RemoveEmptyEntries);
            if (segments.Length != 2)
                continue;

            string mapDir = segments[0].Trim();
            string fileName = segments[1].Trim();
            if (string.IsNullOrEmpty(mapDir) || mapDir is "." or "..")
                continue;

            if (!MinimapTileFileRegex().IsMatch(fileName))
                continue;

            directories.Add(mapDir);
        }

        return directories.OrderBy(static d => d, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    public static bool TryExtractMapDirectoryFromWdtPath(string path, out string? mapDirectory)
    {
        mapDirectory = null;
        if (string.IsNullOrWhiteSpace(path))
            return false;

        string normalized = path.Replace('/', '\\').TrimStart('\\');
        if (normalized.EndsWith(".mpq", StringComparison.OrdinalIgnoreCase))
            normalized = normalized[..^4];

        string[] segments = normalized.Split('\\', StringSplitOptions.RemoveEmptyEntries);
        if (segments.Length < 4)
            return false;

        int mapsIdx = FindWorldMapsIndex(segments);
        if (mapsIdx < 0 || mapsIdx + 2 >= segments.Length)
            return false;

        string dir = segments[mapsIdx + 1];
        string fileName = segments[^1];
        if (!fileName.Equals($"{dir}.wdt", StringComparison.OrdinalIgnoreCase))
            return false;

        mapDirectory = dir;
        return true;
    }

    /// <summary>
    /// Parses a root ADT path (<c>World\Maps\&lt;map&gt;\&lt;map&gt;_&lt;x&gt;_&lt;y&gt;.adt</c> or loose
    /// <c>&lt;map&gt;_&lt;x&gt;_&lt;y&gt;.adt</c>), strictly rejecting split files (<c>_tex0</c>, <c>_tex1</c>,
    /// <c>_obj0</c>, <c>_obj1</c>, <c>_lod</c>) and coordinates outside <c>0..63</c>.
    /// </summary>
    public static bool TryParseRootAdtPath(string path, out string mapDir, out int x, out int y)
    {
        mapDir = string.Empty;
        x = 0;
        y = 0;

        if (string.IsNullOrWhiteSpace(path))
            return false;

        string normalized = path.Replace('/', '\\').Trim();
        if (!normalized.EndsWith(".adt", StringComparison.OrdinalIgnoreCase))
            return false;

        string[] segments = normalized.Split('\\', StringSplitOptions.RemoveEmptyEntries);
        if (segments.Length == 0)
            return false;

        string fileName = segments[^1];
        string stem = fileName[..^4];
        if (string.IsNullOrEmpty(stem))
            return false;

        int mapsIdx = FindWorldMapsIndex(segments);
        if (mapsIdx >= 0)
        {
            if (mapsIdx + 2 != segments.Length - 1)
                return false;

            string dir = segments[mapsIdx + 1];
            if (string.IsNullOrWhiteSpace(dir))
                return false;

            string prefix = dir + "_";
            if (!stem.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                return false;

            string remainder = stem[prefix.Length..];
            string[] coordParts = remainder.Split('_');
            if (coordParts.Length != 2 || !TryParseTileCoordPair(coordParts[0], coordParts[1], out x, out y))
                return false;

            mapDir = dir;
            return true;
        }

        int lastUnderscore = stem.LastIndexOf('_');
        if (lastUnderscore <= 0)
            return false;

        int prevUnderscore = stem.LastIndexOf('_', lastUnderscore - 1);
        if (prevUnderscore <= 0)
            return false;

        string xText = stem[(prevUnderscore + 1)..lastUnderscore];
        string yText = stem[(lastUnderscore + 1)..];
        if (!TryParseTileCoordPair(xText, yText, out x, out y))
            return false;

        string looseMapDir = stem[..prevUnderscore];
        if (string.IsNullOrWhiteSpace(looseMapDir))
            return false;

        mapDir = looseMapDir;
        return true;
    }

    public static string[] BuildPrimaryMinimapCandidates(string map, int x, int y)
    {
        string mapLower = map.ToLowerInvariant();
        return
        [
            $"Textures/Minimap/{map}/map{x:D2}_{y:D2}.blp",
            $"Textures/Minimap/{mapLower}/map{x:D2}_{y:D2}.blp",
            $"Textures/Minimap/{map}/map{x}_{y}.blp",
            $"Textures/Minimap/{mapLower}/map{x}_{y}.blp",
            $"{map}/map{x:D2}_{y:D2}.blp",
            $"{mapLower}/map{x:D2}_{y:D2}.blp",
            $"{map}/map{x}_{y}.blp",
            $"{mapLower}/map{x}_{y}.blp",
        ];
    }

    public static string[] EnumerateHashPaths(string hash)
    {
        string normalized = NormalizeVirtualPath(hash);
        return
        [
            normalized,
            $"Textures\\Minimap\\{normalized}",
            $"Textures\\Minimap\\{normalized}.blp",
            $"{normalized}.blp",
        ];
    }

    public static string NormalizeVirtualPath(string path) =>
        path.Replace('/', '\\').TrimStart('\\');

    public static List<string> BuildArchiveSearchRoots(string clientRoot)
    {
        List<string> roots = [clientRoot];
        string dataDir = Path.Combine(clientRoot, "Data");
        if (!Directory.Exists(dataDir))
            return roots;

        try
        {
            foreach (string subDir in Directory.EnumerateDirectories(dataDir))
            {
                string name = Path.GetFileName(subDir);
                if (name.Length != 4 || !name.All(char.IsLetter))
                    continue;

                bool hasMpq = Directory.EnumerateFiles(subDir, "*", SearchOption.TopDirectoryOnly)
                    .Any(static f => string.Equals(Path.GetExtension(f), ".mpq", StringComparison.OrdinalIgnoreCase));
                if (hasMpq)
                    roots.Add(subDir);
            }
        }
        catch { }

        return roots;
    }

    public static HashSet<string> EnumerateLooseWdtMapDirectories(IEnumerable<string> looseRoots)
    {
        HashSet<string> found = new(StringComparer.OrdinalIgnoreCase);
        foreach (string root in looseRoots)
        {
            string mapsDir = Path.Combine(root, "World", "Maps");
            if (!Directory.Exists(mapsDir))
                continue;

            IEnumerable<string> subDirs;
            try { subDirs = Directory.EnumerateDirectories(mapsDir); }
            catch { continue; }

            foreach (string subDir in subDirs)
            {
                string dirName = Path.GetFileName(subDir);
                if (!string.IsNullOrWhiteSpace(dirName) &&
                    (File.Exists(Path.Combine(subDir, $"{dirName}.wdt")) ||
                     File.Exists(Path.Combine(subDir, $"{dirName}.wdt.mpq"))))
                {
                    found.Add(dirName);
                }
            }
        }

        return found;
    }

    public static void IndexRootAdts(
        IEnumerable<string> catalogFiles,
        IEnumerable<string> looseRoots,
        Dictionary<string, HashSet<(int X, int Y)>> rootAdtsByMap,
        Dictionary<string, HashSet<string>> sourcesByMap)
    {
        foreach (string file in catalogFiles)
        {
            if (TryParseRootAdtPath(file, out string mapDir, out int x, out int y))
                RecordRootAdt(rootAdtsByMap, sourcesByMap, mapDir, x, y, "catalog-adt");
        }

        foreach (string root in looseRoots)
        {
            string mapsDir = Path.Combine(root, "World", "Maps");
            if (!Directory.Exists(mapsDir))
                continue;

            IEnumerable<string> subDirs;
            try { subDirs = Directory.EnumerateDirectories(mapsDir); }
            catch { continue; }

            foreach (string subDir in subDirs)
            {
                IEnumerable<string> adtFiles;
                try { adtFiles = Directory.EnumerateFiles(subDir, "*.adt", SearchOption.TopDirectoryOnly); }
                catch { continue; }

                foreach (string adtFile in adtFiles)
                {
                    if (TryParseRootAdtPath(adtFile, out string mapDir, out int x, out int y))
                        RecordRootAdt(rootAdtsByMap, sourcesByMap, mapDir, x, y, "loose-adt");
                }
            }
        }
    }

    private static void RecordRootAdt(
        Dictionary<string, HashSet<(int X, int Y)>> rootAdtsByMap,
        Dictionary<string, HashSet<string>> sourcesByMap,
        string mapDir,
        int x,
        int y,
        string source)
    {
        if (!rootAdtsByMap.TryGetValue(mapDir, out HashSet<(int X, int Y)>? coords))
        {
            coords = [];
            rootAdtsByMap[mapDir] = coords;
        }

        coords.Add((x, y));

        if (!sourcesByMap.TryGetValue(mapDir, out HashSet<string>? sources))
        {
            sources = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            sourcesByMap[mapDir] = sources;
        }

        sources.Add(source);
    }

    private static int FindWorldMapsIndex(string[] segments)
    {
        for (int i = 0; i < segments.Length - 2; i++)
        {
            if (segments[i].Equals("World", StringComparison.OrdinalIgnoreCase) &&
                segments[i + 1].Equals("Maps", StringComparison.OrdinalIgnoreCase))
            {
                return i + 1;
            }
        }

        return -1;
    }

    private static bool TryParseTileCoordPair(string xText, string yText, out int x, out int y)
    {
        x = 0;
        y = 0;
        if (!int.TryParse(xText, NumberStyles.None, CultureInfo.InvariantCulture, out x) ||
            !int.TryParse(yText, NumberStyles.None, CultureInfo.InvariantCulture, out y))
        {
            return false;
        }

        return x is >= 0 and <= 63 && y is >= 0 and <= 63;
    }

    [GeneratedRegex(@"^map\d+_\d+\.blp$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MinimapTileFileRegex();
}
