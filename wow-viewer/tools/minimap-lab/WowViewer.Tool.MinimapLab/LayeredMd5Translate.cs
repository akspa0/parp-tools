using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Files;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Layered <c>md5translate.txt</c>/<c>md5translate.trs</c> index with last-write precedence.
/// Higher-priority patch MPQs and loose disk overlays prepend their hash candidates ahead of
/// earlier base MPQ entries while keeping base hashes as ordered fallbacks.
/// </summary>
public sealed partial class LayeredMd5TranslateIndex
{
    private readonly Dictionary<string, List<string>> _plainToHashes = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, HashSet<(int X, int Y)>> _tilesByMap = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<string> _loadedLayerSummaries = [];

    public int LayerCount => _loadedLayerSummaries.Count;
    public int EntryCount => _plainToHashes.Count;
    public IReadOnlyList<string> LoadedLayerSummaries => _loadedLayerSummaries;

    public static string NormalizeKey(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        string normalized = value.Replace('\\', '/').Trim().TrimStart('/').ToLowerInvariant();
        if (normalized.StartsWith("world/textures/minimap/", StringComparison.Ordinal))
            normalized = normalized["world/textures/minimap/".Length..];
        else if (normalized.StartsWith("textures/minimap/", StringComparison.Ordinal))
            normalized = normalized["textures/minimap/".Length..];

        return normalized;
    }

    public static string NormalizePath(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return value.Replace('\\', '/').Trim().TrimStart('/').ToLowerInvariant();
    }

    /// <summary>
    /// Adds or overrides a plain minimap key with a single hash path at highest priority (index 0),
    /// removing any earlier duplicate of that hash while preserving other earlier base hashes as fallbacks.
    /// </summary>
    public void AddOrOverride(string plainKey, string hashValue)
    {
        if (string.IsNullOrWhiteSpace(plainKey) || string.IsNullOrWhiteSpace(hashValue))
            return;

        string normalizedPlain = NormalizeKey(plainKey);
        string normalizedHash = NormalizePath(hashValue);
        if (string.IsNullOrEmpty(normalizedPlain) || string.IsNullOrEmpty(normalizedHash))
            return;

        if (!_plainToHashes.TryGetValue(normalizedPlain, out List<string>? candidates))
        {
            candidates = [];
            _plainToHashes[normalizedPlain] = candidates;
        }

        int existingIndex = candidates.FindIndex(c => string.Equals(c, normalizedHash, StringComparison.OrdinalIgnoreCase));
        if (existingIndex >= 0)
            candidates.RemoveAt(existingIndex);

        candidates.Insert(0, normalizedHash);
        TryIndexTileCoordinate(normalizedPlain);
    }

    /// <summary>
    /// Prepends an ordered group of hash path variants for <paramref name="plainKey"/> so that
    /// <paramref name="orderedHashVariants"/>[0] is at index 0, followed by the remaining variants
    /// in order, followed by any lower-priority base hashes already recorded.
    /// </summary>
    public void AddOrOverrideVariants(string plainKey, IReadOnlyList<string> orderedHashVariants)
    {
        if (orderedHashVariants is null || orderedHashVariants.Count == 0)
            return;

        for (int i = orderedHashVariants.Count - 1; i >= 0; i--)
            AddOrOverride(plainKey, orderedHashVariants[i]);
    }

    public IReadOnlyList<string> GetHashCandidates(string plainPath)
    {
        if (string.IsNullOrWhiteSpace(plainPath))
            return Array.Empty<string>();

        string normalized = NormalizeKey(plainPath);
        return _plainToHashes.TryGetValue(normalized, out List<string>? candidates)
            ? candidates
            : Array.Empty<string>();
    }

    public IReadOnlyList<string> GetAllMapDirectories()
    {
        return _tilesByMap.Keys
            .OrderBy(static d => d, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    public IReadOnlyList<(int X, int Y)> GetTileCoordinatesForMap(string mapDir)
    {
        if (string.IsNullOrWhiteSpace(mapDir))
            return Array.Empty<(int X, int Y)>();

        if (!_tilesByMap.TryGetValue(mapDir.Trim(), out HashSet<(int X, int Y)>? coords))
            return Array.Empty<(int X, int Y)>();

        return coords
            .OrderBy(static t => t.Y)
            .ThenBy(static t => t.X)
            .ToArray();
    }

    internal void RecordLayer(string summary)
    {
        if (!string.IsNullOrWhiteSpace(summary))
            _loadedLayerSummaries.Add(summary);
    }

    private void TryIndexTileCoordinate(string normalizedPlain)
    {
        string[] segments = normalizedPlain.Split('/', StringSplitOptions.RemoveEmptyEntries);
        if (segments.Length != 2)
            return;

        string mapDir = segments[0];
        if (string.IsNullOrEmpty(mapDir) || mapDir is "." or "..")
            return;

        Match match = MinimapTileCoordsRegex().Match(segments[1]);
        if (!match.Success)
            return;

        if (!int.TryParse(match.Groups[1].Value, NumberStyles.None, CultureInfo.InvariantCulture, out int x) ||
            !int.TryParse(match.Groups[2].Value, NumberStyles.None, CultureInfo.InvariantCulture, out int y))
        {
            return;
        }

        if (x < 0 || x > 63 || y < 0 || y > 63)
            return;

        if (!_tilesByMap.TryGetValue(mapDir, out HashSet<(int X, int Y)>? coords))
        {
            coords = [];
            _tilesByMap[mapDir] = coords;
        }

        coords.Add((x, y));
    }

    [GeneratedRegex(@"^map(\d+)_(\d+)\.blp$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MinimapTileCoordsRegex();
}

/// <summary>
/// Loads and merges every copy of <c>md5translate.txt</c> and <c>md5translate.trs</c> across all
/// MPQ archive layers (lowest priority first) plus loose disk files (highest priority last).
/// </summary>
public static class LayeredMd5TranslateLoader
{
    private static readonly string[] StandardTxtCandidates =
    [
        @"textures\minimap\md5translate.txt",
        @"world\textures\minimap\md5translate.txt",
        @"data\textures\minimap\md5translate.txt",
    ];

    private static readonly string[] StandardTrsCandidates =
    [
        @"textures\minimap\md5translate.trs",
        @"world\textures\minimap\md5translate.trs",
        @"data\textures\minimap\md5translate.trs",
    ];

    public static LayeredMd5TranslateIndex Load(
        MpqArchiveCatalog catalog,
        IEnumerable<string> looseRoots,
        IEnumerable<string>? knownFiles = null)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        ArgumentNullException.ThrowIfNull(looseRoots);

        LayeredMd5TranslateIndex index = new();
        HashSet<string> loadedMpqPaths = new(StringComparer.OrdinalIgnoreCase);

        // 1. Standard MPQ copies lowest-first: .txt layers then .trs layers.
        foreach (string path in StandardTxtCandidates)
            LoadMpqCopies(catalog, path, inferDirectory: false, loadedMpqPaths, index);

        foreach (string path in StandardTrsCandidates)
            LoadMpqCopies(catalog, path, inferDirectory: false, loadedMpqPaths, index);

        // 2. Any extra *md5translate*.txt / *md5translate*.trs discovered in catalog listfiles.
        if (knownFiles is not null)
        {
            List<string> extraTxt = [];
            List<string> extraTrs = [];
            foreach (string rawPath in knownFiles)
            {
                string fileName = Path.GetFileName(rawPath);
                if (!fileName.Contains("md5translate", StringComparison.OrdinalIgnoreCase))
                    continue;

                if (fileName.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
                    extraTxt.Add(rawPath);
                else if (fileName.EndsWith(".trs", StringComparison.OrdinalIgnoreCase))
                    extraTrs.Add(rawPath);
            }

            foreach (string path in extraTxt.OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
                LoadMpqCopies(catalog, path, inferDirectory: true, loadedMpqPaths, index);

            foreach (string path in extraTrs.OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
                LoadMpqCopies(catalog, path, inferDirectory: true, loadedMpqPaths, index);
        }

        // 3. Loose disk files applied LAST (highest priority): .txt then .trs.
        HashSet<string> loadedDiskFiles = new(StringComparer.OrdinalIgnoreCase);
        string[] roots = looseRoots.Where(static r => !string.IsNullOrWhiteSpace(r)).ToArray();

        foreach (string candidate in StandardTxtCandidates)
            LoadLooseCandidate(roots, candidate, loadedDiskFiles, index);

        foreach (string candidate in StandardTrsCandidates)
            LoadLooseCandidate(roots, candidate, loadedDiskFiles, index);

        return index;
    }

    public static int ParseStream(
        Stream stream,
        LayeredMd5TranslateIndex index,
        string? initialDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(index);

        using StreamReader reader = new(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true);
        string? currentDirectory = string.IsNullOrWhiteSpace(initialDirectory)
            ? null
            : LayeredMd5TranslateIndex.NormalizePath(initialDirectory).Trim('/');

        int parsedEntries = 0;
        while (reader.ReadLine() is { } line)
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;

            string trimmed = line.Trim();
            if (trimmed.StartsWith('#'))
                continue;

            if (trimmed.StartsWith("dir:", StringComparison.OrdinalIgnoreCase))
            {
                string dirName = trimmed[4..].Trim();
                if (!string.IsNullOrWhiteSpace(dirName))
                    currentDirectory = LayeredMd5TranslateIndex.NormalizePath(dirName).Trim('/');
                continue;
            }

            if (!TrySplitEntry(trimmed, out string plainRaw, out string hashedRaw))
                continue;

            AddParsedEntry(index, plainRaw, hashedRaw, currentDirectory);
            parsedEntries++;
        }

        return parsedEntries;
    }

    private static void LoadMpqCopies(
        MpqArchiveCatalog catalog,
        string virtualPath,
        bool inferDirectory,
        HashSet<string> loadedMpqPaths,
        LayeredMd5TranslateIndex index)
    {
        string normalized = MapDiscoveryHelpers.NormalizeVirtualPath(virtualPath);
        if (!loadedMpqPaths.Add(normalized))
            return;

        string? initialDir = inferDirectory ? TryInferDirectoryFromPath(normalized) : null;
        int copyIdx = 0;
        foreach (byte[]? data in catalog.ReadFileCopiesLowestFirst(normalized))
        {
            if (data is not { Length: > 0 })
                continue;

            using MemoryStream ms = new(data, writable: false);
            int entries = ParseStream(ms, index, initialDir);
            index.RecordLayer($"mpq[{copyIdx}]:{normalized} ({entries} entries)");
            copyIdx++;
        }
    }

    private static void LoadLooseCandidate(
        string[] looseRoots,
        string candidate,
        HashSet<string> loadedDiskFiles,
        LayeredMd5TranslateIndex index)
    {
        string relative = candidate.Replace('\\', Path.DirectorySeparatorChar).Replace('/', Path.DirectorySeparatorChar);
        foreach (string root in looseRoots)
        {
            string fullPath = Path.GetFullPath(Path.Combine(root, relative));
            if (!File.Exists(fullPath) || !loadedDiskFiles.Add(fullPath))
                continue;

            using FileStream fs = File.OpenRead(fullPath);
            int entries = ParseStream(fs, index);
            index.RecordLayer($"loose:{candidate} ({entries} entries)");
        }
    }

    private static void AddParsedEntry(
        LayeredMd5TranslateIndex index,
        string plainRaw,
        string hashedRaw,
        string? currentDirectory)
    {
        string plain = LayeredMd5TranslateIndex.NormalizePath(plainRaw);
        string hashed = LayeredMd5TranslateIndex.NormalizePath(hashedRaw);

        string plainDirectory = plain.Contains('/') ? string.Empty : (currentDirectory ?? string.Empty);
        string plainKey = !string.IsNullOrEmpty(plainDirectory)
            ? $"{plainDirectory}/{plain}"
            : plain;

        string hashFile = hashed.Contains('/') ? Path.GetFileName(hashed) : hashed;
        List<string> variants =
        [
            $"textures/minimap/{hashFile}",
            $"world/textures/minimap/{hashFile}",
            $"textures/minimaps/{hashFile}",
        ];

        if (hashed.Contains('/') && !variants.Contains(hashed, StringComparer.OrdinalIgnoreCase))
            variants.Insert(0, hashed);

        index.AddOrOverrideVariants(plainKey, variants);
    }

    private static bool TrySplitEntry(string trimmed, out string plainPath, out string hashedPath)
    {
        int tabIndex = trimmed.IndexOf('\t');
        if (tabIndex >= 0)
        {
            plainPath = trimmed[..tabIndex].Trim();
            hashedPath = trimmed[(tabIndex + 1)..].Trim();
            return !string.IsNullOrWhiteSpace(plainPath) && !string.IsNullOrWhiteSpace(hashedPath);
        }

        int sepIndex = trimmed.LastIndexOfAny([' ', '\t']);
        if (sepIndex <= 0 || sepIndex >= trimmed.Length - 1)
        {
            plainPath = string.Empty;
            hashedPath = string.Empty;
            return false;
        }

        plainPath = trimmed[..sepIndex].Trim();
        hashedPath = trimmed[(sepIndex + 1)..].Trim();
        return !string.IsNullOrWhiteSpace(plainPath) && !string.IsNullOrWhiteSpace(hashedPath);
    }

    private static string? TryInferDirectoryFromPath(string path)
    {
        string[] parts = path.Replace('/', '\\').Split('\\', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length - 2; i++)
        {
            if (parts[i].Equals("World", StringComparison.OrdinalIgnoreCase) &&
                parts[i + 1].Equals("Maps", StringComparison.OrdinalIgnoreCase))
            {
                return parts[i + 2];
            }
        }

        return null;
    }
}
