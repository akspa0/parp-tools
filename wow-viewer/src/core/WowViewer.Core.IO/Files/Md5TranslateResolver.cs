using System.Text;

namespace WowViewer.Core.IO.Files;

public sealed class Md5TranslateIndex
{
    private readonly Dictionary<string, List<string>> _plainToHashes = new(StringComparer.OrdinalIgnoreCase);

    public Dictionary<string, string> HashToPlain { get; } = new(StringComparer.OrdinalIgnoreCase);

    public Dictionary<string, string> PlainToHash { get; } = new(StringComparer.OrdinalIgnoreCase);

    public string Normalize(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return value.Replace('\\', '/').Trim().TrimStart('/').ToLowerInvariant();
    }

    public void Add(string left, string right)
    {
        string normalizedLeft = Normalize(left);
        string normalizedRight = Normalize(right);

        AddPlainHashCandidate(normalizedLeft, normalizedRight);

        if (!HashToPlain.ContainsKey(normalizedLeft))
            HashToPlain[normalizedLeft] = normalizedRight;

        if (!PlainToHash.ContainsKey(normalizedRight))
            PlainToHash[normalizedRight] = normalizedLeft;

        if (!HashToPlain.ContainsKey(normalizedRight))
            HashToPlain[normalizedRight] = normalizedLeft;

        if (!PlainToHash.ContainsKey(normalizedLeft))
            PlainToHash[normalizedLeft] = normalizedRight;
    }

    public void AddOrOverride(string plainPath, string hashPath)
    {
        AddOrOverrideVariants(plainPath, [hashPath]);
    }

    public void AddOrOverrideVariants(string plainPath, IReadOnlyList<string> hashPaths)
    {
        ArgumentNullException.ThrowIfNull(hashPaths);
        if (hashPaths.Count == 0)
            return;

        string normalizedPlain = Normalize(plainPath);
        if (string.IsNullOrEmpty(normalizedPlain))
            return;

        if (!_plainToHashes.TryGetValue(normalizedPlain, out List<string>? candidates))
        {
            candidates = [];
            _plainToHashes[normalizedPlain] = candidates;
        }

        string? primaryHash = null;
        for (int i = hashPaths.Count - 1; i >= 0; i--)
        {
            string normalizedHash = Normalize(hashPaths[i]);
            if (string.IsNullOrEmpty(normalizedHash))
                continue;

            int existing = candidates.FindIndex(c => string.Equals(c, normalizedHash, StringComparison.OrdinalIgnoreCase));
            if (existing >= 0)
                candidates.RemoveAt(existing);

            candidates.Insert(0, normalizedHash);
            HashToPlain[normalizedHash] = normalizedPlain;
            primaryHash = normalizedHash;
        }

        if (primaryHash is not null)
            PlainToHash[normalizedPlain] = primaryHash;
    }

    public IReadOnlyList<string> GetHashCandidates(string plainPath)
    {
        string normalizedPlain = Normalize(plainPath);
        if (_plainToHashes.TryGetValue(normalizedPlain, out List<string>? candidates))
            return candidates;

        return PlainToHash.TryGetValue(normalizedPlain, out string? hashPath)
            ? [hashPath]
            : Array.Empty<string>();
    }

    private void AddPlainHashCandidate(string normalizedPlain, string normalizedHash)
    {
        if (!_plainToHashes.TryGetValue(normalizedPlain, out List<string>? candidates))
        {
            candidates = [];
            _plainToHashes[normalizedPlain] = candidates;
        }

        if (!candidates.Contains(normalizedHash, StringComparer.OrdinalIgnoreCase))
            candidates.Add(normalizedHash);
    }
}

public static class Md5TranslateResolver
{
    private static readonly string[] Candidates =
    [
        "textures/Minimap/md5translate.txt",
        "textures/Minimap/md5translate.trs",
        "textures/minimap/md5translate.txt",
        "textures/minimap/md5translate.trs",
        "world/textures/Minimap/md5translate.txt",
        "world/textures/Minimap/md5translate.trs",
        "world/textures/minimap/md5translate.txt",
        "world/textures/minimap/md5translate.trs",
        "Data/textures/Minimap/md5translate.txt",
        "Data/textures/Minimap/md5translate.trs",
    ];

    public static bool TryLoad(
        IEnumerable<string> searchPaths,
        Func<string, bool> archiveFileExists,
        Func<string, byte[]?> archiveReadFile,
        out Md5TranslateIndex? index,
        IEnumerable<string>? extraCandidates = null)
    {
        ArgumentNullException.ThrowIfNull(searchPaths);
        ArgumentNullException.ThrowIfNull(archiveFileExists);
        ArgumentNullException.ThrowIfNull(archiveReadFile);

        index = null;

        Md5TranslateIndex translateIndex = new();
        bool foundAny = false;

        if (extraCandidates is not null)
        {
            foreach (string candidate in extraCandidates)
            {
                if (TryLoadDiskCandidate(searchPaths, candidate, translateIndex, inferDirectoryFromCandidate: true))
                    foundAny = true;

                if (TryLoadArchiveCandidate(candidate, archiveFileExists, archiveReadFile, translateIndex, inferDirectoryFromCandidate: true))
                    foundAny = true;
            }
        }

        foreach (string candidate in Candidates)
        {
            if (TryLoadDiskCandidate(searchPaths, candidate, translateIndex, inferDirectoryFromCandidate: false))
                foundAny = true;

            if (TryLoadArchiveCandidate(candidate, archiveFileExists, archiveReadFile, translateIndex, inferDirectoryFromCandidate: false))
                foundAny = true;
        }

        if (!foundAny)
            return false;

        index = translateIndex;
        return true;
    }

    private static readonly string[] LayeredTxtCandidates =
    [
        "textures/Minimap/md5translate.txt",
        "world/textures/Minimap/md5translate.txt",
        "Data/textures/Minimap/md5translate.txt",
    ];

    private static readonly string[] LayeredTrsCandidates =
    [
        "textures/Minimap/md5translate.trs",
        "world/textures/Minimap/md5translate.trs",
        "Data/textures/Minimap/md5translate.trs",
    ];

    public static bool TryLoadLayered(
        IEnumerable<string> searchPaths,
        Func<string, IEnumerable<byte[]?>> archiveReadFileCopiesLowestFirst,
        out Md5TranslateIndex? index,
        IEnumerable<string>? extraCandidates = null)
    {
        return TryLoadLayered(
            searchPaths,
            archiveReadFileCopiesLowestFirst,
            out index,
            extraCandidates,
            out _);
    }

    /// <summary>
    /// Merges every copy of <c>md5translate.txt</c> and <c>md5translate.trs</c> across all loaded
    /// archives in ascending priority order (base MPQs before expansion/patch MPQs), followed by
    /// loose disk files (highest priority). Higher-priority layers override matching plain keys
    /// while preserving unpatched base entries and keeping lower-priority hashes as fallbacks.
    /// </summary>
    public static bool TryLoadLayered(
        IEnumerable<string> searchPaths,
        Func<string, IEnumerable<byte[]?>> archiveReadFileCopiesLowestFirst,
        out Md5TranslateIndex? index,
        IEnumerable<string>? extraCandidates,
        out IReadOnlyList<string> loadedLayers)
    {
        ArgumentNullException.ThrowIfNull(searchPaths);
        ArgumentNullException.ThrowIfNull(archiveReadFileCopiesLowestFirst);

        index = null;
        Md5TranslateIndex translateIndex = new();
        List<string> layers = [];
        HashSet<string> visitedArchiveKeys = new(StringComparer.OrdinalIgnoreCase);
        HashSet<string> visitedDiskPaths = new(StringComparer.OrdinalIgnoreCase);

        string[] diskRoots = searchPaths
            .Where(static p => !string.IsNullOrWhiteSpace(p))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        // 1. Archive copies lowest-first: standard .txt, then standard .trs.
        foreach (string candidate in LayeredTxtCandidates)
            LoadArchiveCopiesLayered(candidate, archiveReadFileCopiesLowestFirst, translateIndex, inferDirectory: false, visitedArchiveKeys, layers);

        foreach (string candidate in LayeredTrsCandidates)
            LoadArchiveCopiesLayered(candidate, archiveReadFileCopiesLowestFirst, translateIndex, inferDirectory: false, visitedArchiveKeys, layers);

        // 2. Extra archive candidates (e.g. map-specific or listfile-discovered *md5translate*): .txt then .trs.
        if (extraCandidates is not null)
        {
            List<string> extraTxt = [];
            List<string> extraTrs = [];
            List<string> extraOther = [];
            foreach (string raw in extraCandidates)
            {
                if (string.IsNullOrWhiteSpace(raw))
                    continue;

                if (raw.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
                    extraTxt.Add(raw);
                else if (raw.EndsWith(".trs", StringComparison.OrdinalIgnoreCase))
                    extraTrs.Add(raw);
                else
                    extraOther.Add(raw);
            }

            foreach (string candidate in extraTxt)
                LoadArchiveCopiesLayered(candidate, archiveReadFileCopiesLowestFirst, translateIndex, inferDirectory: true, visitedArchiveKeys, layers);

            foreach (string candidate in extraTrs)
                LoadArchiveCopiesLayered(candidate, archiveReadFileCopiesLowestFirst, translateIndex, inferDirectory: true, visitedArchiveKeys, layers);

            foreach (string candidate in extraOther)
                LoadArchiveCopiesLayered(candidate, archiveReadFileCopiesLowestFirst, translateIndex, inferDirectory: true, visitedArchiveKeys, layers);

            // 3a. Loose extra candidates (highest priority for map-specific overrides).
            foreach (string candidate in extraTxt)
                LoadDiskCandidateLayered(diskRoots, candidate, translateIndex, inferDirectory: true, visitedDiskPaths, layers);

            foreach (string candidate in extraTrs)
                LoadDiskCandidateLayered(diskRoots, candidate, translateIndex, inferDirectory: true, visitedDiskPaths, layers);

            foreach (string candidate in extraOther)
                LoadDiskCandidateLayered(diskRoots, candidate, translateIndex, inferDirectory: true, visitedDiskPaths, layers);
        }

        // 3b. Loose standard files applied LAST (highest priority): .txt then .trs.
        foreach (string candidate in LayeredTxtCandidates)
            LoadDiskCandidateLayered(diskRoots, candidate, translateIndex, inferDirectory: false, visitedDiskPaths, layers);

        foreach (string candidate in LayeredTrsCandidates)
            LoadDiskCandidateLayered(diskRoots, candidate, translateIndex, inferDirectory: false, visitedDiskPaths, layers);

        loadedLayers = layers;
        if (layers.Count == 0)
            return false;

        index = translateIndex;
        return true;
    }

    private static void LoadArchiveCopiesLayered(
        string candidate,
        Func<string, IEnumerable<byte[]?>> archiveReadFileCopiesLowestFirst,
        Md5TranslateIndex index,
        bool inferDirectory,
        HashSet<string> visitedArchiveKeys,
        List<string> layers)
    {
        string archiveKey = candidate.Replace('/', '\\').TrimStart('\\');
        if (!visitedArchiveKeys.Add(archiveKey))
            return;

        string? initialDirectory = inferDirectory ? TryInferInitialDirectory(archiveKey, index) : null;
        int copyIndex = 0;
        foreach (byte[]? data in archiveReadFileCopiesLowestFirst(archiveKey))
        {
            if (data is not { Length: > 0 })
                continue;

            using MemoryStream stream = new(data, writable: false);
            int entries = ParseStream(stream, index, initialDirectory, preferOverride: true);
            layers.Add($"mpq[{copyIndex}]:{archiveKey} ({entries} entries)");
            copyIndex++;
        }
    }

    private static void LoadDiskCandidateLayered(
        string[] diskRoots,
        string candidate,
        Md5TranslateIndex index,
        bool inferDirectory,
        HashSet<string> visitedDiskPaths,
        List<string> layers)
    {
        string relative = candidate.Replace('/', Path.DirectorySeparatorChar).Replace('\\', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
        string? initialDirectory = inferDirectory ? TryInferInitialDirectory(candidate.Replace('/', '\\'), index) : null;

        foreach (string basePath in diskRoots)
        {
            string fullPath = Path.GetFullPath(Path.Combine(basePath, relative));
            if (!File.Exists(fullPath) || !visitedDiskPaths.Add(fullPath))
                continue;

            using FileStream stream = File.OpenRead(fullPath);
            int entries = ParseStream(stream, index, initialDirectory, preferOverride: true);
            layers.Add($"loose:{candidate} ({entries} entries)");
        }
    }

    private static bool TryLoadDiskCandidate(
        IEnumerable<string> searchPaths,
        string candidate,
        Md5TranslateIndex index,
        bool inferDirectoryFromCandidate)
    {
        string candidatePath = candidate.Replace('/', Path.DirectorySeparatorChar).Replace('\\', Path.DirectorySeparatorChar);
        string? initialDirectory = inferDirectoryFromCandidate
            ? TryInferInitialDirectory(candidate.Replace('/', '\\'), index)
            : null;

        foreach (string basePath in searchPaths)
        {
            string fullPath = Path.Combine(basePath, candidatePath);
            if (!File.Exists(fullPath))
                continue;

            using FileStream stream = File.OpenRead(fullPath);
            ParseStream(stream, index, initialDirectory);
            return true;
        }

        return false;
    }

    private static bool TryLoadArchiveCandidate(
        string candidate,
        Func<string, bool> archiveFileExists,
        Func<string, byte[]?> archiveReadFile,
        Md5TranslateIndex index,
        bool inferDirectoryFromCandidate)
    {
        string archiveKey = candidate.Replace("/", "\\", StringComparison.Ordinal);
        if (!archiveFileExists(archiveKey))
            return false;

        byte[]? data = archiveReadFile(archiveKey);
        if (data is null)
            return false;

        string? initialDirectory = inferDirectoryFromCandidate ? TryInferInitialDirectory(archiveKey, index) : null;
        using MemoryStream stream = new(data);
        ParseStream(stream, index, initialDirectory);
        return true;
    }

    private static string? TryInferInitialDirectory(string archiveKey, Md5TranslateIndex index)
    {
        if (!archiveKey.Contains("World\\Maps\\", StringComparison.OrdinalIgnoreCase))
            return null;

        string[] parts = archiveKey.Split('\\', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length - 1; i++)
        {
            if (string.Equals(parts[i], "Maps", StringComparison.OrdinalIgnoreCase))
                return index.Normalize(parts[i + 1]).Trim('/');
        }

        return null;
    }

    private static int ParseStream(Stream stream, Md5TranslateIndex index, string? initialDirectory = null, bool preferOverride = false)
    {
        using StreamReader reader = new(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true);
        string? currentDirectory = initialDirectory;
        int parsed = 0;

        while (reader.ReadLine() is { } line)
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;

            string trimmed = line.Trim();
            if (trimmed.StartsWith("#", StringComparison.Ordinal))
                continue;

            if (trimmed.StartsWith("dir:", StringComparison.OrdinalIgnoreCase))
            {
                string directoryName = trimmed[4..].Trim();
                if (!string.IsNullOrWhiteSpace(directoryName))
                    currentDirectory = index.Normalize(directoryName).Trim('/');

                continue;
            }

            if (TrySplitTranslateEntry(trimmed, out string? plainPath, out string? hashedPath))
            {
                AddWithVariants(index, plainPath, hashedPath, currentDirectory, preferOverride);
                parsed++;
            }
        }

        return parsed;
    }

    private static bool TrySplitTranslateEntry(string trimmed, out string plainPath, out string hashedPath)
    {
        int tabIndex = trimmed.IndexOf('\t');
        if (tabIndex >= 0)
        {
            plainPath = trimmed[..tabIndex].Trim();
            hashedPath = trimmed[(tabIndex + 1)..].Trim();
            return !string.IsNullOrWhiteSpace(plainPath) && !string.IsNullOrWhiteSpace(hashedPath);
        }

        int separatorIndex = trimmed.LastIndexOfAny([' ', '\t']);
        if (separatorIndex <= 0 || separatorIndex >= trimmed.Length - 1)
        {
            plainPath = string.Empty;
            hashedPath = string.Empty;
            return false;
        }

        plainPath = trimmed[..separatorIndex].Trim();
        hashedPath = trimmed[(separatorIndex + 1)..].Trim();
        return !string.IsNullOrWhiteSpace(plainPath) && !string.IsNullOrWhiteSpace(hashedPath);
    }

    private static void AddWithVariants(Md5TranslateIndex index, string plainRaw, string hashedRaw, string? currentDirectory, bool preferOverride = false)
    {
        string plain = index.Normalize(plainRaw);
        string hashed = index.Normalize(hashedRaw);

        string plainDirectory = plain.Contains('/') ? string.Empty : (currentDirectory ?? string.Empty);
        string plainPath = !string.IsNullOrEmpty(plainDirectory)
            ? $"textures/minimap/{plainDirectory}/{plain}"
            : (plain.StartsWith("textures/minimap/") || plain.StartsWith("world/textures/minimap/"))
                ? plain
                : $"textures/minimap/{plain}";

        string hashFile = hashed.Contains('/') ? Path.GetFileName(hashed) : hashed;
        string hashedTexturePath = $"textures/minimap/{hashFile}";
        string hashedWorldPath = $"world/textures/minimap/{hashFile}";
        string hashedPluralPath = $"textures/minimaps/{hashFile}";

        string[] hashVariants = [hashedTexturePath, hashedWorldPath, hashedPluralPath];
        if (preferOverride)
        {
            index.AddOrOverrideVariants(plainPath, hashVariants);
        }
        else
        {
            index.Add(plainPath, hashedTexturePath);
            index.Add(plainPath, hashedWorldPath);
            index.Add(plainPath, hashedPluralPath);
        }

        string shortPlain = plain;
        if (!shortPlain.StartsWith("textures/minimap/") && !shortPlain.StartsWith("world/textures/minimap/"))
        {
            if (!string.IsNullOrEmpty(plainDirectory) && !shortPlain.StartsWith(plainDirectory + "/", StringComparison.Ordinal))
                shortPlain = $"{plainDirectory}/{shortPlain}";

            if (preferOverride)
            {
                index.AddOrOverrideVariants(shortPlain, hashVariants);
            }
            else
            {
                index.Add(shortPlain, hashedTexturePath);
                index.Add(shortPlain, hashedWorldPath);
                index.Add(shortPlain, hashedPluralPath);
            }
        }
    }
}