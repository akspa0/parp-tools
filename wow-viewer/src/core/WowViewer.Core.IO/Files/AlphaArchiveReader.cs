namespace WowViewer.Core.IO.Files;

public static class AlphaArchiveReader
{
    public static byte[]? ReadFromMpq(string mpqPath)
    {
        return ReadFromMpq(mpqPath, Enumerable.Empty<string>());
    }

    public static byte[]? ReadFromMpq(string mpqPath, IEnumerable<string> internalNames)
    {
        using MpqArchiveCatalog catalog = new();
        return catalog.ReadPerAssetFileFromPath(mpqPath, internalNames);
    }

    public static byte[]? ReadWithMpqFallback(string filePath)
    {
        if (filePath.EndsWith(".mpq", StringComparison.OrdinalIgnoreCase))
        {
            string basePath = filePath[..^4];
            List<string> candidates = BuildInternalNameCandidates(basePath).ToList();
            using MpqArchiveCatalog catalog = new();
            byte[]? file0Bytes = catalog.ReadFile0FromPath(filePath, candidates.ToArray());
            if (file0Bytes is { Length: > 0 })
                return file0Bytes;

            return ReadFromMpq(filePath, candidates) ?? ReadFromMpq(filePath);
        }

        if (File.Exists(filePath))
            return File.ReadAllBytes(filePath);

        foreach (string extension in new[] { ".MPQ", ".mpq" })
        {
            string mpqPath = filePath + extension;
            if (!File.Exists(mpqPath))
                continue;

            List<string> candidates = BuildInternalNameCandidates(filePath).ToList();
            using MpqArchiveCatalog catalog = new();
            byte[]? file0Bytes = catalog.ReadFile0FromPath(mpqPath, candidates.ToArray());
            if (file0Bytes is { Length: > 0 })
                return file0Bytes;

            return ReadFromMpq(mpqPath, candidates);
        }

        return null;
    }

    public static IEnumerable<string> BuildInternalNameCandidates(string filePath)
    {
        string? fileName = Path.GetFileName(filePath);
        if (string.IsNullOrEmpty(fileName))
            yield break;

        yield return fileName;

        string[] parts = filePath.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        int worldIndex = Array.FindIndex(parts, static part => string.Equals(part, "World", StringComparison.OrdinalIgnoreCase));
        if (worldIndex >= 0 && worldIndex + 2 < parts.Length && string.Equals(parts[worldIndex + 1], "Maps", StringComparison.OrdinalIgnoreCase))
        {
            string relative = string.Join('\\', parts.Skip(worldIndex));
            yield return relative;

            string? mapName = parts.ElementAtOrDefault(worldIndex + 2);
            if (!string.IsNullOrWhiteSpace(mapName))
            {
                yield return $"{mapName}\\{fileName}";
                yield return $"World\\Maps\\{mapName}\\{fileName}";
            }

            yield break;
        }

        if (worldIndex >= 0)
        {
            for (int start = worldIndex; start < parts.Length - 1; start++)
                yield return string.Join('\\', parts.Skip(start));
        }

        string? inferredMapName = Path.GetFileNameWithoutExtension(fileName);
        if (!string.IsNullOrWhiteSpace(inferredMapName))
        {
            yield return $"{inferredMapName}\\{fileName}";
            yield return $"World\\Maps\\{inferredMapName}\\{fileName}";
        }
    }
}
