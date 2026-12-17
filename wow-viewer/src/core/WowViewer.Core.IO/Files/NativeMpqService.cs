namespace WowViewer.Core.IO.Files;

/// <summary>
/// Epic 320: the MPQ catalog is consolidated on <see cref="MpqArchiveCatalog"/> (the superset:
/// bzip2, <c>ReadFileCopiesLowestFirst</c>, <c>IArchiveFileSourceResolver</c>, deterministic
/// ordering, nested wrapper scanning). This factory now returns the single implementation.
/// </summary>
public sealed class NativeMpqServiceFactory : IArchiveCatalogFactory
{
    public IArchiveCatalog Create() => new MpqArchiveCatalog();
}

/// <summary>
/// Epic 320: thin compatibility wrapper over <see cref="MpqArchiveCatalog"/>. It keeps the
/// historical <see cref="NativeMpqService"/> type name for the existing tool call sites and the
/// <see cref="ListFiles"/> helper; it contains no MPQ parsing of its own.
/// </summary>
public sealed class NativeMpqService : IArchiveCatalog
{
    private readonly MpqArchiveCatalog _inner = new();

    public void LoadArchives(IEnumerable<string> searchPaths) => _inner.LoadArchives(searchPaths);

    public bool FileExists(string virtualPath) => _inner.FileExists(virtualPath);

    public byte[]? ReadFile(string virtualPath) => _inner.ReadFile(virtualPath);

    public void LoadListfile(string path) => _inner.LoadListfile(path);

    public void LoadListfileEntries(IEnumerable<string> entries) => _inner.LoadListfileEntries(entries);

    public IReadOnlyList<string> ExtractInternalListfiles() => _inner.ExtractInternalListfiles();

    public IReadOnlyList<string> GetAllKnownFiles() => _inner.GetAllKnownFiles();

    public IEnumerable<byte[]?> ReadFileCopiesLowestFirst(string virtualPath) =>
        _inner.ReadFileCopiesLowestFirst(virtualPath);

    /// <summary>Pattern-filtered view of <see cref="GetAllKnownFiles"/> (compatibility helper).</summary>
    public List<string> ListFiles(string pattern = "*")
    {
        IReadOnlyList<string> all = _inner.GetAllKnownFiles();
        if (pattern == "*" || pattern == "*.*")
        {
            return all.ToList();
        }

        return all.Where(file => DoesMatchPattern(file, pattern)).ToList();
    }

    private static bool DoesMatchPattern(string filename, string pattern)
    {
        if (pattern == "*" || pattern == "*.*") return true;
        if (pattern.StartsWith("*") && pattern.EndsWith("*"))
            return filename.Contains(pattern.Trim('*'), StringComparison.OrdinalIgnoreCase);
        if (pattern.StartsWith("*"))
            return filename.EndsWith(pattern.TrimStart('*'), StringComparison.OrdinalIgnoreCase);
        if (pattern.EndsWith("*"))
            return filename.StartsWith(pattern.TrimEnd('*'), StringComparison.OrdinalIgnoreCase);

        return filename.Equals(pattern, StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose() => _inner.Dispose();
}
