using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

public enum ClientMapFormat
{
    StandardLK,
    Alpha053,
}

public sealed record DiscoveredMapInfo(
    string Directory,
    string DisplayName,
    int? MapId,
    ClientMapFormat Format,
    int OccupiedTileCount,
    int WdtTileCount,
    int HiddenAdtTileCount,
    int ResolvableMinimapCount,
    int TotalMapMinimapCount,
    IReadOnlyList<(int X, int Y)> OccupiedTiles,
    IReadOnlyList<string> DiscoverySources);

/// <summary>
/// Viewer-identical client data session backed by <see cref="ArchiveCatalogBootstrapper"/>,
/// <see cref="MpqArchiveCatalog"/>, loose-file overlay reads, <see cref="LayeredMd5TranslateLoader"/>,
/// WDT-independent root ADT discovery, and <see cref="MapDbcDiscovery"/>.
/// </summary>
public sealed class ViewerClientSession : IDisposable
{
    private readonly MpqArchiveCatalog _catalog;
    private readonly string[] _looseRoots;
    private readonly Dictionary<string, HashSet<(int X, int Y)>> _indexedRootAdts = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, HashSet<string>> _indexedAdtSources = new(StringComparer.OrdinalIgnoreCase);
    private bool _disposed;

    public string ClientRoot { get; }
    public IArchiveCatalog Catalog => _catalog;
    public ArchiveCatalogBootstrapResult BootstrapResult { get; }
    public int InternalListfileCount => BootstrapResult.InternalFiles.Count;
    public int KnownFileCount => BootstrapResult.KnownFiles.Count;
    public LayeredMd5TranslateIndex LayeredMd5Index { get; }
    public int Md5TranslateLayerCount => LayeredMd5Index.LayerCount;
    public int Md5TranslateEntryCount => LayeredMd5Index.EntryCount;

    public ViewerClientSession(string clientRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(clientRoot);
        string fullRoot = Path.GetFullPath(clientRoot);
        if (!Directory.Exists(fullRoot))
            throw new DirectoryNotFoundException($"Client root directory not found: {fullRoot}");

        ClientRoot = fullRoot;
        string dataDir = Path.Combine(fullRoot, "Data");
        _looseRoots = Directory.Exists(dataDir) ? [fullRoot, dataDir] : [fullRoot];

        List<string> archiveRoots = MapDiscoveryHelpers.BuildArchiveSearchRoots(fullRoot);
        _catalog = new MpqArchiveCatalog();
        BootstrapResult = ArchiveCatalogBootstrapper.Bootstrap(
            _catalog,
            archiveRoots,
            new ArchiveCatalogBootstrapOptions(
                LoadCachedEntries: false,
                PersistListfileCache: false));

        LayeredMd5Index = LayeredMd5TranslateLoader.Load(_catalog, _looseRoots, BootstrapResult.AllFiles);
        MapDiscoveryHelpers.IndexRootAdts(BootstrapResult.AllFiles, _looseRoots, _indexedRootAdts, _indexedAdtSources);
    }

    public bool FileExists(string virtualPath)
    {
        if (string.IsNullOrWhiteSpace(virtualPath))
            return false;

        return TryResolveLoosePath(virtualPath, out _)
            || _catalog.FileExists(MapDiscoveryHelpers.NormalizeVirtualPath(virtualPath));
    }

    public byte[]? ReadFile(string virtualPath)
    {
        if (string.IsNullOrWhiteSpace(virtualPath))
            return null;

        if (TryResolveLoosePath(virtualPath, out string? loosePath) && loosePath is not null)
        {
            try { return File.ReadAllBytes(loosePath); }
            catch { }
        }

        return _catalog.ReadFile(MapDiscoveryHelpers.NormalizeVirtualPath(virtualPath));
    }

    public IReadOnlyList<DiscoveredMapInfo> DiscoverMaps(
        string? buildVersion = null,
        IEnumerable<string>? explicitMaps = null)
    {
        Dictionary<string, CandidateMap> candidates = new(StringComparer.OrdinalIgnoreCase);

        // Source 1: Pre-indexed root *.adt map folders (MPQ internal listfiles + loose folders)
        foreach ((string mapDir, HashSet<string> sources) in _indexedAdtSources)
        {
            foreach (string src in sources)
                AddCandidate(candidates, mapDir, null, null, src);
        }

        // Source 2: *.wdt / *.wdt.mpq from MPQ listfiles + Alpha scans + loose folders
        foreach (string file in BootstrapResult.AllFiles)
        {
            if (TryExtractMapDirectoryFromWdtPath(file, out string? mapDir) && mapDir is not null)
                AddCandidate(candidates, mapDir, null, null, "catalog");
        }

        foreach (string looseMapDir in MapDiscoveryHelpers.EnumerateLooseWdtMapDirectories(_looseRoots))
            AddCandidate(candidates, looseMapDir, null, null, "loose");

        // Source 3: Map.dbc via DbClientFileReader + DBCD (best-effort)
        foreach (DbcMapEntry entry in MapDbcDiscovery.TryReadMapEntries(ReadFile, _catalog, buildVersion))
            AddCandidate(candidates, entry.Directory, entry.DisplayName, entry.MapId, "map.dbc");

        // Source 4: Layered md5translate.txt / .trs map directories
        foreach (string mapDir in LayeredMd5Index.GetAllMapDirectories())
            AddCandidate(candidates, mapDir, null, null, "md5translate");

        // Source 5: Explicit caller overrides
        if (explicitMaps is not null)
        {
            foreach (string mapDir in explicitMaps)
            {
                string trimmed = mapDir.Trim();
                if (!string.IsNullOrEmpty(trimmed))
                    AddCandidate(candidates, trimmed, null, null, "explicit");
            }
        }

        List<DiscoveredMapInfo> results = [];
        foreach (CandidateMap candidate in candidates.Values.OrderBy(static c => c.Directory, StringComparer.OrdinalIgnoreCase))
        {
            DiscoveredMapInfo? info = TryInspectCandidate(candidate);
            if (info is not null)
                results.Add(info);
        }

        return results;
    }

    public DiscoveredMapInfo? TryInspectMap(string mapDirectory, string? buildVersion = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapDirectory);
        string dir = mapDirectory.Trim();

        CandidateMap candidate = new(dir);
        candidate.Sources.Add("explicit");

        if (_indexedAdtSources.TryGetValue(dir, out HashSet<string>? adtSources))
        {
            foreach (string src in adtSources)
                candidate.Sources.Add(src);
        }

        foreach (DbcMapEntry entry in MapDbcDiscovery.TryReadMapEntries(ReadFile, _catalog, buildVersion))
        {
            if (string.Equals(entry.Directory, dir, StringComparison.OrdinalIgnoreCase))
            {
                candidate.MapId = entry.MapId;
                candidate.DisplayName = entry.DisplayName;
                candidate.Sources.Add("map.dbc");
                break;
            }
        }

        return TryInspectCandidate(candidate);
    }

    public bool TryResolveMinimapBlpPath(string map, int x, int y, out string? resolvedPath)
    {
        foreach (string candidate in EnumerateMinimapVirtualPaths(map, x, y))
        {
            if (FileExists(candidate))
            {
                resolvedPath = candidate;
                return true;
            }
        }

        resolvedPath = null;
        return false;
    }

    public byte[]? TryReadMinimapBlp(string map, int x, int y, out string? resolvedPath)
    {
        foreach (string candidate in EnumerateMinimapVirtualPaths(map, x, y))
        {
            byte[]? data = ReadFile(candidate);
            if (data is { Length: > 0 })
            {
                resolvedPath = candidate;
                return data;
            }
        }

        resolvedPath = null;
        return null;
    }

    public static IReadOnlyList<string> ExtractMapDirectoriesFromMd5Index(Md5TranslateIndex index) =>
        MapDiscoveryHelpers.ExtractMapDirectoriesFromMd5Index(index);

    public static bool TryExtractMapDirectoryFromWdtPath(string path, out string? mapDirectory) =>
        MapDiscoveryHelpers.TryExtractMapDirectoryFromWdtPath(path, out mapDirectory);

    public void Dispose()
    {
        if (_disposed) return;
        _catalog.Dispose();
        _disposed = true;
    }

    private IEnumerable<string> EnumerateMinimapVirtualPaths(string map, int x, int y)
    {
        string[] primaryCandidates = MapDiscoveryHelpers.BuildPrimaryMinimapCandidates(map, x, y);
        foreach (string plain in primaryCandidates)
        {
            foreach (string hash in LayeredMd5Index.GetHashCandidates(plain))
            {
                foreach (string hashPath in MapDiscoveryHelpers.EnumerateHashPaths(hash))
                    yield return hashPath;
            }
        }

        foreach (string candidate in primaryCandidates)
            yield return MapDiscoveryHelpers.NormalizeVirtualPath(candidate);
    }

    private DiscoveredMapInfo? TryInspectCandidate(CandidateMap candidate)
    {
        string dir = candidate.Directory;
        string wdtPath = $"World\\Maps\\{dir}\\{dir}.wdt";
        byte[]? wdtBytes = ReadFile(wdtPath);
        IReadOnlyList<(int X, int Y)> md5TileCoords = LayeredMd5Index.GetTileCoordinatesForMap(dir);

        if (wdtBytes is { Length: > 0 } && AlphaWdtReader.IsAlphaWdt(wdtBytes))
        {
            List<(int X, int Y)> alphaTiles = AlphaWdtReader.ReadExistingTiles(wdtBytes).OrderBy(static t => t.Y).ThenBy(static t => t.X).ToList();
            (int tileMmCount, int totalMmCount) = CountResolvableMinimaps(dir, alphaTiles, md5TileCoords);
            return new DiscoveredMapInfo(
                dir,
                string.IsNullOrWhiteSpace(candidate.DisplayName) ? dir : candidate.DisplayName!,
                candidate.MapId,
                ClientMapFormat.Alpha053,
                alphaTiles.Count,
                alphaTiles.Count,
                0,
                tileMmCount,
                totalMmCount,
                alphaTiles,
                candidate.Sources.OrderBy(static s => s, StringComparer.OrdinalIgnoreCase).ToArray());
        }

        // Standard LK (or WDT-less map): merge WDT MAIN + catalog/loose ADTs + md5translate-probed ADTs.
        HashSet<(int X, int Y)> wdtTiles = [];
        if (wdtBytes is { Length: > 0 })
        {
            try
            {
                using MemoryStream ms = new(wdtBytes, writable: false);
                MapFileSummary summary = MapFileSummaryReader.Read(ms, wdtPath);
                foreach (WdtTileCoordinate tile in WdtTileIndexReader.ReadOccupiedTiles(ms, summary))
                    wdtTiles.Add((tile.TileX, tile.TileY));
            }
            catch
            {
                // Unreadable WDT must not hide valid loose/MPQ ADTs.
            }
        }

        HashSet<(int X, int Y)> adtTiles = [];
        if (_indexedRootAdts.TryGetValue(dir, out HashSet<(int X, int Y)>? preIndexed))
            adtTiles.UnionWith(preIndexed);

        foreach ((int x, int y) in wdtTiles)
        {
            if (adtTiles.Contains((x, y)) || FileExists($"World\\Maps\\{dir}\\{dir}_{x}_{y}.adt"))
                adtTiles.Add((x, y));
        }

        foreach ((int x, int y) in md5TileCoords)
        {
            if (!adtTiles.Contains((x, y)) && FileExists($"World\\Maps\\{dir}\\{dir}_{x}_{y}.adt"))
                adtTiles.Add((x, y));
        }

        List<(int X, int Y)> orderedTiles = adtTiles.OrderBy(static t => t.Y).ThenBy(static t => t.X).ToList();
        int hiddenAdtCount = orderedTiles.Count(t => !wdtTiles.Contains(t));
        (int resolvableMm, int totalMapMm) = CountResolvableMinimaps(dir, orderedTiles, md5TileCoords);

        if (orderedTiles.Count == 0 && totalMapMm == 0 && wdtBytes is null)
            return null;

        return new DiscoveredMapInfo(
            dir,
            string.IsNullOrWhiteSpace(candidate.DisplayName) ? dir : candidate.DisplayName!,
            candidate.MapId,
            ClientMapFormat.StandardLK,
            orderedTiles.Count,
            wdtTiles.Count,
            hiddenAdtCount,
            resolvableMm,
            totalMapMm,
            orderedTiles,
            candidate.Sources.OrderBy(static s => s, StringComparer.OrdinalIgnoreCase).ToArray());
    }

    private (int TileMinimapCount, int TotalMapMinimapCount) CountResolvableMinimaps(
        string mapDir,
        IReadOnlyList<(int X, int Y)> occupiedTiles,
        IReadOnlyList<(int X, int Y)> md5TileCoords)
    {
        HashSet<(int X, int Y)> resolvedTiles = [];
        int tileMinimapCount = 0;

        foreach ((int x, int y) in occupiedTiles)
        {
            if (TryResolveMinimapBlpPath(mapDir, x, y, out _))
            {
                tileMinimapCount++;
                resolvedTiles.Add((x, y));
            }
        }

        int totalMapMinimapCount = tileMinimapCount;
        foreach ((int x, int y) in md5TileCoords)
        {
            if (resolvedTiles.Contains((x, y)))
                continue;

            if (TryResolveMinimapBlpPath(mapDir, x, y, out _))
            {
                resolvedTiles.Add((x, y));
                totalMapMinimapCount++;
            }
        }

        return (tileMinimapCount, totalMapMinimapCount);
    }

    private bool TryResolveLoosePath(string virtualPath, out string? fullPath)
    {
        string relative = virtualPath.Replace('/', Path.DirectorySeparatorChar)
            .Replace('\\', Path.DirectorySeparatorChar)
            .TrimStart(Path.DirectorySeparatorChar);

        foreach (string root in _looseRoots)
        {
            string candidate = Path.Combine(root, relative);
            if (File.Exists(candidate))
            {
                fullPath = candidate;
                return true;
            }
        }

        fullPath = null;
        return false;
    }

    private static void AddCandidate(
        Dictionary<string, CandidateMap> candidates,
        string directory,
        string? displayName,
        int? mapId,
        string source)
    {
        if (!candidates.TryGetValue(directory, out CandidateMap? candidate))
        {
            candidate = new CandidateMap(directory);
            candidates[directory] = candidate;
        }

        if (!string.IsNullOrWhiteSpace(displayName) && string.IsNullOrWhiteSpace(candidate.DisplayName))
            candidate.DisplayName = displayName;

        if (mapId.HasValue && !candidate.MapId.HasValue)
            candidate.MapId = mapId;

        candidate.Sources.Add(source);
    }

    private sealed class CandidateMap(string directory)
    {
        public string Directory { get; } = directory;
        public string? DisplayName { get; set; }
        public int? MapId { get; set; }
        public HashSet<string> Sources { get; } = new(StringComparer.OrdinalIgnoreCase);
    }
}
