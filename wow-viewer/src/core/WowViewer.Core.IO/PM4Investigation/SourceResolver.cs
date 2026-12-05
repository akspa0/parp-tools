namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>
/// Resolves a tile's sources from a repository-relative root. Missing companions are recorded as
/// <see cref="SourceAvailability.Missing"/> rather than substituted from another root.
/// </summary>
public sealed class SourceResolver
{
    private readonly string _rootDirectory;
    private readonly string _mapName;
    private readonly string _buildIdentity;

    public SourceResolver(string rootDirectory, string mapName = "development", string buildIdentity = "development")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        _rootDirectory = rootDirectory;
        _mapName = mapName;
        _buildIdentity = buildIdentity;
    }

    public string RootDirectory => _rootDirectory;

    public string MapName => _mapName;

    public IReadOnlyList<SourceAsset> ResolveTile(string tileLabel)
    {
        if (!TileCoordinateMap.TryParse(tileLabel, out int fileX, out int fileY, out _, out _))
            throw new ArgumentException($"Invalid tile label '{tileLabel}'.", nameof(tileLabel));

        string mapDir = $"World/Maps/{_mapName}";
        string stem = $"{_mapName}_{fileX}_{fileY}";
        var result = new List<SourceAsset>
        {
            SourceAsset.FromFile(_rootDirectory, $"{mapDir}/{stem}.pm4", SourceRole.Pm4Classification, _buildIdentity),
            SourceAsset.FromFile(_rootDirectory, $"{mapDir}/{stem}.adt", SourceRole.NativeAdtHeight, _buildIdentity),
            SourceAsset.FromFile(_rootDirectory, $"{mapDir}/{_mapName}.wdl", SourceRole.WdlHeight, _buildIdentity),
            SourceAsset.FromFile(_rootDirectory, $"World/Textures/Minimap/{stem}.png", SourceRole.MinimapReference, _buildIdentity)
        };
        return result;
    }

    public static string Pm4Path(string rootDirectory, string mapName, string tileLabel)
        => ResolvePath(rootDirectory, mapName, tileLabel, "pm4");

    public static string AdtPath(string rootDirectory, string mapName, string tileLabel)
        => ResolvePath(rootDirectory, mapName, tileLabel, "adt");

    private static string ResolvePath(string rootDirectory, string mapName, string tileLabel, string extension)
    {
        if (!TileCoordinateMap.TryParse(tileLabel, out int fileX, out int fileY, out _, out _))
            throw new ArgumentException($"Invalid tile label '{tileLabel}'.", nameof(tileLabel));

        return Path.Combine(
            rootDirectory, "World", "Maps", mapName,
            TileCoordinateMap.FileName(mapName, fileX, fileY, extension));
    }
}
