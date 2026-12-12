using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Per-tile donor signals: WDL 17x17 outer + 16x16 inner heights, plus MCLY texture ids and alpha
/// flags. Texture ids/flags are empty until the MCLY lane lands (Spec 315 P4).
/// </summary>
public sealed record DonorSignalRecord(
    string Map,
    int TileX,
    int TileY,
    short[] OuterHeights,
    short[] InnerHeights,
    IReadOnlyList<int> TextureIds,
    IReadOnlyList<int> AlphaFlags);

/// <summary>Read seam for donor signals. Spec 313's C# datastore reader plugs in behind this later.</summary>
public interface IDonorSignalResolver
{
    DonorSignalRecord? Resolve(string map, int tileX, int tileY);
}

/// <summary>
/// File/MPQ-backed resolver over the T014 inventory. The index is keyed by
/// <c>"<map>/<tx>_<ty>"</c> with an ordinal comparer; no datastore reads here.
/// </summary>
public sealed class FileDonorSignalResolver : IDonorSignalResolver
{
    private readonly IReadOnlyDictionary<string, WdlTileSummary> _index;

    public FileDonorSignalResolver(IReadOnlyDictionary<string, WdlTileSummary> index)
    {
        ArgumentNullException.ThrowIfNull(index);
        _index = new Dictionary<string, WdlTileSummary>(index, StringComparer.Ordinal);
    }

    /// <summary>Builds the index deterministically with an ordinal string comparer.</summary>
    public static FileDonorSignalResolver FromWdlSummaries(IEnumerable<(string Map, WdlTileSummary Tile)> tiles)
    {
        ArgumentNullException.ThrowIfNull(tiles);
        var index = new Dictionary<string, WdlTileSummary>(StringComparer.Ordinal);
        foreach (var (map, tile) in tiles)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(map);
            ArgumentNullException.ThrowIfNull(tile);
            index[Key(map, tile.TileX, tile.TileY)] = tile;
        }
        return new FileDonorSignalResolver(index);
    }

    private static string Key(string map, int tileX, int tileY) => $"{map}/{tileX}_{tileY}";

    public DonorSignalRecord? Resolve(string map, int tileX, int tileY)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(map);
        if (!_index.TryGetValue(Key(map, tileX, tileY), out var tile) || tile is null)
            return null;

        return new DonorSignalRecord(
            map,
            tile.TileX,
            tile.TileY,
            (short[])tile.OuterHeights.Clone(),
            (short[])tile.InnerHeights.Clone(),
            Array.Empty<int>(),
            Array.Empty<int>());
    }
}
