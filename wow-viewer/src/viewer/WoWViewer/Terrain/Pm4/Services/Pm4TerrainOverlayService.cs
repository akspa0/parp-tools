using System.Numerics;
using Silk.NET.OpenGL;
using WoWViewer.DataSources;
using WoWViewer.Logging;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using static WoWViewer.Terrain.Pm4OverlayCacheCodec;
using static WoWViewer.Terrain.Pm4OverlayGeometry;

namespace WoWViewer.Terrain.Pm4.Services;

internal sealed class Pm4TerrainOverlayService : IDisposable
{
    private const int TileRadius = 1;

    private readonly Pm4TerrainOverlayRenderer _renderer = new();
    private readonly Dictionary<(int tileX, int tileY), string> _loosePaths = new();
    private MapSource? _map;
    private Task<Dictionary<(int tileX, int tileY), Pm4TerrainTileMesh?>>? _load;
    private CancellationTokenSource? _cancellation;
    private (int minTileX, int minTileY, int maxTileX, int maxTileY)? _requestedWindow;
    private Dictionary<(int tileX, int tileY), Pm4TerrainTileMesh?> _loaded = new();

    public void Render(
        GL gl, IDataSource? source, string mapName, Vector3 cameraPosition,
        in Matrix4x4 view, in Matrix4x4 projection, bool showPm4, bool showTerrain, bool xRay)
    {
        var visibleTiles = Update(source, mapName, cameraPosition, showPm4, showTerrain);
        _renderer.Render(gl, visibleTiles, view * projection, xRay);
    }

    // Load and retain the current camera window independently of PM4 object coverage.
    internal IReadOnlyList<Pm4TerrainTileMesh> Update(
        IDataSource? source, string mapName, Vector3 cameraPosition, bool showPm4, bool showTerrain)
    {
        if (_map is not null && (!ReferenceEquals(source, _map.Source)
            || !string.Equals(_map.Name, mapName, StringComparison.OrdinalIgnoreCase)))
        {
            _loosePaths.Clear();
            Invalidate();
        }

        if (!showPm4 || !showTerrain || (source is null && _loosePaths.Count == 0) || string.IsNullOrWhiteSpace(mapName))
            return [];

        _map ??= new MapSource(source, mapName);
        if (_load is { IsCompleted: true })
        {
            _loaded = _load.GetAwaiter().GetResult();
            _load = null;
            _cancellation?.Dispose();
            _cancellation = null;
        }

        var window = GetPm4CameraWindow(cameraPosition, TileRadius);
        if (_load is null && _requestedWindow != window)
        {
            _requestedWindow = window;
            var map = _map;
            var retained = _loaded;
            var loosePaths = _loosePaths
                .Where(entry => IsPm4TileInsideCameraWindow(entry.Key.tileX, entry.Key.tileY, window))
                .ToDictionary();
            _cancellation = new CancellationTokenSource();
            CancellationToken token = _cancellation.Token;
            _load = Task.Run(() => LoadWindow(map, window, retained, loosePaths, token));
        }

        return _loaded.Values
            .OfType<Pm4TerrainTileMesh>()
            .Where(tile => IsPm4TileInsideCameraWindow(tile.TileX, tile.TileY, window))
            .ToArray();
    }

    internal bool RegisterLooseTile(string path, Pm4ResearchDocument document)
    {
        if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int first, out int second)
            || !TryMapPm4FileTileToTerrainTile(first, second, out int tileX, out int tileY)
            || !ReadMprr(document).Any(static block => block.IsLeaf && block.BoundsOrdered))
            return false;

        _loosePaths[(tileX, tileY)] = path;
        Invalidate();
        return true;
    }

    internal void Invalidate()
    {
        _cancellation?.Cancel();
        _cancellation?.Dispose();
        _cancellation = null;
        _map = null;
        _load = null;
        _requestedWindow = null;
        _loaded = new();
    }

    public void Dispose()
    {
        Invalidate();
        _loosePaths.Clear();
        _renderer.Dispose();
    }

    private static Dictionary<(int tileX, int tileY), Pm4TerrainTileMesh?> LoadWindow(
        MapSource map, (int minTileX, int minTileY, int maxTileX, int maxTileY) window,
        Dictionary<(int tileX, int tileY), Pm4TerrainTileMesh?> retained,
        Dictionary<(int tileX, int tileY), string> loosePaths, CancellationToken token)
    {
        var loaded = new Dictionary<(int tileX, int tileY), Pm4TerrainTileMesh?>();
        try
        {
            for (int y = window.minTileY; y <= window.maxTileY; y++)
            {
                for (int x = window.minTileX; x <= window.maxTileX; x++)
                {
                    token.ThrowIfCancellationRequested();
                    var key = (x, y);
                    if (!retained.TryGetValue(key, out var tile))
                    {
                        if (loosePaths.TryGetValue(key, out string? path))
                            tile = LoadTile(map, key, path, loose: true);
                        else if (map.Pm4Paths.Value.TryGetValue(key, out path))
                            tile = LoadTile(map, key, path, loose: false);
                    }
                    loaded.Add(key, tile);
                }
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            // A reload or scene disposal has already discarded this window.
        }
        catch (Exception ex)
        {
            ViewerLog.Important(ViewerLog.Category.Terrain, $"[PM4 Terrain] Window load failed: {ex.Message}");
        }
        return loaded;
    }

    private static Pm4TerrainTileMesh? LoadTile(
        MapSource map, (int tileX, int tileY) key, string path, bool loose)
    {
        try
        {
            byte[]? bytes = loose ? File.ReadAllBytes(path) : map.Source?.ReadFile(path);
            if (bytes is not { Length: > 0 })
                return null;

            Pm4ResearchDocument document = Pm4ResearchReader.Read(bytes, path);
            MprrTerrainGrid grid = MprrTerrainGrid.Build(ReadMprr(document));
            if (grid.LeafCount == 0)
                return null;

            LkAdtData? donor = map.ReadDonor(key.tileX, key.tileY, loose ? path : null);
            var mesh = Pm4TerrainTileMesh.FromDonor(key.tileX, key.tileY, grid, donor);
            if (mesh is not null)
                return mesh;

            // WDL's MAOF indices use file order, like ADTs and PM4s.
            WdlTileSummary? wdlTile = null;
            map.Wdl.Value?.TryGetTile(key.tileY, key.tileX, out wdlTile);
            Vector3[] contacts = document.KnownChunks.Mprl
                .Select(static point => Pm4CoordinateService.MprlToAdtPlacement(point.Position))
                .Where(static point => float.IsFinite(point.X) && float.IsFinite(point.Y) && float.IsFinite(point.Z))
                .ToArray();
            return Pm4TerrainTileMesh.FromFallback(key.tileX, key.tileY, grid, wdlTile, contacts);
        }
        catch (Exception ex)
        {
            ViewerLog.Important(ViewerLog.Category.Terrain, $"[PM4 Terrain] Could not load '{path}': {ex.Message}");
            return null;
        }
    }

    private static IReadOnlyList<MprrBlock16> ReadMprr(Pm4ResearchDocument document)
    {
        Pm4ChunkRecord? chunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        return chunk is null ? [] : Pm4MprrAnalyzer.ParseBlocks(chunk.Payload);
    }

    private sealed class MapSource
    {
        public MapSource(IDataSource? source, string name)
        {
            Source = source;
            Name = name;
            Pm4Paths = new(BuildPm4Paths);
            Wdl = new(ReadWdl);
        }

        public IDataSource? Source { get; }
        public string Name { get; }
        public Lazy<Dictionary<(int tileX, int tileY), string>> Pm4Paths { get; }
        public Lazy<WdlSummary?> Wdl { get; }

        private Dictionary<(int tileX, int tileY), string> BuildPm4Paths()
        {
            var paths = new Dictionary<(int tileX, int tileY), string>();
            foreach (string path in Source?.GetFileList(".pm4") ?? [])
            {
                if (IsMapPm4Path(path, Name)
                    && Pm4CoordinateService.TryParseTileCoordinates(path, out int first, out int second)
                    && TryMapPm4FileTileToTerrainTile(first, second, out int tileX, out int tileY))
                    paths.TryAdd((tileX, tileY), path);
            }
            return paths;
        }

        public LkAdtData? ReadDonor(int tileX, int tileY, string? loosePath)
        {
            try
            {
                string name = $"{Name}_{tileY}_{tileX}.adt";
                string folder = $"World\\Maps\\{Name}";
                byte[]? bytes = null;
                if (loosePath is not null)
                {
                    string companion = Path.ChangeExtension(loosePath, ".adt");
                    if (!File.Exists(companion))
                        companion = Path.Combine(Path.GetDirectoryName(loosePath) ?? string.Empty, name);
                    if (File.Exists(companion))
                        bytes = File.ReadAllBytes(companion);
                }

                bytes ??= Source?.ReadFile($"{folder}\\{name}");
                if (bytes is null && (tileX < 10 || tileY < 10))
                    bytes = Source?.ReadFile($"{folder}\\{Name}_{tileY:00}_{tileX:00}.adt");

                return bytes is { Length: > 0 } ? LkAdtReader.Read(bytes, null, null, tileX, tileY) : null;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
            {
                ViewerLog.Info(ViewerLog.Category.Terrain,
                    $"[PM4 Terrain] Companion ADT unavailable for tile ({tileX},{tileY}): {ex.Message}");
                return null;
            }
        }

        private WdlSummary? ReadWdl()
        {
            try
            {
                if (Source is not null
                    && WdlDataSourceResolver.TryReadWdlBytes(Source, Name, out byte[]? bytes, out string? path)
                    && bytes is { Length: > 0 })
                {
                    using var stream = new MemoryStream(bytes, writable: false);
                    return WdlSummaryReader.Read(stream, path ?? Name);
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException)
            {
                ViewerLog.Info(ViewerLog.Category.Terrain, $"[PM4 Terrain] WDL unavailable for '{Name}': {ex.Message}");
            }
            return null;
        }
    }
}
