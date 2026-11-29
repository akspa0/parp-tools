using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using WowViewer.Core.IO.Mdx;
using WoWViewer.DataSources;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using Silk.NET.OpenGL;
using WowViewer.Core.IO.Mdx;
using WowViewer.Core.Runtime.M2;
using WowViewer.Core.Runtime.World;
using WowViewer.Core.IO.Converters;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.M2Chunked;
using WowViewer.Core.IO.M2Era1121;
using WoWViewer.Terrain.Streaming;

namespace WoWViewer.Terrain;



/// <summary>
/// Centralized asset manager for world scene rendering.
/// Ensures each model and texture is loaded exactly once into GPU memory,
/// then instanced via transforms for all placements.
/// 
/// Ownership: WorldAssetManager owns all GPU resources (renderers, textures).
/// WorldScene owns the instance lists (transforms) and delegates rendering here.
/// </summary>
public class WorldAssetManager : IDisposable
{
    private readonly GL _gl;
    private readonly IDataSource? _dataSource;
    private readonly ReplaceableTextureResolver? _texResolver;
    private string? _buildVersion;
    private bool _enableRuntimeWmoGroupVisibility = true;
    private bool _enableRuntimeWmoGroupLiquids = true;
    private bool _objectWireframeEnabled;

    // ── Shared caches ──────────────────────────────────────────────────

    // Model path (normalized) → loaded renderer (null = load attempted but failed)
    private readonly Dictionary<string, IModelRenderer?> _mdxModels = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, WmoRenderer?> _wmoModels = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, WmoMeshSummary> _wmoMeshSummaries = new(StringComparer.OrdinalIgnoreCase);
    // WMOs whose bytes could not be parsed. Remembered so bounds/summary queries, which run per
    // placement and per scene rebuild, do not re-read and re-parse (and re-log) the same file every call.
    private readonly ConcurrentDictionary<string, byte> _unloadableWmoKeys = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, MdxCollisionMeshSummary?> _mdxCollisionSummaries = new(StringComparer.OrdinalIgnoreCase);

    // LRU tracking — keys ordered by last access time (most recent at end)
    private readonly LinkedList<string> _mdxLru = new();
    private readonly Dictionary<string, LinkedListNode<string>> _mdxLruMap = new(StringComparer.OrdinalIgnoreCase);
    private readonly LinkedList<string> _wmoLru = new();
    private readonly Dictionary<string, LinkedListNode<string>> _wmoLruMap = new(StringComparer.OrdinalIgnoreCase);
    // World placements keep instance references long after the initial tile-load callback.
    // Bounded renderer eviction causes placed objects to disappear until the tile reloads,
    // so renderer residency defaults to unlimited while the raw file-data cache stays bounded.
    private static readonly int MaxMdxCached = 0; // 0 = unlimited
    private static readonly int MaxWmoCached = 0; // 0 = unlimited

    // Raw file data cache — avoids re-reading the same file from MPQ multiple times.
    // On CascDataSource, CascDataSource._bytes already holds up to 1 GB of decoded FileDataID bytes
    // lock-free, so ReadFileData skips duplicating those arrays here.
    private readonly Lock _fileCacheLock = new();
    private readonly Dictionary<string, byte[]?> _fileDataCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly LinkedList<string> _fileLru = new();
    private readonly Dictionary<string, LinkedListNode<string>> _fileLruMap = new(StringComparer.OrdinalIgnoreCase);
    private long _fileDataCacheBytes;
    private readonly WorldAssetPathResolver _pathResolver;
    private const int MaxFileCached = 4096; // Max raw file entries cached for MPQ/loose sources
    private const long MaxFileCacheBytes = 512L * 1024 * 1024; // Raw bytes only; parsed renderers have separate lifetimes.

    // Spec 275 Phase 3 & 4: off-thread geometry decode worker + camera-scored priority queue.
    private readonly WorldAssetDecodeWorker _decodeWorker;
    private readonly ConcurrentDictionary<string, byte> _prefetchedModelKeys = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, string?> _bestSkinPathCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly Lock _skinIndexLock = new();
    private readonly ConcurrentDictionary<string, byte> _knownMissingM2SkinPaths = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, byte> _loggedMissingM2SkinPaths = new(StringComparer.OrdinalIgnoreCase);

    // M2 route decision tracking
    private readonly ConcurrentDictionary<string, M2RouteDecision?> _mdxRouteDecisions = new(StringComparer.OrdinalIgnoreCase);

    // Stats
    public int MdxModelsLoaded => _mdxModels.Count(kv => kv.Value != null);
    public int MdxModelsFailed => _mdxModels.Count(kv => kv.Value == null);
    public int WmoModelsLoaded => _wmoModels.Count(kv => kv.Value != null);
    public int WmoModelsFailed => _wmoModels.Count(kv => kv.Value == null);
    public int FileCacheCount
    {
        get
        {
            lock (_fileCacheLock)
                return _fileDataCache.Count;
        }
    }
    public long FileCacheBytes => Interlocked.Read(ref _fileDataCacheBytes);
    public int PendingAssetLoadCount => _decodeWorker.PendingCount;
    public int ReadyDecodedPackageCount => _decodeWorker.ReadyPackageCount;

    /// <summary>
    /// Entries waiting in the distance- and frustum-scored MDX priority queue.
    /// </summary>
    public int PriorityMdxLoadCount => _decodeWorker.PriorityQueue.PriorityMdxCount;

    /// <inheritdoc cref="PriorityMdxLoadCount"/>
    public int PriorityWmoLoadCount => _decodeWorker.PriorityQueue.PriorityWmoCount;
    public int PendingDeferredWmoDoodadLoadCount => _wmoModels.Values.Sum(renderer => renderer?.PendingDoodadModelLoadCount ?? 0);
    public int PendingDeferredWmoMaterialTextureLoadCount => WmoMaterialTextureStreamer.PendingCount;
    public int KnownMissingM2SkinCount => _knownMissingM2SkinPaths.Count;
    public long SuppressedFailedMdxRetryCount => _suppressedFailedMdxRetryCount;

    public M2RouteDecision? GetRouteDecision(string normalizedKey)
        => _mdxRouteDecisions.TryGetValue(normalizedKey, out var decision) ? decision : null;
    public long SuppressedMissingM2SkinLogCount => Interlocked.Read(ref _suppressedMissingM2SkinLogCount);

    private long _fileReadRequests;
    private long _fileReadCacheHits;
    private long _suppressedFailedMdxRetryCount;
    private long _suppressedMissingM2SkinLogCount;

    public WorldAssetManager(GL gl, IDataSource? dataSource, ReplaceableTextureResolver? texResolver = null, string? buildVersion = null)
    {
        _gl = gl;
        _dataSource = dataSource;
        _texResolver = texResolver;
        _buildVersion = buildVersion;
        _pathResolver = new WorldAssetPathResolver(dataSource);
        _decodeWorker = new WorldAssetDecodeWorker(PrepareMdxModelPackage, PrepareWmoModelPackage);
    }

    public void SetBuildVersion(string? buildVersion)
    {
        _buildVersion = buildVersion;
    }

    public bool EnableRuntimeWmoGroupVisibility
    {
        get => _enableRuntimeWmoGroupVisibility;
        set
        {
            if (_enableRuntimeWmoGroupVisibility == value)
                return;

            _enableRuntimeWmoGroupVisibility = value;

            foreach (var renderer in _wmoModels.Values)
                renderer?.SetRuntimeGroupVisibilityEnabled(value);
        }
    }

    public bool EnableRuntimeWmoGroupLiquids
    {
        get => _enableRuntimeWmoGroupLiquids;
        set
        {
            if (_enableRuntimeWmoGroupLiquids == value)
                return;

            _enableRuntimeWmoGroupLiquids = value;

            foreach (var renderer in _wmoModels.Values)
                renderer?.SetRuntimeGroupLiquidsVisible(value);
        }
    }

    public bool ObjectWireframeEnabled => _objectWireframeEnabled;

    public void SetObjectWireframeEnabled(bool enabled)
    {
        _objectWireframeEnabled = enabled;
        EnsureObjectRenderersUseSolidPass();
    }

    private void EnsureObjectRenderersUseSolidPass()
    {
        foreach (IModelRenderer? renderer in _mdxModels.Values)
            EnsureRendererUsesSolidPass(renderer);

        foreach (WmoRenderer? renderer in _wmoModels.Values)
            EnsureRendererUsesSolidPass(renderer);
    }

    private void ApplyObjectWireframePreference(ISceneRenderer? renderer)
    {
        EnsureRendererUsesSolidPass(renderer);
    }

    private static void EnsureRendererUsesSolidPass(ISceneRenderer? renderer)
    {
        if (renderer is { IsWireframe: true })
            renderer.ToggleWireframe();
    }

    public void ApplyTextureSamplingSettings()
    {
        foreach (var renderer in _mdxModels.Values)
            renderer?.ApplyTextureSamplingSettings();

        foreach (var renderer in _wmoModels.Values)
            renderer?.ApplyTextureSamplingSettings();
    }

    public WorldAssetReadStats GetReadStats()
        => new(
            Interlocked.Read(ref _fileReadRequests),
            Interlocked.Read(ref _fileReadCacheHits),
            FileCacheCount,
            Interlocked.Read(ref _fileDataCacheBytes),
            _pathResolver.ResolvedPathCacheHits,
            _pathResolver.PathProbeAttempts,
            _pathResolver.PathProbeResolutions,
            _pathResolver.PathProbeMisses,
            _pathResolver.ResolvedPathCacheCount);

    /// <summary>
    /// Pre-register all model names referenced by the map so we know the full asset set.
    /// Does NOT load anything yet — just prepares the manifest.
    /// </summary>
    public AssetManifest BuildManifest(IReadOnlyList<string> mdxNames, IReadOnlyList<string> wmoNames,
        IReadOnlyList<MddfPlacement> mddfPlacements, IReadOnlyList<ModfPlacement> modfPlacements)
    {
        var manifest = new AssetManifest();

        // Collect unique MDX models actually referenced by placements
        foreach (var p in mddfPlacements)
        {
            if (p.NameIndex >= 0 && p.NameIndex < mdxNames.Count)
                manifest.ReferencedMdx.Add(NormalizeKey(mdxNames[p.NameIndex]));
        }

        // Collect unique WMO models actually referenced by placements
        foreach (var p in modfPlacements)
        {
            if (p.NameIndex >= 0 && p.NameIndex < wmoNames.Count)
                manifest.ReferencedWmo.Add(NormalizeKey(wmoNames[p.NameIndex]));
        }

        ViewerLog.Important(ViewerLog.Category.General, $"Manifest: {manifest.ReferencedMdx.Count} unique MDX, {manifest.ReferencedWmo.Count} unique WMO");
        ViewerLog.Info(ViewerLog.Category.General, $"Name tables: {mdxNames.Count} MDX names, {wmoNames.Count} WMO names");
        ViewerLog.Info(ViewerLog.Category.General, $"Placements: {mddfPlacements.Count} MDDF, {modfPlacements.Count} MODF");
        if (modfPlacements.Count > 0)
        {
            var p = modfPlacements[0];
            string name = p.NameIndex >= 0 && p.NameIndex < wmoNames.Count ? wmoNames[p.NameIndex] : $"BAD_INDEX({p.NameIndex})";
            ViewerLog.Debug(ViewerLog.Category.Wmo, $"First MODF: nameIdx={p.NameIndex} name=\"{name}\" key=\"{NormalizeKey(name)}\"");
        }
        if (mddfPlacements.Count > 0)
        {
            var p = mddfPlacements[0];
            string name = p.NameIndex >= 0 && p.NameIndex < mdxNames.Count ? mdxNames[p.NameIndex] : $"BAD_INDEX({p.NameIndex})";
            ViewerLog.Debug(ViewerLog.Category.Mdx, $"First MDDF: nameIdx={p.NameIndex} name=\"{name}\" key=\"{NormalizeKey(name)}\"");
        }
        return manifest;
    }

    /// <summary>
    /// Load all models in the manifest. Each model is loaded exactly once.
    /// </summary>
    public void LoadManifest(AssetManifest manifest)
    {
        int mdxOk = 0, mdxFail = 0;
        foreach (var key in manifest.ReferencedMdx)
        {
            if (_mdxModels.ContainsKey(key)) continue;
            var renderer = LoadMdxModel(key);
            _mdxModels[key] = renderer;
            if (renderer != null) mdxOk++; else mdxFail++;
        }

        int wmoOk = 0, wmoFail = 0;
        foreach (var key in manifest.ReferencedWmo)
        {
            if (_wmoModels.ContainsKey(key)) continue;
            var renderer = LoadWmoModel(key);
            _wmoModels[key] = renderer;
            if (renderer != null) wmoOk++; else wmoFail++;
        }

        ViewerLog.Important(ViewerLog.Category.General, $"Loaded: MDX {mdxOk} ok / {mdxFail} failed, WMO {wmoOk} ok / {wmoFail} failed");
    }

    /// <summary>
    /// Ensure an MDX model is loaded (lazy load on first reference).
    /// </summary>
    public void EnsureMdxLoaded(string normalizedKey)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out var cachedRenderer))
        {
            if (cachedRenderer != null)
                TouchLru(_mdxLru, _mdxLruMap, normalizedKey);
            else
                _suppressedFailedMdxRetryCount++;

            return;
        }

        var renderer = LoadMdxModel(normalizedKey);
        _mdxModels[normalizedKey] = renderer;
        ApplyObjectWireframePreference(renderer);
        if (renderer != null)
            TouchLru(_mdxLru, _mdxLruMap, normalizedKey);
        EvictMdxIfNeeded();
    }

    /// <summary>
    /// Ensure a WMO model is loaded (lazy load on first reference).
    /// </summary>
    public void EnsureWmoLoaded(string normalizedKey)
    {
        if (_wmoModels.TryGetValue(normalizedKey, out var cachedRenderer) && cachedRenderer != null)
        {
            TouchLru(_wmoLru, _wmoLruMap, normalizedKey);
            return;
        }

        if (_wmoModels.ContainsKey(normalizedKey))
            return;

        var renderer = LoadWmoModel(normalizedKey);
        _wmoModels[normalizedKey] = renderer;
        ApplyObjectWireframePreference(renderer);
        TouchLru(_wmoLru, _wmoLruMap, normalizedKey);
        EvictWmoIfNeeded();
    }

    /// <summary>
    /// Get a loaded MDX renderer by normalized key. Returns null if not loaded or failed.
    /// </summary>
    public IModelRenderer? GetMdx(string normalizedKey)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out var r))
        {
            if (r != null)
                TouchLru(_mdxLru, _mdxLruMap, normalizedKey);
            return r;
        }

        EnsureMdxLoaded(normalizedKey);
        return _mdxModels.TryGetValue(normalizedKey, out r) ? r : null;
    }

    /// <summary>
    /// Get the model-space bounding box for a loaded MDX model.
    /// Returns false if the model is not loaded.
    /// </summary>
    public bool TryGetMdxBounds(string normalizedKey, out Vector3 boundsMin, out Vector3 boundsMax)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out var r) && r != null)
        {
            boundsMin = r.BoundsMin;
            boundsMax = r.BoundsMax;
            return true;
        }

        int texIdx = normalizedKey.IndexOf("#tex:", StringComparison.OrdinalIgnoreCase);
        if (texIdx >= 0 && _mdxModels.TryGetValue(normalizedKey[..texIdx], out r) && r != null)
        {
            boundsMin = r.BoundsMin;
            boundsMax = r.BoundsMax;
            return true;
        }

        boundsMin = boundsMax = Vector3.Zero;
        return false;
    }

    /// <summary>
    /// Get the tight, geometry-derived model-space bounds for a loaded MDX/M2 model, for selection
    /// highlighting and ray picking. Distinct from <see cref="TryGetMdxBounds"/>, which stays
    /// conservative because culling uses it.
    /// Returns false if the model is not loaded.
    /// </summary>
    public bool TryGetMdxSelectionBounds(string normalizedKey, out Vector3 boundsMin, out Vector3 boundsMax)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out var r) && r != null)
        {
            boundsMin = r.SelectionBoundsMin;
            boundsMax = r.SelectionBoundsMax;
            return true;
        }

        int texIdx = normalizedKey.IndexOf("#tex:", StringComparison.OrdinalIgnoreCase);
        if (texIdx >= 0 && _mdxModels.TryGetValue(normalizedKey[..texIdx], out r) && r != null)
        {
            boundsMin = r.SelectionBoundsMin;
            boundsMax = r.SelectionBoundsMax;
            return true;
        }

        boundsMin = boundsMax = Vector3.Zero;
        return false;
    }

    /// <summary>
    /// Get the bounding box center for a loaded MDX model.
    /// MDX geometry is offset from origin — the BB center is the effective pivot.
    /// Returns false if the model is not loaded.
    /// </summary>
    public bool TryGetMdxPivotOffset(string normalizedKey, out Vector3 pivotOffset)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out var r) && r != null)
        {
            pivotOffset = (r.BoundsMin + r.BoundsMax) * 0.5f;
            return true;
        }
        pivotOffset = Vector3.Zero;
        return false;
    }

    /// <summary>
    /// Get the MOHD bounding box for a loaded WMO model (local space).
    /// Returns false if the model is not loaded.
    /// </summary>
    public bool TryGetWmoBounds(string normalizedKey, out Vector3 boundsMin, out Vector3 boundsMax)
    {
        if (_wmoModels.TryGetValue(normalizedKey, out var r) && r != null)
        {
            boundsMin = r.BoundsMin;
            boundsMax = r.BoundsMax;
            return true;
        }
        boundsMin = boundsMax = Vector3.Zero;
        return false;
    }

    /// <summary>
    /// Get geometry-tight local bounds for a WMO model.
    /// Prefers the mesh-summary bounds derived from group vertices and falls back
    /// to raw MOHD root bounds if the geometry summary is unavailable.
    /// </summary>
    public bool TryGetWmoPlacementBounds(string normalizedKey, out Vector3 boundsMin, out Vector3 boundsMax)
    {
        normalizedKey = NormalizeKey(normalizedKey);

        if (TryGetCachedWmoMeshSummary(normalizedKey, out var summary))
        {
            boundsMin = summary.BoundsMin;
            boundsMax = summary.BoundsMax;
            return true;
        }

        return TryGetWmoBounds(normalizedKey, out boundsMin, out boundsMax);
    }

    public bool TryGetWmoMeshSummary(string normalizedKey, out WmoMeshSummary summary)
    {
        normalizedKey = NormalizeKey(normalizedKey);

        if (_wmoMeshSummaries.TryGetValue(normalizedKey, out summary))
            return true;

        WmoV14ToV17Converter.WmoV14Data? wmo = LoadWmoDataModel(normalizedKey);
        if (wmo == null)
        {
            summary = default;
            return false;
        }

        summary = WmoMeshSummaryBuilder.BuildWmoMeshSummary(wmo);
        _wmoMeshSummaries[normalizedKey] = summary;
        return true;
    }

    /// <summary>
    /// Returns a previously built WMO mesh summary without reading or parsing client data.
    /// Scene-graph rebuilds use this metadata-only path so tile residency never performs
    /// synchronous WMO I/O just to mount optional group children.
    /// </summary>
    public bool TryGetCachedWmoMeshSummary(string normalizedKey, out WmoMeshSummary summary)
    {
        normalizedKey = NormalizeKey(normalizedKey);
        return _wmoMeshSummaries.TryGetValue(normalizedKey, out summary);
    }

    public bool TryGetMdxCollisionSummary(string normalizedKey, out MdxCollisionMeshSummary summary)
    {
        normalizedKey = NormalizeKey(normalizedKey);

        if (_mdxCollisionSummaries.TryGetValue(normalizedKey, out MdxCollisionMeshSummary? cachedSummary))
        {
            if (cachedSummary.HasValue)
            {
                summary = cachedSummary.Value;
                return true;
            }

            summary = default;
            return false;
        }

        string resolvedModelPath = ResolveCanonicalModelPath(normalizedKey);
        byte[]? data = ReadFileData(resolvedModelPath);
        if ((data == null || data.Length == 0) && !resolvedModelPath.Equals(normalizedKey, StringComparison.OrdinalIgnoreCase))
            data = ReadFileData(normalizedKey);

        if (data == null || data.Length < 4 || WarcraftNetM2Adapter.IsMd20(data) || WarcraftNetM2Adapter.IsMd21(data))
        {
            _mdxCollisionSummaries[normalizedKey] = null;
            summary = default;
            return false;
        }

        if (!(data[0] == (byte)'M' && data[1] == (byte)'D' && data[2] == (byte)'L' && data[3] == (byte)'X'))
        {
            _mdxCollisionSummaries[normalizedKey] = null;
            summary = default;
            return false;
        }

        try
        {
            using var stream = new MemoryStream(data, writable: false);
            var collisionFile = MdxCollisionReader.Read(stream, resolvedModelPath);
            if (collisionFile.Collision is null)
            {
                _mdxCollisionSummaries[normalizedKey] = null;
                summary = default;
                return false;
            }

            Vector3 boundsMin = collisionFile.Collision.BoundsMin ?? Vector3.Zero;
            Vector3 boundsMax = collisionFile.Collision.BoundsMax ?? Vector3.Zero;
            if (collisionFile.Collision.VertexCount > 0 && collisionFile.Collision.BoundsMin is null)
                WmoMeshSummaryBuilder.ComputeVectorBounds(collisionFile.Collision.Vertices, out boundsMin, out boundsMax);

            summary = new MdxCollisionMeshSummary(
                collisionFile.Collision.VertexCount,
                collisionFile.Collision.TriangleIndexCount,
                collisionFile.Collision.TriangleCount,
                boundsMin,
                boundsMax,
                WmoMeshSummaryBuilder.BuildSampleVertices(collisionFile.Collision.Vertices, 256));
            _mdxCollisionSummaries[normalizedKey] = summary;
            return true;
        }
        catch
        {
            _mdxCollisionSummaries[normalizedKey] = null;
            summary = default;
            return false;
        }
    }

    /// <summary>
    /// Get a loaded WMO renderer by normalized key. Returns null if not loaded or failed.
    /// </summary>
    public WmoRenderer? GetWmo(string normalizedKey)
    {
        if (_wmoModels.TryGetValue(normalizedKey, out var r))
        {
            if (r != null)
                TouchLru(_wmoLru, _wmoLruMap, normalizedKey);
            return r;
        }

        EnsureWmoLoaded(normalizedKey);
        return _wmoModels.TryGetValue(normalizedKey, out r) ? r : null;
    }

    public bool TryGetLoadedMdx(string normalizedKey, out IModelRenderer? renderer)
    {
        if (_mdxModels.TryGetValue(normalizedKey, out renderer) && renderer != null)
        {
            TouchLru(_mdxLru, _mdxLruMap, normalizedKey);
            return true;
        }

        renderer = null;
        return false;
    }

    public bool TryGetLoadedWmo(string normalizedKey, out WmoRenderer? renderer)
    {
        if (_wmoModels.TryGetValue(normalizedKey, out renderer) && renderer != null)
        {
            TouchLru(_wmoLru, _wmoLruMap, normalizedKey);
            return true;
        }

        renderer = null;
        return false;
    }

    public void QueueMdxLoad(string? normalizedKey)
    {
        normalizedKey = NormalizeKey(normalizedKey);
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return;

        if (_mdxModels.TryGetValue(normalizedKey, out var cachedRenderer))
        {
            if (cachedRenderer == null)
                _suppressedFailedMdxRetryCount++;

            return;
        }

        if (_prefetchedModelKeys.TryAdd(normalizedKey, 0))
            PrefetchModelBytes(normalizedKey);

        _decodeWorker.EnqueueOrPromote(
            normalizedKey,
            isMdx: true,
            distanceSq: WorldAssetPriorityQueue.BackgroundTilePrewarmDistanceSq,
            inFrustum: false,
            isPriority: false);
    }

    public void PrioritizeMdxLoad(string? normalizedKey, float distanceSq = 0f, bool inFrustum = true)
    {
        normalizedKey = NormalizeKey(normalizedKey);
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return;

        if (_mdxModels.TryGetValue(normalizedKey, out var cachedRenderer))
        {
            if (cachedRenderer == null)
                _suppressedFailedMdxRetryCount++;

            return;
        }

        if (_prefetchedModelKeys.TryAdd(normalizedKey, 0))
            PrefetchModelBytes(normalizedKey);

        _decodeWorker.EnqueueOrPromote(
            normalizedKey,
            isMdx: true,
            distanceSq: distanceSq,
            inFrustum: inFrustum,
            isPriority: true);
    }

    public void QueueWmoLoad(string? normalizedKey)
    {
        normalizedKey = NormalizeKey(normalizedKey);
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return;

        if (_wmoModels.ContainsKey(normalizedKey))
            return;

        if (_prefetchedModelKeys.TryAdd(normalizedKey, 0))
            PrefetchModelBytes(normalizedKey);

        _decodeWorker.EnqueueOrPromote(
            normalizedKey,
            isMdx: false,
            distanceSq: WorldAssetPriorityQueue.BackgroundTilePrewarmDistanceSq * 0.5f,
            inFrustum: false,
            isPriority: false);
    }

    public void PrioritizeWmoLoad(string? normalizedKey, float distanceSq = 0f, bool inFrustum = true)
    {
        normalizedKey = NormalizeKey(normalizedKey);
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return;

        if (_wmoModels.ContainsKey(normalizedKey))
            return;

        if (_prefetchedModelKeys.TryAdd(normalizedKey, 0))
            PrefetchModelBytes(normalizedKey);

        _decodeWorker.EnqueueOrPromote(
            normalizedKey,
            isMdx: false,
            distanceSq: distanceSq,
            inFrustum: inFrustum,
            isPriority: true);
    }

    /// <summary>
    /// Cost-aware admission for deferred loads (Spec 153 FR-008). Public so diagnostics can read the
    /// deferral and oversized-admission counts — the fix has to be observable to be believed.
    /// </summary>
    public DeferredLoadBudget LoadBudget { get; } = new();

    /// <summary>Per-phase load timings (Spec 256 P0); timing only, no behaviour.</summary>
    public ModelLoadPhaseStats LoadPhases { get; } = new();

    // Spec 256 D4: doodad models shared by every world WMO this manager creates.
    private readonly WmoDoodadModelShare _wmoDoodadModels = new();

    public int SharedWmoDoodadModelCount => _wmoDoodadModels.ModelCount;

    public long SharedWmoDoodadModelHits => _wmoDoodadModels.SharedHits;

    public int ProcessPendingLoads(int maxLoads = 2, double maxBudgetMs = 6.0)
    {
        if (maxLoads <= 0 || maxBudgetMs <= 0)
            return 0;

        var stopwatch = Stopwatch.StartNew();
        int loadsCompleted = 0;
        int loadsStarted = 0;

        // Spec 275 Phase 3: consume off-thread decoded packages; render thread only creates GL buffers.
        while (loadsCompleted < maxLoads
            && LoadBudget.CanStartAnotherLoad(stopwatch.Elapsed.TotalMilliseconds, maxBudgetMs, loadsStarted))
        {
            if (!_decodeWorker.TryDequeueCompleted(out PreparedModelPackage? pkg) || pkg is null)
                break;

            string key = pkg.NormalizedKey;
            if (pkg.IsMdx)
            {
                if (_mdxModels.TryGetValue(key, out var cachedRenderer))
                {
                    if (cachedRenderer == null)
                        _suppressedFailedMdxRetryCount++;
                    continue;
                }

                double uploadStartedMs = stopwatch.Elapsed.TotalMilliseconds;
                IModelRenderer? renderer = UploadMdxPackage(pkg);
                _mdxModels[key] = renderer;
                ApplyObjectWireframePreference(renderer);
                if (renderer != null)
                    TouchLru(_mdxLru, _mdxLruMap, key);
                EvictMdxIfNeeded();
                LoadBudget.RecordLoad(DeferredLoadKind.Mdx, stopwatch.Elapsed.TotalMilliseconds - uploadStartedMs);
                loadsStarted++;
            }
            else
            {
                if (_wmoModels.ContainsKey(key))
                    continue;

                double uploadStartedMs = stopwatch.Elapsed.TotalMilliseconds;
                WmoRenderer? renderer = UploadWmoPackage(pkg);
                _wmoModels[key] = renderer;
                ApplyObjectWireframePreference(renderer);
                if (renderer != null)
                    TouchLru(_wmoLru, _wmoLruMap, key);
                EvictWmoIfNeeded();
                LoadBudget.RecordLoad(DeferredLoadKind.Wmo, stopwatch.Elapsed.TotalMilliseconds - uploadStartedMs);
                loadsStarted++;
            }

            loadsCompleted++;
        }

        return loadsCompleted;
    }

    /// <summary>
    /// Advances deferred WMO doodad model loading once per scene frame.
    /// The previous placement-owned call site ran this work from every
    /// WmoRenderer.RenderWithTransform invocation, multiplying synchronous
    /// client reads by the number of visible WMO placements.
    /// </summary>
    public int ProcessDeferredWmoDoodadLoads(int maxLoads = 1, double maxBudgetMs = 2.0)
    {
        if (maxLoads <= 0 || maxBudgetMs <= 0)
            return 0;

        var stopwatch = Stopwatch.StartNew();
        int loadsCompleted = 0;

        foreach (WmoRenderer? renderer in _wmoModels.Values)
        {
            if (renderer == null)
                continue;

            double remainingBudgetMs = maxBudgetMs - stopwatch.Elapsed.TotalMilliseconds;
            if (loadsCompleted >= maxLoads || remainingBudgetMs <= 0)
                break;

            // Spec 256 D5: doodad model loads were untimed inside DeferredAssetLoads.
            long loadStart = Stopwatch.GetTimestamp();
            int loads = renderer.ProcessDeferredDoodadLoads(maxLoads - loadsCompleted, remainingBudgetMs);
            if (loads > 0)
                LoadPhases.Mark(ModelLoadPhase.WmoDoodadLoad, loadStart);
            loadsCompleted += loads;
        }

        return loadsCompleted;
    }

    public int ProcessDeferredWmoMaterialTextureLoads(int maxLoads = 1, double maxBudgetMs = 2.0)
    {
        if (maxLoads <= 0 || maxBudgetMs <= 0)
            return 0;

        return WmoMaterialTextureStreamer.ProcessCompleted(maxBudgetMs, maxLoads);
    }

    /// <summary>
    /// Read file data from the data source, with thread-safe caching to avoid duplicate archive reads.
    /// </summary>
    public byte[]? ReadFileData(string virtualPath)
    {
        string key = NormalizeKey(virtualPath);
        Interlocked.Increment(ref _fileReadRequests);

        // CascDataSource already maintains a 1 GB lock-free FileDataID byte cache; avoid duplicating
        // those arrays or serializing CASC worker threads on _fileCacheLock.
        if (_dataSource is CascDataSource)
            return _pathResolver.ResolveAndReadFile(key, out _);

        lock (_fileCacheLock)
        {
            if (_fileDataCache.TryGetValue(key, out var cached))
            {
                Interlocked.Increment(ref _fileReadCacheHits);
                return cached;
            }
        }

        byte[]? data = _pathResolver.ResolveAndReadFile(key, out _);
        CacheFileData(key, data);
        return data;
    }

    private void CacheFileData(string key, byte[]? data)
    {
        lock (_fileCacheLock)
        {
            if (_fileDataCache.TryGetValue(key, out byte[]? existing))
                _fileDataCacheBytes -= existing?.LongLength ?? 0;

            _fileDataCache[key] = data;
            _fileDataCacheBytes += data?.LongLength ?? 0;
            TouchLru(_fileLru, _fileLruMap, key);
            EvictFileCacheIfNeededUnderLock();
        }
    }

    public static string NormalizeKey(string? path) => WorldAssetPathResolver.NormalizeKey(path);

    // ── Private off-thread preparation & render-thread GL upload ────────

    private int _mdxLoadFailCount = 0;

    private IModelRenderer? LoadMdxModel(string normalizedKey)
    {
        _decodeWorker.CancelPending(normalizedKey);
        PreparedModelPackage pkg = PrepareMdxModelPackage(normalizedKey);
        return UploadMdxPackage(pkg);
    }

    private IModelRenderer? UploadMdxPackage(PreparedModelPackage pkg)
    {
        string normalizedKey = pkg.NormalizedKey;
        if (pkg.MissingCompanionSkin && !string.IsNullOrEmpty(pkg.ResolvedModelPath))
            RememberMissingM2SkinPath(pkg.ResolvedModelPath, normalizedKey);

        if (pkg.RouteDecision is { } route)
        {
            _mdxRouteDecisions[normalizedKey] = route;
            M2RouteDiagnostics.LogRouteDecision(route);
        }

        if (pkg.Error != null)
        {
            int failNum = Interlocked.Increment(ref _mdxLoadFailCount);
            if (failNum <= 20)
                ViewerLog.Important(ViewerLog.Category.Mdx, $"MDX failed [{failNum}]: {normalizedKey}\n{pkg.Error.Message}");
            return null;
        }

        long gpuStart = Stopwatch.GetTimestamp();
        string resolvedModelPath = pkg.ResolvedModelPath;
        string modelDir = Path.GetDirectoryName(resolvedModelPath) ?? "";

        try
        {
            if (pkg.RuntimeM2 != null)
            {
                M2Renderer createdRenderer = WowViewerM2RuntimeBridge.CreateRenderer(
                    _gl,
                    pkg.RuntimeM2,
                    pkg.AdaptedMdx,
                    Path.GetDirectoryName(resolvedModelPath),
                    _dataSource,
                    _texResolver,
                    _buildVersion,
                    resolvedModelPath,
                    deferInitialTextureLoads: true,
                    explicitTextureVariations: pkg.ExplicitTextures);
                LoadPhases.Mark(ModelLoadPhase.GpuCreate, gpuStart);
                return createdRenderer;
            }

            if (pkg.DirectMdx != null)
            {
                var mdxRenderer = new MdxRenderer(
                    _gl,
                    pkg.DirectMdx,
                    modelDir,
                    _dataSource,
                    _texResolver,
                    resolvedModelPath,
                    pkg.ConvertedM2Fallback,
                    _buildVersion,
                    deferInitialTextureLoads: true,
                    explicitTextureVariations: pkg.ExplicitTextures);
                LoadPhases.Mark(ModelLoadPhase.GpuCreate, gpuStart);
                return pkg.ConvertedM2Fallback
                    ? new M2Renderer(mdxRenderer, resolvedModelPath, explicitTextureVariations: pkg.ExplicitTextures)
                    : mdxRenderer;
            }

            return null;
        }
        catch (Exception ex)
        {
            int failNum = Interlocked.Increment(ref _mdxLoadFailCount);
            if (failNum <= 20)
                ViewerLog.Important(ViewerLog.Category.Mdx, $"MDX GPU upload failed [{failNum}]: {normalizedKey}\n{ex.Message}");
            return null;
        }
    }

    private PreparedModelPackage PrepareMdxModelPackage(string normalizedKey)
    {
        var stopwatch = Stopwatch.StartNew();
        long phaseStart = Stopwatch.GetTimestamp();
        string loadPathKey = normalizedKey;
        string[]? explicitTextures = null;
        int texIdx = normalizedKey.IndexOf("#tex:", StringComparison.OrdinalIgnoreCase);
        if (texIdx >= 0)
        {
            loadPathKey = normalizedKey[..texIdx];
            string texStr = normalizedKey[(texIdx + 5)..];
            if (!string.IsNullOrEmpty(texStr))
                explicitTextures = texStr.Split(';', StringSplitOptions.RemoveEmptyEntries);
        }

        try
        {
            string resolvedModelPath = _pathResolver.ResolveCanonicalModelPath(loadPathKey);
            string buildProfileId = FormatProfileRegistry.ResolveModelProfile(_buildVersion)?.ProfileId ?? "unknown";
            byte[]? data;

            if (!_pathResolver.TryReadPreferredClassicModelData(loadPathKey, out string preferredClassicPath, out data))
            {
                data = ReadFileData(resolvedModelPath);
                if ((data == null || data.Length == 0) && !resolvedModelPath.Equals(loadPathKey, StringComparison.OrdinalIgnoreCase))
                    data = ReadFileData(loadPathKey);
            }
            else
            {
                resolvedModelPath = preferredClassicPath;
            }

            if (data != null && data.Length > 0)
            {
                if (_pathResolver.TryGetCachedResolvedPath(resolvedModelPath, out string? cachedResolved) && !string.IsNullOrWhiteSpace(cachedResolved))
                    resolvedModelPath = cachedResolved;
                else if (_pathResolver.TryGetCachedResolvedPath(loadPathKey, out string? cachedKeyResolved) && !string.IsNullOrWhiteSpace(cachedKeyResolved))
                    resolvedModelPath = cachedKeyResolved;
            }

            if (data == null || data.Length == 0)
            {
                if (Interlocked.Increment(ref _mdxLoadFailCount) <= 5)
                    ViewerLog.Important(ViewerLog.Category.Mdx, $"MDX data null for: \"{normalizedKey}\"");
                return new PreparedModelPackage
                {
                    NormalizedKey = normalizedKey,
                    IsMdx = true,
                    ResolvedModelPath = resolvedModelPath,
                    DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                };
            }

            bool isM2Family = WarcraftNetM2Adapter.IsM2FamilyContainer(data);
            phaseStart = LoadPhases.Mark(ModelLoadPhase.ModelRead, phaseStart);

            if (isM2Family)
            {
                WarcraftNetM2Adapter.ValidateModelProfile(data, resolvedModelPath, _buildVersion);

                // Spec 275 CASC-2: check SFID and direct 00.skin candidates FIRST; only scan the
                // .skin file list if direct candidates miss, avoiding 1.4M CASC listfile scans.
                var directCandidates = new List<string>(6);
                if (WarcraftNetM2Adapter.TryGetSkinPathFromFileDataIds(data) is { } sfidSkinPath)
                    directCandidates.Add(sfidSkinPath);
                directCandidates.AddRange(WarcraftNetM2Adapter.BuildSkinCandidates(resolvedModelPath));

                phaseStart = LoadPhases.Mark(ModelLoadPhase.SkinCandidates, phaseStart);
                Exception? lastSkinError = null;
                bool anySkinFound = false;

                PreparedModelPackage? TryBuildFromSkinCandidates(IEnumerable<string> skinPaths)
                {
                    foreach (string skinPath in skinPaths)
                    {
                        byte[]? skinBytes = ReadFileData(skinPath);
                        phaseStart = LoadPhases.Mark(ModelLoadPhase.SkinRead, phaseStart);
                        if (skinBytes == null || skinBytes.Length == 0)
                            continue;

                        anySkinFound = true;
                        _knownMissingM2SkinPaths.TryRemove(resolvedModelPath, out _);

                        try
                        {
                            ViewerLog.Trace($"[M2] Trying skin for {Path.GetFileName(normalizedKey)}: {skinPath} ({skinBytes.Length} bytes)");
                            M2StaticRenderModel runtimeModel = WowViewerM2RuntimeBridge.BuildStaticRenderModel(data, skinBytes, resolvedModelPath, skinPath);
                            phaseStart = LoadPhases.Mark(ModelLoadPhase.NativeParse, phaseStart);
                            MdxFile? adapted = null;
                            try
                            {
                                if (!WowViewerM2RuntimeBridge.PreferNativeStaticRenderer)
                                    adapted = WarcraftNetM2Adapter.BuildRuntimeModel(data, skinBytes, resolvedModelPath, _buildVersion);
                            }
                            catch (Exception adapterEx)
                            {
                                ViewerLog.Debug(ViewerLog.Category.Mdx,
                                    $"[M2] M2->MDX adapter fallback failed for {Path.GetFileName(resolvedModelPath)}: {adapterEx.Message} (native renderer will be used)");
                            }

                            phaseStart = LoadPhases.Mark(ModelLoadPhase.AdapterParse, phaseStart);
                            var route = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.AdapterSkin, M2RouteType.AdapterSkin, skinPath);
                            ViewerLog.Info(ViewerLog.Category.Mdx,
                                $"[M2] Selected skin for {Path.GetFileName(normalizedKey)}: {skinPath} ({skinBytes.Length} bytes)");

                            return new PreparedModelPackage
                            {
                                NormalizedKey = normalizedKey,
                                IsMdx = true,
                                ResolvedModelPath = resolvedModelPath,
                                RuntimeM2 = runtimeModel,
                                AdaptedMdx = adapted,
                                ExplicitTextures = explicitTextures,
                                RouteDecision = route,
                                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                            };
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Skin candidate failed for {Path.GetFileName(normalizedKey)}: {skinPath} ({ex.Message})");
                        }
                    }

                    return null;
                }

                var triedSkins = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                List<string> uniqueDirect = directCandidates.Where(triedSkins.Add).ToList();
                if (TryBuildFromSkinCandidates(uniqueDirect) is { } directBuilt)
                    return directBuilt;

                if (_dataSource != null && !_knownMissingM2SkinPaths.ContainsKey(resolvedModelPath))
                {
                    string? bestSkinPath = ResolveBestSkinPath(resolvedModelPath);
                    if (!string.IsNullOrWhiteSpace(bestSkinPath) && triedSkins.Add(bestSkinPath))
                    {
                        if (TryBuildFromSkinCandidates([bestSkinPath]) is { } scannedBuilt)
                            return scannedBuilt;
                    }
                }

                bool missingCompanionSkin = false;
                if (!anySkinFound)
                {
                    if (WarcraftNetM2Adapter.SupportsEmbeddedNativeRoute(_buildVersion))
                    {
                        try
                        {
                            M2StaticRenderModel runtimeModel = WarcraftNetM2Adapter.BuildEmbeddedStaticRenderModel(data, resolvedModelPath, _buildVersion);
                            var route = M2RouteDecision.Create(
                                normalizedKey,
                                buildProfileId,
                                M2RouteType.NativeEmbeddedProfile,
                                M2RouteType.NativeEmbeddedProfile,
                                fallbackReason: "No external .skin resolved; using native embedded root-profile geometry");

                            ViewerLog.Info(ViewerLog.Category.Mdx,
                                $"[M2] Loaded native embedded root-profile geometry for {Path.GetFileName(normalizedKey)} after no external .skin resolved");
                            return new PreparedModelPackage
                            {
                                NormalizedKey = normalizedKey,
                                IsMdx = true,
                                ResolvedModelPath = resolvedModelPath,
                                RuntimeM2 = runtimeModel,
                                ExplicitTextures = explicitTextures,
                                RouteDecision = route,
                                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                            };
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Native embedded root-profile world route failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
                        }
                    }

                    if (string.Equals(FormatProfileRegistry.ResolveModelProfile(_buildVersion)?.ProfileId, FormatProfileRegistry.M2Profile3018303.ProfileId, StringComparison.Ordinal))
                    {
                        try
                        {
                            var adapted = WarcraftNetM2Adapter.BuildRuntimeModel(data, null, resolvedModelPath, _buildVersion);
                            var route = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.AdapterEmbeddedProfile, M2RouteType.AdapterEmbeddedProfile, fallbackReason: "No external .skin resolved, using embedded root-profile");
                            ViewerLog.Info(ViewerLog.Category.Mdx,
                                $"[M2] Loaded embedded root-profile geometry for {Path.GetFileName(normalizedKey)} after no external .skin resolved");
                            return new PreparedModelPackage
                            {
                                NormalizedKey = normalizedKey,
                                IsMdx = true,
                                ResolvedModelPath = resolvedModelPath,
                                DirectMdx = adapted,
                                ConvertedM2Fallback = true,
                                ExplicitTextures = explicitTextures,
                                RouteDecision = route,
                                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                            };
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Embedded root-profile world fallback failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
                        }
                    }

                    M2Era1121EraTag detectedEra = M2ModelReaderDispatcher.DetectEra(data.AsSpan(), resolvedModelPath);
                    if (detectedEra is M2Era1121EraTag.Md20_1X_V100_Era100)
                    {
                        try
                        {
                            M2StaticRenderModel runtimeModel = WowViewerM2RuntimeBridge.BuildEra100StaticRenderModel(data, resolvedModelPath);
                            var route = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.AdapterEmbeddedProfile, M2RouteType.AdapterEmbeddedProfile, fallbackReason: $"1.0.0-era MD20 model (era={detectedEra.ToDisplayString()}), embedded division");
                            ViewerLog.Info(ViewerLog.Category.Mdx,
                                $"[M2] Loaded embedded 1.0.0 geometry for {Path.GetFileName(normalizedKey)} (era={detectedEra.ToDisplayString()})");
                            return new PreparedModelPackage
                            {
                                NormalizedKey = normalizedKey,
                                IsMdx = true,
                                ResolvedModelPath = resolvedModelPath,
                                RuntimeM2 = runtimeModel,
                                ExplicitTextures = explicitTextures,
                                RouteDecision = route,
                                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                            };
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Embedded 1.0.0 world fallback failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
                        }
                    }
                    else if (detectedEra is M2Era1121EraTag.Md20_1X_V100 or M2Era1121EraTag.Md20_1X_V101)
                    {
                        try
                        {
                            var adapted = WarcraftNetM2Adapter.BuildRuntimeModel(data, null, resolvedModelPath, _buildVersion);
                            var route = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.AdapterEmbeddedProfile, M2RouteType.AdapterEmbeddedProfile, fallbackReason: $"1.12.1 MD20 model (era={detectedEra.ToDisplayString()}), no external .skin needed");
                            ViewerLog.Info(ViewerLog.Category.Mdx,
                                $"[M2] Loaded embedded 1.12.1 geometry for {Path.GetFileName(normalizedKey)} (era={detectedEra.ToDisplayString()})");
                            return new PreparedModelPackage
                            {
                                NormalizedKey = normalizedKey,
                                IsMdx = true,
                                ResolvedModelPath = resolvedModelPath,
                                DirectMdx = adapted,
                                ConvertedM2Fallback = true,
                                ExplicitTextures = explicitTextures,
                                RouteDecision = route,
                                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                            };
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Embedded 1.12.1 world fallback failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
                        }
                    }

                    missingCompanionSkin = true;
                }

                if (WarcraftNetM2Adapter.IsMd20(data))
                {
                    var convertedBytes = ConvertM2ToMdx(data, resolvedModelPath);
                    if (convertedBytes != null && convertedBytes.Length > 0)
                    {
                        try
                        {
                            using var convertedStream = new MemoryStream(convertedBytes);
                            var convertedMdx = MdxFile.Load(convertedStream);
                            if (WarcraftNetM2Adapter.HasRenderableGeometry(convertedMdx))
                            {
                                var route = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.AdapterSkin, M2RouteType.ConversionFallback, fallbackReason: "Adapter/skin path failed, fell back to M2->MDX conversion");
                                ViewerLog.Info(ViewerLog.Category.Mdx,
                                    $"[M2] Falling back to M2->MDX conversion for {Path.GetFileName(normalizedKey)} after adapter failure");
                                return new PreparedModelPackage
                                {
                                    NormalizedKey = normalizedKey,
                                    IsMdx = true,
                                    ResolvedModelPath = resolvedModelPath,
                                    DirectMdx = convertedMdx,
                                    ConvertedM2Fallback = true,
                                    ExplicitTextures = explicitTextures,
                                    RouteDecision = route,
                                    DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                                };
                            }

                            lastSkinError = new InvalidDataException(
                                $"M2->MDX fallback produced no renderable geometry for {Path.GetFileName(normalizedKey)} ({WarcraftNetM2Adapter.SummarizeGeometry(convertedMdx)})");
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Rejecting converted world fallback for {Path.GetFileName(normalizedKey)}: {WarcraftNetM2Adapter.SummarizeGeometry(convertedMdx)}");
                        }
                        catch (Exception ex)
                        {
                            lastSkinError = ex;
                            ViewerLog.Debug(ViewerLog.Category.Mdx,
                                $"[M2] Converted world fallback load failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
                        }
                    }
                }

                if (lastSkinError != null)
                {
                    return new PreparedModelPackage
                    {
                        NormalizedKey = normalizedKey,
                        IsMdx = true,
                        ResolvedModelPath = resolvedModelPath,
                        MissingCompanionSkin = missingCompanionSkin,
                        Error = new InvalidDataException($"All .skin candidates failed for M2: {Path.GetFileName(normalizedKey)}", lastSkinError),
                        DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                    };
                }

                return new PreparedModelPackage
                {
                    NormalizedKey = normalizedKey,
                    IsMdx = true,
                    ResolvedModelPath = resolvedModelPath,
                    MissingCompanionSkin = missingCompanionSkin,
                    DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                };
            }

            using var ms = new MemoryStream(data, writable: false);
            var mdx = MdxFile.Load(ms);
            var mdxRoute = M2RouteDecision.Create(normalizedKey, buildProfileId, M2RouteType.MdxDirect, M2RouteType.MdxDirect);

            return new PreparedModelPackage
            {
                NormalizedKey = normalizedKey,
                IsMdx = true,
                ResolvedModelPath = resolvedModelPath,
                DirectMdx = mdx,
                ConvertedM2Fallback = false,
                ExplicitTextures = explicitTextures,
                RouteDecision = mdxRoute,
                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
            };
        }
        catch (Exception ex)
        {
            return new PreparedModelPackage
            {
                NormalizedKey = normalizedKey,
                IsMdx = true,
                ResolvedModelPath = loadPathKey,
                Error = ex,
                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
            };
        }
        finally
        {
            if (stopwatch.Elapsed.TotalMilliseconds >= 50)
            {
                ViewerLog.Info(
                    ViewerLog.Category.Mdx,
                    $"[MODEL-DECODE] {normalizedKey}: total {stopwatch.Elapsed.TotalMilliseconds:F1} ms");
            }
        }
    }

    private byte[]? ConvertM2ToMdx(byte[] m2Bytes, string normalizedKey)
    {
        try
        {
            byte[]? skinBytes = null;
            IEnumerable<string> skinCandidates = WarcraftNetM2Adapter.BuildSkinCandidates(normalizedKey);
            if (WarcraftNetM2Adapter.TryGetSkinPathFromFileDataIds(m2Bytes) is { } sfidSkinPath)
                skinCandidates = skinCandidates.Prepend(sfidSkinPath);
            foreach (var skinPath in skinCandidates.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                skinBytes = ReadFileData(skinPath);
                if (skinBytes != null && skinBytes.Length > 0)
                {
                    ViewerLog.Trace($"[M2] Loaded skin for {Path.GetFileName(normalizedKey)} via converter: {skinPath} ({skinBytes.Length} bytes)");
                    break;
                }
            }

            var converter = new WoWViewer.Transfer.M2ToMdxConverter();
            byte[] mdxBytes = converter.ConvertToBytes(m2Bytes, skinBytes, _buildVersion);
            ViewerLog.Trace($"[M2] Converted {Path.GetFileName(normalizedKey)}: {m2Bytes.Length} -> {mdxBytes.Length} bytes");
            return mdxBytes;
        }
        catch (Exception ex)
        {
            ViewerLog.Debug(ViewerLog.Category.Mdx, $"[M2] M2->MDX converter fallback failed for {Path.GetFileName(normalizedKey)}: {ex.Message}");
            return null;
        }
    }

    public string ResolveCanonicalModelPath(string normalizedKey)
        => _pathResolver.ResolveCanonicalModelPath(normalizedKey);

    private readonly SkinPathIndex _skinPathIndex = new();

    private string? ResolveBestSkinPath(string resolvedModelPath)
    {
        if (_bestSkinPathCache.TryGetValue(resolvedModelPath, out var cachedPath))
            return cachedPath;

        long scanStart = Stopwatch.GetTimestamp();
        IReadOnlyList<string> skinList = _dataSource?.GetFileList(".skin") ?? Array.Empty<string>();
        string? resolvedPath;
        lock (_skinIndexLock)
        {
            // Spec 256 P1: same result as WarcraftNetM2Adapter.FindSkinInFileList, without a whole-list scan per model.
            resolvedPath = _skinPathIndex.FindBestSkin(resolvedModelPath, skinList);
        }
        LoadPhases.Mark(ModelLoadPhase.SkinListScan, scanStart);
        _bestSkinPathCache[resolvedModelPath] = resolvedPath;
        return resolvedPath;
    }

    private void PrefetchModelBytes(string normalizedKey)
    {
        if (_dataSource is not { } dataSource)
            return;

        int texIdx = normalizedKey.IndexOf("#tex:", StringComparison.OrdinalIgnoreCase);
        string modelKey = texIdx >= 0 ? normalizedKey[..texIdx] : normalizedKey;

        // Spec 275 CASC-2: CascDataSource resolves FileDataIDs directly and fans out SFID/TXID/GFID/MODI/MOMT
        // off-thread in PrefetchWorkerAsync; never run render-thread .skin listfile scans or .mdx/.mdl probes.
        if (dataSource is CascDataSource)
        {
            dataSource.PrefetchFile(modelKey);
            return;
        }

        string canonicalModelPath = _pathResolver.ResolveCanonicalModelPath(modelKey);
        dataSource.PrefetchFile(canonicalModelPath);

        if (canonicalModelPath.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase))
            return;

        if (canonicalModelPath.Equals(normalizedKey, StringComparison.OrdinalIgnoreCase))
        {
            foreach (string alternatePath in _pathResolver.GetAlternateModelPaths(normalizedKey))
            {
                string resolvedAlternatePath = _pathResolver.ResolveCanonicalModelPath(alternatePath);
                if (!resolvedAlternatePath.Equals(canonicalModelPath, StringComparison.OrdinalIgnoreCase))
                    dataSource.PrefetchFile(resolvedAlternatePath);
            }
        }

        if (_knownMissingM2SkinPaths.ContainsKey(canonicalModelPath))
            return;

        foreach (string skinCandidate in WarcraftNetM2Adapter.BuildSkinCandidates(canonicalModelPath).Distinct(StringComparer.OrdinalIgnoreCase))
        {
            dataSource.PrefetchFile(skinCandidate);
        }
    }

    private WmoRenderer? LoadWmoModel(string normalizedKey)
    {
        _decodeWorker.CancelPending(normalizedKey);
        PreparedModelPackage pkg = PrepareWmoModelPackage(normalizedKey);
        return UploadWmoPackage(pkg);
    }

    private WmoRenderer? UploadWmoPackage(PreparedModelPackage pkg)
    {
        string normalizedKey = pkg.NormalizedKey;
        if (pkg.Error != null)
        {
            ViewerLog.Error(ViewerLog.Category.Wmo, $"WMO failed: {Path.GetFileName(normalizedKey)}\n{pkg.Error}");
            return null;
        }

        if (pkg.WmoData == null)
            return null;

        if (pkg.WmoSummary is { } summary)
            _wmoMeshSummaries[normalizedKey] = summary;

        long gpuStart = Stopwatch.GetTimestamp();
        try
        {
            string modelDir = Path.GetDirectoryName(normalizedKey) ?? "";
            WmoRenderer renderer = new WmoRenderer(_gl, pkg.WmoData, modelDir, _dataSource, _texResolver, _buildVersion,
                deferInitialDoodadLoads: true,
                deferInitialMaterialTextureLoads: true,
                enableRuntimeGroupVisibility: _enableRuntimeWmoGroupVisibility,
                modelPath: normalizedKey)
            {
                DoodadModelShare = _wmoDoodadModels,
            };
            renderer.SetRuntimeGroupLiquidsVisible(_enableRuntimeWmoGroupLiquids);
            LoadPhases.Mark(ModelLoadPhase.WmoGpuCreate, gpuStart);
            return renderer;
        }
        catch (Exception ex)
        {
            ViewerLog.Error(ViewerLog.Category.Wmo, $"WMO GPU upload failed: {Path.GetFileName(normalizedKey)}\n{ex}");
            return null;
        }
    }

    private PreparedModelPackage PrepareWmoModelPackage(string normalizedKey)
    {
        var stopwatch = Stopwatch.StartNew();
        long phaseStart = Stopwatch.GetTimestamp();
        try
        {
            WmoV14ToV17Converter.WmoV14Data? wmo = LoadWmoDataModel(normalizedKey);
            if (wmo == null)
            {
                return new PreparedModelPackage
                {
                    NormalizedKey = normalizedKey,
                    IsMdx = false,
                    ResolvedModelPath = normalizedKey,
                    UnloadableWmo = _unloadableWmoKeys.ContainsKey(normalizedKey),
                    DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
                };
            }

            LoadPhases.Mark(ModelLoadPhase.WmoParse, phaseStart);
            WmoMeshSummary summary = _wmoMeshSummaries.GetOrAdd(normalizedKey, _ => WmoMeshSummaryBuilder.BuildWmoMeshSummary(wmo));

            return new PreparedModelPackage
            {
                NormalizedKey = normalizedKey,
                IsMdx = false,
                ResolvedModelPath = normalizedKey,
                WmoData = wmo,
                WmoSummary = summary,
                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
            };
        }
        catch (Exception ex)
        {
            return new PreparedModelPackage
            {
                NormalizedKey = normalizedKey,
                IsMdx = false,
                ResolvedModelPath = normalizedKey,
                Error = ex,
                DecodeDurationMs = stopwatch.Elapsed.TotalMilliseconds,
            };
        }
        finally
        {
            if (stopwatch.Elapsed.TotalMilliseconds >= 50)
            {
                ViewerLog.Info(
                    ViewerLog.Category.Wmo,
                    $"[WMO-DECODE] {normalizedKey}: total {stopwatch.Elapsed.TotalMilliseconds:F1} ms");
            }
        }
    }

    private WmoV14ToV17Converter.WmoV14Data? LoadWmoDataModel(string normalizedKey)
    {
        if (_unloadableWmoKeys.ContainsKey(normalizedKey))
            return null;

        byte[]? data = ReadFileData(normalizedKey);
        if (data == null || data.Length == 0)
        {
            if (_wmoModels.Count < 3)
                ViewerLog.Debug(ViewerLog.Category.Wmo, $"WMO data null for: \"{normalizedKey}\"");
            return null;
        }

        if (_wmoModels.Count < 3)
            ViewerLog.Debug(ViewerLog.Category.Wmo, $"WMO data found for: \"{normalizedKey}\" ({data.Length} bytes)");

        int version = WmoMeshSummaryBuilder.DetectWmoVersion(data);
        if (version >= 17)
        {
            var v17Parser = new WmoV17ToV14Converter();
            try
            {
                WmoV14ToV17Converter.WmoV14Data wmo = v17Parser.ParseV17ToModel(data, LoadWmoGroupBytes(normalizedKey, data));
                ViewerLog.Trace($"[WMO] Parsed v{version} direct: {Path.GetFileName(normalizedKey)} ({wmo.Groups.Count} groups)");
                return wmo;
            }
            catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException or ArgumentException or IndexOutOfRangeException)
            {
                // A WMO layout this parser does not understand must never take the world down with it.
                if (_unloadableWmoKeys.TryAdd(normalizedKey, 0))
                    ViewerLog.Important(ViewerLog.Category.Wmo, $"[WMO] Skipping {normalizedKey}: {ex.GetType().Name}: {ex.Message}");
                return null;
            }
        }

        // Spec 275 Phase 1: parse WMO v14/v16 directly in memory without writing to Path.GetTempPath().
        var converter = new WmoV14ToV17Converter();
        WmoV14ToV17Converter.WmoV14Data parsedV14 = converter.ParseWmoV14(data);

        if (parsedV14.Groups.Count == 0 && parsedV14.GroupCount > 0 && _dataSource != null)
        {
            string wmoDir = Path.GetDirectoryName(normalizedKey)?.Replace('/', '\\') ?? "";
            string wmoBase = Path.GetFileNameWithoutExtension(normalizedKey);
            for (int gi = 0; gi < parsedV14.GroupCount; gi++)
            {
                string groupName = $"{wmoBase}_{gi:D3}.wmo";
                string groupPath = string.IsNullOrEmpty(wmoDir) ? groupName : $"{wmoDir}\\{groupName}";
                byte[]? groupBytes = ReadFileData(groupPath);
                if (groupBytes != null && groupBytes.Length > 0)
                    converter.ParseGroupFile(groupBytes, parsedV14, gi);
            }

            for (int gi = 0; gi < parsedV14.Groups.Count; gi++)
            {
                if (parsedV14.Groups[gi].Name == null)
                    parsedV14.Groups[gi].Name = $"group_{gi}";
            }
        }

        return parsedV14;
    }

    private List<byte[]> LoadWmoGroupBytes(string normalizedKey, byte[] rootBytes)
    {
        string directory = Path.GetDirectoryName(normalizedKey)?.Replace('/', '\\') ?? "";
        string baseName = Path.GetFileNameWithoutExtension(normalizedKey);
        var groupBytesList = new List<byte[]>();

        // Spec 239: v17 roots from FileDataID-era builds list their group files in GFID.
        uint[] groupFileDataIds = WmoV17ToV14Converter.ReadGroupFileDataIds(rootBytes);
        if (groupFileDataIds.Length > 0)
        {
            foreach (uint groupFileDataId in groupFileDataIds)
            {
                byte[]? groupBytes = groupFileDataId == 0 ? null : ReadFileData(FileDataIdPaths.Resolve(groupFileDataId));
                if (groupBytes == null || groupBytes.Length == 0)
                {
                    ViewerLog.Debug(ViewerLog.Category.Wmo, $"[WMO] {baseName}: GFID group {groupFileDataId} not readable; stopping group load");
                    break;
                }

                groupBytesList.Add(groupBytes);
            }

            return groupBytesList;
        }

        for (int gi = 0; gi < 512; gi++)
        {
            string groupName = $"{baseName}_{gi:D3}.wmo";
            string groupPath = string.IsNullOrEmpty(directory) ? groupName : $"{directory}\\{groupName}";
            byte[]? groupBytes = ReadFileData(groupPath);
            if (groupBytes == null || groupBytes.Length == 0)
                break;

            groupBytesList.Add(groupBytes);
        }

        return groupBytesList;
    }



    // ── LRU helpers ─────────────────────────────────────────────────────

    private static void TouchLru(LinkedList<string> lru, Dictionary<string, LinkedListNode<string>> map, string key)
    {
        if (map.TryGetValue(key, out var node))
        {
            lru.Remove(node);
            lru.AddLast(node);
        }
        else
        {
            var newNode = lru.AddLast(key);
            map[key] = newNode;
        }
    }

    private void RememberMissingM2SkinPath(string resolvedModelPath, string normalizedKey)
    {
        _knownMissingM2SkinPaths.TryAdd(resolvedModelPath, 0);

        if (_loggedMissingM2SkinPaths.TryAdd(resolvedModelPath, 0))
        {
            ViewerLog.Important(ViewerLog.Category.Mdx, $"[M2] Missing companion .skin for: {Path.GetFileName(normalizedKey)}");
            return;
        }

        Interlocked.Increment(ref _suppressedMissingM2SkinLogCount);
    }

    private void EvictMdxIfNeeded()
    {
        if (MaxMdxCached <= 0)
            return;

        while (_mdxModels.Count > MaxMdxCached && _mdxLru.Count > 0)
        {
            string oldest = _mdxLru.First!.Value;
            _mdxLru.RemoveFirst();
            _mdxLruMap.Remove(oldest);
            if (_mdxModels.TryGetValue(oldest, out var r))
            {
                r?.Dispose();
                _mdxModels.Remove(oldest);
            }
        }
    }

    private void EvictWmoIfNeeded()
    {
        if (MaxWmoCached <= 0)
            return;

        while (_wmoModels.Count > MaxWmoCached && _wmoLru.Count > 0)
        {
            string oldest = _wmoLru.First!.Value;
            _wmoLru.RemoveFirst();
            _wmoLruMap.Remove(oldest);
            if (_wmoModels.TryGetValue(oldest, out var r))
            {
                r?.Dispose();
                _wmoModels.Remove(oldest);
            }
        }
    }

    private void EvictFileCacheIfNeededUnderLock()
    {
        while ((_fileDataCache.Count > MaxFileCached || _fileDataCacheBytes > MaxFileCacheBytes) && _fileLru.Count > 0)
        {
            string oldest = _fileLru.First!.Value;
            _fileLru.RemoveFirst();
            _fileLruMap.Remove(oldest);
            if (_fileDataCache.TryGetValue(oldest, out byte[]? data))
                _fileDataCacheBytes -= data?.LongLength ?? 0;
            _fileDataCache.Remove(oldest);
        }
    }

    public void Dispose()
    {
        _decodeWorker.Dispose();
        foreach (var r in _mdxModels.Values)
            r?.Dispose();
        _mdxModels.Clear();
        _mdxLru.Clear();
        _mdxLruMap.Clear();

        foreach (var r in _wmoModels.Values)
            r?.Dispose();
        _wmoModels.Clear();
        _wmoLru.Clear();
        _wmoLruMap.Clear();

        lock (_fileCacheLock)
        {
            _fileDataCache.Clear();
            _fileDataCacheBytes = 0;
            _fileLru.Clear();
            _fileLruMap.Clear();
        }

        _prefetchedModelKeys.Clear();
        _bestSkinPathCache.Clear();
        _knownMissingM2SkinPaths.Clear();
        _loggedMissingM2SkinPaths.Clear();
        _pathResolver.Clear();
    }
}

