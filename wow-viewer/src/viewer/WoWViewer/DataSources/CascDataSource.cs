using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text;
using System.Threading.Channels;
using WoWViewer.Logging;
using WowViewer.Core.IO.Casc;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.M2;

namespace WoWViewer.DataSources;

/// <summary>
/// Spec 238: data source over one or more products of a local CASC install. Virtual paths resolve
/// through the community listfile to FileDataIDs; each product is tried in order and the first
/// that returns bytes wins. This matters when a product lists a file in its root but does not have
/// the data on disk (measured: wow_classic_beta 1.60.1 lists the DAT v26 tileset BLPs without local
/// data, while wow_classic_era 1.15.9 has most of them).
/// <para>
/// Loading speed (measured 2026-09-16 on the beta development map): first-time CDN downloads of the
/// 460 WMO material textures took 87.7 s one at a time versus 1.0 s warm. <see cref="PrefetchFile"/>
/// therefore reads in the background on a worker pool, fans out to the files a model needs (M2 SFID
/// skin + TXID textures; WMO GFID groups, MOMT texture FileDataIDs, MODI doodads) and keeps the bytes
/// in a bounded cache the render-thread loaders then hit.
/// </para>
/// </summary>
public sealed class CascDataSource : IDataSource
{
    private const long MaxCachedBytes = 1024L * 1024 * 1024;

    private readonly IReadOnlyList<CascStorage> _storages;
    private readonly CommunityListfile _listfile;
    private readonly Func<uint, string?> _resolver;
    private readonly ConcurrentDictionary<string, uint> _aliases = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, IReadOnlyList<string>> _fileListsByExtension = new(StringComparer.OrdinalIgnoreCase);
    private readonly Lazy<List<string>> _fileList;

    private readonly ConcurrentDictionary<uint, byte[]> _bytes = new();
    private readonly ConcurrentQueue<uint> _cacheOrder = new();
    private long _cachedBytes;
    private readonly ConcurrentDictionary<uint, byte> _prefetchSeen = new();
    private readonly ConcurrentDictionary<uint, byte> _dependenciesEnqueued = new();
    private readonly ConcurrentDictionary<uint, Lazy<byte[]?>> _inFlightReads = new();
    // Two-lane prefetch (Spec 275 CASC-2): model/WMO roots, SFID skins, and GFID groups drain ahead
    // of bulk TXID/MOMT textures and MODI doodad fan-out so continent texture floods never starve geometry.
    private readonly Channel<uint> _priorityPrefetchQueue = Channel.CreateUnbounded<uint>(new UnboundedChannelOptions { SingleReader = false });
    private readonly Channel<uint> _bulkPrefetchQueue = Channel.CreateUnbounded<uint>(new UnboundedChannelOptions { SingleReader = false });
    private readonly SemaphoreSlim _prefetchSignal = new(0);
    private readonly CancellationTokenSource _prefetchCancellation = new();
    private long _prefetchCompleted;
    private long _cacheHits;
    private long _coalescedHits;
    private long _loaderMisses, _loaderMissTicks, _prefetchReadTicks;

    public CascDataSource(IReadOnlyList<CascStorage> storages, CommunityListfile listfile)
    {
        if (storages.Count == 0)
            throw new ArgumentException("At least one CASC product is required.", nameof(storages));

        _storages = storages;
        foreach (CascStorage storage in storages)
            storage.Log ??= static message => ViewerLog.Important(ViewerLog.Category.MpqData, message);
        _listfile = listfile;
        _resolver = listfile.GetPath;
        FileDataIdPaths.Resolver = _resolver;
        _fileList = new Lazy<List<string>>(() => _listfile.Entries
            .Where(entry => FileExists(entry.Key))
            .Select(static entry => entry.Value.Replace('/', '\\'))
            .ToList());

        int workers = Math.Clamp(Environment.ProcessorCount / 2, 4, 12);
        for (int i = 0; i < workers; i++)
            _ = Task.Run(() => PrefetchWorkerAsync(_prefetchCancellation.Token));
    }

    public string Name => "CASC: " + string.Join(" + ", _storages.Select(static s => $"{s.Product.Product} {s.Product.Version}"));

    public bool IsLoaded => true;

    public IReadOnlyList<CascStorage> Storages => _storages;

    /// <summary>Background prefetch reads completed, cache hits served to loaders, and bytes held.</summary>
    public (long PrefetchCompleted, long CacheHits, long CachedBytes) Stats => (Interlocked.Read(ref _prefetchCompleted), Interlocked.Read(ref _cacheHits), Interlocked.Read(ref _cachedBytes));

    /// <summary>
    /// Spec 275 CASC-1: how reads are being served. <c>LoaderMisses</c> are <see cref="ReadFile(uint)"/>
    /// calls the prefetch cache did not hold, each of which blocks its caller (often the render thread)
    /// for a full read; a low count with a high prefetch count means prefetch is keeping ahead.
    /// </summary>
    public CascDataSourceReadStats ReadStats => new(
        CascReadStats.Combine(_storages.Select(static s => s.ReadStats)),
        Interlocked.Read(ref _loaderMisses),
        Interlocked.Read(ref _loaderMissTicks) * 1000.0 / Stopwatch.Frequency,
        Interlocked.Read(ref _prefetchCompleted),
        Interlocked.Read(ref _prefetchReadTicks) * 1000.0 / Stopwatch.Frequency,
        Interlocked.Read(ref _coalescedHits));

    public bool FileExists(string virtualPath) =>
        TryGetFileDataId(virtualPath, out uint fileDataId) && FileExists(fileDataId);

    public bool FileExists(uint fileDataId) => _storages.Any(s => s.FileExists(fileDataId));

    public byte[]? ReadFile(string virtualPath) =>
        TryGetFileDataId(virtualPath, out uint fileDataId) ? ReadFile(fileDataId) : null;

    public byte[]? ReadFile(uint fileDataId)
    {
        if (fileDataId == 0)
            return null;

        if (_bytes.TryGetValue(fileDataId, out byte[]? cached))
        {
            Interlocked.Increment(ref _cacheHits);
            return cached;
        }

        long started = Stopwatch.GetTimestamp();
        byte[]? data = ReadAndCacheCoalesced(fileDataId, isPrefetch: false);
        Interlocked.Increment(ref _loaderMisses);
        Interlocked.Add(ref _loaderMissTicks, Stopwatch.GetTimestamp() - started);
        return data;
    }

    public void PrefetchFile(string virtualPath)
    {
        if (TryGetFileDataId(virtualPath, out uint fileDataId))
            EnqueuePrefetch(fileDataId, highPriority: true);
    }

    public void PrefetchFile(uint fileDataId, bool highPriority = true) =>
        EnqueuePrefetch(fileDataId, highPriority);

    public void RegisterFileDataIdAlias(string virtualPath, uint fileDataId)
    {
        if (fileDataId != 0)
            _aliases[NormalizeAlias(virtualPath)] = fileDataId;
    }

    public bool TryResolveWritablePath(string virtualPath, out string? fullPath)
    {
        fullPath = null;
        return false;
    }

    public IReadOnlyList<string> GetFileList(string? extensionFilter = null)
    {
        if (extensionFilter is null)
            return _fileList.Value;

        // Measured: one filter pass over the ~1.4M present entries costs ~23 ms; callers invoke this per
        // model (skin lookup) and per missing texture, so cache each extension's list once.
        return _fileListsByExtension.GetOrAdd(extensionFilter, ext =>
            _fileList.Value.Where(f => f.EndsWith(ext, StringComparison.OrdinalIgnoreCase)).ToList());
    }

    public void Dispose()
    {
        _prefetchCancellation.Cancel();
        _priorityPrefetchQueue.Writer.TryComplete();
        _bulkPrefetchQueue.Writer.TryComplete();
        if (FileDataIdPaths.Resolver == _resolver)
            FileDataIdPaths.Resolver = null;
        foreach (CascStorage storage in _storages)
            storage.Dispose();
        _prefetchCancellation.Dispose();
        _prefetchSignal.Dispose();
    }

    /// <summary>Resolves explicit IDs, registered aliases, or a virtual path through the CASC listfile.</summary>
    public bool TryGetFileDataId(string virtualPath, out uint fileDataId) =>
        FileDataIdPaths.TryParse(virtualPath, out fileDataId)
        || _aliases.TryGetValue(NormalizeAlias(virtualPath), out fileDataId)
        || _listfile.TryGetFileDataId(virtualPath, out fileDataId);

    private static string NormalizeAlias(string path) => path.Replace('/', '\\').TrimStart('\\').ToLowerInvariant();

    private byte[]? ReadFromStorages(uint fileDataId)
    {
        foreach (CascStorage storage in _storages)
        {
            if (storage.TryReadFile(fileDataId, out byte[]? data) == CascReadStatus.Ok && data is not null)
                return data;
        }

        return null;
    }

    private byte[]? ReadAndCacheCoalesced(uint fileDataId, bool isPrefetch)
    {
        if (_bytes.TryGetValue(fileDataId, out byte[]? existing))
            return existing;

        bool createdOwner = false;
        Lazy<byte[]?> lazy = _inFlightReads.GetOrAdd(
            fileDataId,
            id =>
            {
                createdOwner = true;
                return new Lazy<byte[]?>(() => ReadFromStorages(id), LazyThreadSafetyMode.ExecutionAndPublication);
            });

        if (!createdOwner)
            Interlocked.Increment(ref _coalescedHits);

        try
        {
            long started = isPrefetch ? Stopwatch.GetTimestamp() : 0;
            byte[]? data = lazy.Value;
            if (isPrefetch && createdOwner)
                Interlocked.Add(ref _prefetchReadTicks, Stopwatch.GetTimestamp() - started);

            if (data is not null)
            {
                AddToCache(fileDataId, data);
                if (_dependenciesEnqueued.TryAdd(fileDataId, 0))
                    EnqueueDependencies(data);
            }

            return data;
        }
        finally
        {
            if (createdOwner)
                _inFlightReads.TryRemove(new KeyValuePair<uint, Lazy<byte[]?>>(fileDataId, lazy));
        }
    }

    private void EnqueuePrefetch(uint fileDataId, bool highPriority)
    {
        if (fileDataId == 0 || _bytes.ContainsKey(fileDataId) || !_prefetchSeen.TryAdd(fileDataId, 0))
            return;

        ChannelWriter<uint> writer = highPriority ? _priorityPrefetchQueue.Writer : _bulkPrefetchQueue.Writer;
        if (writer.TryWrite(fileDataId))
            _prefetchSignal.Release();
    }

    private async Task PrefetchWorkerAsync(CancellationToken cancellationToken)
    {
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                await _prefetchSignal.WaitAsync(cancellationToken).ConfigureAwait(false);
                if (!_priorityPrefetchQueue.Reader.TryRead(out uint fileDataId)
                    && !_bulkPrefetchQueue.Reader.TryRead(out fileDataId))
                {
                    continue;
                }

                if (_bytes.ContainsKey(fileDataId))
                    continue;

                try
                {
                    byte[]? data = ReadAndCacheCoalesced(fileDataId, isPrefetch: true);
                    if (data is not null)
                        Interlocked.Increment(ref _prefetchCompleted);
                }
                catch (Exception ex)
                {
                    _prefetchSeen.TryRemove(fileDataId, out _);
                    ViewerLog.Debug(ViewerLog.Category.MpqData, $"[CASC] prefetch {fileDataId} failed: {ex.Message}");
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void AddToCache(uint fileDataId, byte[] data)
    {
        if (!_bytes.TryAdd(fileDataId, data))
            return;

        _prefetchSeen.TryAdd(fileDataId, 0);
        _cacheOrder.Enqueue(fileDataId);
        Interlocked.Add(ref _cachedBytes, data.Length);
        while (Interlocked.Read(ref _cachedBytes) > MaxCachedBytes && _cacheOrder.TryDequeue(out uint evict))
        {
            if (_bytes.TryRemove(evict, out byte[]? removed))
            {
                Interlocked.Add(ref _cachedBytes, -removed.Length);
                // Allow evicted entries to be re-prefetched if the camera returns across a continent.
                _prefetchSeen.TryRemove(evict, out _);
            }
        }
    }

    /// <summary>Queues the files a just-read model will ask for next.</summary>
    private void EnqueueDependencies(byte[] data)
    {
        if (M2ChunkedFileIds.TryRead(data, out M2ChunkedFileIds ids))
        {
            if (ids.SkinFileDataIds.Length > 0)
                EnqueuePrefetch(ids.SkinFileDataIds[0], highPriority: true);
            foreach (uint texture in ids.TextureFileDataIds)
                EnqueuePrefetch(texture, highPriority: false);
            return;
        }

        if (!IsWmoRoot(data))
            return;

        bool hasMotx = false;
        (int Offset, int Size)? momt = null;
        int position = 0;
        while (position + 8 <= data.Length)
        {
            string id = ChunkId(data, position);
            int size = BitConverter.ToInt32(data, position + 4);
            if (size < 0 || position + 8L + size > data.Length)
                break;

            int payload = position + 8;
            switch (id)
            {
                case "MOTX":
                    hasMotx = true;
                    break;
                case "MOMT":
                    momt = (payload, size);
                    break;
                case "GFID":
                    // Only the full-detail groups: GFID repeats the group list per LOD (see ReadGroupFileDataIds).
                    foreach (uint groupFileDataId in WowViewer.Core.IO.Converters.WmoV17ToV14Converter.ReadGroupFileDataIds(data))
                        EnqueuePrefetch(groupFileDataId, highPriority: true);
                    break;
                case "MODI":
                    for (int i = 0; i + 4 <= size; i += 4)
                        EnqueuePrefetch(BitConverter.ToUInt32(data, payload + i), highPriority: false);
                    break;
            }

            position += 8 + size;
        }

        // v17 MOMT (64 bytes): texture1 +0x0C, texture2 +0x18, texture3 +0x24 are FileDataIDs when MOTX is absent.
        if (!hasMotx && momt is { } materials)
        {
            for (int record = materials.Offset; record + 64 <= materials.Offset + materials.Size; record += 64)
            {
                EnqueuePrefetch(BitConverter.ToUInt32(data, record + 0x0C), highPriority: false);
                EnqueuePrefetch(BitConverter.ToUInt32(data, record + 0x18), highPriority: false);
                EnqueuePrefetch(BitConverter.ToUInt32(data, record + 0x24), highPriority: false);
            }
        }
    }

    private static bool IsWmoRoot(byte[] data) =>
        data.Length >= 16 && ChunkId(data, 0) == "MVER" && ChunkId(data, 8 + BitConverter.ToInt32(data, 4)) == "MOHD";

    private static string ChunkId(byte[] data, int offset) =>
        offset + 4 <= data.Length ? new string(Encoding.ASCII.GetString(data, offset, 4).Reverse().ToArray()) : string.Empty;
}

/// <summary>Read counters for the CASC data source (Spec 275 CASC-1).</summary>
/// <param name="Storage">Fast/stock read counters summed over the opened products.</param>
/// <param name="LoaderMisses">Synchronous <c>ReadFile</c> calls the prefetch cache did not hold.</param>
/// <param name="LoaderMissTotalMs">Total time callers spent blocked in those reads.</param>
/// <param name="PrefetchReads">Background prefetch reads completed.</param>
/// <param name="PrefetchReadTotalMs">Total worker time spent reading for prefetch.</param>
public readonly record struct CascDataSourceReadStats(
    CascReadStats Storage,
    long LoaderMisses,
    double LoaderMissTotalMs,
    long PrefetchReads,
    double PrefetchReadTotalMs,
    long CoalescedHits = 0)
{
    public double LoaderMissAverageMs => LoaderMisses == 0 ? 0 : LoaderMissTotalMs / LoaderMisses;

    public double PrefetchReadAverageMs => PrefetchReads == 0 ? 0 : PrefetchReadTotalMs / PrefetchReads;
}
