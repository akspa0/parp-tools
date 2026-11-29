using System.Collections.Concurrent;
using WoWViewer.Logging;

namespace WoWViewer.Terrain.Streaming;

/// <summary>
/// Spec 275 Phase 3: bounded background worker pool that pulls camera-ranked M2 and WMO requests
/// from <see cref="WorldAssetPriorityQueue"/>, performs all archive reads and CPU geometry decoding
/// off the render thread, and publishes <see cref="PreparedModelPackage"/>s for fast GL upload.
/// </summary>
internal sealed class WorldAssetDecodeWorker : IDisposable
{
    private readonly WorldAssetPriorityQueue _queue = new();
    private readonly SemaphoreSlim _signal = new(0);
    private readonly ConcurrentDictionary<string, byte> _inFlight = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentQueue<PreparedModelPackage> _completed = new();
    private readonly CancellationTokenSource _cts = new();
    private readonly Func<string, PreparedModelPackage> _decodeMdx;
    private readonly Func<string, PreparedModelPackage> _decodeWmo;
    private int _completedCount;
    private volatile bool _disposed;

    public WorldAssetDecodeWorker(
        Func<string, PreparedModelPackage> decodeMdx,
        Func<string, PreparedModelPackage> decodeWmo)
    {
        _decodeMdx = decodeMdx ?? throw new ArgumentNullException(nameof(decodeMdx));
        _decodeWmo = decodeWmo ?? throw new ArgumentNullException(nameof(decodeWmo));

        int workerCount = Math.Clamp(Environment.ProcessorCount / 2, 2, 6);
        for (int i = 0; i < workerCount; i++)
            _ = Task.Run(() => WorkerLoopAsync(_cts.Token));
    }

    public WorldAssetPriorityQueue PriorityQueue => _queue;

    public int PendingCount => _queue.Count + _inFlight.Count + Volatile.Read(ref _completedCount);

    public int ReadyPackageCount => Volatile.Read(ref _completedCount);

    public void EnqueueOrPromote(
        string normalizedKey,
        bool isMdx,
        float distanceSq,
        bool inFrustum,
        bool isPriority)
    {
        if (_disposed || string.IsNullOrWhiteSpace(normalizedKey))
            return;

        // If a worker is already decoding this exact key right now, do not queue a duplicate decode.
        if (_inFlight.ContainsKey(normalizedKey))
            return;

        if (_queue.EnqueueOrUpdate(normalizedKey, isMdx, distanceSq, inFrustum, isPriority))
            _signal.Release();
    }

    public bool TryDequeueCompleted(out PreparedModelPackage? package)
    {
        if (_completed.TryDequeue(out package))
        {
            Interlocked.Decrement(ref _completedCount);
            return true;
        }

        return false;
    }

    public void CancelPending(string normalizedKey) => _queue.Remove(normalizedKey);

    private async Task WorkerLoopAsync(CancellationToken cancellationToken)
    {
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                await _signal.WaitAsync(cancellationToken).ConfigureAwait(false);
                if (!_queue.TryDequeue(out bool isMdx, out string? key) || string.IsNullOrWhiteSpace(key))
                    continue;

                if (!_inFlight.TryAdd(key, 0))
                    continue;

                try
                {
                    PreparedModelPackage pkg = isMdx ? _decodeMdx(key) : _decodeWmo(key);
                    _completed.Enqueue(pkg);
                    Interlocked.Increment(ref _completedCount);
                }
                catch (Exception ex)
                {
                    ViewerLog.Debug(ViewerLog.Category.General, $"[DecodeWorker] {key} failed: {ex.Message}");
                    _completed.Enqueue(new PreparedModelPackage
                    {
                        NormalizedKey = key,
                        IsMdx = isMdx,
                        Error = ex,
                    });
                    Interlocked.Increment(ref _completedCount);
                }
                finally
                {
                    _inFlight.TryRemove(key, out _);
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

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        _cts.Cancel();
        _queue.Clear();
        while (_completed.TryDequeue(out _))
        {
        }
        Volatile.Write(ref _completedCount, 0);
        _cts.Dispose();
        _signal.Dispose();
    }
}
