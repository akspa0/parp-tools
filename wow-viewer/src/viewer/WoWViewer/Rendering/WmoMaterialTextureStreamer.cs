using System.Collections.Concurrent;
using System.Diagnostics;
using System.Threading.Channels;
using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WoWViewer.DataSources;
using WoWViewer.Logging;

namespace WoWViewer.Rendering;

/// <summary>
/// Spec 275 Phase 5: off-render-thread BLP reading and direct DXT packet preparation for world WMO
/// material textures, paired with <see cref="M2TextureCache"/> for cross-WMO GPU texture sharing.
/// </summary>
internal static class WmoMaterialTextureStreamer
{
    internal sealed class Request
    {
        public required WmoMaterialManager Owner { get; init; }
        public required int Generation { get; init; }
        public required int MaterialIndex { get; init; }
        public required string TextureName { get; init; }
        public required string SharedRequestKey { get; init; }
        public bool ForceDecode { get; init; }
    }

    internal sealed class Result
    {
        public required Request Request { get; init; }
        public string ResolvedPath { get; init; } = string.Empty;
        public BlpCompressedTexture? Compressed { get; init; }
        public byte[]? Pixels { get; init; }
        public int Width { get; init; }
        public int Height { get; init; }
        public bool ResolvedOnly { get; init; }
        public int WaitFrames { get; init; }
        public bool Succeeded => !string.IsNullOrEmpty(ResolvedPath) && (ResolvedOnly || Compressed != null || Pixels != null);
    }

    private static readonly Channel<Request> Queue = Channel.CreateUnbounded<Request>(new UnboundedChannelOptions { SingleReader = false });
    private static readonly ConcurrentQueue<Result> Completed = new();
    private static readonly ConcurrentQueue<Result> Deferred = new();
    private static readonly ConcurrentDictionary<string, byte> DecodedKeys = new(StringComparer.OrdinalIgnoreCase);

    private static int _workersStarted;
    private static long _queued;
    private static long _decoded;
    private static long _sharedHits;
    private static long _uploaded;
    private static double _decodeMsTotal;
    private static double _uploadMsTotal;
    private static readonly Lock StatsLock = new();

    public static int PendingCount =>
        Math.Max(0, (int)(Interlocked.Read(ref _queued) - Interlocked.Read(ref _decoded) - Interlocked.Read(ref _sharedHits))) + Completed.Count;

    public static (long Queued, long Decoded, long SharedHits, long Uploaded, double AvgDecodeMs, double AvgUploadMs) Stats
    {
        get
        {
            lock (StatsLock)
            {
                long decoded = Interlocked.Read(ref _decoded);
                long uploaded = Interlocked.Read(ref _uploaded);
                return (
                    Interlocked.Read(ref _queued),
                    decoded,
                    Interlocked.Read(ref _sharedHits),
                    uploaded,
                    decoded == 0 ? 0 : _decodeMsTotal / decoded,
                    uploaded == 0 ? 0 : _uploadMsTotal / uploaded);
            }
        }
    }

    public static void Enqueue(Request request)
    {
        EnsureWorkers();
        Interlocked.Increment(ref _queued);
        Queue.Writer.TryWrite(request);
    }

    public static int ProcessCompleted(double budgetMs, int maxUploads = int.MaxValue)
    {
        while (Deferred.TryDequeue(out Result? waiting))
            Completed.Enqueue(waiting);

        if (Completed.IsEmpty || maxUploads <= 0 || budgetMs <= 0)
            return 0;

        long start = Stopwatch.GetTimestamp();
        int processed = 0;
        while (processed < maxUploads && Completed.TryDequeue(out Result? result))
        {
            long uploadStart = Stopwatch.GetTimestamp();
            bool uploaded = result.Request.Owner.CompleteStreamedMaterialTexture(result);
            if (uploaded)
            {
                double ms = Stopwatch.GetElapsedTime(uploadStart).TotalMilliseconds;
                lock (StatsLock)
                    _uploadMsTotal += ms;
                Interlocked.Increment(ref _uploaded);
            }

            processed++;
            if (Stopwatch.GetElapsedTime(start).TotalMilliseconds >= budgetMs)
                break;
        }

        return processed;
    }

    internal static string DecodedKey(IDataSource? dataSource, string resolvedPath)
        => $"{(dataSource is null ? 0 : System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(dataSource))}|wmo|{resolvedPath.Replace('/', '\\').ToLowerInvariant()}";

    internal static void ForgetDecoded(string decodedKey) => DecodedKeys.TryRemove(decodedKey, out _);

    internal static void RecordImmediateSharedHit() => Interlocked.Increment(ref _sharedHits);

    internal static void DeferShared(Result result)
        => Deferred.Enqueue(new Result
        {
            Request = result.Request,
            ResolvedPath = result.ResolvedPath,
            ResolvedOnly = true,
            WaitFrames = result.WaitFrames + 1,
        });

    private static void EnsureWorkers()
    {
        if (Interlocked.Exchange(ref _workersStarted, 1) == 1)
            return;

        int workers = Math.Clamp(Environment.ProcessorCount / 4, 2, 4);
        for (int i = 0; i < workers; i++)
            _ = Task.Run(WorkerLoopAsync);
    }

    private static async Task WorkerLoopAsync()
    {
        await foreach (Request request in Queue.Reader.ReadAllAsync().ConfigureAwait(false))
        {
            Result result;
            try
            {
                result = ResolveOffThread(request);
            }
            catch (Exception ex)
            {
                ViewerLog.Debug(ViewerLog.Category.Wmo, $"[WMO] Streamed material texture failed for '{request.TextureName}': {ex.Message}");
                Interlocked.Increment(ref _decoded);
                result = new Result { Request = request };
            }

            Completed.Enqueue(result);
        }
    }

    private static Result ResolveOffThread(Request request)
    {
        IDataSource? dataSource = request.Owner.TextureDataSource;
        if (dataSource == null || !TryReadBlpBytes(dataSource, request.TextureName, out byte[]? blpBytes, out string resolvedPath) || blpBytes == null)
        {
            Interlocked.Increment(ref _decoded);
            return new Result { Request = request };
        }

        string key = DecodedKey(dataSource, resolvedPath);
        if (!request.ForceDecode && !DecodedKeys.TryAdd(key, 0))
        {
            Interlocked.Increment(ref _sharedHits);
            return new Result
            {
                Request = request,
                ResolvedPath = resolvedPath,
                ResolvedOnly = true,
            };
        }

        DecodedKeys.TryAdd(key, 0);
        long decodeStart = Stopwatch.GetTimestamp();

        if (BlpCompressedTexture.TryCreate(blpBytes, resolvedPath) is { } compressed)
        {
            double dxtMs = Stopwatch.GetElapsedTime(decodeStart).TotalMilliseconds;
            lock (StatsLock)
                _decodeMsTotal += dxtMs;
            Interlocked.Increment(ref _decoded);
            return new Result
            {
                Request = request,
                ResolvedPath = resolvedPath,
                Compressed = compressed,
            };
        }

        try
        {
            using var ms = new MemoryStream(blpBytes, writable: false);
            using var blp = new BlpFile(ms);
            using Image<Rgba32> image = blp.GetImage(0);
            byte[] pixels = new byte[image.Width * image.Height * 4];
            image.CopyPixelDataTo(pixels);

            double rgbaMs = Stopwatch.GetElapsedTime(decodeStart).TotalMilliseconds;
            lock (StatsLock)
                _decodeMsTotal += rgbaMs;
            Interlocked.Increment(ref _decoded);
            return new Result
            {
                Request = request,
                ResolvedPath = resolvedPath,
                Pixels = pixels,
                Width = image.Width,
                Height = image.Height,
            };
        }
        catch (Exception ex)
        {
            DecodedKeys.TryRemove(key, out _);
            ViewerLog.Trace($"[WmoRenderer] Failed to decode BLP {resolvedPath}: {ex.Message}");
            Interlocked.Increment(ref _decoded);
            return new Result { Request = request };
        }
    }

    private static bool TryReadBlpBytes(IDataSource dataSource, string texName, out byte[]? blpData, out string resolvedPath)
    {
        resolvedPath = texName.Replace('/', '\\');
        blpData = dataSource.ReadFile(texName);
        if (blpData is { Length: > 0 })
            return true;

        if (!string.Equals(texName, resolvedPath, StringComparison.Ordinal))
        {
            blpData = dataSource.ReadFile(resolvedPath);
            if (blpData is { Length: > 0 })
                return true;
        }

        if (dataSource is MpqDataSource mpqDs)
        {
            string? found = mpqDs.FindInFileSet(resolvedPath);
            if (!string.IsNullOrEmpty(found))
            {
                blpData = dataSource.ReadFile(found);
                if (blpData is { Length: > 0 })
                {
                    resolvedPath = found.Replace('/', '\\');
                    return true;
                }
            }
        }

        blpData = null;
        return false;
    }
}
