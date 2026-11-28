namespace WoWViewer.Terrain.Streaming;

/// <summary>
/// Spec 275 Phase 4: thread-safe camera-distance and frustum-weighted priority queue for world
/// M2/MDX and WMO asset loads. Nearest in-frustum candidates pop first; closer re-observations
/// promote already-queued keys in O(log N) via lazy versioned heap entries.
/// </summary>
public sealed class WorldAssetPriorityQueue
{
    public const float FrustumScoreMultiplier = 0.25f;
    public const float BackgroundTilePrewarmDistanceSq = 900_000f; // ~950 yd baseline score for unplaced prewarm
    public const int PruneTriggerThreshold = 512;
    public const float MaxRetainedStaleScore = 2500f * 2500f;

    private sealed class EntryState
    {
        public required string Key { get; init; }
        public required bool IsMdx { get; init; }
        public float BestScore;
        public long Version;
        public bool IsPriority;
    }

    private readonly Lock _sync = new();
    private readonly PriorityQueue<(string Key, long Version), float> _heap = new();
    private readonly Dictionary<string, EntryState> _entries = new(StringComparer.OrdinalIgnoreCase);
    private long _nextVersion;
    private int _priorityMdxCount;
    private int _priorityWmoCount;

    public static float ComputeScore(float distanceSq, bool inFrustum)
    {
        float clampedDistanceSq = float.IsFinite(distanceSq) && distanceSq > 0f ? distanceSq : 0f;
        return clampedDistanceSq * (inFrustum ? FrustumScoreMultiplier : 1.0f);
    }

    public int Count
    {
        get
        {
            lock (_sync)
                return _entries.Count;
        }
    }

    public int PriorityMdxCount => Volatile.Read(ref _priorityMdxCount);

    public int PriorityWmoCount => Volatile.Read(ref _priorityWmoCount);

    public bool EnqueueOrUpdate(
        string normalizedKey,
        bool isMdx,
        float distanceSq = BackgroundTilePrewarmDistanceSq,
        bool inFrustum = false,
        bool isPriority = false)
    {
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return false;

        float score = ComputeScore(distanceSq, inFrustum);

        lock (_sync)
        {
            if (_entries.TryGetValue(normalizedKey, out EntryState? existing))
            {
                bool promotedPriority = isPriority && !existing.IsPriority;
                if (promotedPriority)
                {
                    existing.IsPriority = true;
                    IncrementPriorityCount(existing.IsMdx);
                }

                // Re-insert only when the new observation meaningfully improves priority (> 5% closer).
                if (score < existing.BestScore * 0.95f || (score < existing.BestScore && existing.BestScore - score > 16f))
                {
                    existing.BestScore = score;
                    existing.Version = ++_nextVersion;
                    _heap.Enqueue((existing.Key, existing.Version), score);
                }

                return false;
            }

            long version = ++_nextVersion;
            var created = new EntryState
            {
                Key = normalizedKey,
                IsMdx = isMdx,
                BestScore = score,
                Version = version,
                IsPriority = isPriority,
            };
            _entries[normalizedKey] = created;
            if (isPriority)
                IncrementPriorityCount(isMdx);

            _heap.Enqueue((normalizedKey, version), score);

            if (_entries.Count > PruneTriggerThreshold)
                PruneStaleEntriesUnderLock(MaxRetainedStaleScore);

            return true;
        }
    }

    public bool TryDequeue(out bool isMdx, out string? normalizedKey)
    {
        lock (_sync)
        {
            while (_heap.TryDequeue(out (string Key, long Version) item, out _))
            {
                if (!_entries.TryGetValue(item.Key, out EntryState? state) || state.Version != item.Version)
                    continue;

                _entries.Remove(item.Key);
                if (state.IsPriority)
                    DecrementPriorityCount(state.IsMdx);

                isMdx = state.IsMdx;
                normalizedKey = state.Key;
                return true;
            }
        }

        isMdx = false;
        normalizedKey = null;
        return false;
    }

    public bool Remove(string normalizedKey)
    {
        if (string.IsNullOrWhiteSpace(normalizedKey))
            return false;

        lock (_sync)
        {
            if (!_entries.Remove(normalizedKey, out EntryState? removed))
                return false;

            if (removed.IsPriority)
                DecrementPriorityCount(removed.IsMdx);
            return true;
        }
    }

    public int PruneBeyond(float maxScore)
    {
        lock (_sync)
            return PruneStaleEntriesUnderLock(maxScore);
    }

    public void Clear()
    {
        lock (_sync)
        {
            _heap.Clear();
            _entries.Clear();
            Volatile.Write(ref _priorityMdxCount, 0);
            Volatile.Write(ref _priorityWmoCount, 0);
        }
    }

    private int PruneStaleEntriesUnderLock(float maxScore)
    {
        List<string>? toRemove = null;
        foreach (KeyValuePair<string, EntryState> pair in _entries)
        {
            if (pair.Value.BestScore > maxScore)
            {
                toRemove ??= new List<string>();
                toRemove.Add(pair.Key);
            }
        }

        if (toRemove is null)
            return 0;

        for (int i = 0; i < toRemove.Count; i++)
        {
            if (_entries.Remove(toRemove[i], out EntryState? removed) && removed.IsPriority)
                DecrementPriorityCount(removed.IsMdx);
        }

        return toRemove.Count;
    }

    private void IncrementPriorityCount(bool isMdx)
    {
        if (isMdx)
            Interlocked.Increment(ref _priorityMdxCount);
        else
            Interlocked.Increment(ref _priorityWmoCount);
    }

    private void DecrementPriorityCount(bool isMdx)
    {
        if (isMdx)
            Interlocked.Decrement(ref _priorityMdxCount);
        else
            Interlocked.Decrement(ref _priorityWmoCount);
    }
}
