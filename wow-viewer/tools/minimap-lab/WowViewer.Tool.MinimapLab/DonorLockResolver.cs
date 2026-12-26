using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Named diagnostic reason codes emitted by <see cref="DonorLockResolver"/>.</summary>
public static class DonorLockDiagnosticCodes
{
    public const string InvalidCoordinate = "invalid_coordinate";
    public const string InvalidChunkMaskHex = "invalid_chunk_mask_hex";
    public const string EmptyChunkMask = "empty_chunk_mask";
    public const string NoOpLock = "no_op_lock";
    public const string SupersededByIndex = "superseded_by_index";
    public const string UnresolvedDonor = "unresolved_donor";
}

/// <summary>One named lock diagnostic tied to an index in <see cref="DonorLockManifest.Locks"/>.</summary>
public sealed record DonorLockDiagnostic(string Code, int EntryIndex, string Message);

/// <summary>
/// Per-tile, per-chunk authoritative lock decision (<c>specs/328-donor-area-locks/data-model.md</c>).
/// <c>ChunkIndex</c> is <c>chunkY * 16 + chunkX</c>.
/// </summary>
public sealed record ResolvedLockDecision(
    (int TileX, int TileY) TargetTile,
    int ChunkIndex,
    PhaseDataChannel ChannelWinner,
    int WinningEntryIndex,
    string? Diagnostic = null);

/// <summary>
/// Deterministic resolution of a v1 <see cref="DonorLockManifest"/> into per-tile/per-chunk channel
/// winners, named diagnostics, and the <c>AppliedLocks</c> / <c>ConflictedLocks</c> /
/// <c>UnfulfilledLocks</c> counters required by FR-005 and FR-012.
/// </summary>
public sealed class DonorLockResolution
{
    private readonly Dictionary<(int TileX, int TileY), ResolvedLockDecision[]> _decisionsByTile;
    private readonly Dictionary<(int TileX, int TileY, int ChunkIndex, PhaseDataChannel Channel), int> _channelOwners;
    private readonly Dictionary<(int TileX, int TileY, int ChunkIndex), int> _lastWriterByChunk;

    internal DonorLockResolution(
        Dictionary<(int TileX, int TileY), ResolvedLockDecision[]> decisionsByTile,
        Dictionary<(int TileX, int TileY, int ChunkIndex, PhaseDataChannel Channel), int> channelOwners,
        Dictionary<(int TileX, int TileY, int ChunkIndex), int> lastWriterByChunk,
        IReadOnlyList<DonorLockDiagnostic> diagnostics,
        IReadOnlyList<int> appliedEntryIndices,
        IReadOnlyList<int> conflictedEntryIndices,
        IReadOnlyList<int> unfulfilledEntryIndices)
    {
        _decisionsByTile = decisionsByTile;
        _channelOwners = channelOwners;
        _lastWriterByChunk = lastWriterByChunk;
        Diagnostics = diagnostics;
        AppliedEntryIndices = appliedEntryIndices;
        ConflictedEntryIndices = conflictedEntryIndices;
        UnfulfilledEntryIndices = unfulfilledEntryIndices;
    }

    public IReadOnlyDictionary<(int TileX, int TileY), ResolvedLockDecision[]> DecisionsByTile => _decisionsByTile;
    public IReadOnlyList<DonorLockDiagnostic> Diagnostics { get; }
    public IReadOnlyList<int> AppliedEntryIndices { get; }
    public IReadOnlyList<int> ConflictedEntryIndices { get; }
    public IReadOnlyList<int> UnfulfilledEntryIndices { get; }

    public int AppliedLocks => AppliedEntryIndices.Count;
    public int ConflictedLocks => ConflictedEntryIndices.Count;
    public int UnfulfilledLocks => UnfulfilledEntryIndices.Count;

    public bool TryGetDecision(int tileX, int tileY, int chunkIndex, out ResolvedLockDecision decision)
    {
        decision = null!;
        if ((uint)chunkIndex >= 256 ||
            !_decisionsByTile.TryGetValue((tileX, tileY), out ResolvedLockDecision[]? decisions))
            return false;

        decision = decisions[chunkIndex];
        return decision is not null;
    }

    /// <summary>Returns the winning entry index for one specific channel on one chunk.</summary>
    public bool TryGetWinningEntry(int tileX, int tileY, int chunkIndex, PhaseDataChannel channel, out int entryIndex)
        => _channelOwners.TryGetValue((tileX, tileY, chunkIndex, channel), out entryIndex);

    public bool IsChannelLocked(int tileX, int tileY, int chunkIndex, PhaseDataChannel channel)
        => TryGetWinningEntry(tileX, tileY, chunkIndex, channel, out _);

    public bool HasAnyLock(int tileX, int tileY, int chunkIndex)
        => TryGetDecision(tileX, tileY, chunkIndex, out ResolvedLockDecision? decision)
           && decision.ChannelWinner != PhaseDataChannel.None;

    /// <summary>
    /// True when a chunk is covered by a valid lock whose channel selection excludes both
    /// <see cref="PhaseDataChannel.Doodads"/> and <see cref="PhaseDataChannel.WorldObjects"/>.
    /// </summary>
    public bool ExcludesObjects(int tileX, int tileY, int chunkIndex)
        => TryGetDecision(tileX, tileY, chunkIndex, out ResolvedLockDecision? decision)
           && decision.ChannelWinner != PhaseDataChannel.None
           && (decision.ChannelWinner & (PhaseDataChannel.Doodads | PhaseDataChannel.WorldObjects)) == PhaseDataChannel.None;

    internal int GetLastWriterEntryIndex(int tileX, int tileY, int chunkIndex)
        => _lastWriterByChunk.TryGetValue((tileX, tileY, chunkIndex), out int index) ? index : -1;
}

/// <summary>
/// Resolves ordered <see cref="DonorLockEntry"/> bindings into deterministic per-tile/per-chunk
/// channel winners. Precedence is last-writer-wins ordered by <c>(layer_index, list order)</c>:
/// a later layer wins over an earlier layer, and within a layer a later explicit placement wins.
/// Every rejected, superseded, or unresolved entry receives a named diagnostic.
/// </summary>
public static class DonorLockResolver
{
    public const int ChunksPerTile = 256;

    private static readonly PhaseDataChannel[] Channels =
    [
        PhaseDataChannel.Heightmap,
        PhaseDataChannel.Normals,
        PhaseDataChannel.TextureLayers,
        PhaseDataChannel.VertexColors,
        PhaseDataChannel.Holes,
        PhaseDataChannel.Shadows,
        PhaseDataChannel.Liquid,
        PhaseDataChannel.Doodads,
        PhaseDataChannel.WorldObjects,
        PhaseDataChannel.AreaId,
    ];

    /// <summary>
    /// Resolves <paramref name="manifest"/>. When <paramref name="isDonorAvailable"/> is supplied,
    /// entries whose named donor tile cannot be resolved are rejected with <c>unresolved_donor</c>
    /// and do not participate in conflict resolution.
    /// </summary>
    public static DonorLockResolution Resolve(
        DonorLockManifest? manifest,
        Func<DonorLockEntry, bool>? isDonorAvailable = null)
    {
        List<DonorLockDiagnostic> diagnostics = [];
        List<int> applied = [], conflicted = [], unfulfilled = [];
        Dictionary<(int TileX, int TileY), ResolvedLockDecision[]> decisionsByTile = new();
        Dictionary<(int TileX, int TileY, int ChunkIndex, PhaseDataChannel Channel), int> channelOwners = new();
        Dictionary<(int TileX, int TileY, int ChunkIndex), int> lastWriterByChunk = new();
        Dictionary<(int TileX, int TileY, int ChunkIndex), bool> chunkHadConflict = new();

        if (manifest is null || manifest.Locks.Count == 0)
        {
            return new DonorLockResolution(
                decisionsByTile, channelOwners, lastWriterByChunk, diagnostics, applied, conflicted, unfulfilled);
        }

        List<(int EntryIndex, DonorLockEntry Entry)> ordered = [];
        for (int i = 0; i < manifest.Locks.Count; i++)
        {
            DonorLockEntry entry = manifest.Locks[i];
            if (entry is null || !entry.Locked || !entry.Included)
                continue;

            string? rejection = ValidateEntry(entry, isDonorAvailable);
            if (rejection is not null)
            {
                diagnostics.Add(new DonorLockDiagnostic(rejection, i, DescribeRejection(rejection, i, entry)));
                unfulfilled.Add(i);
                continue;
            }

            ordered.Add((i, entry));
        }

        // Stable deterministic order: later layer wins, then later explicit placement in list order.
        ordered.Sort(static (a, b) =>
        {
            int byLayer = a.Entry.LayerIndex.CompareTo(b.Entry.LayerIndex);
            return byLayer != 0 ? byLayer : a.EntryIndex.CompareTo(b.EntryIndex);
        });

        HashSet<int> appliedSet = [], conflictedSet = [];
        Dictionary<int, int> firstSupersededBy = new();

        foreach ((int entryIndex, DonorLockEntry entry) in ordered)
        {
            (int tx, int ty) = (entry.TargetTileX, entry.TargetTileY);
            PhaseChunkMask mask = entry.ParsedChunkMask ?? PhaseChunkMask.All;

            for (int chunkIndex = 0; chunkIndex < ChunksPerTile; chunkIndex++)
            {
                if (!mask.IsIncluded(chunkIndex & 15, chunkIndex >> 4))
                    continue;

                foreach (PhaseDataChannel channel in Channels)
                {
                    if ((entry.ChannelFlags & channel) == PhaseDataChannel.None)
                        continue;

                    var key = (tx, ty, chunkIndex, channel);
                    if (channelOwners.TryGetValue(key, out int previousOwner) && previousOwner != entryIndex)
                    {
                        conflictedSet.Add(previousOwner);
                        firstSupersededBy.TryAdd(previousOwner, entryIndex);
                        chunkHadConflict[(tx, ty, chunkIndex)] = true;
                    }

                    channelOwners[key] = entryIndex;
                    lastWriterByChunk[(tx, ty, chunkIndex)] = entryIndex;
                    appliedSet.Add(entryIndex);
                }
            }
        }

        foreach ((int entryIndex, int winnerIndex) in firstSupersededBy
                     .OrderBy(static kv => kv.Key)
                     .ThenBy(static kv => kv.Value))
        {
            diagnostics.Add(new DonorLockDiagnostic(
                DonorLockDiagnosticCodes.SupersededByIndex,
                entryIndex,
                $"Entry {entryIndex} was superseded by entry {winnerIndex} on overlapping target/channel/chunk."));
        }

        foreach (KeyValuePair<(int TileX, int TileY, int ChunkIndex, PhaseDataChannel Channel), int> kv in channelOwners)
        {
            (int tx, int ty, int chunkIndex, PhaseDataChannel channel) = kv.Key;
            var tileKey = (tx, ty);
            if (!decisionsByTile.TryGetValue(tileKey, out ResolvedLockDecision[]? decisions))
            {
                decisions = new ResolvedLockDecision[ChunksPerTile];
                decisionsByTile[tileKey] = decisions;
            }

            PhaseDataChannel winnerChannels = decisions[chunkIndex]?.ChannelWinner ?? PhaseDataChannel.None;
            winnerChannels |= channel;
            string? diagnostic = chunkHadConflict.ContainsKey((tx, ty, chunkIndex))
                ? DonorLockDiagnosticCodes.SupersededByIndex
                : null;
            decisions[chunkIndex] = new ResolvedLockDecision(
                (tx, ty), chunkIndex, winnerChannels, lastWriterByChunk[(tx, ty, chunkIndex)], diagnostic);
        }

        applied.AddRange(appliedSet.Order());
        conflicted.AddRange(conflictedSet.Order());
        diagnostics.Sort(static (a, b) =>
        {
            int byIndex = a.EntryIndex.CompareTo(b.EntryIndex);
            return byIndex != 0 ? byIndex : string.CompareOrdinal(a.Code, b.Code);
        });

        return new DonorLockResolution(
            decisionsByTile, channelOwners, lastWriterByChunk, diagnostics, applied, conflicted, unfulfilled);
    }

    private static string? ValidateEntry(DonorLockEntry entry, Func<DonorLockEntry, bool>? isDonorAvailable)
    {
        if (!entry.HasValidCoordinates)
            return DonorLockDiagnosticCodes.InvalidCoordinate;
        if (entry.ChunkMaskHex is not null && !DonorLockEntry.IsValidChunkMaskHex(entry.ChunkMaskHex))
            return DonorLockDiagnosticCodes.InvalidChunkMaskHex;
        if (entry.ParsedChunkMask == PhaseChunkMask.None)
            return DonorLockDiagnosticCodes.EmptyChunkMask;
        if (entry.ChannelFlags == PhaseDataChannel.None)
            return DonorLockDiagnosticCodes.NoOpLock;
        if (isDonorAvailable is not null && !isDonorAvailable(entry))
            return DonorLockDiagnosticCodes.UnresolvedDonor;
        return null;
    }

    private static string DescribeRejection(string code, int index, DonorLockEntry entry) => code switch
    {
        DonorLockDiagnosticCodes.InvalidCoordinate =>
            $"Entry {index} has a donor or target coordinate outside [0, 63].",
        DonorLockDiagnosticCodes.InvalidChunkMaskHex =>
            $"Entry {index} has a chunk_mask_hex that is not 64 hexadecimal characters.",
        DonorLockDiagnosticCodes.EmptyChunkMask =>
            $"Entry {index} has an empty chunk mask (PhaseChunkMask.None).",
        DonorLockDiagnosticCodes.NoOpLock =>
            $"Entry {index} selects no channels (channels == 0) and is a no-op.",
        DonorLockDiagnosticCodes.UnresolvedDonor =>
            $"Entry {index} names an unreadable or missing donor '{entry.LayerName}' tile ({entry.DonorTileX}, {entry.DonorTileY}).",
        _ => $"Entry {index} rejected with '{code}'.",
    };
}
