using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Rectangular span of a brush. <c>Tile0X/Tile0Y/Tile1X/Tile1Y</c> are global chunk coordinates
/// (<c>tileIndex * 16 + chunkIndex</c>), so the four fields encode both the tile and the chunk
/// extent of the region in the shape the record provides.
/// </summary>
public sealed record BrushRegion(string Map, int Tile0X, int Tile0Y, int Tile1X, int Tile1Y);

/// <summary>
/// A promoted brush: a connected component of agreeing cell matches spanning at least
/// <c>minChunks</c> distinct chunks. <see cref="Members"/> are indices into the input row list.
/// </summary>
public sealed record BrushInstance(
    string BrushId,
    BrushRegion SourceRegion,
    BrushRegion TargetRegion,
    DonorDihedralTransform Transform,
    float ZScale,
    float ZOffset,
    int[] Members,
    bool EdgeContinuity,
    string ProvenanceLevel);

/// <summary>Ledger row projected into the grouper's input shape.</summary>
public sealed record BrushRow(
    string Target, int ChunkX, int ChunkY,
    string? DonorMap, string? DonorTile, int? DonorChunkX, int? DonorChunkY,
    DonorDihedralTransform? Transform, float? ZScale, float? ZOffset,
    string Status, short[] TargetAnchors, IReadOnlyList<CellCandidate>? Candidates);

/// <summary>
/// Groups adjacent cell matches into brush instances (T015). Two rows are adjacent when they are
/// 4-neighbours in the same target tile, agree on donor map/tile/transform/Z scale/offset, and their
/// shared edge heights agree within 0.0001 yd. Connected components spanning at least
/// <paramref name="minChunks"/> distinct chunks become brushes. Ambiguous rows are disambiguated
/// when one of their candidates matches an adjacent brush's donor identity.
/// </summary>
public static class DonorBrushGrouper
{
    private const float ZScaleTolerance = 0.001f;
    private const float ZOffsetTolerance = 0.5f;
    private const float EdgeToleranceYd = 0.0001f;
    private const string TargetMap = "development";

    private static readonly (int Dx, int Dy)[] Neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    public static IReadOnlyList<BrushInstance> Group(IReadOnlyList<BrushRow> rows, int minChunks = 2)
    {
        ArgumentNullException.ThrowIfNull(rows);
        if (minChunks < 1) throw new ArgumentOutOfRangeException(nameof(minChunks));

        // Eligible payload rows: unique rows carrying a complete donor payload.
        var payload = new List<int>();
        for (int i = 0; i < rows.Count; i++)
            if (IsPayload(rows[i])) payload.Add(i);

        // Cell index for adjacency lookups. First row wins for duplicate cells (section ledgers).
        var cellIndex = new Dictionary<(string Target, int X, int Y), int>();
        foreach (int i in payload)
        {
            var r = rows[i];
            var key = (r.Target, r.ChunkX, r.ChunkY);
            if (!cellIndex.ContainsKey(key)) cellIndex[key] = i;
        }

        var parent = new int[rows.Count];
        for (int i = 0; i < parent.Length; i++) parent[i] = i;
        int Find(int x)
        {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        }
        void Union(int a, int b)
        {
            int ra = Find(a), rb = Find(b);
            if (ra != rb) parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
        }

        foreach (int i in payload)
        {
            var r = rows[i];
            if (cellIndex.TryGetValue((r.Target, r.ChunkX + 1, r.ChunkY), out int right) &&
                Adjacent(r, rows[right], horizontal: true))
                Union(i, right);
            if (cellIndex.TryGetValue((r.Target, r.ChunkX, r.ChunkY + 1), out int down) &&
                Adjacent(r, rows[down], horizontal: false))
                Union(i, down);
        }

        var components = new Dictionary<int, List<int>>();
        foreach (int i in payload)
        {
            int root = Find(i);
            if (!components.TryGetValue(root, out var list)) components[root] = list = new List<int>();
            list.Add(i);
        }

        var drafts = new List<Draft>();
        foreach (var (root, members) in components)
        {
            var chunks = new HashSet<(int X, int Y)>();
            foreach (int m in members) chunks.Add((rows[m].ChunkX, rows[m].ChunkY));
            if (chunks.Count < minChunks) continue;
            drafts.Add(BuildDraft(root, members, rows));
        }

        // Disambiguate ambiguous rows into an adjacent promoted brush whose donor identity matches
        // one of the row's candidates. Deterministic: roots are visited in sorted order.
        var draftByRoot = drafts.ToDictionary(d => d.Root);
        for (int i = 0; i < rows.Count; i++)
        {
            var r = rows[i];
            if (!string.Equals(r.Status, "ambiguous", StringComparison.Ordinal) ||
                r.Candidates is not { Count: > 0 })
                continue;

            var roots = new SortedSet<int>();
            foreach (var (dx, dy) in Neighbours)
                if (cellIndex.TryGetValue((r.Target, r.ChunkX + dx, r.ChunkY + dy), out int neighbour))
                {
                    int root = Find(neighbour);
                    if (draftByRoot.ContainsKey(root)) roots.Add(root);
                }

            foreach (int root in roots)
            {
                var draft = draftByRoot[root];
                if (MatchesCandidate(r.Candidates, draft))
                {
                    draft.Members.Add(i);
                    break;
                }
            }
        }

        var ordered = drafts
            .OrderBy(d => d.Target.Tile0X).ThenBy(d => d.Target.Tile0Y)
            .ThenBy(d => d.Target.Tile1X).ThenBy(d => d.Target.Tile1Y)
            .ThenBy(d => d.Transform)
            .ThenBy(d => d.Members.Min())
            .ToArray();

        var brushes = new List<BrushInstance>(ordered.Length);
        for (int ordinal = 0; ordinal < ordered.Length; ordinal++)
        {
            var d = ordered[ordinal];
            int[] members = d.Members.Distinct().OrderBy(m => m).ToArray();
            brushes.Add(new BrushInstance(
                BrushId(d.Source, d.Transform, d.ZScale, ordinal),
                d.Source, d.Target, d.Transform, d.ZScale, d.ZOffset,
                members, EdgeContinuity: true, ProvenanceLevel: "donor"));
        }

        return brushes
            .OrderBy(b => b.TargetRegion.Tile0X).ThenBy(b => b.TargetRegion.Tile0Y)
            .ThenBy(b => b.TargetRegion.Tile1X).ThenBy(b => b.TargetRegion.Tile1Y)
            .ThenBy(b => b.Transform)
            .ThenBy(b => b.BrushId, StringComparer.Ordinal)
            .ToArray();
    }

    private sealed class Draft
    {
        public required int Root { get; init; }
        public required List<int> Members { get; init; }
        public required BrushRegion Source { get; init; }
        public required BrushRegion Target { get; init; }
        public required string DonorTile { get; init; }
        public required DonorDihedralTransform Transform { get; init; }
        public required float ZScale { get; init; }
        public required float ZOffset { get; init; }
    }

    private static Draft BuildDraft(int root, List<int> members, IReadOnlyList<BrushRow> rows)
    {
        var head = rows[members.Min()];
        int s0x = int.MaxValue, s0y = int.MaxValue, s1x = int.MinValue, s1y = int.MinValue;
        int t0x = int.MaxValue, t0y = int.MaxValue, t1x = int.MinValue, t1y = int.MinValue;
        foreach (int m in members)
        {
            var r = rows[m];
            if (!TryParseTile(r.DonorTile, out int dtx, out int dty) ||
                r.DonorChunkX is null || r.DonorChunkY is null)
                throw new InvalidDataException($"row {m} lacks a complete donor payload");
            int gx = (dtx * 16) + r.DonorChunkX.Value;
            int gy = (dty * 16) + r.DonorChunkY.Value;
            s0x = Math.Min(s0x, gx); s0y = Math.Min(s0y, gy);
            s1x = Math.Max(s1x, gx); s1y = Math.Max(s1y, gy);

            if (!TryParseTile(r.Target, out int ttx, out int tty))
                throw new InvalidDataException($"row {m} has an invalid target '{r.Target}'");
            int tgx = (ttx * 16) + r.ChunkX;
            int tgy = (tty * 16) + r.ChunkY;
            t0x = Math.Min(t0x, tgx); t0y = Math.Min(t0y, tgy);
            t1x = Math.Max(t1x, tgx); t1y = Math.Max(t1y, tgy);
        }

        return new Draft
        {
            Root = root,
            Members = members.ToList(),
            Source = new BrushRegion(head.DonorMap!, s0x, s0y, s1x, s1y),
            Target = new BrushRegion(TargetMap, t0x, t0y, t1x, t1y),
            DonorTile = head.DonorTile!,
            Transform = head.Transform!.Value,
            ZScale = head.ZScale!.Value,
            ZOffset = head.ZOffset!.Value,
        };
    }

    private static bool IsPayload(BrushRow row) =>
        string.Equals(row.Status, "unique", StringComparison.Ordinal) &&
        row.DonorMap is not null && row.DonorTile is not null &&
        row.DonorChunkX is not null && row.DonorChunkY is not null &&
        row.Transform is not null && row.ZScale is not null && row.ZOffset is not null &&
        row.TargetAnchors.Length == 5;

    private static bool Adjacent(BrushRow a, BrushRow b, bool horizontal)
    {
        if (!string.Equals(a.Target, b.Target, StringComparison.Ordinal)) return false;
        if (!string.Equals(a.DonorMap, b.DonorMap, StringComparison.Ordinal)) return false;
        if (!string.Equals(a.DonorTile, b.DonorTile, StringComparison.Ordinal)) return false;
        if (a.Transform != b.Transform) return false;
        if (a.ZScale is null || b.ZScale is null ||
            Math.Abs(a.ZScale.Value - b.ZScale.Value) > ZScaleTolerance) return false;
        if (a.ZOffset is null || b.ZOffset is null ||
            Math.Abs(a.ZOffset.Value - b.ZOffset.Value) > ZOffsetTolerance) return false;

        // Anchors are NW, NE, SW, SE, Center. a is always the left/top row.
        return horizontal
            ? EdgeEqual(a.TargetAnchors[1], b.TargetAnchors[0]) &&
              EdgeEqual(a.TargetAnchors[3], b.TargetAnchors[2])
            : EdgeEqual(a.TargetAnchors[2], b.TargetAnchors[0]) &&
              EdgeEqual(a.TargetAnchors[3], b.TargetAnchors[1]);
    }

    private static bool EdgeEqual(short a, short b) => Math.Abs(a - b) <= EdgeToleranceYd;

    private static bool MatchesCandidate(IReadOnlyList<CellCandidate> candidates, Draft draft)
    {
        foreach (var c in candidates)
        {
            if (!string.Equals(c.Map, draft.Source.Map, StringComparison.Ordinal)) continue;
            if (!string.Equals($"{c.X / 16}_{c.Y / 16}", draft.DonorTile, StringComparison.Ordinal)) continue;
            if (c.Transform != draft.Transform) continue;
            if (Math.Abs(c.ZScale - draft.ZScale) > ZScaleTolerance) continue;
            return true;
        }
        return false;
    }

    private static bool TryParseTile(string? tile, out int x, out int y)
    {
        x = 0;
        y = 0;
        if (string.IsNullOrWhiteSpace(tile)) return false;
        string[] parts = tile.Split('_');
        return parts.Length == 2 &&
            int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out x) &&
            int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out y);
    }

    private static string BrushId(BrushRegion source, DonorDihedralTransform transform, float zScale, int ordinal)
    {
        string canonical = string.Create(CultureInfo.InvariantCulture,
            $"{source.Map}|{source.Tile0X}|{source.Tile0Y}|{source.Tile1X}|{source.Tile1Y}|{transform}|{zScale:F3}|{ordinal}");
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(canonical));
        return Convert.ToHexString(hash)[..16].ToLowerInvariant();
    }
}
