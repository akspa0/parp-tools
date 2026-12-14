using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-fill</c>: resolve <c>absent</c> ledger cells from a donor corpus and transfer
/// them through the same review-gated writer and gates as <c>brush-apply</c>. Every written row is
/// labelled with provenance <c>corpus-fill</c>.
///
/// <para>The sanctioned source is the Spec 316 archive read through <see cref="DonorArchiveReader"/>
/// (<c>--from-datastore <archive> --rev-id <rev> --map <map></c>). A loose-ADT
/// <c>--file-fallback</c> exists only as a test/throughput seam; it never reads MPQs and never
/// fabricates a donor when a file is missing. The obsolete Blosc+Zstd
/// <c>ZarrTileDatasetLoader</c> is deliberately not used.</para>
///
/// <para>Fail-closed rule: if the archive records a required signal as absent-with-reason, no donor
/// is resolved from it. The run reports the reason instead of inventing terrain.</para>
/// </summary>
internal static class DonorBrushFillSupport
{
    internal const string ProvenanceLevel = "corpus-fill";

    private const string ReportName = "brush-fill-report.json";
    private const string ProvenanceName = "fill-provenance.csv";
    private const float DefaultMaxMaeYd = 8f;
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    private const string Usage =
        "inspect brush-fill --ledger <cell-matches.json> --base <development-adt-dir> " +
        "--out <output-dir> --from-datastore <archive> --rev-id <rev> --map <map> " +
        "[--tiles <tx_ty,...>] [--provenance <csv>] [--max-mae <yd>] [--same-tile] " +
        "[--file-fallback <loose-adt-dir>]   # fallback is test-only; needs --map";

    internal sealed record Options(
        string Ledger, string Base, string Out,
        string? FromDatastore, string? RevId, string? Map, string? FileFallback,
        IReadOnlyList<(int X, int Y)>? Tiles, string? Provenance, float MaxMaeYd,
        bool SameTile = false);

    /// <summary>One ledger row reduced to what fill needs. Only <c>absent</c> rows are eligible.</summary>
    internal sealed record FillRow(
        string Target, int ChunkX, int ChunkY, short[] TargetAnchors, string Status);

    internal sealed record FillMatch(FillRow Row, CellCandidate Candidate);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out var options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            var rows = LoadRows(options!.Ledger);
            if (options.Tiles is not null)
            {
                rows = rows.Where(r => TryParseTile(r.Target, out int tx, out int ty) &&
                                       options.Tiles.Contains((tx, ty))).ToArray();
            }

            var tiles = LoadTiles(options.Base, rows);
            Func<FillRow, CellCandidate?> resolveCandidate;
            Func<CellCandidate, float[]> resolveMesh;

            if (!string.IsNullOrWhiteSpace(options.FromDatastore))
            {
                AssertNoAbsentReason(options.FromDatastore!, options.RevId!);
                var index = BuildArchiveIndex(options.FromDatastore!, options.RevId!, options.Map!);
                resolveCandidate = row =>
                    ResolveFromIndex(index, row, options.MaxMaeYd) ??
                    (options.SameTile ? ResolveSameTile(options, row, options.MaxMaeYd) : null);
                resolveMesh = candidate => ResolveArchiveMesh(options, candidate);
            }
            else if (!string.IsNullOrWhiteSpace(options.FileFallback))
            {
                // Test-only seam: same-coordinate donor lookup in a loose-ADT directory.
                resolveCandidate = row => ResolveFromFileFallback(options, row);
                resolveMesh = candidate => ResolveFileMesh(options.FileFallback!, candidate);
            }
            else
            {
                Console.Error.WriteLine("brush-fill: --from-datastore or --file-fallback is required");
                return 2;
            }

            return Execute(options, rows, tiles, resolveCandidate, resolveMesh);
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"brush-fill: {e.Message}");
            Console.Error.WriteLine(e.StackTrace);
            return 2;
        }
    }

    /// <summary>
    /// Testable core. Resolves only <c>absent</c> rows, writes through
    /// <see cref="DonorBrushTransfer.Apply"/>, runs the brush-apply gates and emits the report and
    /// provenance table. Returns 0 when every gate passes, 1 on a gate failure.
    /// </summary>
    internal static int Execute(
        Options options,
        IReadOnlyList<FillRow> rows,
        IReadOnlyList<WdlTileSummary> tiles,
        Func<FillRow, CellCandidate?> resolveCandidate,
        Func<CellCandidate, float[]> resolveMesh)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(resolveCandidate);
        ArgumentNullException.ThrowIfNull(resolveMesh);

        var watch = Stopwatch.StartNew();
        var absent = SelectAbsent(rows);
        var matches = new List<FillMatch>(absent.Count);
        int unresolved = 0;
        foreach (var row in absent)
        {
            var candidate = resolveCandidate(row);
            if (candidate is null || !TryParseTile(row.Target, out _, out _))
            {
                unresolved++;
                continue;
            }
            matches.Add(new FillMatch(row, candidate));
        }

        var transferMatches = matches
            .Select(m => new BrushTransferMatch(
                int.Parse(m.Row.Target.Split('_')[0], CultureInfo.InvariantCulture) * 16 + m.Row.ChunkX,
                int.Parse(m.Row.Target.Split('_')[1], CultureInfo.InvariantCulture) * 16 + m.Row.ChunkY,
                m.Candidate))
            .ToArray();

        var cache = new Dictionary<CellCandidate, float[]>();
        float[] ResolveCached(CellCandidate candidate)
        {
            if (!cache.TryGetValue(candidate, out var mesh))
                cache[candidate] = mesh = resolveMesh(candidate);
            return mesh;
        }

        var writtenMatches = new List<BrushTransferMatch>(transferMatches.Length);
        var (written, skipped, conflicts) = DonorBrushTransfer.Apply(
            options.Base, tiles, transferMatches, ResolveCached, options.Out,
            m => writtenMatches.Add(m));

        // Donor texturing: the terrain writer preserves every non-mesh byte, so a filled chunk keeps
        // the base tile's (often absent) textures. Rebuild the written chunks with the donor's
        // MCLY/MCAL/MTEX when the datastore is the source.
        Func<CellCandidate, DonorBrushTextureTransfer.DonorChunkTexture?>? textureResolver = null;
        int textured = 0;
        if (!string.IsNullOrWhiteSpace(options.FromDatastore))
        {
            textureResolver = DonorBrushApplySupport.BuildTextureResolver(options.FromDatastore!, options.RevId!);
            textured = DonorBrushTextureTransfer.Apply(options.Out, tiles, writtenMatches, textureResolver);
        }

        var writtenChunks = writtenMatches
            .GroupBy(m => (m.TargetX / 16, m.TargetY / 16))
            .ToDictionary(g => g.Key,
                g => new HashSet<int>(g.Select(m => (m.TargetY % 16) * 16 + (m.TargetX % 16))));

        var validate = DonorBrushApplySupport.RunValidateGate(options.Out);
        var mcvt = DonorBrushApplySupport.RunMcvtGate(options.Out, options.Base, writtenChunks, null);
        var determinism = DonorBrushApplySupport.RunDeterminismGate(
            options.Out, options.Base, tiles, transferMatches, ResolveCached, writtenMatches, textureResolver);
        bool ok = validate.Ok && mcvt.Ok && determinism.Ok;
        watch.Stop();

        WriteProvenance(options, matches, writtenMatches);
        WriteReport(options, rows, absent, matches, unresolved, written, skipped, conflicts,
            validate, mcvt, determinism, ok, watch.ElapsedMilliseconds);

        Console.WriteLine($"brush-fill: source={(options.FromDatastore is null ? "file-fallback" : "datastore")} " +
            $"rows={rows.Count} absent={absent.Count} filled={matches.Count} unresolved={unresolved} " +
            $"written={written} skipped={skipped} conflicts={conflicts} textured={textured} provenance={ProvenanceLevel}");
        Console.WriteLine($"  validate: files={validate.Files} passed={validate.Passed} " +
            $"failed={validate.Failed} ok={validate.Ok}");
        Console.WriteLine($"  mcvt: files={mcvt.Files} nonFinite={mcvt.NonFinite} " +
            $"innerZero={mcvt.InnerZero} newInnerZero={mcvt.NewInnerZero} " +
            $"wildSpans={mcvt.WildSpans} spikeTiles={mcvt.SpikeTiles} ok={mcvt.Ok}");
        Console.WriteLine($"  determinism: files={determinism.Files} identical={determinism.Identical} " +
            $"ok={determinism.Ok}");
        Console.WriteLine($"  elapsedMs={watch.ElapsedMilliseconds} " +
            $"chunksPerSecond={(watch.ElapsedMilliseconds > 0 ? matches.Count * 1000.0 / watch.ElapsedMilliseconds : 0.0):F2}");

        if (!ok)
        {
            string? failing = validate.FailingFile ?? mcvt.FailingFile ?? determinism.FailingFile;
            Console.Error.WriteLine($"brush-fill: gate failure{(failing is null ? string.Empty : $" at {failing}")}");
        }

        return ok ? 0 : 1;
    }

    /// <summary>Only <c>absent</c> rows are fill candidates; every other status is left untouched.</summary>
    internal static IReadOnlyList<FillRow> SelectAbsent(IReadOnlyList<FillRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        return rows.Where(r => string.Equals(r.Status, "absent", StringComparison.OrdinalIgnoreCase))
            .ToArray();
    }

    /// <summary>
    /// Fail closed on an unpublished revision. Per-cell fail-closed is enforced by the
    /// resolvers: <see cref="ResolveSameTile"/> returns null and <see cref="ResolveArchiveMesh"/>
    /// throws when the specific donor chunk has no mcvt/base_height, so a cell is never
    /// fabricated. An aggregate absent count (e.g. 3 denormal chunks in 1.2M) must not block
    /// the other 1,299,997 usable cells.
    /// </summary>
    internal static void AssertNoAbsentReason(string archive, string revId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(archive);
        ArgumentException.ThrowIfNullOrWhiteSpace(revId);
        string revision = Path.Combine(archive, "revisions", revId);
        string complete = Path.Combine(revision, "COMPLETE.json");
        if (!File.Exists(complete))
            throw new InvalidDataException($"brush-fill: archive revision has no COMPLETE.json at {complete}");

        using var doc = JsonDocument.Parse(File.ReadAllBytes(complete));
        if (doc.RootElement.TryGetProperty("state", out var state) &&
            !string.Equals(state.GetString(), "complete", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"brush-fill: archive revision state is {state.GetString()}, not complete");
    }

    /// <summary>Build a WDL-anchor index over every tile the archive actually has for this map.</summary>
    internal static WdlCellMatcher BuildArchiveIndex(string archive, string revId, string map)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(archive);
        ArgumentException.ThrowIfNullOrWhiteSpace(revId);
        ArgumentException.ThrowIfNullOrWhiteSpace(map);
        string outerPath = Path.Combine(archive, "revisions", revId, "signals", map, "wdl_outer_17", "c");
        if (!Directory.Exists(outerPath))
            throw new DirectoryNotFoundException($"brush-fill: no wdl_outer_17 signal for map {map}");

        var coords = new HashSet<(int X, int Y)>();
        foreach (string file in Directory.EnumerateFiles(outerPath, "*", SearchOption.AllDirectories))
        {
            string relative = Path.GetRelativePath(outerPath, file).Replace('\\', '/');
            string[] parts = relative.Split('/');
            if (parts.Length < 3 || !int.TryParse(parts[1], out int y) || !int.TryParse(parts[2], out int x))
                continue;
            coords.Add((x, y));
        }

        var matcher = new WdlCellMatcher();
        foreach (var (x, y) in coords.OrderBy(c => c.Y).ThenBy(c => c.X))
        {
            var outer = DonorArchiveReader.ReadSignal(archive, revId, map, "wdl_outer_17", x, y) as float[]
                ?? throw new InvalidDataException($"brush-fill: wdl_outer_17 missing for {map}_{x}_{y}");
            var inner = DonorArchiveReader.ReadSignal(archive, revId, map, "wdl_inner_16", x, y) as float[]
                ?? throw new InvalidDataException($"brush-fill: wdl_inner_16 missing for {map}_{x}_{y}");
            if (outer.Length != WdlTileSummary.OuterHeightCount || inner.Length != WdlTileSummary.InnerHeightCount)
                throw new InvalidDataException($"brush-fill: bad WDL signal shape for {map}_{x}_{y}");
            matcher.Add(map, new WdlTileSummary(x, y, ToShorts(outer), ToShorts(inner), 0, 0));
        }
        return matcher;
    }

    /// <summary>Resolve an absent cell to the best archive donor whose WDL shape fits within the MAE gate.</summary>
    internal static CellCandidate? ResolveFromIndex(WdlCellMatcher index, FillRow row, float maxMaeYd)
    {
        ArgumentNullException.ThrowIfNull(index);
        ArgumentNullException.ThrowIfNull(row);
        if (row.TargetAnchors.Length != 5) return null;

        var outer = new short[WdlTileSummary.OuterHeightCount];
        var inner = new short[WdlTileSummary.InnerHeightCount];
        outer[0] = row.TargetAnchors[0];
        outer[1] = row.TargetAnchors[1];
        outer[WdlTileSummary.OuterGridSize] = row.TargetAnchors[2];
        outer[WdlTileSummary.OuterGridSize + 1] = row.TargetAnchors[3];
        inner[0] = row.TargetAnchors[4];
        var target = new WdlTileSummary(0, 0, outer, inner, 0, 0);

        var candidates = index.FindScaledCandidates(target, 0, 0, maxMaeYd, out int candidateCount);
        if (candidateCount <= 0 || candidates.Count == 0) return null;
        var best = candidates[0];
        return best.HeightMaeYd <= maxMaeYd ? best : null;
    }

    /// <summary>
    /// Opt-in (<c>--same-tile</c>) cross-era fill: resolve an absent cell from the archive's
    /// same-coordinate tile/chunk. The donor mesh is real archive data; a Z-fit against the target
    /// anchors is used when it passes the MAE gate, otherwise the identity map is recorded. A tile
    /// with no archive mcvt/base_height is never filled.
    /// </summary>
    internal static CellCandidate? ResolveSameTile(Options options, FillRow row, float maxMaeYd)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(row);
        if (options.FromDatastore is null || options.RevId is null || options.Map is null ||
            !TryParseTile(row.Target, out int tx, out int ty)) return null;

        int chunk = (row.ChunkY * 16) + row.ChunkX;
        var relative = DonorArchiveReader.ReadChunkSignal(
            options.FromDatastore, options.RevId, options.Map, "mcvt", tx, ty, chunk) as float[];
        var baseSignal = DonorArchiveReader.ReadChunkSignal(
            options.FromDatastore, options.RevId, options.Map, "base_height", tx, ty, chunk) as float[];
        if (relative is null || relative.Length != 145 || baseSignal is null || baseSignal.Length == 0)
            return null;

        var outer = DonorArchiveReader.ReadSignal(
            options.FromDatastore, options.RevId, options.Map, "wdl_outer_17", tx, ty) as float[];
        var inner = DonorArchiveReader.ReadSignal(
            options.FromDatastore, options.RevId, options.Map, "wdl_inner_16", tx, ty) as float[];
        if (outer is { Length: WdlTileSummary.OuterHeightCount } &&
            inner is { Length: WdlTileSummary.InnerHeightCount })
        {
            int o = (row.ChunkY * WdlTileSummary.OuterGridSize) + row.ChunkX;
            int i = (row.ChunkY * WdlTileSummary.InnerGridSize) + row.ChunkX;
            var donorTile = new WdlTileSummary(tx, ty,
                new short[WdlTileSummary.OuterHeightCount], new short[WdlTileSummary.InnerHeightCount], 0, 0);
            donorTile.OuterHeights[o] = checked((short)Math.Round(outer[o], MidpointRounding.AwayFromZero));
            donorTile.OuterHeights[o + 1] = checked((short)Math.Round(outer[o + 1], MidpointRounding.AwayFromZero));
            donorTile.OuterHeights[o + WdlTileSummary.OuterGridSize] =
                checked((short)Math.Round(outer[o + WdlTileSummary.OuterGridSize], MidpointRounding.AwayFromZero));
            donorTile.OuterHeights[o + WdlTileSummary.OuterGridSize + 1] =
                checked((short)Math.Round(outer[o + WdlTileSummary.OuterGridSize + 1], MidpointRounding.AwayFromZero));
            donorTile.InnerHeights[i] = checked((short)Math.Round(inner[i], MidpointRounding.AwayFromZero));

            var index = new WdlCellMatcher();
            index.Add(options.Map, donorTile);
            var fitted = ResolveFromIndex(index, row, maxMaeYd);
            if (fitted is not null) return fitted;
        }

        return new CellCandidate(options.Map, tx * 16 + row.ChunkX, ty * 16 + row.ChunkY,
            DonorDihedralTransform.Identity, 0f, 1f, 0f);
    }

    /// <summary>
    /// Shared archive mesh read for brush-fill and brush-apply. The donor map comes from the
    /// candidate (the ledger's real DonorMap), never from a single fixed --map. Returns a named
    /// reason instead of fabricating a mesh when the specific donor chunk has no mcvt/base_height
    /// or is malformed; the caller decides whether to skip that cell.
    /// </summary>
    internal static (float[]? Mesh, string? Reason) TryResolveArchiveMesh(
        string archive, string revId, CellCandidate candidate)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(archive);
        ArgumentException.ThrowIfNullOrWhiteSpace(revId);
        ArgumentNullException.ThrowIfNull(candidate);

        int tx = candidate.X / 16, ty = candidate.Y / 16;
        int chunk = (candidate.Y % 16) * 16 + (candidate.X % 16);
        string cell = $"{candidate.Map}_{tx}_{ty} chunk {chunk}";
        var relative = DonorArchiveReader.ReadChunkSignal(
            archive, revId, candidate.Map, "mcvt", tx, ty, chunk) as float[];
        if (relative is null || relative.Length != 145)
            return (null, $"missing-mcvt: {cell}");
        var baseSignal = DonorArchiveReader.ReadChunkSignal(
            archive, revId, candidate.Map, "base_height", tx, ty, chunk) as float[];
        if (baseSignal is null || baseSignal.Length == 0)
            return (null, $"missing-base_height: {cell}");

        float baseHeight = baseSignal[0];
        if (!float.IsFinite(baseHeight))
            return (null, $"non-finite-base_height: {cell}");
        var absolute = new float[relative.Length];
        for (int i = 0; i < absolute.Length; i++)
        {
            absolute[i] = baseHeight + relative[i];
            if (!float.IsFinite(absolute[i]))
                return (null, $"non-finite-mcvt: {cell} vertex {i}");
        }
        try
        {
            var mesh = OriginalDonorReview.ApplyScale(
                OriginalDonorReview.Transform(absolute, candidate.Transform),
                candidate.ZScale, candidate.ZOffset);
            return (mesh, null);
        }
        catch (Exception e) when (e is InvalidDataException or ArgumentException)
        {
            return (null, $"invalid-mesh: {cell}: {e.Message}");
        }
    }

    /// <summary>Read the donor's absolute 145-vertex mesh from the archive and apply D4 + Z map.</summary>
    internal static float[] ResolveArchiveMesh(string archive, string revId, CellCandidate candidate)
    {
        var (mesh, reason) = TryResolveArchiveMesh(archive, revId, candidate);
        return mesh ?? throw new InvalidDataException($"brush-fill: {reason}");
    }

    internal static float[] ResolveArchiveMesh(Options options, CellCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.FromDatastore is null || options.RevId is null || options.Map is null)
            throw new InvalidOperationException("brush-fill: --from-datastore, --rev-id and --map are required");
        return ResolveArchiveMesh(options.FromDatastore, options.RevId, candidate);
    }

    /// <summary>Test-only same-coordinate donor lookup in a loose-ADT directory.</summary>
    internal static CellCandidate? ResolveFromFileFallback(Options options, FillRow row)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(row);
        if (options.Map is null || !TryParseTile(row.Target, out int tx, out int ty)) return null;
        string path = Path.Combine(options.FileFallback!, $"{options.Map}_{tx}_{ty}.adt");
        return File.Exists(path) && new FileInfo(path).Length > 0
            ? new CellCandidate(options.Map, tx * 16 + row.ChunkX, ty * 16 + row.ChunkY,
                DonorDihedralTransform.Identity, 0f, 1f, 0f)
            : null;
    }

    internal static float[] ResolveFileMesh(string directory, CellCandidate candidate)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(candidate);
        int tx = candidate.X / 16, ty = candidate.Y / 16;
        string path = Path.Combine(directory, $"{candidate.Map}_{tx}_{ty}.adt");
        var adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, tx, ty);
        var chunk = adt.Chunks.FirstOrDefault(c =>
            c.IndexX == candidate.X % 16 && c.IndexY == candidate.Y % 16);
        if (chunk is null || chunk.Heights.Length != 145)
            throw new InvalidDataException($"brush-fill: no chunk {candidate.X % 16},{candidate.Y % 16} in {path}");
        var absolute = new float[145];
        for (int i = 0; i < absolute.Length; i++) absolute[i] = chunk.BaseHeight + chunk.Heights[i];
        return OriginalDonorReview.ApplyScale(
            OriginalDonorReview.Transform(absolute, candidate.Transform), candidate.ZScale, candidate.ZOffset);
    }

    private static short[] ToShorts(float[] values)
    {
        var result = new short[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = checked((short)Math.Round(values[i], MidpointRounding.AwayFromZero));
        return result;
    }

    internal static IReadOnlyList<FillRow> LoadRows(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (!doc.RootElement.TryGetProperty("rows", out var rowsNode) || rowsNode.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("brush-fill: ledger has no rows array");
        var rows = new List<FillRow>(rowsNode.GetArrayLength());
        foreach (var node in rowsNode.EnumerateArray())
        {
            var anchors = Array.Empty<short>();
            if (node.TryGetProperty("evidence", out var evidence) &&
                evidence.TryGetProperty("targetAnchors", out var a) && a.ValueKind == JsonValueKind.Array)
                anchors = a.EnumerateArray().Select(v => v.GetInt16()).ToArray();
            rows.Add(new FillRow(
                node.GetProperty("target").GetString()!,
                node.GetProperty("chunkX").GetInt32(),
                node.GetProperty("chunkY").GetInt32(),
                anchors,
                node.GetProperty("status").GetString()!));
        }
        return rows;
    }

    internal static IReadOnlyList<WdlTileSummary> LoadTiles(string baseRoot, IReadOnlyList<FillRow> rows)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseRoot);
        ArgumentNullException.ThrowIfNull(rows);
        var wanted = new HashSet<(int X, int Y)>();
        foreach (var row in rows)
            if (TryParseTile(row.Target, out int tx, out int ty)) wanted.Add((tx, ty));
        if (wanted.Count == 0) throw new InvalidDataException("brush-fill: ledger has no target tiles");

        string wdlPath = Path.Combine(baseRoot, "development.wdl");
        var summary = WdlSummaryReader.Read(new MemoryStream(File.ReadAllBytes(wdlPath)), wdlPath);
        var tiles = new List<WdlTileSummary>(wanted.Count);
        foreach (var (tx, ty) in wanted.OrderBy(k => k.Y).ThenBy(k => k.X))
        {
            if (!summary.TryGetTile(tx, ty, out var tile) || tile is null)
                throw new InvalidDataException($"brush-fill: base WDL has no tile {tx}_{ty}");
            tiles.Add(tile);
        }
        return tiles;
    }

    private static void WriteProvenance(
        Options options, IReadOnlyList<FillMatch> matches, IReadOnlyList<BrushTransferMatch> written)
    {
        string path = options.Provenance ?? Path.Combine(options.Out, ProvenanceName);
        var writtenKeys = new HashSet<(int X, int Y)>(written.Select(m => (m.TargetX, m.TargetY)));
        var sb = new StringBuilder();
        sb.AppendLine("targetTile,targetChunkX,targetChunkY,provenance,donorMap,donorTile," +
                      "donorChunkX,donorChunkY,transform,zScale,zOffset,heightMaeYd");
        foreach (var match in matches
                     .Where(m => TryParseTile(m.Row.Target, out int tx, out int ty) &&
                                 writtenKeys.Contains((tx * 16 + m.Row.ChunkX, ty * 16 + m.Row.ChunkY)))
                     .OrderBy(m => m.Row.Target, StringComparer.Ordinal)
                     .ThenBy(m => m.Row.ChunkY).ThenBy(m => m.Row.ChunkX))
        {
            int tx = int.Parse(match.Row.Target.Split('_')[0], CultureInfo.InvariantCulture);
            int ty = int.Parse(match.Row.Target.Split('_')[1], CultureInfo.InvariantCulture);
            var c = match.Candidate;
            sb.Append(match.Row.Target).Append(',')
              .Append(match.Row.ChunkX).Append(',').Append(match.Row.ChunkY).Append(',')
              .Append(ProvenanceLevel).Append(',')
              .Append(c.Map).Append(',')
              .Append(c.X / 16).Append('_').Append(c.Y / 16).Append(',')
              .Append(c.X % 16).Append(',').Append(c.Y % 16).Append(',')
              .Append(c.Transform).Append(',')
              .Append(c.ZScale.ToString("0.######", CultureInfo.InvariantCulture)).Append(',')
              .Append(c.ZOffset.ToString("0.######", CultureInfo.InvariantCulture)).Append(',')
              .Append(c.HeightMaeYd.ToString("0.######", CultureInfo.InvariantCulture))
              .AppendLine();
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString());
        Console.WriteLine($"  provenance: {written.Count} rows -> {path}");
    }

    private static void WriteReport(
        Options options, IReadOnlyList<FillRow> rows, IReadOnlyList<FillRow> absent,
        IReadOnlyList<FillMatch> matches, int unresolved, int written, int skipped, int conflicts,
        DonorBrushApplySupport.ValidateGate validate, DonorBrushApplySupport.McvtGate mcvt,
        DonorBrushApplySupport.DeterminismGate determinism, bool ok, long elapsedMs)
    {
        double seconds = elapsedMs > 0 ? elapsedMs / 1000.0 : 0.0;
        var payload = new
        {
            ledger = options.Ledger,
            baseRoot = options.Base,
            outRoot = options.Out,
            source = options.FromDatastore is null ? "file-fallback" : "datastore",
            archive = options.FromDatastore,
            revId = options.RevId,
            map = options.Map,
            sameTile = options.SameTile,
            provenanceLevel = ProvenanceLevel,
            rows = rows.Count,
            absentRows = absent.Count,
            filled = matches.Count,
            unresolved,
            written,
            skipped,
            conflicts,
            gates = new
            {
                validate = new
                {
                    ok = validate.Ok, files = validate.Files, passed = validate.Passed,
                    failed = validate.Failed, failingFile = validate.FailingFile,
                },
                mcvt = new
                {
                    ok = mcvt.Ok, files = mcvt.Files, nonFinite = mcvt.NonFinite,
                    innerZero = mcvt.InnerZero, newInnerZero = mcvt.NewInnerZero,
                    wildSpans = mcvt.WildSpans, spikeTiles = mcvt.SpikeTiles,
                    failingFile = mcvt.FailingFile,
                },
                determinism = new
                {
                    ok = determinism.Ok, files = determinism.Files, identical = determinism.Identical,
                    failingFile = determinism.FailingFile,
                },
            },
            elapsedMs,
            chunksPerSecond = seconds > 0 ? matches.Count / seconds : 0.0,
            ok,
        };
        Directory.CreateDirectory(options.Out);
        File.WriteAllBytes(Path.Combine(options.Out, ReportName),
            JsonSerializer.SerializeToUtf8Bytes(payload, Json));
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

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? ledger = null, baseRoot = null, outDir = null, archive = null, revId = null;
        string? map = null, fallback = null, provenance = null, tilesValue = null, maxMae = null;
        bool sameTile = false;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--ledger":
                    if (!Next(args, ref i, out ledger)) { error = "--ledger needs a value"; return false; }
                    break;
                case "--base":
                    if (!Next(args, ref i, out baseRoot)) { error = "--base needs a value"; return false; }
                    break;
                case "--out":
                    if (!Next(args, ref i, out outDir)) { error = "--out needs a value"; return false; }
                    break;
                case "--from-datastore":
                    if (!Next(args, ref i, out archive)) { error = "--from-datastore needs a value"; return false; }
                    break;
                case "--rev-id":
                    if (!Next(args, ref i, out revId)) { error = "--rev-id needs a value"; return false; }
                    break;
                case "--map":
                    if (!Next(args, ref i, out map)) { error = "--map needs a value"; return false; }
                    break;
                case "--file-fallback":
                    if (!Next(args, ref i, out fallback)) { error = "--file-fallback needs a value"; return false; }
                    break;
                case "--provenance":
                    if (!Next(args, ref i, out provenance)) { error = "--provenance needs a value"; return false; }
                    break;
                case "--tiles":
                    if (!Next(args, ref i, out tilesValue)) { error = "--tiles needs a value"; return false; }
                    break;
                case "--max-mae":
                    if (!Next(args, ref i, out maxMae)) { error = "--max-mae needs a value"; return false; }
                    break;
                case "--same-tile":
                    sameTile = true;
                    break;
                default:
                    error = $"Unknown option '{args[i]}'";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(ledger) || string.IsNullOrWhiteSpace(baseRoot) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            error = "--ledger, --base and --out are required";
            return false;
        }
        if (string.IsNullOrWhiteSpace(archive) == string.IsNullOrWhiteSpace(fallback))
        {
            error = "choose exactly one of --from-datastore or --file-fallback";
            return false;
        }
        if (string.IsNullOrWhiteSpace(map))
        {
            error = "--map is required (donor map name)";
            return false;
        }
        if (archive is not null && string.IsNullOrWhiteSpace(revId))
        {
            error = "--rev-id is required with --from-datastore";
            return false;
        }

        float maxMaeValue = DefaultMaxMaeYd;
        if (maxMae is not null &&
            (!float.TryParse(maxMae, NumberStyles.Float, CultureInfo.InvariantCulture, out maxMaeValue) ||
             maxMaeValue <= 0))
        {
            error = "--max-mae must be a positive number";
            return false;
        }

        IReadOnlyList<(int X, int Y)>? tiles = null;
        if (tilesValue is not null)
        {
            if (!DonorBrushMatchSupport.TryParseTiles(tilesValue, out var parsed, out var tileError))
            {
                error = tileError;
                return false;
            }
            tiles = parsed;
        }

        options = new Options(ledger!, baseRoot!, outDir!, archive, revId, map, fallback,
            tiles, provenance, maxMaeValue, sameTile);
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }
}
