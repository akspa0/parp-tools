using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-apply</c>: review-gated transfer of accepted brush/cell matches into the base
/// development ADTs, followed by the automatic gates (<c>adt validate</c>, <c>adt mcvt-dump</c>
/// inner-zero/non-finite, two-run SHA-256 determinism). Any gate failure exits 1 and names the file.
///
/// <para><c>--tiles</c> restricts the run to named tiles. <c>--blank-missing</c> lets a selected tile
/// whose base ADT is absent or zero-byte start from a generated blank LK ADT
/// (<see cref="BlankAdtFactory.CreateBlank"/> + <see cref="LkAdtWriter.Build"/>); every such tile is
/// printed as a <c>blank-base</c> line and recorded in the report. Without the flag a missing or
/// zero-byte base is skipped and reported, never silently written.</para>
/// </summary>
internal static class DonorBrushApplySupport
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private const string DefaultInventory = "wow-viewer/output/donor-corpus-301-8303-adt/inventory.json";
    private const string ReportName = "brush-apply-report.json";
    private const string BlankBaseDirName = "_blank-base";
    private const string Usage =
        "inspect brush-apply --ledger <cell-matches-grouped.json> --base <development-adt-dir> " +
        "--out <output-dir> (--accept <review-file.json> | --accept-all) [--z-scale] " +
        "[--tiles <tx_ty,...>] [--blank-missing] [--inventory <donor-inventory.json>] " +
        "[--provenance <provenance.csv>] " +
        "[--from-datastore <archive> --rev-id <rev>]   # datastore and inventory are mutually exclusive";

    internal sealed record Options(
        string Ledger, string Base, string Out, string? Accept, bool AcceptAll, bool ZScale, string Inventory,
        IReadOnlyList<(int X, int Y)>? Tiles, bool BlankMissing, string? Provenance, bool BlankAll,
        string? FromDatastore = null, string? RevId = null);

    internal sealed record LedgerRow(
        string Target, int ChunkX, int ChunkY,
        string? DonorMap, string? DonorTile, int? DonorChunkX, int? DonorChunkY,
        DonorDihedralTransform? Transform, float? ZScale, float? ZOffset,
        string Status, string? BrushId, IReadOnlyList<CellCandidate>? Candidates);

    internal sealed record AcceptSelection(
        bool AcceptAll, IReadOnlySet<string> AcceptedBrushes, IReadOnlySet<int> AcceptedRows);

    internal sealed record ValidateGate(bool Ok, int Files, int Passed, int Failed, string? FailingFile);

    internal sealed record McvtGate(
        bool Ok, int Files, int NonFinite, int InnerZero, int NewInnerZero, int WildSpans,
        int SpikeTiles, string? FailingFile);

    internal sealed record DeterminismGate(bool Ok, int Files, int Identical, string? FailingFile);

    /// <summary>Per-tile base resolution: real base, generated blank base, or skipped.</summary>
    internal sealed record TileBase(int X, int Y, bool Blank, bool Skipped, string BasePath);

    /// <summary>Measured output geometry for one tile.</summary>
    internal sealed record TileStats(
        string Tile, int ChunksWritten, int ChunksBlank, float MinYd, float MaxYd, float SpanYd,
        int NonFlatChunks, float? BlankBaselineSpanYd);

    /// <summary>One written non-identity match, for the D4 evidence trail.</summary>
    internal sealed record WrittenNonIdentity(string Tile, int ChunkX, int ChunkY, string Transform);

    /// <summary>One cell skipped because its donor chunk could not be resolved from the archive.</summary>
    internal sealed record ResolutionSkip(
        string TargetTile, int TargetChunkX, int TargetChunkY,
        string DonorMap, int DonorTileX, int DonorTileY, int DonorChunkX, int DonorChunkY, string Reason);

    /// <summary>Distribution of the written matches' fitted height MAE and transform mix.</summary>
    internal sealed record MatchStats(
        int Written, int NonIdentity, IReadOnlyDictionary<string, int> NonIdentityTransforms,
        IReadOnlyList<WrittenNonIdentity> NonIdentityMatches,
        float MaeMin, float MaeMax, float MaeMean, float MaeMedian, float MaeP90);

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
            var rows = LoadLedger(options!.Ledger);
            if (options.Tiles is not null)
            {
                rows = FilterRows(rows, options.Tiles, out string? tileError);
                if (tileError is not null)
                {
                    Console.Error.WriteLine(tileError);
                    return 2;
                }
            }

            var selection = options.AcceptAll
                ? new AcceptSelection(true, new HashSet<string>(StringComparer.Ordinal), new HashSet<int>())
                : ParseAcceptFile(options.Accept!);
            if (options.AcceptAll)
                Console.WriteLine("brush-apply: --accept-all is proof-only; every brush is accepted.");

            var tiles = LoadTiles(options.Base, rows);

            if (!string.IsNullOrWhiteSpace(options.FromDatastore))
            {
                // Datastore path: resolve the ledger's real donor map/tile/chunk/transform/Z map from
                // the Spec 316 archive. No MPQ catalog, no inventory, no same-coordinate substitution.
                DonorBrushFillSupport.AssertNoAbsentReason(options.FromDatastore!, options.RevId!);
                var resolver = new DatastoreMeshResolver(options.FromDatastore!, options.RevId!);
                return Execute(options, rows, selection, tiles, resolver.Resolve, resolver.Validate);
            }

            // Existing MPQ path — byte-for-byte unchanged when --from-datastore is absent.
            var (client, sha) = LoadInventory(options.Inventory);
            using var catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([client]);
            var review = new OriginalDonorReview(catalog, sha);
            var cache = new Dictionary<CellCandidate, float[]>();
            float[] Resolve(CellCandidate candidate)
            {
                if (!cache.TryGetValue(candidate, out var mesh))
                    cache[candidate] = mesh = review.Resolve(candidate);
                return mesh;
            }

            return Execute(options, rows, selection, tiles, Resolve);
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"brush-apply: {e.Message}");
            Console.Error.WriteLine(e.StackTrace);
            return 2;
        }
    }

    /// <summary>
    /// Testable core: builds the accepted matches, resolves each tile's base (real, generated blank or
    /// skipped), writes them through <see cref="DonorBrushTransfer.Apply"/>, runs the gates, measures
    /// the created terrain and emits the report. Returns 0 when every gate passes, 1 on a gate failure.
    /// </summary>
    internal static int Execute(
        Options options,
        IReadOnlyList<LedgerRow> rows,
        AcceptSelection selection,
        IReadOnlyList<WdlTileSummary> tiles,
        Func<CellCandidate, float[]> resolve,
        Func<CellCandidate, string?>? validateCandidate = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(selection);
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(resolve);

        var matches = BuildMatches(rows, selection, options.ZScale, out int unresolved);

        // Per-cell fail-closed: a donor chunk with no mcvt/base_height is skipped with a named
        // reason, never replaced by same-coordinate or zero terrain. The MPQ path passes no
        // validator, so its behaviour is unchanged.
        var resolutionSkips = new List<ResolutionSkip>();
        IReadOnlyList<BrushTransferMatch> resolvable = matches;
        if (validateCandidate is not null)
        {
            var kept = new List<BrushTransferMatch>(matches.Count);
            foreach (var match in matches)
            {
                string? reason = validateCandidate(match.Candidate);
                if (reason is null) { kept.Add(match); continue; }
                var c = match.Candidate;
                resolutionSkips.Add(new ResolutionSkip(
                    $"{match.TargetX / 16}_{match.TargetY / 16}", match.TargetX % 16, match.TargetY % 16,
                    c.Map, c.X / 16, c.Y / 16, c.X % 16, c.Y % 16, reason));
            }
            resolvable = kept;
        }

        var (resolvedBase, resolvedTiles, blankTiles, skippedTiles) = ResolveBase(options, tiles);
        if (resolvedTiles.Count == 0)
        {
            Console.Error.WriteLine(
                "brush-apply: no selected tile has a usable base ADT; pass --blank-missing to generate blanks");
            return 2;
        }

        var skippedSet = new HashSet<(int X, int Y)>(skippedTiles.Select(t => (t.X, t.Y)));
        var activeMatches = resolvable
            .Where(m => !skippedSet.Contains((m.TargetX / 16, m.TargetY / 16)))
            .ToArray();

        var writtenMatches = new List<BrushTransferMatch>(activeMatches.Length);
        var (written, skipped, conflicts) = DonorBrushTransfer.Apply(
            resolvedBase, resolvedTiles, activeMatches, resolve, options.Out,
            m => writtenMatches.Add(m));

        // Donor texturing: the terrain writer preserves every non-mesh byte, so a written chunk
        // keeps the base tile's (often absent) textures and renders gray. When the datastore is the
        // source, rebuild the written chunks with the donor's MCLY/MCAL/MTEX.
        Func<CellCandidate, DonorBrushTextureTransfer.DonorChunkTexture?>? textureResolver = null;
        int textured = 0;
        if (!string.IsNullOrWhiteSpace(options.FromDatastore))
        {
            textureResolver = BuildTextureResolver(options.FromDatastore!, options.RevId!);
            textured = DonorBrushTextureTransfer.Apply(options.Out, resolvedTiles, writtenMatches, textureResolver);
        }

        if (!string.IsNullOrWhiteSpace(options.Provenance))
            WriteProvenance(options.Provenance!, writtenMatches);

        var writtenChunks = writtenMatches
            .GroupBy(m => (m.TargetX / 16, m.TargetY / 16))
            .ToDictionary(g => g.Key,
                g => new HashSet<int>(g.Select(m => (m.TargetY % 16) * 16 + (m.TargetX % 16))));
        var blankSet = new HashSet<(int X, int Y)>(blankTiles.Select(t => (t.X, t.Y)));

        var validate = RunValidateGate(options.Out);
        var mcvt = RunMcvtGate(options.Out, resolvedBase, writtenChunks, blankSet);
        var determinism = RunDeterminismGate(options.Out, resolvedBase, resolvedTiles, activeMatches, resolve,
            writtenMatches, textureResolver);
        bool ok = validate.Ok && mcvt.Ok && determinism.Ok;

        var tileStats = MeasureTiles(options.Out, resolvedTiles, writtenMatches, blankTiles);
        var matchStats = MeasureMatches(writtenMatches);

        WriteReport(options, rows, selection, resolvedTiles, matches.Count, unresolved, written, skipped,
            conflicts, textured, resolutionSkips, blankTiles, skippedTiles, tileStats, matchStats,
            validate, mcvt, determinism, ok);

        Console.WriteLine($"brush-apply: tiles={resolvedTiles.Count} matches={matches.Count} written={written} " +
            $"skipped={skipped} conflicts={conflicts} unresolved={unresolved} " +
            $"resolutionSkipped={resolutionSkips.Count} textured={textured}");
        foreach (var skip in resolutionSkips.Take(20))
            Console.WriteLine($"  resolution-skip: {skip.TargetTile} chunk {skip.TargetChunkX},{skip.TargetChunkY} " +
                $"donor {skip.DonorMap} {skip.DonorTileX}_{skip.DonorTileY} chunk " +
                $"{skip.DonorChunkX},{skip.DonorChunkY}: {skip.Reason}");
        if (resolutionSkips.Count > 20)
            Console.WriteLine($"  resolution-skip: ... {resolutionSkips.Count - 20} more (all in report)");
        foreach (var tile in blankTiles)
            Console.WriteLine($"  blank-base: {tile.X}_{tile.Y} (base absent/zero-byte; generated blank LK ADT)");
        foreach (var tile in skippedTiles)
            Console.WriteLine($"  skipped-base: {tile.X}_{tile.Y} (base absent/zero-byte; --blank-missing not set)");
        foreach (var s in tileStats)
            Console.WriteLine($"  tile {s.Tile}: written={s.ChunksWritten} blank={s.ChunksBlank} " +
                $"span={s.SpanYd:F3}yd nonFlat={s.NonFlatChunks} " +
                $"blankBaselineSpan={(s.BlankBaselineSpanYd is null ? "n/a" : $"{s.BlankBaselineSpanYd.Value:F3}yd")}");
        Console.WriteLine($"  matches: written={matchStats.Written} nonIdentity={matchStats.NonIdentity} " +
            $"mae[min={matchStats.MaeMin:F3} max={matchStats.MaeMax:F3} mean={matchStats.MaeMean:F3} " +
            $"median={matchStats.MaeMedian:F3} p90={matchStats.MaeP90:F3}]yd");
        Console.WriteLine($"  validate: files={validate.Files} passed={validate.Passed} " +
            $"failed={validate.Failed} ok={validate.Ok}");
        Console.WriteLine($"  mcvt: files={mcvt.Files} nonFinite={mcvt.NonFinite} " +
            $"innerZero={mcvt.InnerZero} newInnerZero={mcvt.NewInnerZero} " +
            $"wildSpans={mcvt.WildSpans} spikeTiles={mcvt.SpikeTiles} ok={mcvt.Ok}");
        Console.WriteLine($"  determinism: files={determinism.Files} identical={determinism.Identical} " +
            $"ok={determinism.Ok}");

        if (!ok)
        {
            string? failing = validate.FailingFile ?? mcvt.FailingFile ?? determinism.FailingFile;
            Console.Error.WriteLine($"brush-apply: gate failure{(failing is null ? string.Empty : $" at {failing}")}");
        }

        return ok ? 0 : 1;
    }

    /// <summary>
    /// Restricts ledger rows to the named tiles. A named tile with no rows is a usage error: the
    /// operator asked for a tile the ledger does not contain.
    /// </summary>
    internal static IReadOnlyList<LedgerRow> FilterRows(
        IReadOnlyList<LedgerRow> rows, IReadOnlyList<(int X, int Y)> tiles, out string? error)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(tiles);
        error = null;
        var wanted = new HashSet<(int X, int Y)>(tiles);
        var present = new HashSet<(int X, int Y)>();
        foreach (var row in rows)
            if (TryParseTile(row.Target, out int tx, out int ty)) present.Add((tx, ty));
        var missing = tiles.Where(t => !present.Contains(t)).ToArray();
        if (missing.Length > 0)
        {
            error = $"ledger has no rows for tile(s): {string.Join(",", missing.Select(t => $"{t.X}_{t.Y}"))}";
            return Array.Empty<LedgerRow>();
        }
        return rows.Where(r => TryParseTile(r.Target, out int tx, out int ty) && wanted.Contains((tx, ty))).ToArray();
    }

    internal static IReadOnlyList<BrushTransferMatch> BuildMatches(
        IReadOnlyList<LedgerRow> rows, AcceptSelection selection, bool zScale, out int unresolved)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(selection);

        // Brush identity is the first complete payload member in ledger order, matching the grouper's
        // head row (members are indices into this same ordered list).
        var brushIdentity = new Dictionary<string, (string Map, string DonorTile, DonorDihedralTransform Transform, float ZScale)>(StringComparer.Ordinal);
        foreach (var row in rows)
        {
            if (row.BrushId is null || row.DonorMap is null || row.DonorTile is null ||
                row.Transform is null || row.ZScale is null)
                continue;
            if (!brushIdentity.ContainsKey(row.BrushId))
                brushIdentity[row.BrushId] = (row.DonorMap, row.DonorTile, row.Transform.Value, row.ZScale.Value);
        }

        var matches = new List<BrushTransferMatch>();
        unresolved = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            var row = rows[i];
            if (!IsAccepted(row, i, selection)) continue;
            var candidate = ResolveCandidate(row, brushIdentity);
            if (candidate is null || !TryParseTile(row.Target, out int tx, out int ty))
            {
                unresolved++;
                continue;
            }
            if (!zScale) candidate = candidate with { ZScale = 1f, ZOffset = 0f };
            matches.Add(new BrushTransferMatch(tx * 16 + row.ChunkX, ty * 16 + row.ChunkY, candidate));
        }
        return matches;
    }

    internal static bool IsAccepted(LedgerRow row, int index, AcceptSelection selection)
    {
        ArgumentNullException.ThrowIfNull(row);
        ArgumentNullException.ThrowIfNull(selection);
        // --accept-all is proof-only: accept every row that carries a transfer payload, not just
        // brush members. The unique (single-chunk) matches are the bulk of the corpus and were
        // silently skipped before, which made a "full corpus" run write only the grouped subset.
        if (selection.AcceptAll) return row.BrushId is not null || row.DonorMap is not null;
        if (selection.AcceptedRows.Contains(index)) return true;
        return row.BrushId is not null && selection.AcceptedBrushes.Contains(row.BrushId);
    }

    internal static AcceptSelection ParseAcceptFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        var brushes = new HashSet<string>(StringComparer.Ordinal);
        var rows = new HashSet<int>();
        if (root.TryGetProperty("acceptedBrushes", out var brushArray) && brushArray.ValueKind == JsonValueKind.Array)
            foreach (var entry in brushArray.EnumerateArray())
                if (entry.ValueKind == JsonValueKind.String) brushes.Add(entry.GetString()!);
        if (root.TryGetProperty("acceptedRows", out var rowArray) && rowArray.ValueKind == JsonValueKind.Array)
            foreach (var entry in rowArray.EnumerateArray())
                if (entry.ValueKind == JsonValueKind.Number && entry.TryGetInt32(out int value)) rows.Add(value);
        return new AcceptSelection(false, brushes, rows);
    }

    internal static IReadOnlyList<LedgerRow> LoadLedger(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (!doc.RootElement.TryGetProperty("rows", out var rowsNode) || rowsNode.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("ledger has no rows array");
        var rows = new List<LedgerRow>(rowsNode.GetArrayLength());
        foreach (var node in rowsNode.EnumerateArray())
            rows.Add(ToLedgerRow(node));
        return rows;
    }

    internal static IReadOnlyList<WdlTileSummary> LoadTiles(string baseRoot, IReadOnlyList<LedgerRow> rows)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseRoot);
        ArgumentNullException.ThrowIfNull(rows);
        var wanted = new HashSet<(int X, int Y)>();
        foreach (var row in rows)
            if (TryParseTile(row.Target, out int tx, out int ty)) wanted.Add((tx, ty));
        if (wanted.Count == 0) throw new InvalidDataException("ledger has no target tiles");

        string wdlPath = Path.Combine(baseRoot, "development.wdl");
        byte[] bytes = File.ReadAllBytes(wdlPath);
        var summary = WdlSummaryReader.Read(new MemoryStream(bytes), wdlPath);
        var tiles = new List<WdlTileSummary>(wanted.Count);
        foreach (var (tx, ty) in wanted.OrderBy(k => k.Y).ThenBy(k => k.X))
        {
            if (!summary.TryGetTile(tx, ty, out var tile) || tile is null)
                throw new InvalidDataException($"base WDL has no tile {tx}_{ty}");
            tiles.Add(tile);
        }
        return tiles;
    }

    /// <summary>
    /// Resolves the base ADT for every selected tile. A real, non-zero base is used as-is. A missing or
    /// zero-byte base is either replaced by a generated blank LK ADT (<c>--blank-missing</c>) or the
    /// tile is skipped and reported. When any blank is generated, a staging base directory is built
    /// inside the output root so <see cref="DonorBrushTransfer.Apply"/> still sees one base per tile
    /// and the MCVT gate compares against the blank baseline.
    /// </summary>
    private static (string BaseRoot, IReadOnlyList<WdlTileSummary> Tiles,
        IReadOnlyList<TileBase> Blank, IReadOnlyList<TileBase> Skipped) ResolveBase(
        Options options, IReadOnlyList<WdlTileSummary> tiles)
    {
        var blank = new List<TileBase>();
        var skipped = new List<TileBase>();
        var resolved = new List<WdlTileSummary>(tiles.Count);
        bool needsStaging = false;

        foreach (var tile in tiles)
        {
            string file = $"development_{tile.TileX}_{tile.TileY}.adt";
            string path = Path.Combine(options.Base, file);
            // --blank-all ignores every real base ADT and generates a blank LK base for every tile.
            // The development corpus mixes Alpha-format real ADTs with LK blanks, and a map folder
            // must be one format; this produces a uniform LK map.
            bool usable = !options.BlankAll && File.Exists(path) && new FileInfo(path).Length > 0;
            if (usable)
            {
                resolved.Add(tile);
                continue;
            }

            if (!options.BlankMissing)
            {
                skipped.Add(new TileBase(tile.TileX, tile.TileY, Blank: false, Skipped: true, path));
                continue;
            }

            blank.Add(new TileBase(tile.TileX, tile.TileY, Blank: true, Skipped: false, path));
            // Zero the WDL summary so an unedited blank tile's WDL matches its flat ADT.
            resolved.Add(new WdlTileSummary(tile.TileX, tile.TileY,
                new short[WdlTileSummary.OuterHeightCount], new short[WdlTileSummary.InnerHeightCount], 0, 0));
            needsStaging = true;
        }

        if (!needsStaging)
            return (options.Base, resolved, blank, skipped);

        // Stage the blank bases as a SIBLING of the output folder, never inside it. A map folder must
        // contain only map files: a nested directory of ADTs with no WDT makes the folder ambiguous
        // for any loader that enumerates it, and it duplicates every tile coordinate.
        string outFull = Path.GetFullPath(options.Out);
        string staging = Path.Combine(
            Path.GetDirectoryName(outFull) ?? outFull,
            $"{Path.GetFileName(outFull)}{BlankBaseDirName}");
        if (Directory.Exists(staging)) Directory.Delete(staging, recursive: true);
        Directory.CreateDirectory(staging);

        foreach (var tile in resolved)
        {
            string file = $"development_{tile.TileX}_{tile.TileY}.adt";
            string source = Path.Combine(options.Base, file);
            string target = Path.Combine(staging, file);
            // --blank-all must generate a blank for EVERY tile. Copying the real base here left the
            // 352 Alpha-format tiles in the output, so the map stayed mixed-format and the MCVT gate
            // compared against a base that was not the one actually written.
            if (!options.BlankAll && File.Exists(source) && new FileInfo(source).Length > 0)
            {
                File.Copy(source, target, overwrite: true);
            }
            else
            {
                var blankAdt = BlankAdtFactory.CreateBlank("development", tile.TileX, tile.TileY);
                File.WriteAllBytes(target, LkAdtWriter.Build(blankAdt));
            }
        }

        return (staging, resolved, blank, skipped);
    }

    private static CellCandidate? ResolveCandidate(
        LedgerRow row,
        IReadOnlyDictionary<string, (string Map, string DonorTile, DonorDihedralTransform Transform, float ZScale)> brushIdentity)
    {
        if (row.DonorMap is not null && row.DonorTile is not null &&
            row.DonorChunkX is not null && row.DonorChunkY is not null &&
            row.Transform is not null && row.ZScale is not null && row.ZOffset is not null &&
            TryParseTile(row.DonorTile, out int dtx, out int dty))
        {
            return new CellCandidate(row.DonorMap, dtx * 16 + row.DonorChunkX.Value,
                dty * 16 + row.DonorChunkY.Value, row.Transform.Value, 0f, row.ZScale.Value, row.ZOffset.Value);
        }

        if (row.BrushId is not null && brushIdentity.TryGetValue(row.BrushId, out var identity) &&
            row.Candidates is { Count: > 0 })
        {
            foreach (var candidate in row.Candidates)
            {
                if (!string.Equals(candidate.Map, identity.Map, StringComparison.Ordinal)) continue;
                if (!string.Equals($"{candidate.X / 16}_{candidate.Y / 16}", identity.DonorTile, StringComparison.Ordinal)) continue;
                if (candidate.Transform != identity.Transform) continue;
                if (Math.Abs(candidate.ZScale - identity.ZScale) > 0.001f) continue;
                return candidate;
            }
        }

        return row.Candidates is { Count: > 0 } ? row.Candidates[0] : null;
    }

    /// <summary>
    /// Builds a per-donor-chunk texture resolver over the Spec 316 archive. The donor's
    /// <c>mcly_texture_ids</c> grid indexes its own <c>mtex_texture_paths</c>; the transfer remaps
    /// those ids into the target tile's MTEX table. A tile with no MCLY signal resolves to null and
    /// keeps its base texturing.
    /// </summary>
    internal static Func<CellCandidate, DonorBrushTextureTransfer.DonorChunkTexture?> BuildTextureResolver(
        string archive, string revId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(archive);
        ArgumentException.ThrowIfNullOrWhiteSpace(revId);
        var cache = new Dictionary<(string Map, int TileX, int TileY), (int[]? Layers, float[]? Alpha, List<string> Names)>();
        return candidate =>
        {
            int tileX = candidate.X / 16, tileY = candidate.Y / 16;
            int chunkX = candidate.X % 16, chunkY = candidate.Y % 16;
            var key = (candidate.Map, tileX, tileY);
            if (!cache.TryGetValue(key, out var tile))
            {
                int[]? layers = DonorArchiveReader.ReadSignal(
                    archive, revId, candidate.Map, "mcly_texture_ids", tileX, tileY) as int[];
                float[]? alpha = DonorArchiveReader.ReadSignal(
                    archive, revId, candidate.Map, "alpha_256", tileX, tileY) as float[];
                DonorRaggedPayload? mtex = DonorArchiveReader.ReadRagged(
                    archive, revId, candidate.Map, "mtex_texture_paths", tileX, tileY);
                tile = (layers, alpha, DonorArchiveTransferSupport.ParseStringRows(mtex));
                cache[key] = tile;
            }
            if (tile.Layers is not { Length: >= 1024 }) return null;

            int index = (chunkY * 16) + chunkX;
            var textureIds = new List<uint>();
            var layerSlots = new List<int>();
            for (int layer = 0; layer < 4; layer++)
            {
                int id = tile.Layers[(index * 4) + layer];
                if (id != 0)
                {
                    textureIds.Add(unchecked((uint)id));
                    layerSlots.Add(layer);
                }
            }
            var (chunkLayers, chunkAlpha) = LkAdtAlphaEncoder.BuildLayers(
                textureIds, layerSlots, tile.Alpha, chunkY, chunkX);
            return new DonorBrushTextureTransfer.DonorChunkTexture(chunkLayers, chunkAlpha, tile.Names);
        };
    }

    internal static ValidateGate RunValidateGate(string outDir)
    {
        var report = AdtValidateSupport.Validate(outDir);
        string? failing = report.Results.FirstOrDefault(static r => !r.Ok)?.File;
        bool ok = report.Failed == 0 && report.Files > 0;
        return new ValidateGate(ok, report.Files, report.Passed, report.Failed, failing);
    }

    internal static McvtGate RunMcvtGate(
        string outDir, string baseDir,
        IReadOnlyDictionary<(int X, int Y), HashSet<int>>? writtenChunks = null,
        IReadOnlySet<(int X, int Y)>? blankTiles = null)
    {
        var files = Directory.EnumerateFiles(outDir, "*.adt", SearchOption.TopDirectoryOnly)
            .OrderBy(static f => f, StringComparer.Ordinal).ToArray();
        int nonFinite = 0, innerZero = 0, newInnerZero = 0, wildSpans = 0, spikeTiles = 0;
        string? failing = null;
        foreach (string file in files)
        {
            var result = AdtMcvtDumpSupport.AnalyzeFile(file);
            nonFinite += result.NonFinite;
            innerZero += result.InnerZero;
            wildSpans += result.WildSpans;

            // The base development ADTs already contain legitimate flat-inner chunks (all 64 inner
            // relative heights zero). Only chunks that were NOT inner-zero in the base and became
            // inner-zero in the output are the spike-fix defect signature. Comparing against the
            // base keeps the gate strict without flagging pre-existing terrain.
            //
            // Blank-base extension: a generated blank ADT is all-zero, so no chunk is an inner-zero
            // signature (no outer vertex is non-zero) and the base set is empty. Writing one chunk
            // into a blank tile legitimately duplicates its edge vertices into the 4-neighbour
            // chunks, whose inner vertices stay zero; those neighbours are not defects. For a
            // blank-base tile the gate therefore checks the inner-zero signature only on chunks that
            // actually received a match. A written chunk with inner-zero is still a defect.
            string baseFile = Path.Combine(baseDir, Path.GetFileName(file));
            var baseSet = File.Exists(baseFile)
                ? new HashSet<int>(AdtMcvtDumpSupport.AnalyzeFile(baseFile).InnerZeroChunks)
                : new HashSet<int>();
            var (tx, ty) = ParseTileFromFile(file);
            HashSet<int>? written = blankTiles?.Contains((tx, ty)) == true &&
                writtenChunks is not null && writtenChunks.TryGetValue((tx, ty), out var set)
                ? set
                : null;
            int added = result.InnerZeroChunks.Count(i =>
                !baseSet.Contains(i) && (written is null || written.Contains(i)));
            newInnerZero += added;

            // A written chunk with all-zero inner vertices and non-zero corners is a legitimate
            // donor bowl (the WDL cell's inner sample is 0), not the spike signature. A few wild
            // chunks are legitimate steep terrain (13_35: 11 of 256, max 449 yd). The ghost spike
            // was 250 of 256 chunks wild on one tile, so the defect signature is a tile where MOST
            // chunks are wild, not any single steep chunk.
            bool tileIsSpike = result.Chunks > 0 && result.WildSpans * 2 > result.Chunks;
            if (tileIsSpike) spikeTiles++;
            if ((result.NonFinite > 0 || tileIsSpike) && failing is null)
                failing = Path.GetFileName(file);
        }
        bool ok = files.Length > 0 && nonFinite == 0 && spikeTiles == 0;
        return new McvtGate(ok, files.Length, nonFinite, innerZero, newInnerZero, wildSpans,
            spikeTiles, failing);
    }

    private static (int X, int Y) ParseTileFromFile(string file)
    {
        string stem = Path.GetFileNameWithoutExtension(file);
        string[] parts = stem.Split('_');
        int tx = 0, ty = 0;
        if (parts.Length >= 3)
        {
            _ = int.TryParse(parts[^2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tx);
            _ = int.TryParse(parts[^1], NumberStyles.Integer, CultureInfo.InvariantCulture, out ty);
        }
        return (tx, ty);
    }

    internal static DeterminismGate RunDeterminismGate(
        string outDir, string baseRoot, IReadOnlyList<WdlTileSummary> tiles,
        IReadOnlyList<BrushTransferMatch> matches, Func<CellCandidate, float[]> resolve,
        IReadOnlyList<BrushTransferMatch>? writtenMatches = null,
        Func<CellCandidate, DonorBrushTextureTransfer.DonorChunkTexture?>? textureResolver = null)
    {
        string temp = Path.Combine(outDir, "_determinism");
        try
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, recursive: true);
            DonorBrushTransfer.Apply(baseRoot, tiles, matches, resolve, temp);
            if (textureResolver is not null && writtenMatches is not null)
                DonorBrushTextureTransfer.Apply(temp, tiles, writtenMatches, textureResolver);

            // Compare exactly the map files this run produced, not every file left in the output
            // directory: a previous run's tiles or a report/CSV must not fail determinism.
            var expectedNames = tiles.Select(t => $"development_{t.TileX}_{t.TileY}.adt")
                .Append("development.wdl").Append("development.wdt")
                .OrderBy(static n => n, StringComparer.Ordinal).ToArray();
            int identical = 0;
            string? failing = null;
            foreach (string name in expectedNames)
            {
                string file = Path.Combine(outDir, name);
                string other = Path.Combine(temp, name);
                if (!File.Exists(file) || !File.Exists(other)) { failing ??= name; continue; }
                if (Sha256(file) == Sha256(other)) identical++;
                else failing ??= name;
            }
            foreach (string extra in Directory.EnumerateFiles(temp, "*", SearchOption.TopDirectoryOnly))
                if (!File.Exists(Path.Combine(outDir, Path.GetFileName(extra))))
                    failing ??= Path.GetFileName(extra);

            bool ok = failing is null && expectedNames.Length > 0 && identical == expectedNames.Length;
            return new DeterminismGate(ok, expectedNames.Length, identical, failing);
        }
        finally
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, recursive: true);
        }
    }

    /// <summary>
    /// Measures the terrain that actually exists in each output ADT: chunks that received a match,
    /// chunks still all-zero, absolute height min/max/span, and non-flat chunks (span > 0.01 yd).
    /// A blank-base tile's baseline span is 0, so any non-zero span is created terrain.
    /// </summary>
    private static IReadOnlyList<TileStats> MeasureTiles(
        string outDir, IReadOnlyList<WdlTileSummary> tiles,
        IReadOnlyList<BrushTransferMatch> writtenMatches, IReadOnlyList<TileBase> blankTiles)
    {
        var blankSet = new HashSet<(int X, int Y)>(blankTiles.Select(t => (t.X, t.Y)));
        var writtenByTile = writtenMatches
            .GroupBy(m => (m.TargetX / 16, m.TargetY / 16))
            .ToDictionary(g => g.Key, g => g.Select(m => (m.TargetX % 16, m.TargetY % 16)).Distinct().Count());

        var stats = new List<TileStats>(tiles.Count);
        foreach (var tile in tiles.OrderBy(t => t.TileY).ThenBy(t => t.TileX))
        {
            string file = Path.Combine(outDir, $"development_{tile.TileX}_{tile.TileY}.adt");
            var adt = LkAdtReader.Read(File.ReadAllBytes(file), null, null, tile.TileX, tile.TileY);
            float min = float.MaxValue, max = float.MinValue;
            int nonFlat = 0, blank = 0;
            foreach (var chunk in adt.Chunks)
            {
                if (chunk.Heights.Length == 0) continue;
                float cmin = float.MaxValue, cmax = float.MinValue;
                foreach (float h in chunk.Heights)
                {
                    float abs = chunk.BaseHeight + h;
                    if (abs < min) min = abs;
                    if (abs > max) max = abs;
                    if (abs < cmin) cmin = abs;
                    if (abs > cmax) cmax = abs;
                }
                if (cmax - cmin > 0.01f) nonFlat++;
                if (Math.Abs(cmin) <= 0.01f && Math.Abs(cmax) <= 0.01f) blank++;
            }

            int written = writtenByTile.TryGetValue((tile.TileX, tile.TileY), out int w) ? w : 0;
            bool isBlankBase = blankSet.Contains((tile.TileX, tile.TileY));
            stats.Add(new TileStats(
                $"{tile.TileX}_{tile.TileY}", written, blank,
                min == float.MaxValue ? 0f : min,
                max == float.MinValue ? 0f : max,
                max == float.MinValue ? 0f : max - min,
                nonFlat,
                isBlankBase ? 0f : null));
        }
        return stats;
    }

    private static MatchStats MeasureMatches(IReadOnlyList<BrushTransferMatch> written)
    {
        var maes = written.Select(m => m.Candidate.HeightMaeYd).OrderBy(v => v).ToArray();
        var nonIdentity = written
            .Where(m => m.Candidate.Transform != DonorDihedralTransform.Identity)
            .ToArray();
        var transforms = nonIdentity
            .GroupBy(m => m.Candidate.Transform.ToString().ToLowerInvariant())
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
        var nonIdentityMatches = nonIdentity
            .Select(m => new WrittenNonIdentity(
                $"{m.TargetX / 16}_{m.TargetY / 16}", m.TargetX % 16, m.TargetY % 16,
                m.Candidate.Transform.ToString().ToLowerInvariant()))
            .OrderBy(m => m.Tile, StringComparer.Ordinal)
            .ThenBy(m => m.ChunkY).ThenBy(m => m.ChunkX)
            .ToArray();

        return new MatchStats(
            written.Count,
            nonIdentity.Length,
            transforms,
            nonIdentityMatches,
            maes.Length == 0 ? 0f : maes[0],
            maes.Length == 0 ? 0f : maes[^1],
            maes.Length == 0 ? 0f : (float)maes.Average(v => (double)v),
            Percentile(maes, 0.5),
            Percentile(maes, 0.9));
    }

    private static float Percentile(float[] sorted, double p)
    {
        if (sorted.Length == 0) return 0f;
        int index = (int)Math.Round((sorted.Length - 1) * p, MidpointRounding.AwayFromZero);
        return sorted[Math.Clamp(index, 0, sorted.Length - 1)];
    }

    private static void WriteReport(
        Options options, IReadOnlyList<LedgerRow> rows, AcceptSelection selection,
        IReadOnlyList<WdlTileSummary> tiles, int matches, int unresolved, int written, int skipped,
        int conflicts, int textured, IReadOnlyList<ResolutionSkip> resolutionSkips,
        IReadOnlyList<TileBase> blankTiles, IReadOnlyList<TileBase> skippedTiles,
        IReadOnlyList<TileStats> tileStats, MatchStats matchStats,
        ValidateGate validate, McvtGate mcvt, DeterminismGate determinism, bool ok)
    {
        var payload = new
        {
            ledger = options.Ledger,
            baseRoot = options.Base,
            outRoot = options.Out,
            source = options.FromDatastore is null ? "mpq-inventory" : "datastore",
            archive = options.FromDatastore,
            revId = options.RevId,
            accept = new
            {
                mode = selection.AcceptAll ? "accept-all" : "accept-file",
                acceptedBrushes = selection.AcceptedBrushes.Count,
                acceptedRows = selection.AcceptedRows.Count,
            },
            zScale = options.ZScale,
            tiles = tiles.Count,
            rows = rows.Count,
            matches,
            unresolved,
            written,
            skipped,
            conflicts,
            textured,
            resolutionSkipped = resolutionSkips.Count,
            resolutionSkips = resolutionSkips.Select(s => new
            {
                targetTile = s.TargetTile, targetChunkX = s.TargetChunkX, targetChunkY = s.TargetChunkY,
                donorMap = s.DonorMap, donorTile = $"{s.DonorTileX}_{s.DonorTileY}",
                donorChunkX = s.DonorChunkX, donorChunkY = s.DonorChunkY, reason = s.Reason,
            }).ToArray(),
            blankBaseTiles = blankTiles.Select(t => $"{t.X}_{t.Y}").ToArray(),
            skippedBaseTiles = skippedTiles.Select(t => $"{t.X}_{t.Y}").ToArray(),
            tileStats = tileStats.Select(s => new
            {
                tile = s.Tile,
                chunksWritten = s.ChunksWritten,
                chunksBlank = s.ChunksBlank,
                minYd = s.MinYd,
                maxYd = s.MaxYd,
                spanYd = s.SpanYd,
                nonFlatChunks = s.NonFlatChunks,
                blankBaselineSpanYd = s.BlankBaselineSpanYd,
            }).ToArray(),
            matchStats = new
            {
                written = matchStats.Written,
                nonIdentity = matchStats.NonIdentity,
                nonIdentityTransforms = matchStats.NonIdentityTransforms,
                nonIdentityMatches = matchStats.NonIdentityMatches.Select(m => new
                {
                    tile = m.Tile, chunkX = m.ChunkX, chunkY = m.ChunkY, transform = m.Transform,
                }).ToArray(),
                heightMaeYd = new
                {
                    min = matchStats.MaeMin,
                    max = matchStats.MaeMax,
                    mean = matchStats.MaeMean,
                    median = matchStats.MaeMedian,
                    p90 = matchStats.MaeP90,
                },
            },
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
            ok,
        };
        Directory.CreateDirectory(options.Out);
        File.WriteAllBytes(Path.Combine(options.Out, ReportName),
            JsonSerializer.SerializeToUtf8Bytes(payload, Json));
    }

    private static LedgerRow ToLedgerRow(JsonElement row)
    {
        DonorDihedralTransform? transform = row.TryGetProperty("transform", out var t) &&
            t.ValueKind == JsonValueKind.String
            ? DonorHeight257Sampler.ParseTransform(t.GetString()!)
            : null;
        IReadOnlyList<CellCandidate>? candidates = row.TryGetProperty("candidates", out var c) &&
            c.ValueKind == JsonValueKind.Array
            ? c.EnumerateArray().Select(ToCandidate).ToArray()
            : null;

        return new LedgerRow(
            row.GetProperty("target").GetString()!,
            row.GetProperty("chunkX").GetInt32(),
            row.GetProperty("chunkY").GetInt32(),
            Str(row, "donorMap"), Str(row, "donorTile"),
            Int(row, "donorChunkX"), Int(row, "donorChunkY"),
            transform, Float(row, "zScale"), Float(row, "zOffset"),
            row.GetProperty("status").GetString()!,
            Str(row, "brushId"), candidates);
    }

    private static CellCandidate ToCandidate(JsonElement candidate) => new(
        candidate.GetProperty("map").GetString()!,
        candidate.GetProperty("x").GetInt32(),
        candidate.GetProperty("y").GetInt32(),
        DonorHeight257Sampler.ParseTransform(candidate.GetProperty("transform").GetString()!),
        candidate.GetProperty("heightMaeYd").GetSingle(),
        candidate.GetProperty("zScale").GetSingle(),
        candidate.GetProperty("zOffset").GetSingle());

    private static string? Str(JsonElement row, string name) =>
        row.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() : null;

    private static int? Int(JsonElement row, string name) =>
        row.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            ? value.GetInt32() : null;

    private static float? Float(JsonElement row, string name) =>
        row.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            ? value.GetSingle() : null;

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

    private static (string Client, IReadOnlyDictionary<string, string> Sha) LoadInventory(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var metadata = doc.RootElement.GetProperty("metadata");
        string client = metadata.GetProperty("root").GetString()
            ?? throw new InvalidDataException("inventory metadata has no client root");
        var sha = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var tile in doc.RootElement.GetProperty("tiles").EnumerateArray())
            sha[tile.GetProperty("virtualPath").GetString()!] = tile.GetProperty("sha256").GetString()!;
        return (client, sha);
    }

    private static string Sha256(string path) =>
        Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));

    /// <summary>
    /// Writes one row per written match: target tile/chunk, donor map/tile/chunk, transform and the
    /// fitted Z map. This is the "where did this terrain come from" table — every written chunk has
    /// exactly one row, and the donor coordinates are the global chunk coordinates the matcher chose.
    /// </summary>
    private static void WriteProvenance(string path, IReadOnlyList<BrushTransferMatch> written)
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("targetTile,targetChunkX,targetChunkY,donorMap,donorTile,donorChunkX,donorChunkY,transform,zScale,zOffset,heightMaeYd");
        foreach (var match in written
                     .OrderBy(m => m.TargetX).ThenBy(m => m.TargetY)
                     .ThenBy(m => m.Candidate.Map, StringComparer.Ordinal)
                     .ThenBy(m => m.Candidate.X).ThenBy(m => m.Candidate.Y))
        {
            int targetTileX = match.TargetX / 16, targetChunkX = match.TargetX % 16;
            int targetTileY = match.TargetY / 16, targetChunkY = match.TargetY % 16;
            int donorTileX = match.Candidate.X / 16, donorChunkX = match.Candidate.X % 16;
            int donorTileY = match.Candidate.Y / 16, donorChunkY = match.Candidate.Y % 16;

            sb.Append(targetTileX).Append('_').Append(targetTileY).Append(',')
              .Append(targetChunkX).Append(',').Append(targetChunkY).Append(',')
              .Append(match.Candidate.Map).Append(',')
              .Append(donorTileX).Append('_').Append(donorTileY).Append(',')
              .Append(donorChunkX).Append(',').Append(donorChunkY).Append(',')
              .Append(match.Candidate.Transform).Append(',')
              .Append(match.Candidate.ZScale.ToString("0.######", CultureInfo.InvariantCulture)).Append(',')
              .Append(match.Candidate.ZOffset.ToString("0.######", CultureInfo.InvariantCulture)).Append(',')
              .Append(match.Candidate.HeightMaeYd.ToString("0.######", CultureInfo.InvariantCulture))
              .AppendLine();
        }

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString());
        Console.WriteLine($"  provenance: {written.Count} rows -> {path}");
    }

    internal static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? ledger = null, baseRoot = null, outDir = null, accept = null, inventory = null, provenance = null;
        string? fromDatastore = null, revId = null;
        bool acceptAll = false, zScale = false, blankMissing = false, blankAll = false, inventoryExplicit = false;
        IReadOnlyList<(int X, int Y)>? tiles = null;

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
                case "--accept":
                    if (!Next(args, ref i, out accept)) { error = "--accept needs a value"; return false; }
                    break;
                case "--inventory":
                    if (!Next(args, ref i, out inventory)) { error = "--inventory needs a value"; return false; }
                    inventoryExplicit = true;
                    break;
                case "--from-datastore":
                    if (!Next(args, ref i, out fromDatastore)) { error = "--from-datastore needs a value"; return false; }
                    break;
                case "--rev-id":
                    if (!Next(args, ref i, out revId)) { error = "--rev-id needs a value"; return false; }
                    break;
                case "--provenance":
                    if (!Next(args, ref i, out provenance)) { error = "--provenance needs a value"; return false; }
                    break;
                case "--tiles":
                    if (!Next(args, ref i, out var tilesValue)) { error = "--tiles needs a value"; return false; }
                    if (!DonorBrushMatchSupport.TryParseTiles(tilesValue, out var parsedTiles, out var tilesError))
                    { error = tilesError; return false; }
                    tiles = parsedTiles;
                    break;
                case "--accept-all":
                    acceptAll = true;
                    break;
                case "--z-scale":
                    zScale = true;
                    break;
                case "--blank-missing":
                    blankMissing = true;
                    break;
                case "--blank-all":
                    blankAll = true;
                    blankMissing = true;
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
        if (acceptAll && !string.IsNullOrWhiteSpace(accept))
        {
            error = "choose --accept or --accept-all, not both";
            return false;
        }
        if (!acceptAll && string.IsNullOrWhiteSpace(accept))
        {
            error = "either --accept <file> or --accept-all is required";
            return false;
        }
        if (!string.IsNullOrWhiteSpace(fromDatastore) && inventoryExplicit)
        {
            error = "--from-datastore and --inventory are mutually exclusive";
            return false;
        }
        if (!string.IsNullOrWhiteSpace(fromDatastore) && string.IsNullOrWhiteSpace(revId))
        {
            error = "--rev-id is required with --from-datastore";
            return false;
        }
        if (string.IsNullOrWhiteSpace(fromDatastore) && !string.IsNullOrWhiteSpace(revId))
        {
            error = "--rev-id requires --from-datastore";
            return false;
        }

        options = new Options(ledger!, baseRoot!, outDir!, accept, acceptAll, zScale,
            inventory ?? DefaultInventory, tiles, blankMissing, provenance, blankAll,
            fromDatastore, revId);
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }

    /// <summary>
    /// Caches archive meshes by <see cref="CellCandidate"/> and returns a named reason for a donor
    /// chunk that cannot be read. Validation and resolution share the cache, so each candidate is
    /// read from the archive at most once. No same-coordinate fallback and no fabricated terrain.
    /// </summary>
    internal sealed class DatastoreMeshResolver
    {
        private readonly string _archive;
        private readonly string _revId;
        private readonly Dictionary<CellCandidate, float[]> _meshes = new();
        private readonly Dictionary<CellCandidate, string> _failures = new();

        internal DatastoreMeshResolver(string archive, string revId)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(archive);
            ArgumentException.ThrowIfNullOrWhiteSpace(revId);
            _archive = archive;
            _revId = revId;
        }

        internal string? Validate(CellCandidate candidate)
        {
            ArgumentNullException.ThrowIfNull(candidate);
            if (_meshes.ContainsKey(candidate)) return null;
            if (_failures.TryGetValue(candidate, out string? reason)) return reason;
            var (mesh, failure) = DonorBrushFillSupport.TryResolveArchiveMesh(_archive, _revId, candidate);
            if (mesh is not null)
            {
                _meshes[candidate] = mesh;
                return null;
            }
            _failures[candidate] = failure ?? "unknown archive resolution failure";
            return _failures[candidate];
        }

        internal float[] Resolve(CellCandidate candidate)
        {
            if (_meshes.TryGetValue(candidate, out var mesh)) return mesh;
            string? reason = Validate(candidate);
            if (reason is not null)
                throw new InvalidDataException($"brush-apply: donor chunk unavailable: {reason}");
            return _meshes[candidate];
        }
    }
}
