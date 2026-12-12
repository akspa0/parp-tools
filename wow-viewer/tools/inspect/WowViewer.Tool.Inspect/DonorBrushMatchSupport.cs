using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-match</c>: transform- and Z-scale-aware corpus sweep. The sweep core is exposed
/// separately so headless tests can drive it with already-loaded WDL summaries (no MPQ required).
/// </summary>
internal static class DonorBrushMatchSupport
{
    private const int T014aBaselineUniqueMain = 17711;
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private const string Usage =
        "inspect brush-match --inventory <donor-inventory.json> --original-root <original_development-dir> " +
        "[--out <dir>] [--sections cell|half|quarter] [--texture-weight <0..1>] " +
        "[--transform <name>] [--max-candidates <n>] [--tiles <tx_ty,...>] " +
        "[--emit-candidates <n>] [--from-datastore <path>]";

    private sealed record Donor(string Map, int X, int Y, string VirtualPath, string Sha256, string Signal,
        short[] OuterHeights);

    private sealed record Options(string Inventory, string OriginalRoot, string Out,
        BrushSectionGranularity Sections, float TextureWeight, DonorDihedralTransform? Transform,
        int? MaxCandidates, string? FromDatastore, IReadOnlyList<(int X, int Y)>? Tiles, int EmitCandidates);

    internal sealed record SweepRow(
        string Target, int ChunkX, int ChunkY, SectionWindow? Section,
        string? DonorMap, string? DonorTile, int? DonorChunkX, int? DonorChunkY, SectionWindow? DonorSection,
        string? Transform, float? ZScale, float? ZOffset, float? HeightMaeYd,
        float? TextureScore, float? RankScore, string Status, short[] TargetAnchors,
        int CandidateCount, int ExactCount, IReadOnlyList<CellCandidate>? Candidates)
    {
        public string SectionKey => Section is null
            ? string.Empty
            : $"{Section.Value.X0}_{Section.Value.Y0}_{Section.Value.Size}";
    }

    internal sealed record SweepSummary(
        int Targets, int Flat, int Ambiguous, int Absent, int Unique, int UniqueExactBaseline, int Conflicts);

    internal sealed record SweepResult(
        IReadOnlyList<SweepRow> Rows, SweepSummary Summary, IReadOnlyDictionary<string, int> Histogram);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out var options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 1;
        }
        try
        {
            if (options!.FromDatastore is not null)
                Console.WriteLine("datastore reader pending Spec 313; using file/MPQ path");

            var (donors, _, client) = LoadInventory(options.Inventory);
            var targets = LoadTargets(options.OriginalRoot);
            if (options.Tiles is not null)
            {
                targets = FilterTargets(targets, options.Tiles, out string? tileError);
                if (tileError is not null)
                {
                    Console.Error.WriteLine(tileError);
                    return 1;
                }
            }
            var matcher = BuildMatcher(donors, client);
            var result = Sweep(targets, matcher, options.Sections, options.TextureWeight,
                options.Transform, options.MaxCandidates, options.EmitCandidates);

            Directory.CreateDirectory(options.Out);
            File.WriteAllBytes(Path.Combine(options.Out, "cell-matches.json"), SerializeLedger(result));
            File.WriteAllBytes(Path.Combine(options.Out, "transform-histogram.json"), SerializeHistogram(result));

            var s = result.Summary;
            Console.WriteLine($"brush-match: targets={s.Targets} unique={s.Unique} flat={s.Flat} " +
                $"ambiguous={s.Ambiguous} absent={s.Absent} uniqueExactBaseline={s.UniqueExactBaseline} " +
                $"conflicts={s.Conflicts} sections={options.Sections}");
            foreach (var (name, count) in result.Histogram.OrderBy(k => k.Key, StringComparer.Ordinal))
                Console.WriteLine($"  {name}: {count}");
            Console.WriteLine($"  t014aBaselineUniqueMain: {T014aBaselineUniqueMain}");
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"brush-match: {e.Message}");
            return 2;
        }
    }

    /// <summary>
    /// Sweeps already-loaded target summaries against an already-built matcher. Every row is
    /// classified from the fitted candidate list after the optional transform filter and cap.
    /// </summary>
    internal static SweepResult Sweep(
        IReadOnlyList<WdlTileSummary> targets,
        WdlCellMatcher matcher,
        BrushSectionGranularity sections,
        float textureWeight,
        DonorDihedralTransform? transformFilter,
        int? maxCandidates,
        int emitCandidates = 0)
    {
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(matcher);

        var rows = new List<SweepRow>();
        int flat = 0, ambiguous = 0, absent = 0, unique = 0, uniqueExactBaseline = 0;
        var histogram = new SortedDictionary<string, int>(StringComparer.Ordinal);
        foreach (string name in Enum.GetNames<DonorDihedralTransform>())
            histogram[name.ToLowerInvariant()] = 0;

        void AddRow(WdlTileSummary tile, SectionWindow window, short[] anchors,
            IReadOnlyList<CellCandidate> candidates, int candidateCount, SectionWindow? section)
        {
            // The T014a exact search is authoritative for whole cells: an exact 5-height match is
            // unique provenance even when the scale/offset-invariant shape bucket also contains
            // affine-equivalent donors. Without this, the extended sweep would withhold thousands
            // of exact matches as "ambiguous" and regress the baseline (S2). Sub-cell sections have
            // no exact-cell counterpart, so they keep the candidate-only path.
            CellHit? exact = null;
            int exactCount = 0;
            if (section is null)
            {
                exact = matcher.Find(tile, window.X0, window.Y0, 1, out exactCount);
                if (exact is not null)
                {
                    uniqueExactBaseline++;
                    candidates = new[]
                    {
                        new CellCandidate(exact.Map, exact.X, exact.Y, exact.Transform, 0f, 1f, 0f)
                    };
                    candidateCount = 1;
                }
            }

            if (transformFilter is not null)
                candidates = candidates.Where(c => c.Transform == transformFilter.Value).ToArray();
            if (maxCandidates is not null && candidates.Count > maxCandidates.Value)
                candidates = candidates.Take(maxCandidates.Value).ToArray();

            string status = candidateCount < 0 ? "flat"
                : candidates.Count == 0 ? "absent"
                : candidates.Count > 1 ? "ambiguous" : "unique";
            var winner = status == "unique" ? candidates[0] : null;

            // MCLY/MCAL decoding is a later slice; empty lists yield no texture evidence (null).
            float? textureScore = DonorTextureSignal.Score(Array.Empty<int>(), Array.Empty<int>(),
                Array.Empty<int>(), Array.Empty<int>());
            float? rankScore = winner is null
                ? null
                : DonorTextureSignal.Combine(winner.HeightMaeYd, DonorBrushMatcher.DefaultMaxMaeYd,
                    textureScore, textureWeight);

            // Top-N candidates for the grouper's neighbour-agreement disambiguation. Ranked by the
            // same score the winner uses, then by the deterministic tie-breakers.
            IReadOnlyList<CellCandidate>? emitted = null;
            if (emitCandidates > 0 && candidates.Count > 0)
            {
                emitted = candidates
                    .OrderByDescending(c => DonorTextureSignal.Combine(
                        c.HeightMaeYd, DonorBrushMatcher.DefaultMaxMaeYd, textureScore, textureWeight))
                    .ThenBy(c => c.HeightMaeYd)
                    .ThenBy(c => c.Map, StringComparer.Ordinal)
                    .ThenBy(c => c.X)
                    .ThenBy(c => c.Y)
                    .ThenBy(c => c.Transform)
                    .Take(emitCandidates)
                    .ToArray();
            }

            rows.Add(new SweepRow(
                $"{tile.TileX}_{tile.TileY}", window.X0, window.Y0, section,
                winner?.Map, winner is null ? null : $"{winner.X / 16}_{winner.Y / 16}",
                winner?.X % 16, winner?.Y % 16, winner is null ? null : section,
                winner?.Transform.ToString().ToLowerInvariant(), winner?.ZScale, winner?.ZOffset,
                winner?.HeightMaeYd, textureScore, rankScore, status, anchors, candidateCount, exactCount,
                emitted));

            switch (status)
            {
                case "flat": flat++; break;
                case "absent": absent++; break;
                case "ambiguous": ambiguous++; break;
                default:
                    unique++;
                    histogram[winner!.Transform.ToString().ToLowerInvariant()]++;
                    break;
            }
        }

        foreach (var tile in targets.OrderBy(t => t.TileY).ThenBy(t => t.TileX))
        {
            if (sections == BrushSectionGranularity.Cell)
            {
                // Whole-cell lane: the T014a baseline and the extended candidate search both read
                // the same five cell anchors (4 corners + inner center), so call the matcher directly.
                for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++)
                {
                    short[] anchors =
                    [
                        tile.GetOuterHeight(x, y), tile.GetOuterHeight(x + 1, y),
                        tile.GetOuterHeight(x, y + 1), tile.GetOuterHeight(x + 1, y + 1),
                        tile.GetInnerHeight(x, y),
                    ];
                    var candidates = matcher.FindScaledCandidates(
                        tile, x, y, DonorBrushMatcher.DefaultMaxMaeYd, out int candidateCount);
                    AddRow(tile, new SectionWindow(x, y, 16), anchors, candidates, candidateCount, null);
                }
            }
            else
            {
                // Sub-cell lane: section windows read their own same-parity anchors and project
                // into the same matcher via DonorSectionMatcher.MatchSection.
                foreach (var window in DonorSectionMatcher.Enumerate(sections))
                {
                    var (anchors, _) = DonorSectionMatcher.ReadSection(tile, window);
                    var candidates = DonorSectionMatcher.MatchSection(
                        matcher, tile, window, DonorBrushMatcher.DefaultMaxMaeYd, out int candidateCount);
                    AddRow(tile, window, anchors, candidates, candidateCount, window);
                }
            }
        }

        var ordered = rows
            .OrderBy(r => r.Target, StringComparer.Ordinal)
            .ThenBy(r => r.ChunkY)
            .ThenBy(r => r.ChunkX)
            .ThenBy(r => r.SectionKey, StringComparer.Ordinal)
            .ThenBy(r => r.Transform ?? string.Empty, StringComparer.Ordinal)
            .ToArray();
        // Edge-continuity conflict detection belongs to brush grouping (T015), not this sweep.
        var summary = new SweepSummary(targets.Count, flat, ambiguous, absent, unique, uniqueExactBaseline, 0);
        return new SweepResult(ordered, summary, histogram);
    }

    internal static byte[] SerializeLedger(SweepResult result)
    {
        var rows = result.Rows.Select(r => new
        {
            target = r.Target,
            chunkX = r.ChunkX,
            chunkY = r.ChunkY,
            section = Window(r.Section),
            donorMap = r.DonorMap,
            donorTile = r.DonorTile,
            donorChunkX = r.DonorChunkX,
            donorChunkY = r.DonorChunkY,
            donorSection = Window(r.DonorSection),
            transform = r.Transform,
            zScale = r.ZScale,
            zOffset = r.ZOffset,
            heightMaeYd = r.HeightMaeYd,
            textureScore = r.TextureScore,
            rankScore = r.RankScore,
            status = r.Status,
            evidence = new
            {
                targetAnchors = r.TargetAnchors,
                residual = r.HeightMaeYd,
                candidateCount = r.CandidateCount,
                exactCount = r.ExactCount,
            },
            candidates = r.Candidates is null ? null : r.Candidates.Select(c => new
            {
                map = c.Map,
                x = c.X,
                y = c.Y,
                transform = c.Transform.ToString().ToLowerInvariant(),
                heightMaeYd = c.HeightMaeYd,
                zScale = c.ZScale,
                zOffset = c.ZOffset,
            }).ToArray(),
        }).ToArray();
        var s = result.Summary;
        return JsonSerializer.SerializeToUtf8Bytes(new
        {
            summary = new
            {
                targets = s.Targets, flat = s.Flat, ambiguous = s.Ambiguous, absent = s.Absent,
                unique = s.Unique, uniqueExactBaseline = s.UniqueExactBaseline, conflicts = s.Conflicts,
            },
            rows,
        }, Json);
    }

    internal static byte[] SerializeHistogram(SweepResult result)
    {
        var s = result.Summary;
        return JsonSerializer.SerializeToUtf8Bytes(new
        {
            t014aBaselineUniqueMain = T014aBaselineUniqueMain,
            uniqueByTransform = result.Histogram,
            totals = new
            {
                targets = s.Targets, unique = s.Unique, flat = s.Flat, ambiguous = s.Ambiguous,
                absent = s.Absent, uniqueExactBaseline = s.UniqueExactBaseline, conflicts = s.Conflicts,
            },
        }, Json);
    }

    private static object? Window(SectionWindow? w) => w is null
        ? null
        : new { x0 = w.Value.X0, y0 = w.Value.Y0, size = w.Value.Size };

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? inventory = null, originalRoot = null, outDir = null, fromDatastore = null, transformName = null;
        var sections = BrushSectionGranularity.Cell;
        float textureWeight = 0.25f;
        int? maxCandidates = null;
        DonorDihedralTransform? transform = null;
        IReadOnlyList<(int X, int Y)>? tiles = null;
        int emitCandidates = 0;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--inventory":
                    if (!Next(args, ref i, out inventory)) { error = "--inventory needs a value"; return false; }
                    break;
                case "--original-root":
                    if (!Next(args, ref i, out originalRoot)) { error = "--original-root needs a value"; return false; }
                    break;
                case "--out":
                    if (!Next(args, ref i, out outDir)) { error = "--out needs a value"; return false; }
                    break;
                case "--sections":
                    if (!Next(args, ref i, out var s) || !TryParseSections(s, out sections))
                    { error = "--sections must be cell|half|quarter"; return false; }
                    break;
                case "--texture-weight":
                    if (!Next(args, ref i, out var tw) ||
                        !float.TryParse(tw, NumberStyles.Float, CultureInfo.InvariantCulture, out textureWeight) ||
                        textureWeight is < 0f or > 1f)
                    { error = "--texture-weight must be in [0,1]"; return false; }
                    break;
                case "--transform":
                    if (!Next(args, ref i, out transformName) ||
                        !DonorHeight257Sampler.TryParseTransform(transformName, out var parsed))
                    { error = "--transform must name a D4 transform"; return false; }
                    transform = parsed;
                    break;
                case "--max-candidates":
                    if (!Next(args, ref i, out var mc) ||
                        !int.TryParse(mc, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n <= 0)
                    { error = "--max-candidates must be a positive integer"; return false; }
                    maxCandidates = n;
                    break;
                case "--tiles":
                    if (!Next(args, ref i, out var tilesValue))
                    { error = "--tiles needs a value"; return false; }
                    if (!TryParseTiles(tilesValue, out var parsedTiles, out var tilesError))
                    { error = tilesError; return false; }
                    tiles = parsedTiles;
                    break;
                case "--emit-candidates":
                    if (!Next(args, ref i, out var ec) ||
                        !int.TryParse(ec, NumberStyles.Integer, CultureInfo.InvariantCulture, out emitCandidates) ||
                        emitCandidates < 0)
                    { error = "--emit-candidates must be a non-negative integer"; return false; }
                    break;
                case "--from-datastore":
                    if (!Next(args, ref i, out fromDatastore)) { error = "--from-datastore needs a value"; return false; }
                    break;
                default:
                    error = $"Unknown option '{args[i]}'";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(inventory) || string.IsNullOrWhiteSpace(originalRoot))
        {
            error = "--inventory and --original-root are required";
            return false;
        }
        options = new Options(inventory!, originalRoot!,
            outDir ?? "wow-viewer/output/exports/donor-brush-matcher",
            sections, textureWeight, transform, maxCandidates, fromDatastore, tiles, emitCandidates);
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }

    private static bool TryParseSections(string? name, out BrushSectionGranularity sections)
    {
        switch (name?.ToLowerInvariant())
        {
            case "cell": sections = BrushSectionGranularity.Cell; return true;
            case "half": sections = BrushSectionGranularity.Half; return true;
            case "quarter": sections = BrushSectionGranularity.Quarter; return true;
            default: sections = BrushSectionGranularity.Cell; return false;
        }
    }

    /// <summary>
    /// Parses a comma-separated <c><x>_<y></c> tile list. Coordinates must be 0..63.
    /// </summary>
    internal static bool TryParseTiles(string? value, out IReadOnlyList<(int X, int Y)> tiles, out string? error)
    {
        tiles = Array.Empty<(int, int)>();
        error = null;
        if (string.IsNullOrWhiteSpace(value))
        {
            error = "--tiles needs a value";
            return false;
        }

        var parsed = new List<(int X, int Y)>();
        foreach (string part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] bits = part.Split('_');
            if (bits.Length != 2 ||
                !int.TryParse(bits[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) ||
                !int.TryParse(bits[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int y) ||
                x is < 0 or > 63 || y is < 0 or > 63)
            {
                error = $"invalid tile '{part}' (expected <x>_<y> with 0..63)";
                return false;
            }
            parsed.Add((x, y));
        }

        if (parsed.Count == 0)
        {
            error = "--tiles needs at least one tile";
            return false;
        }

        tiles = parsed;
        return true;
    }

    /// <summary>
    /// Restricts the target list to the named tiles. A named tile absent from the loaded WDL is a
    /// usage error: the operator asked for a tile the corpus does not contain.
    /// </summary>
    internal static IReadOnlyList<WdlTileSummary> FilterTargets(
        IReadOnlyList<WdlTileSummary> targets, IReadOnlyList<(int X, int Y)> tiles, out string? error)
    {
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(tiles);
        error = null;
        var wanted = new HashSet<(int X, int Y)>(tiles);
        var present = new HashSet<(int X, int Y)>(targets.Select(t => (t.TileX, t.TileY)));
        var missing = tiles.Where(t => !present.Contains(t)).ToArray();
        if (missing.Length > 0)
        {
            error = $"unknown tile(s): {string.Join(",", missing.Select(t => $"{t.X}_{t.Y}"))}";
            return Array.Empty<WdlTileSummary>();
        }
        return targets.Where(t => wanted.Contains((t.TileX, t.TileY))).ToArray();
    }

    private static (Donor[] Donors, string Build, string Client) LoadInventory(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var metadata = doc.RootElement.GetProperty("metadata");
        var raw = doc.RootElement.GetProperty("tiles");
        string fingerprint = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(raw.GetRawText())));
        var donors = raw.Deserialize<Donor[]>(Json)!;
        if (fingerprint != metadata.GetProperty("fingerprint").GetString() || donors.Length == 0 ||
            metadata.GetProperty("failures").GetArrayLength() != 0 ||
            new[] { "found", "indexed", "derived" }.Any(k => metadata.GetProperty(k).GetInt32() != donors.Length) ||
            donors.Any(d => d.Signal != "adt" || d.OuterHeights.Length != 289 ||
                !string.Equals(d.VirtualPath, $@"World\Maps\{d.Map}\{d.Map}_{d.X}_{d.Y}.adt",
                    StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("A complete fingerprinted ADT-derived inventory is required.");
        return (donors, metadata.GetProperty("build").GetString()!, metadata.GetProperty("root").GetString()!);
    }

    private static IReadOnlyList<WdlTileSummary> LoadTargets(string originalRoot)
    {
        if (!string.Equals(new DirectoryInfo(originalRoot).Name, "original_development", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("The source must be the original_development directory.");
        string source = Path.GetFullPath(Path.Combine(originalRoot, "World", "Maps", "development", "development.wdl"));
        byte[] bytes = File.ReadAllBytes(source);
        var targets = WdlSummaryReader.Read(new MemoryStream(bytes), source).Tiles;
        if (targets.Count == 0) throw new InvalidDataException("Empty original WDL.");
        return targets;
    }

    private static WdlCellMatcher BuildMatcher(Donor[] donors, string client)
    {
        using var catalog = new MpqArchiveCatalog();
        catalog.LoadArchives([client]);
        var matcher = new WdlCellMatcher();
        int indexed = 0;
        foreach (var group in donors.GroupBy(d => d.Map, StringComparer.OrdinalIgnoreCase))
        {
            string path = $@"World\Maps\{group.Key}\{group.Key}.wdl";
            byte[]? wdl = catalog.ReadFile(path);
            if (wdl is { Length: > 0 })
            {
                var summary = WdlSummaryReader.Read(new MemoryStream(wdl), path);
                foreach (var d in group)
                {
                    if (!summary.TryGetTile(d.X, d.Y, out var tile) || tile is null) continue;
                    matcher.Add(group.Key, tile);
                    indexed++;
                }
            }
        }
        if (indexed != donors.Length)
            throw new InvalidDataException($"Incomplete native WDL coverage: {indexed}/{donors.Length}.");
        return matcher;
    }
}
