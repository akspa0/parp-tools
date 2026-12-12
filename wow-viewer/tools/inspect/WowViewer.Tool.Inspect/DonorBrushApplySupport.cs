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
/// </summary>
internal static class DonorBrushApplySupport
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private const string DefaultInventory = "wow-viewer/output/donor-corpus-301-8303-adt/inventory.json";
    private const string ReportName = "brush-apply-report.json";
    private const string Usage =
        "inspect brush-apply --ledger <cell-matches-grouped.json> --base <development-adt-dir> " +
        "--out <output-dir> (--accept <review-file.json> | --accept-all) [--z-scale] " +
        "[--inventory <donor-inventory.json>]";

    internal sealed record Options(
        string Ledger, string Base, string Out, string? Accept, bool AcceptAll, bool ZScale, string Inventory);

    internal sealed record LedgerRow(
        string Target, int ChunkX, int ChunkY,
        string? DonorMap, string? DonorTile, int? DonorChunkX, int? DonorChunkY,
        DonorDihedralTransform? Transform, float? ZScale, float? ZOffset,
        string Status, string? BrushId, IReadOnlyList<CellCandidate>? Candidates);

    internal sealed record AcceptSelection(
        bool AcceptAll, IReadOnlySet<string> AcceptedBrushes, IReadOnlySet<int> AcceptedRows);

    internal sealed record ValidateGate(bool Ok, int Files, int Passed, int Failed, string? FailingFile);

    internal sealed record McvtGate(
        bool Ok, int Files, int NonFinite, int InnerZero, int NewInnerZero, string? FailingFile);

    internal sealed record DeterminismGate(bool Ok, int Files, int Identical, string? FailingFile);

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
            var selection = options.AcceptAll
                ? new AcceptSelection(true, new HashSet<string>(StringComparer.Ordinal), new HashSet<int>())
                : ParseAcceptFile(options.Accept!);
            if (options.AcceptAll)
                Console.WriteLine("brush-apply: --accept-all is proof-only; every brush is accepted.");

            var tiles = LoadTiles(options.Base, rows);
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
            return 2;
        }
    }

    /// <summary>
    /// Testable core: builds the accepted matches, writes them, runs the gates and emits the report.
    /// Returns 0 when every gate passes, 1 on a gate failure.
    /// </summary>
    internal static int Execute(
        Options options,
        IReadOnlyList<LedgerRow> rows,
        AcceptSelection selection,
        IReadOnlyList<WdlTileSummary> tiles,
        Func<CellCandidate, float[]> resolve)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(selection);
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(resolve);

        var matches = BuildMatches(rows, selection, options.ZScale, out int unresolved);
        var (written, skipped, conflicts) = DonorBrushTransfer.Apply(
            options.Base, tiles, matches, resolve, options.Out);

        var validate = RunValidateGate(options.Out);
        var mcvt = RunMcvtGate(options.Out, options.Base);
        var determinism = RunDeterminismGate(options, tiles, matches, resolve);
        bool ok = validate.Ok && mcvt.Ok && determinism.Ok;

        WriteReport(options, rows, selection, tiles, matches.Count, unresolved, written, skipped, conflicts,
            validate, mcvt, determinism, ok);

        Console.WriteLine($"brush-apply: tiles={tiles.Count} matches={matches.Count} written={written} " +
            $"skipped={skipped} conflicts={conflicts} unresolved={unresolved}");
        Console.WriteLine($"  validate: files={validate.Files} passed={validate.Passed} " +
            $"failed={validate.Failed} ok={validate.Ok}");
        Console.WriteLine($"  mcvt: files={mcvt.Files} nonFinite={mcvt.NonFinite} " +
            $"innerZero={mcvt.InnerZero} newInnerZero={mcvt.NewInnerZero} ok={mcvt.Ok}");
        Console.WriteLine($"  determinism: files={determinism.Files} identical={determinism.Identical} " +
            $"ok={determinism.Ok}");

        if (!ok)
        {
            string? failing = validate.FailingFile ?? mcvt.FailingFile ?? determinism.FailingFile;
            Console.Error.WriteLine($"brush-apply: gate failure{(failing is null ? string.Empty : $" at {failing}")}");
        }

        return ok ? 0 : 1;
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
        if (selection.AcceptAll) return row.BrushId is not null;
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

    private static ValidateGate RunValidateGate(string outDir)
    {
        var report = AdtValidateSupport.Validate(outDir);
        string? failing = report.Results.FirstOrDefault(static r => !r.Ok)?.File;
        bool ok = report.Failed == 0 && report.Files > 0;
        return new ValidateGate(ok, report.Files, report.Passed, report.Failed, failing);
    }

    private static McvtGate RunMcvtGate(string outDir, string baseDir)
    {
        var files = Directory.EnumerateFiles(outDir, "*.adt", SearchOption.TopDirectoryOnly)
            .OrderBy(static f => f, StringComparer.Ordinal).ToArray();
        int nonFinite = 0, innerZero = 0, newInnerZero = 0;
        string? failing = null;
        foreach (string file in files)
        {
            var result = AdtMcvtDumpSupport.AnalyzeFile(file);
            nonFinite += result.NonFinite;
            innerZero += result.InnerZero;

            // The base development ADTs already contain legitimate flat-inner chunks (all 64 inner
            // relative heights zero). Only chunks that were NOT inner-zero in the base and became
            // inner-zero in the output are the spike-fix defect signature. Comparing against the
            // base keeps the gate strict without flagging pre-existing terrain.
            string baseFile = Path.Combine(baseDir, Path.GetFileName(file));
            var baseSet = File.Exists(baseFile)
                ? new HashSet<int>(AdtMcvtDumpSupport.AnalyzeFile(baseFile).InnerZeroChunks)
                : new HashSet<int>();
            int added = result.InnerZeroChunks.Count(i => !baseSet.Contains(i));
            newInnerZero += added;

            if ((result.NonFinite > 0 || added > 0) && failing is null)
                failing = Path.GetFileName(file);
        }
        bool ok = files.Length > 0 && nonFinite == 0 && newInnerZero == 0;
        return new McvtGate(ok, files.Length, nonFinite, innerZero, newInnerZero, failing);
    }

    private static DeterminismGate RunDeterminismGate(
        Options options, IReadOnlyList<WdlTileSummary> tiles,
        IReadOnlyList<BrushTransferMatch> matches, Func<CellCandidate, float[]> resolve)
    {
        string temp = Path.Combine(options.Out, "_determinism");
        try
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, recursive: true);
            DonorBrushTransfer.Apply(options.Base, tiles, matches, resolve, temp);

            var expected = Directory.EnumerateFiles(options.Out, "*", SearchOption.TopDirectoryOnly)
                .Where(f => !string.Equals(Path.GetFileName(f), ReportName, StringComparison.OrdinalIgnoreCase))
                .OrderBy(static f => f, StringComparer.Ordinal).ToArray();
            int identical = 0;
            string? failing = null;
            foreach (string file in expected)
            {
                string name = Path.GetFileName(file);
                string other = Path.Combine(temp, name);
                if (!File.Exists(other)) { failing ??= name; continue; }
                if (Sha256(file) == Sha256(other)) identical++;
                else failing ??= name;
            }
            foreach (string extra in Directory.EnumerateFiles(temp, "*", SearchOption.TopDirectoryOnly))
                if (!File.Exists(Path.Combine(options.Out, Path.GetFileName(extra))))
                    failing ??= Path.GetFileName(extra);

            bool ok = failing is null && expected.Length > 0 && identical == expected.Length;
            return new DeterminismGate(ok, expected.Length, identical, failing);
        }
        finally
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, recursive: true);
        }
    }

    private static void WriteReport(
        Options options, IReadOnlyList<LedgerRow> rows, AcceptSelection selection,
        IReadOnlyList<WdlTileSummary> tiles, int matches, int unresolved, int written, int skipped,
        int conflicts, ValidateGate validate, McvtGate mcvt, DeterminismGate determinism, bool ok)
    {
        var payload = new
        {
            ledger = options.Ledger,
            baseRoot = options.Base,
            outRoot = options.Out,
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

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? ledger = null, baseRoot = null, outDir = null, accept = null, inventory = null;
        bool acceptAll = false, zScale = false;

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
                    break;
                case "--accept-all":
                    acceptAll = true;
                    break;
                case "--z-scale":
                    zScale = true;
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

        options = new Options(ledger!, baseRoot!, outDir!, accept, acceptAll, zScale,
            inventory ?? DefaultInventory);
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }
}
