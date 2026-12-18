using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Whole-tile / multi-tile swath reconstruction. Donor priority is
/// <c>original_development</c> (the map's own past) first, then 0.5.3, then 3.0.1. Each blank
/// development tile is matched to a donor tile by its centred WDL shape (<c>--signal wdl</c>) or
/// by its development minimap (<c>--signal minimap</c>, needed when the WDL is flat). Adjacent
/// target tiles that resolve to the same donor translation are grouped into a swath and pasted
/// together with one Z offset, so the result is a contiguous donor region rather than scattered
/// chunk patches. Tiles that still carry real development terrain are preserved byte-for-byte.
/// </summary>
internal static class DevelopmentSwathReconstructSupport
{
    private const int VectorLength = WdlTileSummary.OuterHeightCount + WdlTileSummary.InnerHeightCount;
    private const float FlatEpsilon = 0.5f;
    private const float HasDataSpanYd = 1f;
    private const float PriorityMargin = 1.05f;
    private const int MinimapGrid = 16;

    private const string OriginalSource = "original_development";
    private const string DefaultRevs = "01M9Q6PN7KG4SZ52Q2EQY2XEXE,01M9QRGXMW9T126DWCSXC910ZB,01M9RAY7X5AE9RRR8CTEP8HMWA";

    private const string Usage =
        "development-swath-reconstruct --archive <root> --original-root <original_development> " +
        "--dev-wdl <development.wdl> --base <base map dir> --out <out dir> " +
        "[--signal wdl|minimap] [--minimap-dir <dir>] [--revs <rev1,rev2>] [--tiles x_y,...] " +
        "[--provenance <csv>] [--max-mae <float>] [--swath-min <n>] [--no-preserve-base]";

    private static readonly Dictionary<string, string> RevLabels = new(StringComparer.Ordinal)
    {
        ["01M9Q6PN7KG4SZ52Q2EQY2XEXE"] = "0_5_3_3368",
        ["01M9QB94A5KQXXBPPZTKZ3Q5M1"] = "2_0_0_5610",
        ["01M9QRGXMW9T126DWCSXC910ZB"] = "3_0_1_8303",
        ["01M9RAY7X5AE9RRR8CTEP8HMWA"] = "3_0_1_8334",
    };

    internal sealed record Options(
        string Archive,
        string OriginalRoot,
        IReadOnlyList<string> Revs,
        string DevWdl,
        string Base,
        string Out,
        IReadOnlyList<(int X, int Y)>? Tiles,
        string Provenance,
        float? MaxMae,
        int SwathMin,
        bool PreserveBase,
        string Signal,
        string MinimapDir,
        bool OriginalOnly);

    internal sealed record DonorTile(
        string Source, string RevId, string Map, int X, int Y,
        float[]? Centered, float Mean, string? LooseRoot, float[]? Minimap);

    internal sealed record Match(
        int TargetX, int TargetY, DonorTile Donor, float Mae, int Dx, int Dy);

    internal sealed record Swath(
        int Id, string Source, int Dx, int Dy, IReadOnlyList<Match> Members);

    internal sealed record Row(
        int TargetX, int TargetY, string Action, string Source, string DonorTile,
        int Dx, int Dy, float Mae, float ZOffset, int SwathId, int SwathSize,
        bool Ok, int Bytes, string? Error);

    public static int Run(string[] args)
    {
        (Options? options, string? error) = ParseArguments(args);
        if (options is null)
        {
            Console.Error.WriteLine(error ?? Usage);
            return 2;
        }

        var watch = Stopwatch.StartNew();
        try
        {
            WdlSummary dev = WdlSummaryReader.Read(options.DevWdl);
            List<DonorTile> donors = options.Signal == "minimap"
                ? BuildMinimapDonorIndex(options, out int flatSkipped)
                : BuildWdlDonorIndex(options, dev, out flatSkipped);
            if (donors.Count == 0)
                throw new InvalidDataException("no donor tiles in the selected sources");

            List<(int X, int Y)> targets = ResolveTargets(dev, options.Tiles);
            Directory.CreateDirectory(options.Out);
            CopyBaseFiles(options, options.Out);

            var matches = new List<Match>(targets.Count);
            var rows = new List<Row>();
            foreach ((int tx, int ty) in targets)
            {
                string basePath = Path.Combine(options.Base, $"development_{tx}_{ty}.adt");
                string output = Path.Combine(options.Out, $"development_{tx}_{ty}.adt");
                float baseSpan = File.Exists(basePath) ? BaseSpan(basePath) : 0f;
                if (options.PreserveBase && baseSpan >= HasDataSpanYd && File.Exists(basePath))
                {
                    File.Copy(basePath, output, overwrite: true);
                    BakeMccv(options, tx, ty, output);
                    rows.Add(new Row(tx, ty, "preserved", "development-base (LK)", "", 0, 0, 0f, 0f, -1, 0,
                        true, checked((int)new FileInfo(output).Length), null));
                    continue;
                }

                Match? match = options.Signal == "minimap"
                    ? MatchTileByMinimap(options, tx, ty, donors)
                    : MatchTileByWdl(dev, tx, ty, donors, options.MaxMae);
                if (match is null)
                {
                    // Keep the base tile (blank) and bake MCCV so the map is complete and coloured.
                    if (File.Exists(basePath)) File.Copy(basePath, output, overwrite: true);
                    BakeMccv(options, tx, ty, output);
                    rows.Add(new Row(tx, ty, "unmatched", "", "", 0, 0, float.NaN, 0f, -1, 0,
                        File.Exists(output), File.Exists(output) ? checked((int)new FileInfo(output).Length) : 0,
                        "no donor within gate"));
                    continue;
                }
                matches.Add(match);
            }

            List<Swath> swaths = GroupSwaths(matches, options.SwathMin);
            int swathId = 0;
            foreach (Swath swath in swaths)
            {
                float zOffset = SwathZOffset(dev, swath);
                foreach (Match m in swath.Members)
                {
                    string output = Path.Combine(options.Out, $"development_{m.TargetX}_{m.TargetY}.adt");
                    (bool ok, int bytes, string? pasteError) = Paste(options, m, zOffset, output);
                    rows.Add(new Row(m.TargetX, m.TargetY, "swath-paste", m.Donor.Source,
                        $"{m.Donor.X}_{m.Donor.Y}", m.Dx, m.Dy, m.Mae, zOffset, swathId,
                        swath.Members.Count, ok, bytes, pasteError));
                }
                swathId++;
            }

            WriteProvenance(options.Provenance, rows);
            watch.Stop();
            Console.WriteLine(JsonSerializer.Serialize(BuildSummary(options, rows, swaths, flatSkipped, watch.ElapsedMilliseconds)));
            return rows.All(static r => r.Ok) ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-swath-reconstruct: {e.Message}");
            return 2;
        }
    }

    internal static (Options? Options, string? Error) ParseArguments(string[] args)
    {
        string? archive = null, originalRoot = null, revs = null, devWdl = null, baseDir = null;
        string? outDir = null, tiles = null, provenance = null, maxMae = null, swathMin = null;
        string? signal = null, minimapDir = null;
        bool preserve = true, originalOnly = false;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--archive": archive = Next(args, ref i); break;
                case "--original-root": originalRoot = Next(args, ref i); break;
                case "--revs": revs = Next(args, ref i); break;
                case "--dev-wdl": devWdl = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--tiles": tiles = Next(args, ref i); break;
                case "--provenance": provenance = Next(args, ref i); break;
                case "--max-mae": maxMae = Next(args, ref i); break;
                case "--swath-min": swathMin = Next(args, ref i); break;
                case "--signal": signal = Next(args, ref i); break;
                case "--minimap-dir": minimapDir = Next(args, ref i); break;
                case "--no-preserve-base": preserve = false; break;
                case "--original-only": originalOnly = true; break;
                default: return (null, $"development-swath-reconstruct: unknown option {args[i]}");
            }
        }

        if (string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(originalRoot) ||
            string.IsNullOrWhiteSpace(devWdl) || string.IsNullOrWhiteSpace(baseDir) ||
            string.IsNullOrWhiteSpace(outDir))
            return (null, Usage);

        string sig = string.IsNullOrWhiteSpace(signal) ? "wdl" : signal!.Trim().ToLowerInvariant();
        if (sig is not ("wdl" or "minimap"))
            return (null, "development-swath-reconstruct: --signal must be wdl or minimap");

        IReadOnlyList<(int X, int Y)>? tileList = null;
        if (!string.IsNullOrWhiteSpace(tiles))
        {
            var parsed = new List<(int, int)>();
            foreach (string token in tiles!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!TryParseTile(token, out int x, out int y))
                    return (null, "development-swath-reconstruct: --tiles entries must be x_y");
                parsed.Add((x, y));
            }
            if (parsed.Count == 0)
                return (null, "development-swath-reconstruct: --tiles must list at least one tile");
            tileList = parsed;
        }

        float? max = null;
        if (!string.IsNullOrWhiteSpace(maxMae))
        {
            if (!float.TryParse(maxMae, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || value < 0)
                return (null, "development-swath-reconstruct: --max-mae must be a non-negative number");
            max = value;
        }

        int min = 1;
        if (!string.IsNullOrWhiteSpace(swathMin) &&
            (!int.TryParse(swathMin, NumberStyles.Integer, CultureInfo.InvariantCulture, out min) || min < 1))
            return (null, "development-swath-reconstruct: --swath-min must be a positive integer");

        string prov = string.IsNullOrWhiteSpace(provenance) ? Path.Combine(outDir!, "provenance.csv") : provenance!;
        var revList = string.IsNullOrWhiteSpace(revs)
            ? DefaultRevs.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList()
            : revs!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        if (revList.Count == 0)
            return (null, "development-swath-reconstruct: --revs must list at least one revision");
        string minimap = string.IsNullOrWhiteSpace(minimapDir)
            ? Path.Combine(originalRoot!, "World", "Textures", "Minimap")
            : minimapDir!;
        if (originalOnly) revList.Clear();
        return (new Options(archive!, originalRoot!, revList, devWdl!, baseDir!, outDir!, tileList, prov,
            max, min, preserve, sig, minimap, originalOnly), null);
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;

    private static bool TryParseTile(string? text, out int x, out int y)
    {
        x = 0; y = 0;
        if (string.IsNullOrWhiteSpace(text)) return false;
        string[] parts = text.Split('_');
        return parts.Length == 2 && int.TryParse(parts[0], out x) && int.TryParse(parts[1], out y);
    }

    /// <summary>
    /// WDL donor index in priority order: <c>original_development</c> first, then the archive
    /// revisions (0.5.3, 3.0.1). A donor is a tile with a real ADT and a non-flat WDL.
    /// </summary>
    internal static List<DonorTile> BuildWdlDonorIndex(Options options, WdlSummary dev, out int flatSkipped)
    {
        var donors = new List<DonorTile>();
        flatSkipped = 0;

        string originalMap = Path.Combine(options.OriginalRoot, "World", "Maps", "development");
        if (Directory.Exists(originalMap))
        {
            foreach (WdlTileSummary tile in dev.Tiles.OrderBy(t => t.TileY).ThenBy(t => t.TileX))
            {
                string adt = Path.Combine(originalMap, $"development_{tile.TileX}_{tile.TileY}.adt");
                if (!File.Exists(adt) || new FileInfo(adt).Length == 0) continue;
                if (BaseSpan(adt) < HasDataSpanYd) continue;
                float[] centered = Center(tile, out float mean);
                if (IsFlat(centered)) { flatSkipped++; continue; }
                donors.Add(new DonorTile(OriginalSource, OriginalSource, "development",
                    tile.TileX, tile.TileY, centered, mean, adt, null));
            }
        }

        foreach (string rev in options.Revs)
        {
            string signalsRoot = Path.Combine(options.Archive, "revisions", rev, "signals");
            if (!Directory.Exists(signalsRoot))
                throw new DirectoryNotFoundException($"development-swath-reconstruct: no signals for revision {rev}");
            string build = RevLabels.TryGetValue(rev, out string? label) ? label : rev;
            foreach (string mapDir in Directory.EnumerateDirectories(signalsRoot).OrderBy(Path.GetFileName, StringComparer.Ordinal))
            {
                string map = Path.GetFileName(mapDir);
                string chunkRoot = Path.Combine(mapDir, "wdl_outer_17", "c");
                if (!Directory.Exists(chunkRoot)) continue;
                var coords = new HashSet<(int X, int Y)>();
                foreach (string file in Directory.EnumerateFiles(chunkRoot, "*", SearchOption.AllDirectories))
                {
                    string relative = Path.GetRelativePath(chunkRoot, file).Replace('\\', '/');
                    string[] parts = relative.Split('/');
                    if (parts.Length < 3 || !int.TryParse(parts[0], out int y) || !int.TryParse(parts[1], out int x))
                        continue;
                    coords.Add((x, y));
                }
                foreach ((int x, int y) in coords.OrderBy(c => c.Y).ThenBy(c => c.X))
                {
                    var outer = DonorArchiveReader.ReadSignal(options.Archive, rev, map, "wdl_outer_17", x, y) as float[];
                    var inner = DonorArchiveReader.ReadSignal(options.Archive, rev, map, "wdl_inner_16", x, y) as float[];
                    if (outer is null || inner is null ||
                        outer.Length != WdlTileSummary.OuterHeightCount ||
                        inner.Length != WdlTileSummary.InnerHeightCount)
                        continue;
                    if (!HasTextureData(options.Archive, rev, map, x, y)) { flatSkipped++; continue; }
                    float[] centered = Center(outer, inner, out float mean);
                    if (IsFlat(centered)) { flatSkipped++; continue; }
                    donors.Add(new DonorTile(build, rev, map, x, y, centered, mean, null, null));
                }
            }
        }
        return donors;
    }

    /// <summary>
    /// Minimap donor index: <c>original_development</c> PNGs first, then archive <c>minimap_rgb</c>.
    /// This is the signal for blank tiles whose WDL is flat.
    /// </summary>
    internal static List<DonorTile> BuildMinimapDonorIndex(Options options, out int flatSkipped)
    {
        var donors = new List<DonorTile>();
        flatSkipped = 0;

        string originalMap = Path.Combine(options.OriginalRoot, "World", "Maps", "development");
        if (Directory.Exists(originalMap) && Directory.Exists(options.MinimapDir))
        {
            foreach (string png in Directory.EnumerateFiles(options.MinimapDir, "development_*.png").OrderBy(p => p, StringComparer.Ordinal))
            {
                string stem = Path.GetFileNameWithoutExtension(png);
                string[] parts = stem.Split('_');
                if (parts.Length != 3 || !int.TryParse(parts[1], out int x) || !int.TryParse(parts[2], out int y))
                    continue;
                string adt = Path.Combine(originalMap, $"development_{x}_{y}.adt");
                if (!File.Exists(adt) || new FileInfo(adt).Length == 0) continue;
                if (BaseSpan(adt) < HasDataSpanYd) continue;
                float[]? signature = LoadMinimapSignature(png);
                if (signature is null || IsFlatSignature(signature)) { flatSkipped++; continue; }
                donors.Add(new DonorTile(OriginalSource, OriginalSource, "development",
                    x, y, null, 0f, adt, signature));
            }
        }

        foreach (string rev in options.Revs)
        {
            string signalsRoot = Path.Combine(options.Archive, "revisions", rev, "signals");
            if (!Directory.Exists(signalsRoot)) continue;
            string build = RevLabels.TryGetValue(rev, out string? label) ? label : rev;
            foreach (string mapDir in Directory.EnumerateDirectories(signalsRoot).OrderBy(Path.GetFileName, StringComparer.Ordinal))
            {
                string map = Path.GetFileName(mapDir);
                string rgbRoot = Path.Combine(mapDir, "minimap_rgb", "c");
                if (!Directory.Exists(rgbRoot)) continue;
                var coords = new HashSet<(int X, int Y)>();
                foreach (string file in Directory.EnumerateFiles(rgbRoot, "*", SearchOption.AllDirectories))
                {
                    string relative = Path.GetRelativePath(rgbRoot, file).Replace('\\', '/');
                    string[] parts = relative.Split('/');
                    if (parts.Length < 3 || !int.TryParse(parts[0], out int y) || !int.TryParse(parts[1], out int x))
                        continue;
                    coords.Add((x, y));
                }
                foreach ((int x, int y) in coords.OrderBy(c => c.Y).ThenBy(c => c.X))
                {
                    if (DonorArchiveReader.ReadSignal(options.Archive, rev, map, "minimap_rgb", x, y) is not byte[] rgb ||
                        rgb.Length < 256 * 256 * 3)
                        continue;
                    // A tile with no texture/layer data (dungeon interiors, empty grid slots) is
                    // not a usable terrain donor even when its minimap happens to match.
                    if (!HasTextureData(options.Archive, rev, map, x, y)) { flatSkipped++; continue; }
                    float[] signature = DownsampleRgb(rgb);
                    if (IsFlatSignature(signature)) { flatSkipped++; continue; }
                    donors.Add(new DonorTile(build, rev, map, x, y, null, 0f, null, signature));
                }
            }
        }
        return donors;
    }

    internal static Match? MatchTileByWdl(WdlSummary dev, int tx, int ty, IReadOnlyList<DonorTile> donors, float? maxMae)
    {
        if (!dev.TryGetTile(tx, ty, out WdlTileSummary? target) || target is null) return null;
        float[] centered = Center(target, out _);
        if (IsFlat(centered)) return null;
        return PickBest(tx, ty, donors, d => d.Centered is null ? float.MaxValue : CenteredMae(centered, d.Centered), maxMae);
    }

    internal static Match? MatchTileByMinimap(Options options, int tx, int ty, IReadOnlyList<DonorTile> donors)
    {
        string png = Path.Combine(options.MinimapDir, $"development_{tx}_{ty}.png");
        float[]? signature = LoadMinimapSignature(png);
        if (signature is null || IsFlatSignature(signature)) return null;
        return PickBest(tx, ty, donors, d => d.Minimap is null ? float.MaxValue : SignatureMae(signature, d.Minimap), options.MaxMae);
    }

    private static Match? PickBest(
        int tx, int ty, IReadOnlyList<DonorTile> donors, Func<DonorTile, float> score, float? maxMae)
    {
        var bestBySource = new Dictionary<string, (DonorTile Donor, float Mae)>(StringComparer.Ordinal);
        foreach (DonorTile donor in donors)
        {
            float mae = score(donor);
            if (mae == float.MaxValue) continue;
            if (!bestBySource.TryGetValue(donor.Source, out var current) || mae < current.Mae)
                bestBySource[donor.Source] = (donor, mae);
        }
        if (bestBySource.Count == 0) return null;

        var ordered = bestBySource.OrderBy(kv => SourceRank(kv.Key)).ThenBy(kv => kv.Value.Mae).ToArray();
        (DonorTile donor, float mae) winner = ordered[0].Value;
        float bestOverall = ordered.Min(kv => kv.Value.Mae);
        foreach (var kv in ordered)
        {
            if (kv.Value.Mae <= bestOverall * PriorityMargin)
            {
                winner = kv.Value;
                break;
            }
        }
        if (maxMae is not null && winner.mae > maxMae.Value) return null;
        return new Match(tx, ty, winner.donor, winner.mae, winner.donor.X - tx, winner.donor.Y - ty);
    }

    private static int SourceRank(string source) => source switch
    {
        OriginalSource => 0,
        "0_5_3_3368" => 1,
        "3_0_1_8303" => 2,
        "3_0_1_8334" => 3,
        _ => 4,
    };

    /// <summary>Groups 4-connected target tiles that resolve to the same donor translation.</summary>
    internal static List<Swath> GroupSwaths(IReadOnlyList<Match> matches, int swathMin)
    {
        var byKey = matches
            .GroupBy(m => (m.Donor.Source, m.Dx, m.Dy))
            .ToDictionary(g => g.Key, g => g.ToList());
        var swaths = new List<Swath>();
        int id = 0;
        foreach (var (key, members) in byKey.OrderBy(kv => kv.Key.Source, StringComparer.Ordinal)
                     .ThenBy(kv => kv.Key.Dx).ThenBy(kv => kv.Key.Dy))
        {
            var index = members.ToDictionary(m => (m.TargetX, m.TargetY));
            var visited = new HashSet<(int X, int Y)>();
            foreach (Match seed in members.OrderBy(m => m.TargetY).ThenBy(m => m.TargetX))
            {
                if (!visited.Add((seed.TargetX, seed.TargetY))) continue;
                var component = new List<Match> { seed };
                var queue = new Queue<Match>();
                queue.Enqueue(seed);
                while (queue.Count > 0)
                {
                    Match current = queue.Dequeue();
                    foreach ((int dx, int dy) in new[] { (-1, 0), (1, 0), (0, -1), (0, 1) })
                    {
                        var neighbour = (current.TargetX + dx, current.TargetY + dy);
                        if (!index.TryGetValue(neighbour, out Match? next) || !visited.Add(neighbour)) continue;
                        component.Add(next);
                        queue.Enqueue(next);
                    }
                }
                if (component.Count < swathMin) continue;
                swaths.Add(new Swath(id++, key.Source, key.Dx, key.Dy,
                    component.OrderBy(m => m.TargetY).ThenBy(m => m.TargetX).ToArray()));
            }
        }
        return swaths;
    }

    private static float SwathZOffset(WdlSummary dev, Swath swath)
    {
        double sum = 0;
        int count = 0;
        foreach (Match m in swath.Members)
        {
            if (!dev.TryGetTile(m.TargetX, m.TargetY, out WdlTileSummary? target) || target is null) continue;
            Center(target, out float targetMean);
            sum += targetMean - m.Donor.Mean;
            count++;
        }
        return count == 0 ? 0f : (float)(sum / count);
    }

    private static (bool Ok, int Bytes, string? Error) Paste(Options options, Match match, float zOffset, string output)
    {
        try
        {
            if (match.Donor.LooseRoot is not null)
            {
                PasteLoose(match.Donor, match.TargetX, match.TargetY, zOffset, output);
            }
            else if (match.Donor.Source == "0_5_3_3368")
            {
                // 0.5.3 stores terrain as height_257, not per-chunk mcvt; the alpha converter
                // rebuilds the LK ADT (terrain, converted MCAL, placements, liquid).
                AlphaDonorTransferSupport.AlphaTransferResult transfer =
                    AlphaDonorTransferSupport.TransferTile(options.Archive, match.Donor.RevId,
                        match.Donor.Map, match.Donor.X, match.Donor.Y, output, zOffset);
                if (!transfer.Ok) return (false, 0, transfer.Error);
            }
            else
            {
                string tile = $"{match.TargetX}_{match.TargetY}";
                var transferOptions = new DonorArchiveTransferSupport.TransferOptions(
                    options.Archive, match.Donor.RevId, match.Donor.Map, false, tile, output,
                    [new DonorArchiveTransferSupport.TileCoord(match.TargetX, match.TargetY)],
                    null, null, null, null);
                DonorArchiveTransferSupport.TileTransferResult transfer =
                    DonorArchiveTransferSupport.TransferTile(transferOptions, tile,
                        match.Donor.X, match.Donor.Y, output, zOffset);
                if (!transfer.Ok) return (false, 0, transfer.Error);
            }

            BakeMccv(options, match.TargetX, match.TargetY, output);
            return (true, checked((int)new FileInfo(output).Length), null);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return (false, 0, e.Message);
        }
    }

    /// <summary>
    /// Bakes the development minimap into MCCV so the viewer shows the map's colours even when the
    /// donor MTEX names do not resolve to client BLPs. Full brightness: the viewer renders MCCV
    /// without a 2x multiply, so Halved bakes dark.
    /// </summary>
    private static void BakeMccv(Options options, int tx, int ty, string output)
    {
        string minimap = Path.Combine(options.MinimapDir, $"development_{tx}_{ty}.png");
        if (!File.Exists(minimap) || !File.Exists(output)) return;
        var warnings = new List<string>();
        MccvMinimapBaker.BakeTileFile(output, minimap, output, MccvBrightnessMode.Full, warnings);
    }

    /// <summary>
    /// Rebuilds the matched <c>original_development</c> donor tile as one LK ADT. The donor is a
    /// Cataclysm split root: terrain in the root, MTEX/MCLY/MCAL in <c>_tex0</c>, objects in
    /// <c>_obj0</c>. <see cref="LkAdtReader"/> merges the three, <see cref="LkAdtWriter"/> writes
    /// one LK ADT with MCIN, and the caller then bakes MCCV from the development minimap so the
    /// viewer shows colours even when the donor MTEX names do not resolve to client BLPs.
    /// </summary>
    private static void PasteLoose(DonorTile donor, int tx, int ty, float zOffset, string output)
    {
        string root = donor.LooseRoot!;
        string dir = Path.GetDirectoryName(root)!;
        string stem = Path.GetFileNameWithoutExtension(root);
        string tex0 = Path.Combine(dir, stem + "_tex0.adt");
        string obj0 = Path.Combine(dir, stem + "_obj0.adt");
        byte[]? tex0Bytes = File.Exists(tex0) ? File.ReadAllBytes(tex0) : null;
        byte[]? obj0Bytes = File.Exists(obj0) ? File.ReadAllBytes(obj0) : null;
        LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(root), tex0Bytes, obj0Bytes, tx, ty);
        var chunks = new List<LkMcnkData>(adt.Chunks.Count);
        foreach (LkMcnkData chunk in adt.Chunks)
            chunks.Add(ShiftChunk(chunk, zOffset));
        var shifted = new LkAdtData
        {
            MapName = adt.MapName,
            TileX = tx,
            TileY = ty,
            TextureNames = adt.TextureNames,
            ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames,
            ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds,
        };
        File.WriteAllBytes(output, LkAdtWriter.Build(shifted));
    }

    private static LkMcnkData ShiftChunk(LkMcnkData c, float dz) => new()
    {
        IndexX = c.IndexX,
        IndexY = c.IndexY,
        Flags = c.Flags,
        AreaId = c.AreaId,
        NLayers = c.NLayers,
        HoleMask = c.HoleMask,
        BaseHeight = c.BaseHeight + dz,
        Heights = c.Heights,
        Normals = c.Normals,
        ShadowMap = c.ShadowMap,
        AlphaMapData = c.AlphaMapData,
        AlphaMapSize = c.AlphaMapSize,
        Layers = c.Layers,
        DoodadRefs = c.DoodadRefs,
        WorldModelRefs = c.WorldModelRefs,
        LiquidData = c.LiquidData,
        MccvColors = c.MccvColors,
        MclvLighting = c.MclvLighting,
        McseData = c.McseData,
        PosX = c.PosX,
        PosY = c.PosY,
        PosZ = c.PosZ + dz,
    };

    /// <summary>
    /// A usable donor tile must carry real texture data: at least one MTEX name and a non-zero
    /// MCLY texture id. Dungeon interior tiles and empty grid slots have a minimap but no
    /// layers, and pasting them produces a 0-texture ADT.
    /// </summary>
    private static bool HasTextureData(string archive, string revId, string map, int tileX, int tileY)
    {
        DonorRaggedPayload? mtex = DonorArchiveReader.ReadRagged(
            archive, revId, map, "mtex_texture_paths", tileX, tileY);
        if (mtex is null || mtex.RowCount == 0)
            return false;
        if (DonorArchiveReader.ReadSignal(archive, revId, map, "mcly_texture_ids", tileX, tileY) is not int[] ids)
            return false;
        for (int i = 0; i < ids.Length; i++)
        {
            if (ids[i] != 0)
                return true;
        }
        return false;
    }

    private static float[]? LoadMinimapSignature(string path)
    {
        if (!File.Exists(path)) return null;
        try
        {
            using Image<Rgba32> image = Image.Load<Rgba32>(path);
            var signature = new float[MinimapGrid * MinimapGrid];
            for (int gy = 0; gy < MinimapGrid; gy++)
            for (int gx = 0; gx < MinimapGrid; gx++)
            {
                int x0 = gx * image.Width / MinimapGrid, x1 = (gx + 1) * image.Width / MinimapGrid;
                int y0 = gy * image.Height / MinimapGrid, y1 = (gy + 1) * image.Height / MinimapGrid;
                double sum = 0;
                int count = 0;
                for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++)
                {
                    Rgba32 p = image[x, y];
                    sum += (p.R + p.G + p.B) / 3.0;
                    count++;
                }
                signature[(gy * MinimapGrid) + gx] = count == 0 ? 0f : (float)(sum / count);
            }
            return signature;
        }
        catch { return null; }
    }

    private static float[] DownsampleRgb(byte[] rgb)
    {
        var signature = new float[MinimapGrid * MinimapGrid];
        for (int gy = 0; gy < MinimapGrid; gy++)
        for (int gx = 0; gx < MinimapGrid; gx++)
        {
            int x0 = gx * 256 / MinimapGrid, x1 = (gx + 1) * 256 / MinimapGrid;
            int y0 = gy * 256 / MinimapGrid, y1 = (gy + 1) * 256 / MinimapGrid;
            double sum = 0;
            int count = 0;
            for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
            {
                int i = ((y * 256) + x) * 3;
                sum += (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3.0;
                count++;
            }
            signature[(gy * MinimapGrid) + gx] = count == 0 ? 0f : (float)(sum / count);
        }
        return signature;
    }

    private static bool IsFlatSignature(float[] signature)
    {
        float min = float.MaxValue, max = float.MinValue;
        foreach (float v in signature)
        {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return max - min < 4f;
    }

    private static float SignatureMae(float[] target, float[] donor)
    {
        double sum = 0;
        for (int i = 0; i < target.Length; i++) sum += Math.Abs(target[i] - donor[i]);
        return (float)(sum / target.Length);
    }

    private static List<(int X, int Y)> ResolveTargets(WdlSummary dev, IReadOnlyList<(int X, int Y)>? requested)
    {
        if (requested is not null) return requested.ToList();
        return dev.Tiles.OrderBy(static t => t.TileY).ThenBy(static t => t.TileX)
            .Select(static t => (t.TileX, t.TileY)).ToList();
    }

    private static void CopyBaseFiles(Options options, string outDir)
    {
        foreach (string name in new[] { "development.wdt", "development.wdl" })
        {
            string source = Path.Combine(options.Base, name);
            if (File.Exists(source)) File.Copy(source, Path.Combine(outDir, name), overwrite: true);
        }

        // Carry the PM4 (MPRR) files and any WL* liquid companions so the viewer's PM4 overlay and
        // liquid data still work in the output folder.
        string originalMap = Path.Combine(options.OriginalRoot, "World", "Maps", "development");
        if (Directory.Exists(originalMap))
        {
            foreach (string pattern in new[] { "*.pm4", "*.wlw", "*.wlm", "*.wll" })
            foreach (string file in Directory.EnumerateFiles(originalMap, pattern))
                File.Copy(file, Path.Combine(outDir, Path.GetFileName(file)), overwrite: true);
        }
    }

    private static float BaseSpan(string path)
    {
        try
        {
            LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, 0, 0);
            float min = float.MaxValue, max = float.MinValue;
            foreach (LkMcnkData chunk in adt.Chunks)
            {
                min = MathF.Min(min, chunk.BaseHeight);
                max = MathF.Max(max, chunk.BaseHeight);
                foreach (float h in chunk.Heights)
                {
                    if (float.IsNaN(h) || float.IsInfinity(h)) continue;
                    min = MathF.Min(min, chunk.BaseHeight + h);
                    max = MathF.Max(max, chunk.BaseHeight + h);
                }
            }
            return min == float.MaxValue ? 0f : max - min;
        }
        catch { return 0f; }
    }

    internal static float[] Center(WdlTileSummary tile, out float mean)
    {
        var outer = new float[WdlTileSummary.OuterHeightCount];
        var inner = new float[WdlTileSummary.InnerHeightCount];
        for (int i = 0; i < outer.Length; i++) outer[i] = tile.OuterHeights[i];
        for (int i = 0; i < inner.Length; i++) inner[i] = tile.InnerHeights[i];
        return Center(outer, inner, out mean);
    }

    internal static float[] Center(float[] outer, float[] inner, out float mean)
    {
        var vector = new float[VectorLength];
        Array.Copy(outer, vector, WdlTileSummary.OuterHeightCount);
        Array.Copy(inner, 0, vector, WdlTileSummary.OuterHeightCount, WdlTileSummary.InnerHeightCount);
        mean = 0f;
        foreach (float v in vector) mean += v;
        mean /= VectorLength;
        for (int i = 0; i < vector.Length; i++) vector[i] -= mean;
        return vector;
    }

    internal static bool IsFlat(float[] centered)
    {
        foreach (float v in centered)
            if (Math.Abs(v) >= FlatEpsilon) return false;
        return true;
    }

    internal static float CenteredMae(float[] target, float[] donor)
    {
        if (target.Length != donor.Length) throw new ArgumentException("vector length mismatch");
        double sum = 0;
        for (int i = 0; i < target.Length; i++) sum += Math.Abs(target[i] - donor[i]);
        return (float)(sum / target.Length);
    }

    private static void WriteProvenance(string path, IReadOnlyList<Row> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("target_tile,action,source,donor_tile,dx,dy,match_mae,z_offset_yd,swath_id,swath_size,ok,bytes,error");
        foreach (Row row in rows.OrderBy(r => r.TargetY).ThenBy(r => r.TargetX))
        {
            string[] fields =
            [
                $"{row.TargetX}_{row.TargetY}", row.Action, row.Source, row.DonorTile,
                row.Dx.ToString(CultureInfo.InvariantCulture), row.Dy.ToString(CultureInfo.InvariantCulture),
                float.IsNaN(row.Mae) ? "" : row.Mae.ToString("F6", CultureInfo.InvariantCulture),
                row.ZOffset.ToString("F6", CultureInfo.InvariantCulture),
                row.SwathId.ToString(CultureInfo.InvariantCulture), row.SwathSize.ToString(CultureInfo.InvariantCulture),
                row.Ok ? "true" : "false", row.Bytes.ToString(CultureInfo.InvariantCulture), row.Error ?? "",
            ];
            sb.AppendLine(string.Join(',', fields.Select(Csv)));
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (dir is not null) Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
    }

    private static string Csv(string value) =>
        value.Contains(',') || value.Contains('"') || value.Contains('\n')
            ? "\"" + value.Replace("\"", "\"\"") + "\"" : value;

    internal static object BuildSummary(
        Options options, IReadOnlyList<Row> rows, IReadOnlyList<Swath> swaths, int flatSkipped, long elapsedMs)
    {
        double[] maes = rows.Where(static r => !float.IsNaN(r.Mae)).Select(static r => (double)r.Mae).Order().ToArray();
        return new
        {
            verb = "development-swath-reconstruct",
            signal = options.Signal,
            revs = options.Revs,
            tiles_attempted = rows.Count,
            preserved = rows.Count(static r => r.Action == "preserved"),
            swath_pasted = rows.Count(static r => r.Action == "swath-paste"),
            unmatched = rows.Count(static r => r.Action == "unmatched"),
            failed = rows.Count(static r => r.Action == "failed"),
            swaths = swaths.Count,
            largest_swath = swaths.Count == 0 ? 0 : swaths.Max(s => s.Members.Count),
            by_source = rows.Where(static r => r.Action == "swath-paste")
                .GroupBy(static r => r.Source).OrderByDescending(static g => g.Count())
                .ToDictionary(static g => g.Key, static g => g.Count()),
            donor_index_flat_skipped = flatSkipped,
            mae_min = maes.Length == 0 ? 0 : maes[0],
            mae_median = maes.Length == 0 ? 0 : maes[maes.Length / 2],
            mae_max = maes.Length == 0 ? 0 : maes[^1],
            provenance = options.Provenance,
            elapsed_ms = elapsedMs,
        };
    }
}
