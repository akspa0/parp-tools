using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 development reconstruction, corrected after operator review. Tiles that still carry
/// real development terrain are preserved byte-for-byte. Blank tiles are filled from a whole
/// 0.5.3 Azeroth donor tile: the donor shape is matched on the development WDL, its Z is shifted
/// onto the target WDL lattice, alpha MCAL is converted by <see cref="AlphaToLkConverter"/>, and
/// MCCV is painted from the target development minimap. Every row records its source build.
/// </summary>
internal static class DevelopmentWholeTileReconstructSupport
{
    private const int VectorLength = WdlTileSummary.OuterHeightCount + WdlTileSummary.InnerHeightCount;
    private const float FlatEpsilon = 0.5f;
    private const float HasDataSpanYd = 1f;

    private const string DefaultRevs = "01M9QRGXMW9T126DWCSXC910ZB,01M9RAY7X5AE9RRR8CTEP8HMWA"; // 3.0.1.8303 / 3.0.1.8334
    private const string DefaultMinimapDir = "wow-viewer/test_data/development/World/Textures/Minimap";

    private const string Usage =
        "development-whole-tile-reconstruct --archive <root> --dev-wdl <development.wdl> " +
        "--base <base map dir> --out <out dir> [--revs <rev1,rev2>] " +
        "[--minimap-dir <dir>] [--tiles x_y,...] [--provenance <csv>] [--max-mae <float>] " +
        "[--no-preserve-base] [--no-z-fit] [--no-bake-mccv]";

    private static readonly Dictionary<string, string> RevLabels = new(StringComparer.Ordinal)
    {
        ["01M9Q6PN7KG4SZ52Q2EQY2XEXE"] = "0_5_3_3368",
        ["01M9QB94A5KQXXBPPZTKZ3Q5M1"] = "2_0_0_5610",
        ["01M9QRGXMW9T126DWCSXC910ZB"] = "3_0_1_8303",
        ["01M9RAY7X5AE9RRR8CTEP8HMWA"] = "3_0_1_8334",
    };

    internal sealed record Options(
        string Archive,
        IReadOnlyList<string> Revs,
        string DevWdl,
        string Base,
        string Out,
        IReadOnlyList<(int X, int Y)>? Tiles,
        string Provenance,
        float? MaxMae,
        string MinimapDir,
        bool PreserveBase,
        bool ZFit,
        bool BakeMccv);

    internal sealed record DonorTile(
        string RevId, string Build, string Map, int X, int Y, float[] Centered, float Mean);

    internal sealed record MatchRow(
        int TargetX,
        int TargetY,
        string Action,
        string SourceBuild,
        DonorTile? Donor,
        float Mae,
        float ZOffset,
        bool GatePass,
        bool Ok,
        int Bytes,
        bool MccvBaked,
        bool McalConverted,
        bool Placements,
        float BaseSpanYd,
        string? Error);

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
            List<DonorTile> donors = BuildDonorIndex(options.Archive, options.Revs, out int flatSkipped);
            if (donors.Count == 0)
                throw new InvalidDataException("no donor tiles in the selected revisions");

            List<(int X, int Y)> targets = ResolveTargets(dev, options.Tiles);
            Directory.CreateDirectory(options.Out);
            CopyBaseFiles(options.Base, options.Out);

            var rows = new List<MatchRow>(targets.Count);
            foreach ((int tx, int ty) in targets)
                rows.Add(ReconstructTile(options, dev, donors, tx, ty));

            WriteProvenance(options.Provenance, rows);
            WriteBuildManifest(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(options.Provenance))!, "build-manifest.json"), rows, options);
            watch.Stop();
            Console.WriteLine(JsonSerializer.Serialize(BuildSummary(options, rows, flatSkipped, watch.ElapsedMilliseconds)));
            return rows.All(static r => r.Ok) ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-whole-tile-reconstruct: {e.Message}");
            return 2;
        }
    }

    internal static (Options? Options, string? Error) ParseArguments(string[] args)
    {
        string? archive = null, revs = null, devWdl = null, baseDir = null;
        string? outDir = null, tiles = null, provenance = null, maxMae = null, minimapDir = null;
        bool preserve = true, zFit = true, bakeMccv = true;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--archive": archive = Next(args, ref i); break;
                case "--revs": revs = Next(args, ref i); break;
                case "--dev-wdl": devWdl = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--tiles": tiles = Next(args, ref i); break;
                case "--provenance": provenance = Next(args, ref i); break;
                case "--max-mae": maxMae = Next(args, ref i); break;
                case "--minimap-dir": minimapDir = Next(args, ref i); break;
                case "--no-preserve-base": preserve = false; break;
                case "--no-z-fit": zFit = false; break;
                case "--no-bake-mccv": bakeMccv = false; break;
                default: return (null, $"development-whole-tile-reconstruct: unknown option {args[i]}");
            }
        }

        if (string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(devWdl) ||
            string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(outDir))
            return (null, Usage);

        IReadOnlyList<(int X, int Y)>? tileList = null;
        if (!string.IsNullOrWhiteSpace(tiles))
        {
            var parsed = new List<(int, int)>();
            foreach (string token in tiles!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!TryParseTile(token, out int x, out int y))
                    return (null, "development-whole-tile-reconstruct: --tiles entries must be x_y");
                parsed.Add((x, y));
            }
            if (parsed.Count == 0)
                return (null, "development-whole-tile-reconstruct: --tiles must list at least one tile");
            tileList = parsed;
        }

        float? max = null;
        if (!string.IsNullOrWhiteSpace(maxMae))
        {
            if (!float.TryParse(maxMae, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || value < 0)
                return (null, "development-whole-tile-reconstruct: --max-mae must be a non-negative number");
            max = value;
        }

        string prov = string.IsNullOrWhiteSpace(provenance) ? Path.Combine(outDir!, "provenance.csv") : provenance!;
        var revList = string.IsNullOrWhiteSpace(revs)
            ? DefaultRevs.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList()
            : revs!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        if (revList.Count == 0)
            return (null, "development-whole-tile-reconstruct: --revs must list at least one revision");
        return (new Options(archive!, revList, devWdl!, baseDir!, outDir!, tileList, prov, max,
            minimapDir ?? DefaultMinimapDir, preserve, zFit, bakeMccv), null);
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;

    private static bool TryParseTile(string? text, out int x, out int y)
    {
        x = 0; y = 0;
        if (string.IsNullOrWhiteSpace(text)) return false;
        string[] parts = text.Split('_');
        return parts.Length == 2 && int.TryParse(parts[0], out x) && int.TryParse(parts[1], out y);
    }

    internal static List<DonorTile> BuildDonorIndex(string archive, IReadOnlyList<string> revs, out int flatSkipped)
    {
        var donors = new List<DonorTile>();
        flatSkipped = 0;
        foreach (string rev in revs)
        {
            string signalsRoot = Path.Combine(archive, "revisions", rev, "signals");
            if (!Directory.Exists(signalsRoot))
                throw new DirectoryNotFoundException($"development-whole-tile-reconstruct: no signals for revision {rev}");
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
                    var outer = DonorArchiveReader.ReadSignal(archive, rev, map, "wdl_outer_17", x, y) as float[];
                    var inner = DonorArchiveReader.ReadSignal(archive, rev, map, "wdl_inner_16", x, y) as float[];
                    if (outer is null || inner is null ||
                        outer.Length != WdlTileSummary.OuterHeightCount ||
                        inner.Length != WdlTileSummary.InnerHeightCount)
                        continue;
                    float[] centered = Center(outer, inner, out float mean);
                    if (IsFlat(centered)) { flatSkipped++; continue; }
                    donors.Add(new DonorTile(rev, build, map, x, y, centered, mean));
                }
            }
        }
        return donors;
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

    internal static float[] Center(WdlTileSummary tile, out float mean)
    {
        var outer = new float[WdlTileSummary.OuterHeightCount];
        var inner = new float[WdlTileSummary.InnerHeightCount];
        for (int i = 0; i < outer.Length; i++) outer[i] = tile.OuterHeights[i];
        for (int i = 0; i < inner.Length; i++) inner[i] = tile.InnerHeights[i];
        return Center(outer, inner, out mean);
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

    private static List<(int X, int Y)> ResolveTargets(WdlSummary dev, IReadOnlyList<(int X, int Y)>? requested)
    {
        if (requested is not null) return requested.ToList();
        return dev.Tiles.OrderBy(static t => t.TileY).ThenBy(static t => t.TileX)
            .Select(static t => (t.TileX, t.TileY)).ToList();
    }

    private static void CopyBaseFiles(string baseDir, string outDir)
    {
        foreach (string name in new[] { "development.wdt", "development.wdl" })
        {
            string source = Path.Combine(baseDir, name);
            if (File.Exists(source)) File.Copy(source, Path.Combine(outDir, name), overwrite: true);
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

    private static MatchRow ReconstructTile(
        Options options, WdlSummary dev, IReadOnlyList<DonorTile> donors, int tx, int ty)
    {
        string tile = $"{tx}_{ty}";
        string output = Path.Combine(options.Out, $"development_{tile}.adt");
        string basePath = Path.Combine(options.Base, $"development_{tile}.adt");
        float baseSpan = File.Exists(basePath) ? BaseSpan(basePath) : 0f;

        if (options.PreserveBase && baseSpan >= HasDataSpanYd && File.Exists(basePath))
        {
            File.Copy(basePath, output, overwrite: true);
            return new MatchRow(tx, ty, "preserved", "development-base (LK)", null, 0f, 0f,
                true, true, checked((int)new FileInfo(output).Length), false, false, false, baseSpan, null);
        }

        if (!dev.TryGetTile(tx, ty, out WdlTileSummary? target) || target is null)
            return new MatchRow(tx, ty, "failed", "", null, float.NaN, 0f, false, false, 0, false, false, false, baseSpan, "no development WDL tile");

        float[] centered = Center(target, out float targetMean);
        float best = float.MaxValue;
        DonorTile? winner = null;
        foreach (DonorTile donor in donors)
        {
            float sum = 0f;
            float threshold = best * VectorLength;
            for (int i = 0; i < VectorLength; i++)
            {
                sum += Math.Abs(centered[i] - donor.Centered[i]);
                if (sum >= threshold) break;
            }
            if (sum < threshold) { best = sum / VectorLength; winner = donor; }
        }
        if (winner is null)
            return new MatchRow(tx, ty, "failed", "", null, float.NaN, 0f, false, false, 0, false, false, false, baseSpan, "no donor matched");

        bool gate = options.MaxMae is null || best <= options.MaxMae.Value;
        float zOffset = options.ZFit ? targetMean - winner.Mean : 0f;
        var transferOptions = new DonorArchiveTransferSupport.TransferOptions(
            options.Archive, winner.RevId, winner.Map, false, tile, output,
            [new DonorArchiveTransferSupport.TileCoord(tx, ty)], null, null, null, null);
        DonorArchiveTransferSupport.TileTransferResult transfer =
            DonorArchiveTransferSupport.TransferTile(transferOptions, tile, winner.X, winner.Y, output, zOffset);
        if (!transfer.Ok)
            return new MatchRow(tx, ty, "failed", winner.Build, winner, best, zOffset, gate, false, 0, false, false, false, baseSpan, transfer.Error);

        bool mccvBaked = false;
        if (options.BakeMccv)
        {
            string minimap = Path.Combine(options.MinimapDir, $"development_{tile}.png");
            if (File.Exists(minimap))
            {
                var warnings = new List<string>();
                MccvBakeTileResult baked = MccvMinimapBaker.BakeTileFile(
                    output, minimap, output, MccvBrightnessMode.Halved, warnings);
                mccvBaked = baked.Baked;
            }
        }
        return new MatchRow(tx, ty, "reconstructed", winner.Build, winner, best, zOffset, gate,
            transfer.Valid, transfer.Bytes, mccvBaked, transfer.Mcal, transfer.Placements, baseSpan, null);
    }

    private static void WriteProvenance(string path, IReadOnlyList<MatchRow> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("target_tile,action,source_build,donor_rev_id,donor_map,donor_tile,match_mae,z_offset_yd,mae_gate_pass,ok,bytes,mccv_baked,mcal_converted,placements,base_span_yd,error");
        foreach (MatchRow row in rows)
        {
            string[] fields =
            [
                $"{row.TargetX}_{row.TargetY}", row.Action, row.SourceBuild,
                row.Donor?.RevId ?? "", row.Donor?.Map ?? "",
                row.Donor is null ? "" : $"{row.Donor.X}_{row.Donor.Y}",
                float.IsNaN(row.Mae) ? "" : row.Mae.ToString("F6", CultureInfo.InvariantCulture),
                row.ZOffset.ToString("F6", CultureInfo.InvariantCulture),
                row.GatePass ? "true" : "false", row.Ok ? "true" : "false",
                row.Bytes.ToString(CultureInfo.InvariantCulture),
                row.MccvBaked ? "true" : "false", row.McalConverted ? "true" : "false",
                row.Placements ? "true" : "false",
                row.BaseSpanYd.ToString("F3", CultureInfo.InvariantCulture), row.Error ?? "",
            ];
            sb.AppendLine(string.Join(',', fields.Select(Csv)));
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (dir is not null) Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
    }

    private static void WriteBuildManifest(string path, IReadOnlyList<MatchRow> rows, Options options)
    {
        var byBuild = rows.GroupBy(static r => r.SourceBuild).OrderByDescending(static g => g.Count())
            .ToDictionary(static g => g.Key, static g => g.Count());
        var manifest = new
        {
            verb = "development-whole-tile-reconstruct",
            revs = options.Revs,
            minimap_dir = options.MinimapDir,
            preserve_base = options.PreserveBase,
            z_fit = options.ZFit,
            bake_mccv = options.BakeMccv,
            tiles = rows.Count,
            by_source_build = byBuild,
            preserved = rows.Count(static r => r.Action == "preserved"),
            reconstructed = rows.Count(static r => r.Action == "reconstructed"),
            failed = rows.Count(static r => r.Action == "failed"),
            mccv_baked = rows.Count(static r => r.MccvBaked),
            mcal_converted = rows.Count(static r => r.McalConverted),
        };
        File.WriteAllText(path, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static string Csv(string value) =>
        value.Contains(',') || value.Contains('"') || value.Contains('\n')
            ? "\"" + value.Replace("\"", "\"\"") + "\"" : value;

    internal static object BuildSummary(Options options, IReadOnlyList<MatchRow> rows, int flatSkipped, long elapsedMs)
    {
        double[] maes = rows.Where(static r => !float.IsNaN(r.Mae)).Select(static r => (double)r.Mae).Order().ToArray();
        return new
        {
            verb = "development-whole-tile-reconstruct",
            revs = options.Revs,
            tiles_attempted = rows.Count,
            preserved = rows.Count(static r => r.Action == "preserved"),
            reconstructed = rows.Count(static r => r.Action == "reconstructed"),
            failed = rows.Count(static r => r.Action == "failed"),
            donor_index_flat_skipped = flatSkipped,
            mae_min = maes.Length == 0 ? 0 : maes[0],
            mae_median = maes.Length == 0 ? 0 : maes[maes.Length / 2],
            mae_max = maes.Length == 0 ? 0 : maes[^1],
            mccv_baked = rows.Count(static r => r.MccvBaked),
            mcal_converted = rows.Count(static r => r.McalConverted),
            provenance = options.Provenance,
            elapsed_ms = elapsedMs,
        };
    }
}
