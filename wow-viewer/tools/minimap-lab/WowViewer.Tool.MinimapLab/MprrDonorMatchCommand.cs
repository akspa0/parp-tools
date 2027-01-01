using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// <c>match-mprr-donors</c>: matches target PM4 <c>MPRR</c> tiles against one or more donor
/// PM4 directories across the 4-channel structural representation (<c>Steep</c>, <c>Liquid</c>,
/// <c>ObjectCover</c>, <c>Walkable</c>) and writes <c>mprr-donor-matches.json</c> plus a
/// diagnostic <c>mprr-match-pairs.png</c> contact sheet.
/// </summary>
public static partial class MprrDonorMatchCommand
{
    private const string MatchesFileName = "mprr-donor-matches.json";
    private const string PairsPngFileName = "mprr-match-pairs.png";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    [GeneratedRegex(@"(3\.3\.5|3_3_5|335)", RegexOptions.IgnoreCase)]
    private static partial Regex ForbiddenEraPattern();

    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.pm4$", RegexOptions.IgnoreCase)]
    private static partial Regex Pm4TileCoordsRegex();

    /// <summary>
    /// Amendment A4 era guard predicate: returns <see langword="true"/> if <paramref name="path"/>
    /// refers to forbidden <c>3.3.5</c> / <c>3_3_5</c> / <c>335</c> donor data.
    /// </summary>
    internal static bool IsForbiddenDonorEra(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return false;

        return ForbiddenEraPattern().IsMatch(path.Replace('\\', '/'));
    }

    public static int Run(string[] args)
    {
        string? targetPm4Dir = GetOption(args, "--target-pm4-dir");
        IReadOnlyList<string> donorSpecs = GetOptions(args, "--donor-pm4-dir");
        IReadOnlyList<string> donorRoots = GetOptions(args, "--donor-root");
        string? outDir = GetOption(args, "--out", "-o");
        int macroBlockSize = ParsePositiveInt(args, "--macro-block-size", 3);
        int fineRes = ParsePositiveInt(args, "--fine-res", 64);
        int topK = ParsePositiveInt(args, "--top-k", 5);
        float minScore = ParseFloat(args, "--min-score", 0.15f);
        bool allowReflections = !HasFlag(args, "--no-reflections");
        bool allowAnyEra = HasFlag(args, "--allow-any-era");
        bool includeSelfAuthored = HasFlag(args, "--include-self-authored");
        bool donorRequireAdt = HasFlag(args, "--donor-require-adt");

        if (string.IsNullOrWhiteSpace(targetPm4Dir)
            || (!includeSelfAuthored && donorSpecs.Count == 0 && donorRoots.Count == 0)
            || string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine(
                "Error: 'match-mprr-donors' requires --target-pm4-dir <dir>, (--donor-pm4-dir <[name=]dir>, --donor-root <dir>, or --include-self-authored), and --out <dir>.");
            return 2;
        }

        List<(string MapName, string Directory, bool RequireAdt)> donors = [];
        foreach (string rawRoot in donorRoots)
        {
            if (!allowAnyEra && IsForbiddenDonorEra(rawRoot))
            {
                Console.Error.WriteLine(
                    $"Error: Amendment A4 era guard rejected --donor-root path '{rawRoot}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
                return 2;
            }

            string fullRoot = Path.GetFullPath(rawRoot);
            if (!allowAnyEra && IsForbiddenDonorEra(fullRoot))
            {
                Console.Error.WriteLine(
                    $"Error: Amendment A4 era guard rejected --donor-root path '{fullRoot}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
                return 2;
            }

            if (!Directory.Exists(fullRoot))
            {
                Console.Error.WriteLine($"Error: donor root directory not found: '{fullRoot}'.");
                return 2;
            }

            string[] subDirs = Directory.GetDirectories(fullRoot);
            Array.Sort(subDirs, StringComparer.OrdinalIgnoreCase);
            foreach (string subDir in subDirs)
            {
                if (Directory.EnumerateFiles(subDir, "*.pm4", SearchOption.TopDirectoryOnly).Any())
                    donors.Add((GetDirectoryLeafName(subDir), subDir, donorRequireAdt));
            }
        }

        foreach (string spec in donorSpecs)
        {
            (string mapName, string rawDir) = ParseDonorSpec(spec);
            if (!allowAnyEra && IsForbiddenDonorEra(rawDir))
            {
                Console.Error.WriteLine(
                    $"Error: Amendment A4 era guard rejected donor path '{rawDir}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
                return 2;
            }

            string fullDir = Path.GetFullPath(rawDir);
            if (!allowAnyEra && IsForbiddenDonorEra(fullDir))
            {
                Console.Error.WriteLine(
                    $"Error: Amendment A4 era guard rejected donor path '{fullDir}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
                return 2;
            }

            if (!Directory.Exists(fullDir))
            {
                Console.Error.WriteLine($"Error: donor PM4 directory not found: '{fullDir}'.");
                return 2;
            }

            if (Directory.EnumerateFiles(fullDir, "*.pm4", SearchOption.TopDirectoryOnly).Any())
            {
                donors.Add((mapName, fullDir, donorRequireAdt));
                continue;
            }

            // `master-pm4 --all-maps` writes `<out>/<map>/<map>_xx_yy.pm4`. Accept that layout
            // here too, instead of silently matching against zero donor tiles.
            string[] subDirs = Directory.GetDirectories(fullDir);
            Array.Sort(subDirs, StringComparer.OrdinalIgnoreCase);
            int expanded = 0;
            foreach (string subDir in subDirs)
            {
                if (Directory.EnumerateFiles(subDir, "*.pm4", SearchOption.TopDirectoryOnly).Any())
                {
                    donors.Add((GetDirectoryLeafName(subDir), subDir, donorRequireAdt));
                    expanded++;
                }
            }

            if (expanded == 0)
            {
                Console.Error.WriteLine(
                    $"Error: donor PM4 directory '{fullDir}' contains no .pm4 files (top level or one subdirectory down).");
                return 2;
            }
        }

        string fullTargetDir = Path.GetFullPath(targetPm4Dir);
        if (!Directory.Exists(fullTargetDir))
        {
            Console.Error.WriteLine($"Error: target PM4 directory not found: '{fullTargetDir}'.");
            return 2;
        }

        string targetMapName = GetDirectoryLeafName(fullTargetDir);
        if (includeSelfAuthored && !donors.Any(d => string.Equals(Path.GetFullPath(d.Directory), fullTargetDir, StringComparison.OrdinalIgnoreCase)))
            donors.Add((targetMapName, fullTargetDir, true));

        if (donors.Count == 0)
        {
            Console.Error.WriteLine("Error: no donor PM4 directories containing .pm4 files were found.");
            return 2;
        }

        string fullOutDir = Path.GetFullPath(outDir);
        Directory.CreateDirectory(fullOutDir);

        Console.WriteLine($"Loading target MPRR tiles from '{fullTargetDir}'...");
        Console.Out.Flush();
        List<Pm4MprrTileFeatures> targetTiles = LoadMprrFeaturesFromDirectory(fullTargetDir, targetMapName, fineRes);

        Console.WriteLine($"Loading donor MPRR tiles from {donors.Count} map(s)...");
        Console.Out.Flush();
        List<Pm4MprrTileFeatures> donorTiles = [];
        foreach ((string donorMap, string donorDir, bool requireAdt) in donors)
        {
            bool isSelfDir = string.Equals(Path.GetFullPath(donorDir), fullTargetDir, StringComparison.OrdinalIgnoreCase);
            List<Pm4MprrTileFeatures> loaded = LoadMprrFeaturesFromDirectory(
                donorDir,
                donorMap,
                fineRes,
                requireCompanionAdt: requireAdt || isSelfDir);
            donorTiles.AddRange(loaded);
        }

        if (donorTiles.Count == 0)
        {
            Console.Error.WriteLine(
                "Error: no donor MPRR tiles were loaded. Check that the donor directories contain mastered .pm4 files (and that the target/donor layout is flat or one map-directory deep).");
            return 2;
        }

        Pm4MprrMatchOptions options = new(
            MacroBlockSize: macroBlockSize,
            FineResolution: fineRes,
            TopK: topK,
            MinScore: minScore,
            AllowReflections: allowReflections);

        Console.WriteLine($"Matching macro regions ({targetTiles.Count} target vs {donorTiles.Count} donor tile(s))...");
        Console.Out.Flush();
        IReadOnlyList<Pm4MprrMacroRegionMatch> macroMatches =
            Pm4MprrDonorMatcher.MatchMacroRegions(targetTiles, donorTiles, options);

        Console.WriteLine($"Matching fine tiles ({targetTiles.Count} target vs {donorTiles.Count} donor tile(s))...");
        Console.Out.Flush();
        IReadOnlyList<Pm4MprrDonorMatch> fineMatches =
            Pm4MprrDonorMatcher.MatchTilesFine(targetTiles, donorTiles, options);

        string manifestPath = Path.Combine(fullOutDir, MatchesFileName);
        var manifest = new
        {
            generated_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            target_pm4_dir = fullTargetDir,
            target_tile_count = targetTiles.Count,
            donor_tile_count = donorTiles.Count,
            allow_any_era = allowAnyEra,
            donors = donors.Select(static d => new { map = d.MapName, dir = d.Directory, require_adt = d.RequireAdt }).ToArray(),
            options = new
            {
                macro_block_size = options.MacroBlockSize,
                macro_cell_resolution = options.MacroCellResolution,
                fine_resolution = options.FineResolution,
                top_k = options.TopK,
                min_score = options.MinScore,
                allow_reflections = options.AllowReflections,
            },
            macro_match_count = macroMatches.Count,
            fine_match_count = fineMatches.Count,
            macro_matches = macroMatches.Select(static m => new
            {
                target_origin_x = m.TargetOriginX,
                target_origin_y = m.TargetOriginY,
                width_tiles = m.WidthTiles,
                height_tiles = m.HeightTiles,
                donor_map = m.DonorMap,
                donor_origin_x = m.DonorOriginX,
                donor_origin_y = m.DonorOriginY,
                transform = m.Transform.ToString(),
                score = MathF.Round(m.Score, 6),
                steep_iou = MathF.Round(m.SteepIoU, 6),
                liquid_iou = MathF.Round(m.LiquidIoU, 6),
                cover_iou = MathF.Round(m.CoverIoU, 6),
                walkable_iou = MathF.Round(m.WalkableIoU, 6),
                is_reflection = m.IsReflection,
                rank = m.Rank,
            }).ToArray(),
            fine_matches = fineMatches.Select(static m => new
            {
                target_tile_x = m.TargetTileX,
                target_tile_y = m.TargetTileY,
                donor_map = m.DonorMap,
                donor_tile_x = m.DonorTileX,
                donor_tile_y = m.DonorTileY,
                transform = m.Transform.ToString(),
                score = MathF.Round(m.Score, 6),
                steep_iou = MathF.Round(m.SteepIoU, 6),
                liquid_iou = MathF.Round(m.LiquidIoU, 6),
                cover_iou = MathF.Round(m.CoverIoU, 6),
                walkable_iou = MathF.Round(m.WalkableIoU, 6),
                is_reflection = m.IsReflection,
                rank = m.Rank,
            }).ToArray(),
        };
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, JsonOptions));

        string pairsPath = Path.Combine(fullOutDir, PairsPngFileName);
        WritePairsContactSheet(pairsPath, targetTiles, donorTiles, fineMatches);

        Console.WriteLine(
            $"MPRR donor match complete: targets={targetTiles.Count}, donors={donorTiles.Count}, " +
            $"macroMatches={macroMatches.Count}, fineMatches={fineMatches.Count}");
        Console.WriteLine($"  Wrote matches: {manifestPath}");
        Console.WriteLine($"  Wrote pairs:   {pairsPath}");
        return 0;
    }

    private static bool HasCompanionRootAdt(string directory, string mapName, int tileX, int tileY)
    {
        string unpadded = Path.Combine(directory, $"{mapName}_{tileX}_{tileY}.adt");
        if (File.Exists(unpadded) && new FileInfo(unpadded).Length > 0)
            return true;

        string padded = Path.Combine(directory, $"{mapName}_{tileX:D2}_{tileY:D2}.adt");
        return File.Exists(padded) && new FileInfo(padded).Length > 0;
    }

    private static List<Pm4MprrTileFeatures> LoadMprrFeaturesFromDirectory(
        string directory,
        string mapName,
        int fineRes,
        bool requireCompanionAdt = false)
    {
        string[] pm4Files = Directory.GetFiles(directory, "*.pm4", SearchOption.TopDirectoryOnly);
        Array.Sort(pm4Files, StringComparer.OrdinalIgnoreCase);

        Pm4MprrTileFeatures?[] slots = new Pm4MprrTileFeatures?[pm4Files.Length];

        void LoadAt(int i)
        {
            string file = pm4Files[i];
            if (!TryParsePm4TileCoords(file, out int tileX, out int tileY))
                return;

            if (requireCompanionAdt && !HasCompanionRootAdt(directory, mapName, tileX, tileY))
                return;

            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(file);
            Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (mprrChunk is null || mprrChunk.Payload.Length == 0)
                return;

            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload);
            if (blocks.Count == 0)
                return;

            slots[i] = Pm4MprrTileFeatures.FromBlocks(mapName, tileX, tileY, blocks, fineRes);
        }

        if (pm4Files.Length >= 8)
            Parallel.For(0, pm4Files.Length, LoadAt);
        else
        {
            for (int i = 0; i < pm4Files.Length; i++)
                LoadAt(i);
        }

        List<Pm4MprrTileFeatures> features = new(slots.Length);
        for (int i = 0; i < slots.Length; i++)
        {
            if (slots[i] is { } f)
                features.Add(f);
        }

        return features;
    }

    private static void WritePairsContactSheet(
        string outputPath,
        IReadOnlyList<Pm4MprrTileFeatures> targetTiles,
        IReadOnlyList<Pm4MprrTileFeatures> donorTiles,
        IReadOnlyList<Pm4MprrDonorMatch> fineMatches,
        int maxPairs = 12)
    {
        const int cellPx = 128;
        const int gap = 8;
        const int headerH = 24;
        const int cols = 2; // target left, transformed donor right

        Dictionary<(int X, int Y), Pm4MprrTileFeatures> targetByCoord = new();
        foreach (Pm4MprrTileFeatures t in targetTiles)
            targetByCoord[(t.TileX, t.TileY)] = t;

        Dictionary<(string Map, int X, int Y), Pm4MprrTileFeatures> donorByKey = new(DonorKeyComparer.Instance);
        foreach (Pm4MprrTileFeatures d in donorTiles)
            donorByKey[(d.MapName, d.TileX, d.TileY)] = d;

        List<Pm4MprrDonorMatch> selected = fineMatches
            .OrderByDescending(static m => m.Score)
            .ThenBy(static m => m.Rank)
            .Take(Math.Max(0, maxPairs))
            .ToList();

        int rows = Math.Max(1, selected.Count);
        int width = (cols * cellPx) + ((cols + 1) * gap);
        int height = headerH + (rows * (cellPx + gap)) + gap;

        Rgba32 bg = new(18, 18, 22, 255);
        Rgba32 border = new(96, 102, 114, 255);
        Rgba32 legendSteep = new(235, 80, 50, 255);
        Rgba32 legendLiquid = new(45, 130, 240, 255);
        Rgba32 legendCover = new(245, 220, 45, 255);
        Rgba32 legendWalk = new(62, 104, 68, 255);

        using Image<Rgba32> sheet = new(width, height, bg);

        // Simple color swatch legend in header (Steep, Liquid, Cover, Walkable).
        FillRect(sheet, gap, 6, 12, 12, legendSteep);
        FillRect(sheet, gap + 18, 6, 12, 12, legendLiquid);
        FillRect(sheet, gap + 36, 6, 12, 12, legendCover);
        FillRect(sheet, gap + 54, 6, 12, 12, legendWalk);

        for (int i = 0; i < selected.Count; i++)
        {
            Pm4MprrDonorMatch match = selected[i];
            int y0 = headerH + (i * (cellPx + gap));
            int targetX0 = gap;
            int donorX0 = gap + cellPx + gap;

            if (targetByCoord.TryGetValue((match.TargetTileX, match.TargetTileY), out Pm4MprrTileFeatures? target))
                RenderFeatures(sheet, targetX0, y0, cellPx, target, Pm4D4Transform.Rot0);

            if (donorByKey.TryGetValue((match.DonorMap, match.DonorTileX, match.DonorTileY), out Pm4MprrTileFeatures? donor))
                RenderFeatures(sheet, donorX0, y0, cellPx, donor, match.Transform);

            // Border around target and donor panels; highlight score with bar along top edge.
            DrawBorder(sheet, targetX0, y0, cellPx, cellPx, border);
            DrawBorder(sheet, donorX0, y0, cellPx, cellPx, border);
            int scoreBarW = (int)MathF.Round(Math.Clamp(match.Score, 0f, 1f) * (cellPx - 2));
            Rgba32 barColor = match.IsReflection
                ? new Rgba32(255, 165, 40, 255)
                : new Rgba32(80, 230, 120, 255);
            if (scoreBarW > 0)
                FillRect(sheet, donorX0 + 1, y0 + 1, scoreBarW, 3, barColor);
        }

        sheet.SaveAsPng(outputPath);
    }

    private static void RenderFeatures(
        Image<Rgba32> image,
        int originX,
        int originY,
        int cellPx,
        Pm4MprrTileFeatures features,
        Pm4D4Transform transform)
    {
        int size = features.Size;
        if (size <= 0)
            return;

        Pm4D4Transform inv = transform.Inverse();
        for (int py = 0; py < cellPx; py++)
        {
            int ty = (py * size) / cellPx;
            for (int px = 0; px < cellPx; px++)
            {
                int tx = (px * size) / cellPx;
                (int sx, int sy) = inv.TransformCoords(tx, ty, size);
                int idx = (sy * size) + sx;

                float w = features.Walkable[idx];
                float s = features.Steep[idx];
                float l = features.Liquid[idx];
                float c = features.ObjectCover[idx];

                float r = 20f + (w * 42f) + (s * 225f) + (c * 215f) + (l * 25f);
                float g = 20f + (w * 84f) + (s * 55f) + (c * 195f) + (l * 95f);
                float b = 24f + (w * 44f) + (s * 28f) + (c * 20f) + (l * 220f);

                image[originX + px, originY + py] = new Rgba32(
                    (byte)Math.Clamp((int)MathF.Round(r), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(g), 0, 255),
                    (byte)Math.Clamp((int)MathF.Round(b), 0, 255),
                    255);
            }
        }
    }

    private static void FillRect(Image<Rgba32> image, int x0, int y0, int w, int h, Rgba32 color)
    {
        int x1 = Math.Min(image.Width, x0 + w);
        int y1 = Math.Min(image.Height, y0 + h);
        for (int y = Math.Max(0, y0); y < y1; y++)
        {
            for (int x = Math.Max(0, x0); x < x1; x++)
                image[x, y] = color;
        }
    }

    private static void DrawBorder(Image<Rgba32> image, int x0, int y0, int w, int h, Rgba32 color)
    {
        FillRect(image, x0, y0, w, 1, color);
        FillRect(image, x0, y0 + h - 1, w, 1, color);
        FillRect(image, x0, y0, 1, h, color);
        FillRect(image, x0 + w - 1, y0, 1, h, color);
    }

    private static (string MapName, string Directory) ParseDonorSpec(string spec)
    {
        int eqIdx = spec.IndexOf('=');
        if (eqIdx > 0)
        {
            int slashIdx = spec.IndexOfAny(['/', '\\']);
            if (slashIdx < 0 || eqIdx < slashIdx)
            {
                string explicitName = spec[..eqIdx].Trim();
                string explicitDir = spec[(eqIdx + 1)..].Trim();
                if (!string.IsNullOrWhiteSpace(explicitName) && !string.IsNullOrWhiteSpace(explicitDir))
                    return (explicitName, explicitDir);
            }
        }

        string trimmed = spec.Trim();
        return (GetDirectoryLeafName(trimmed), trimmed);
    }

    private static string GetDirectoryLeafName(string dir)
    {
        string trimmed = dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string leaf = Path.GetFileName(trimmed);
        return string.IsNullOrWhiteSpace(leaf) ? "map" : leaf;
    }

    private static bool TryParsePm4TileCoords(string path, out int tileX, out int tileY)
    {
        Match match = Pm4TileCoordsRegex().Match(Path.GetFileName(path));
        if (match.Success &&
            int.TryParse(match.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(match.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            (uint)tileX < 64u && (uint)tileY < 64u)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static int ParsePositiveInt(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value <= 0)
            throw new ArgumentException($"Option '{name}' requires a positive integer, got '{raw}'.");
        return value;
    }

    private static float ParseFloat(string[] args, string name, float defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || !float.IsFinite(value))
            throw new ArgumentException($"Option '{name}' requires a finite float, got '{raw}'.");
        return value;
    }

    private static IReadOnlyList<string> GetOptions(string[] args, string longName, string? shortName = null)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                values.Add(args[++i]);
        }

        return values;
    }

    private static string? GetOption(string[] args, string longName, string? shortName = null)
    {
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                return args[i + 1];
        }

        return null;
    }

    private sealed class DonorKeyComparer : IEqualityComparer<(string Map, int X, int Y)>
    {
        public static DonorKeyComparer Instance { get; } = new();

        public bool Equals((string Map, int X, int Y) a, (string Map, int X, int Y) b) =>
            a.X == b.X && a.Y == b.Y && string.Equals(a.Map, b.Map, StringComparison.OrdinalIgnoreCase);

        public int GetHashCode((string Map, int X, int Y) key) =>
            HashCode.Combine(StringComparer.OrdinalIgnoreCase.GetHashCode(key.Map), key.X, key.Y);
    }
}
