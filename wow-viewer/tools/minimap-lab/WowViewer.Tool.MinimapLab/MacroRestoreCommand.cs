using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Terrain;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// <c>macro-restore</c>: matches donor minimaps against the canonical development minimap at
/// macro (multi-tile, non-tile-aligned) scale and optionally writes congealed restoration output.
/// Match-only is the default; <c>--apply</c> is required before any ADT or minimap is written.
/// Only 3.0.1 and 0.5.3 donor data is permitted; 3.3.5 is rejected by the provenance guard.
/// </summary>
public static partial class MacroRestoreCommand
{
    private const int MccvVertexCount = 145;
    private const int MccvByteCount = MccvVertexCount * 4;
    private const int MccvFlag = 0x40;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = 33.3333333f;
    private const int MinimapTilePixels = 256;

    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    [GeneratedRegex(@"(3\.3\.5|3_3_5|335)", RegexOptions.IgnoreCase)]
    private static partial Regex ForbiddenEraPattern();

    public static int Run(string[] args)
    {
        string? devMinimaps = GetOption(args, "--development-minimaps");
        IReadOnlyList<string> donorRoots = GetOptions(args, "--donor-minimaps-root");
        string? outDir = GetOption(args, "--out");
        string? minRText = GetOption(args, "--min-r");
        string? windowTilesText = GetOption(args, "--window-tiles");
        string? maxRegionsText = GetOption(args, "--max-regions");
        string? mirrorModesText = GetOption(args, "--mirror-modes");
        (IReadOnlyList<string> donorAdtRoots, IReadOnlyList<string> clientRoots) = ParseAdtSourceOptions(args);
        bool apply = HasFlag(args, "--apply");

        if (string.IsNullOrWhiteSpace(devMinimaps) || donorRoots.Count == 0 || string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine(
                "Error: 'macro-restore' requires --development-minimaps <dir>, --donor-minimaps-root <dir> (repeatable), and --out <dir>.");
            return 2;
        }

        float minR = 0.50f;
        if (minRText is not null &&
            (!float.TryParse(minRText, NumberStyles.Float, CultureInfo.InvariantCulture, out minR) ||
             !float.IsFinite(minR) || minR is < -1f or > 1f))
            throw new ArgumentException($"Invalid --min-r '{minRText}'. Expected a finite value in [-1, 1].");

        int[] windowTiles = [8, 12];
        if (windowTilesText is not null)
        {
            string[] tokens = windowTilesText.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            windowTiles = tokens.Select(t =>
            {
                if (!int.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out int w) || w is < 1 or > 64)
                    throw new ArgumentException($"Invalid --window-tiles entry '{t}'. Expected integers in 1..64.");
                return w;
            }).Distinct().OrderBy(static w => w).ToArray();
            if (windowTiles.Length == 0)
                throw new ArgumentException("--window-tiles contains no valid window sizes.");
        }

        int maxRegions = 24;
        if (maxRegionsText is not null &&
            (!int.TryParse(maxRegionsText, NumberStyles.Integer, CultureInfo.InvariantCulture, out maxRegions) || maxRegions <= 0))
            throw new ArgumentException($"Invalid --max-regions '{maxRegionsText}'. Expected a positive integer.");

        IReadOnlyList<MirrorMode> mirrorModes = ParseMirrorModes(mirrorModesText);

        foreach (string root in donorRoots)
            EnsureCanonicalDonorRoot(root);

        string fullDevMinimaps = Path.GetFullPath(devMinimaps);
        string fullOut = Path.GetFullPath(outDir);
        if (!Directory.Exists(fullDevMinimaps))
            throw new DirectoryNotFoundException($"Development minimap directory does not exist: '{fullDevMinimaps}'.");

        MacroMatchOptions options = new(minR, windowTiles, maxRegions, MirrorModes: mirrorModes);
        IReadOnlyList<MacroRegion> allRegions = MacroMinimapMatcher.MatchAll(fullDevMinimaps, donorRoots, options, Console.Out);
        IReadOnlyList<MacroRegion> regions = FilterSelectedRegions(allRegions, GetOptions(args, "--only-region"));

        Directory.CreateDirectory(fullOut);
        string manifestPath = Path.Combine(fullOut, "macro-matches.json");
        string overlayPath = Path.Combine(fullOut, "macro-matches-overlay.png");
        string pairsPath = Path.Combine(fullOut, "macro-match-pairs.png");

        WriteManifest(manifestPath, fullDevMinimaps, donorRoots, regions, options, apply);
        Console.WriteLine($"Wrote manifest: {manifestPath}");

        MacroMosaic devMosaic = MacroMinimapMatcher.BuildMosaic(fullDevMinimaps, "development");
        WriteOverlayPng(overlayPath, devMosaic, regions);
        Console.WriteLine($"Wrote overlay:  {overlayPath}");

        WritePairSheetPng(pairsPath, fullDevMinimaps, donorRoots, regions);
        Console.WriteLine($"Wrote pairs:    {pairsPath}");

        if (!apply)
        {
            Console.WriteLine("Match-only mode: no ADT or minimap output written (pass --apply to write congealed output).");
            return 0;
        }

        if (donorAdtRoots.Count == 0 && clientRoots.Count == 0)
        {
            Console.Error.WriteLine(
                "Error: --apply requires at least one --donor-adt-root <dir> or --client-root <dir>.");
            return 2;
        }

        ApplyResult result = ApplyCongealedRegions(
            fullDevMinimaps, donorRoots, donorAdtRoots, fullOut, regions, clientRoots);
        Console.WriteLine(
            $"Applied congealed output: realAdtsCopied={result.RealAdtsCopied}, " +
            $"donorTilesWritten={result.DonorTilesWritten}, mccvPaintedTiles={result.MccvPaintedTiles}, " +
            $"skippedRealTiles={result.SkippedRealTiles}, skippedMissingDonorAdts={result.SkippedMissingDonorAdts}, " +
            $"skippedMirroredDonorAdts={result.SkippedMirroredDonorAdts}");
        return 0;
    }

    /// <summary>
    /// Parses the comma-separated <c>--mirror-modes</c> option (default: all four transforms).
    /// </summary>
    internal static IReadOnlyList<MirrorMode> ParseMirrorModes(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [MirrorMode.None, MirrorMode.FlipX, MirrorMode.FlipY, MirrorMode.Rotate180];

        List<MirrorMode> modes = [];
        foreach (string token in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            MirrorMode mode = token.ToLowerInvariant() switch
            {
                "none" => MirrorMode.None,
                "flipx" => MirrorMode.FlipX,
                "flipy" => MirrorMode.FlipY,
                "rot180" or "rotate180" => MirrorMode.Rotate180,
                _ => throw new ArgumentException(
                    $"Invalid --mirror-modes entry '{token}'. Expected none,flipx,flipy,rot180."),
            };
            if (!modes.Contains(mode))
                modes.Add(mode);
        }
        if (modes.Count == 0)
            throw new ArgumentException("--mirror-modes contains no valid modes.");
        return modes;
    }

    internal static string FormatMirrorMode(MirrorMode mode) => MacroMatchOptions.FormatMirrorMode(mode);

    /// <summary>
    /// Parses and provenance-checks the repeatable donor ADT source options. Loose
    /// <c>--donor-adt-root</c> and client MPQ <c>--client-root</c> may be combined freely.
    /// </summary>
    internal static (IReadOnlyList<string> DonorAdtRoots, IReadOnlyList<string> ClientRoots)
        ParseAdtSourceOptions(string[] args)
    {
        IReadOnlyList<string> donorAdtRoots = GetOptions(args, "--donor-adt-root");
        IReadOnlyList<string> clientRoots = GetOptions(args, "--client-root");
        foreach (string root in donorAdtRoots)
            EnsureCanonicalDonorRoot(root);
        foreach (string root in clientRoots)
            EnsureCanonicalDonorRoot(root);
        return (donorAdtRoots, clientRoots);
    }

    /// <summary>
    /// Canonical provenance guard: 3.3.5 donor data is forbidden by the 2026-12-27 restoration
    /// contract; only 3.0.1 and 0.5.3 donor roots are accepted.
    /// </summary>
    public static void EnsureCanonicalDonorRoot(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string full = Path.GetFullPath(path);
        if (ForbiddenEraPattern().IsMatch(full.Replace('\\', '/')))
            throw new ArgumentException(
                $"3.3.5 donor data is forbidden by the restoration contract (3.0.1 and 0.5.3 only): '{full}'.");
        if (!Directory.Exists(full))
            throw new DirectoryNotFoundException($"Donor root does not exist: '{full}'.");
    }

    private static IReadOnlyList<MacroRegion> FilterSelectedRegions(
        IReadOnlyList<MacroRegion> all,
        IReadOnlyList<string> selections)
    {
        if (selections.Count == 0) return all;
        HashSet<int> indices = [];
        foreach (string raw in selections)
        {
            foreach (string part in raw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!int.TryParse(part, NumberStyles.Integer, CultureInfo.InvariantCulture, out int idx) || idx < 1 || idx > all.Count)
                    throw new ArgumentException($"Invalid --only-region '{part}'. Expected 1..{all.Count}.");
                indices.Add(idx);
            }
        }
        return all.Where((_, i) => indices.Contains(i + 1)).ToList();
    }

    public static void WriteManifest(
        string path,
        string developmentMinimaps,
        IReadOnlyList<string> donorRoots,
        IReadOnlyList<MacroRegion> regions,
        MacroMatchOptions options,
        bool applied)
    {
        var manifest = new
        {
            generated_utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            development_minimaps = developmentMinimaps,
            donor_minimaps_roots = donorRoots.Select(Path.GetFullPath).ToArray(),
            min_r = options.MinR,
            window_tiles = options.EffectiveWindowTiles,
            mirror_modes = options.EffectiveMirrorModes.Select(FormatMirrorMode).ToArray(),
            max_regions = options.MaxRegions,
            applied,
            region_count = regions.Count,
            regions = regions.Select(static r => new
            {
                donor_map = r.DonorMap,
                donor_era = r.DonorEra,
                donor_minimaps_root = r.DonorMinimapRoot,
                mirror_mode = FormatMirrorMode(r.Mirror),
                window_tiles = r.WindowTiles,
                correlation = MathF.Round(r.Correlation, 6),
                offset_tiles = new[] { Math.Round(r.OffsetXTiles, 4), Math.Round(r.OffsetYTiles, 4) },
                dev_px = new[] { r.DevPixelX, r.DevPixelY },
                donor_px = new[] { r.DonorPixelX, r.DonorPixelY },
                dev_tiles = new[] { r.DevTileMinX, r.DevTileMaxX, r.DevTileMinY, r.DevTileMaxY },
                donor_tiles = new[] { r.DonorTileMinX, r.DonorTileMaxX, r.DonorTileMinY, r.DonorTileMaxY },
                tile_count = r.TileCount,
                valid_pixels = r.ValidPixels,
            }).ToArray(),
        };

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(manifest, JsonOptions));
    }

    /// <summary>
    /// Renders the development mosaic with one colored rectangle per selected congealed region.
    /// </summary>
    public static void WriteOverlayPng(string path, MacroMosaic devMosaic, IReadOnlyList<MacroRegion> regions)
    {
        int side = devMosaic.SidePixels;
        int ppt = devMosaic.PixelsPerTile;
        using Image<Rgba32> image = new(side, side);
        float[] lum = devMosaic.Luminance;

        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < side; y++)
            {
                Span<Rgba32> row = accessor.GetRowSpan(y);
                for (int x = 0; x < side; x++)
                {
                    byte v = (byte)Math.Clamp((int)MathF.Round(lum[(y * side) + x]), 0, 255);
                    row[x] = new Rgba32(v, v, v, 255);
                }
            }
        });

        Rgba32[] palette =
        [
            new(255, 64, 64, 255), new(64, 255, 128, 255), new(64, 160, 255, 255),
            new(255, 220, 64, 255), new(255, 96, 255, 255), new(64, 255, 255, 255),
            new(255, 160, 64, 255), new(180, 128, 255, 255),
        ];

        for (int i = 0; i < regions.Count; i++)
        {
            MacroRegion r = regions[i];
            Rgba32 color = palette[i % palette.Length];
            int x0 = Math.Clamp(r.DevPixelX, 0, side - 1);
            int y0 = Math.Clamp(r.DevPixelY, 0, side - 1);
            int x1 = Math.Clamp(r.DevPixelX + (r.WindowTiles * ppt) - 1, 0, side - 1);
            int y1 = Math.Clamp(r.DevPixelY + (r.WindowTiles * ppt) - 1, 0, side - 1);
            DrawRect(image, x0, y0, x1, y1, color, 2);
            DrawIndex(image, x0 + 3, y0 + 3, i + 1, color);
        }

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        image.SaveAsPng(path);
    }

    /// <summary>
    /// Renders side-by-side dev (left) and donor (right) patches for the top selected regions
    /// directly from the actual minimap PNGs, with map/era/r/offset labels so matches can be
    /// visually verified before <c>--apply</c>.
    /// </summary>
    public static void WritePairSheetPng(
        string path,
        string developmentMinimaps,
        IReadOnlyList<string> donorMinimapRoots,
        IReadOnlyList<MacroRegion> regions,
        int maxPairs = 8)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentException.ThrowIfNullOrWhiteSpace(developmentMinimaps);
        ArgumentNullException.ThrowIfNull(donorMinimapRoots);
        ArgumentNullException.ThrowIfNull(regions);

        const int patchPx = 256;
        const int labelWidth = 360;
        const int gap = 8;
        const int headerHeight = 28;
        int count = Math.Clamp(maxPairs, 0, regions.Count);
        int rowHeight = patchPx + gap;
        int width = labelWidth + (patchPx * 2) + (gap * 3);
        int height = headerHeight + (count * rowHeight) + gap;

        Rgba32 background = new(18, 18, 22, 255);
        Rgba32 textColor = new(245, 225, 90, 255);
        Rgba32 borderColor = new(90, 90, 100, 255);
        using Image<Rgba32> sheet = new(width, height, background);
        DrawText(sheet, 8, 7, "DEV (LEFT)  |  DONOR (RIGHT)  |  STRUCTURAL MATCH PAIRS", textColor, 2);

        Dictionary<string, Rgba32[]> tileCache = new(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < count; i++)
        {
            MacroRegion r = regions[i];
            int rowY = headerHeight + (i * rowHeight);
            int devX = labelWidth;
            int donorX = devX + patchPx + gap;

            DrawText(sheet, 8, rowY + 8, $"#{i + 1} {r.DonorMap.ToUpperInvariant()} ({r.DonorEra})", textColor, 2);
            DrawText(sheet, 8, rowY + 28, $"R={r.Correlation:F3} W={r.WindowTiles}", textColor, 2);
            DrawText(sheet, 8, rowY + 48,
                $"OFF=({FormatOffset(r.OffsetXTiles)},{FormatOffset(r.OffsetYTiles)})", textColor, 2);
            DrawText(sheet, 8, rowY + 68,
                $"DEV=[{r.DevTileMinX}..{r.DevTileMaxX},{r.DevTileMinY}..{r.DevTileMaxY}]", textColor, 2);
            DrawText(sheet, 8, rowY + 88,
                $"DON=[{r.DonorTileMinX}..{r.DonorTileMaxX},{r.DonorTileMinY}..{r.DonorTileMaxY}]", textColor, 2);
            DrawText(sheet, 8, rowY + 108, $"VALID={r.ValidPixels}", textColor, 2);
            DrawText(sheet, 8, rowY + 128, $"MIRROR={FormatMirrorMode(r.Mirror)}", textColor, 2);

            RenderPatch(sheet, devX, rowY, patchPx, developmentMinimaps, "development",
                r.DevPixelX, r.DevPixelY, r.WindowTiles, MirrorMode.None, tileCache);
            string donorDir = ResolveDonorMapDir(donorMinimapRoots, r.DonorMinimapRoot, r.DonorMap);
            RenderPatch(sheet, donorX, rowY, patchPx, donorDir, r.DonorMap,
                r.DonorPixelX, r.DonorPixelY, r.WindowTiles, r.Mirror, tileCache);
            DrawRect(sheet, devX, rowY, devX + patchPx - 1, rowY + patchPx - 1, borderColor, 1);
            DrawRect(sheet, donorX, rowY, donorX + patchPx - 1, rowY + patchPx - 1, borderColor, 1);
        }

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        sheet.SaveAsPng(path);
    }

    private static string FormatOffset(double value) =>
        value.ToString("+0.00;-0.00;0.00", CultureInfo.InvariantCulture);

    private static string ResolveDonorMapDir(
        IReadOnlyList<string> donorMinimapRoots, string preferredRoot, string map)
    {
        foreach (string rawRoot in new[] { preferredRoot }.Concat(donorMinimapRoots))
        {
            if (string.IsNullOrWhiteSpace(rawRoot))
                continue;
            string root = Path.GetFullPath(rawRoot);
            string mapDir = Path.Combine(root, map);
            if (Directory.Exists(mapDir))
                return mapDir;
            if (Path.GetFileName(root).Equals(map, StringComparison.OrdinalIgnoreCase))
                return root;
        }
        return Path.Combine(Path.GetFullPath(preferredRoot), map);
    }

    private static void RenderPatch(
        Image<Rgba32> target, int dstX, int dstY, int patchPx,
        string minimapsDir, string mapName, int mosaicPixelX, int mosaicPixelY,
        int windowTiles, MirrorMode mirror, Dictionary<string, Rgba32[]> tileCache)
    {
        const int sourceTilePixels = 256;
        int scale = sourceTilePixels / MacroMinimapMatcher.PixelsPerTile;
        long srcX0 = (long)mosaicPixelX * scale;
        long srcY0 = (long)mosaicPixelY * scale;
        long srcSize = (long)windowTiles * sourceTilePixels;
        Rgba32 missing = new(16, 16, 16, 255);

        for (int dy = 0; dy < patchPx; dy++)
        {
            for (int dx = 0; dx < patchPx; dx++)
            {
                MacroMinimapMatcher.MirrorCoordinate(dx, dy, patchPx, mirror, out int sampleDx, out int sampleY);
                int sx = (int)(srcX0 + ((sampleDx * srcSize) / patchPx));
                int sy = (int)(srcY0 + ((sampleY * srcSize) / patchPx));
                int tx = sx / sourceTilePixels;
                int ty = sy / sourceTilePixels;
                int lx = sx % sourceTilePixels;
                int ly = sy % sourceTilePixels;
                string tilePath = Path.Combine(minimapsDir, $"{mapName}_{tx}_{ty}.png");
                Rgba32[]? tile = LoadTileRgba(tilePath, tileCache);
                target[dstX + dx, dstY + dy] = tile is not null
                    ? tile[(ly * sourceTilePixels) + lx]
                    : missing;
            }
        }
    }

    private static Rgba32[]? LoadTileRgba(string path, Dictionary<string, Rgba32[]> cache)
    {
        if (cache.TryGetValue(path, out Rgba32[]? cached))
            return cached;
        if (!File.Exists(path))
        {
            cache[path] = null!;
            return null;
        }

        using Image<Rgba32> image = Image.Load<Rgba32>(path);
        if (image.Width != 256 || image.Height != 256)
            image.Mutate(ctx => ctx.Resize(256, 256, KnownResamplers.Bicubic));

        Rgba32[] pixels = new Rgba32[256 * 256];
        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < 256; y++)
                accessor.GetRowSpan(y).CopyTo(pixels.AsSpan(y * 256, 256));
        });
        cache[path] = pixels;
        return pixels;
    }

    public sealed record ApplyResult(
        int RealAdtsCopied,
        int DonorTilesWritten,
        int MccvPaintedTiles,
        int SkippedRealTiles,
        int SkippedMissingDonorAdts,
        int SkippedMirroredDonorAdts = 0);

    /// <summary>
    /// Copies canonical <c>original_development</c> ADTs verbatim, then writes each selected
    /// congealed macro region from whole donor ADTs at the matched offset into tiles that have
    /// no real ADT. Chunks lacking texturing receive MCCV painted from the donor minimap.
    /// No fusion, no chunk quilting, and no texture carry-over from non-matching chunks.
    /// </summary>
    public static ApplyResult ApplyCongealedRegions(
        string developmentMinimapsDir,
        IReadOnlyList<string> donorMinimapRoots,
        IReadOnlyList<string> donorAdtRoots,
        string outDir,
        IReadOnlyList<MacroRegion> regions,
        IReadOnlyList<string>? clientRoots = null)
    {
        string devMapsDir = Path.GetFullPath(
            Path.Combine(developmentMinimapsDir, "..", "..", "Maps", "development"));
        if (!Directory.Exists(devMapsDir))
            throw new DirectoryNotFoundException(
                $"Canonical development ADT directory derived from --development-minimaps does not exist: '{devMapsDir}'.");

        string outMapsDir = Path.Combine(outDir, "World", "Maps", "development");
        string outMinimapsDir = Path.Combine(outDir, "World", "Textures", "Minimap");
        Directory.CreateDirectory(outMapsDir);
        Directory.CreateDirectory(outMinimapsDir);

        List<ViewerClientSession> clientSessions = [];
        try
        {
            if (clientRoots is not null)
            {
                foreach (string rawRoot in clientRoots)
                {
                    EnsureCanonicalDonorRoot(rawRoot);
                    clientSessions.Add(new ViewerClientSession(rawRoot));
                }
            }

            int realAdtsCopied = 0;
            HashSet<(int X, int Y)> realTiles = [];
            foreach (string file in Directory.EnumerateFiles(devMapsDir)
                .Where(static f => f.EndsWith(".adt", StringComparison.OrdinalIgnoreCase) ||
                                   f.EndsWith(".wdl", StringComparison.OrdinalIgnoreCase) ||
                                   f.EndsWith(".wdt", StringComparison.OrdinalIgnoreCase))
                .OrderBy(static f => f, StringComparer.OrdinalIgnoreCase))
            {
                string name = Path.GetFileName(file);
                File.Copy(file, Path.Combine(outMapsDir, name), overwrite: true);
                realAdtsCopied++;
                if (TryParseDevelopmentAdtTile(name, out int x, out int y))
                    realTiles.Add((x, y));
            }

            int donorTilesWritten = 0, mccvPaintedTiles = 0, skippedReal = 0, skippedMissing = 0;
            int skippedMirroredDonorAdts = 0;
            HashSet<(int X, int Y)> written = [];

            foreach (MacroRegion region in regions)
            {
                for (int ty = region.DevTileMinY; ty <= region.DevTileMaxY; ty++)
                {
                    for (int tx = region.DevTileMinX; tx <= region.DevTileMaxX; tx++)
                    {
                        if (tx < 0 || tx >= 64 || ty < 0 || ty >= 64)
                            continue;
                        if (realTiles.Contains((tx, ty)) || written.Contains((tx, ty)))
                        {
                            skippedReal++;
                            continue;
                        }

                        TransformDonorTileCoordinate(region, tx, ty, out int dtx, out int dty);
                        byte[]? minimapRgb = TryLoadDonorMinimapRgb(donorMinimapRoots, region.DonorMap, dtx, dty);
                        byte[]? orientedRgb = minimapRgb is null
                            ? null
                            : ApplyMirrorToRgb(minimapRgb, MinimapTilePixels, MinimapTilePixels, region.Mirror);

                        // A reflected donor ADT would require reflecting MCSE doodad placements,
                        // WMO transforms, vertex normals and liquid/alpha layers together; that
                        // transform is not implemented here. Skip the ADT copy for mirrored
                        // regions rather than emitting a wrong-orientation ADT, while still
                        // writing the reflected donor minimap PNG.
                        if (region.Mirror != MirrorMode.None)
                        {
                            if (orientedRgb is not null)
                                WriteRgbMinimapPng(Path.Combine(outMinimapsDir, $"development_{tx}_{ty}.png"), orientedRgb);
                            skippedMirroredDonorAdts++;
                            written.Add((tx, ty));
                            continue;
                        }

                        if (!TryResolveDonorAdtFamily(donorAdtRoots, clientSessions, region.DonorMap, dtx, dty,
                            out byte[]? rootBytes, out byte[]? tex0Bytes, out byte[]? obj0Bytes))
                        {
                            skippedMissing++;
                            continue;
                        }

                        LkAdtData donor = LkAdtReader.Read(rootBytes!, tex0Bytes, obj0Bytes, tx, ty);
                        bool painted = false;

                        List<LkMcnkData> chunks = new(donor.Chunks.Count);
                        foreach (LkMcnkData chunk in donor.Chunks)
                        {
                            float posX = MapOrigin - (ty * TileSize) - (chunk.IndexY * ChunkSize);
                            float posY = MapOrigin - (tx * TileSize) - (chunk.IndexX * ChunkSize);
                            byte[]? mccv = chunk.MccvColors;
                            if ((chunk.Layers.Count == 0 || chunk.NLayers == 0) &&
                                (mccv is null || mccv.Length < MccvByteCount) &&
                                orientedRgb is not null)
                            {
                                mccv = PaintMccvFromMinimap(orientedRgb, chunk.IndexX, chunk.IndexY);
                                painted = true;
                            }

                            chunks.Add(new LkMcnkData
                            {
                                IndexX = chunk.IndexX,
                                IndexY = chunk.IndexY,
                                Flags = mccv is { Length: >= MccvByteCount } ? chunk.Flags | MccvFlag : chunk.Flags,
                                AreaId = chunk.AreaId,
                                NLayers = chunk.NLayers,
                                HoleMask = chunk.HoleMask,
                                BaseHeight = chunk.BaseHeight,
                                Heights = chunk.Heights,
                                Normals = chunk.Normals,
                                ShadowMap = chunk.ShadowMap,
                                AlphaMapData = chunk.AlphaMapData,
                                AlphaMapSize = chunk.AlphaMapSize,
                                Layers = chunk.Layers,
                                DoodadRefs = chunk.DoodadRefs,
                                WorldModelRefs = chunk.WorldModelRefs,
                                LiquidData = chunk.LiquidData,
                                MccvColors = mccv,
                                MclvLighting = chunk.MclvLighting,
                                McseData = chunk.McseData,
                                PosX = posX,
                                PosY = posY,
                            });
                        }

                        LkAdtData relocated = new()
                        {
                            MapName = "development",
                            TileX = tx,
                            TileY = ty,
                            TextureNames = donor.TextureNames,
                            ModelNames = donor.ModelNames,
                            WorldModelNames = donor.WorldModelNames,
                            ModelPlacements = donor.ModelPlacements,
                            WorldModelPlacements = donor.WorldModelPlacements,
                            Chunks = chunks,
                            MhdrFlags = donor.MhdrFlags,
                            MfboFlightBounds = donor.MfboFlightBounds,
                        };

                        LkAdtWriter.Write(Path.Combine(outMapsDir, $"development_{tx}_{ty}.adt"), relocated);
                        written.Add((tx, ty));
                        donorTilesWritten++;
                        if (painted)
                            mccvPaintedTiles++;

                        if (minimapRgb is not null && orientedRgb is not null)
                        {
                            string? donorMinimapPath = TryResolveDonorMinimapPath(donorMinimapRoots, region.DonorMap, dtx, dty);
                            if (donorMinimapPath is not null && region.Mirror == MirrorMode.None)
                                File.Copy(donorMinimapPath, Path.Combine(outMinimapsDir, $"development_{tx}_{ty}.png"), overwrite: true);
                            else
                                WriteRgbMinimapPng(Path.Combine(outMinimapsDir, $"development_{tx}_{ty}.png"), orientedRgb);
                        }
                    }
                }
            }

            return new ApplyResult(
                realAdtsCopied, donorTilesWritten, mccvPaintedTiles, skippedReal, skippedMissing,
                skippedMirroredDonorAdts);
        }
        finally
        {
            foreach (ViewerClientSession session in clientSessions)
                session.Dispose();
        }
    }

    /// <summary>
    /// Maps a development tile inside a matched region to the corresponding donor tile after
    /// applying the region's mirror transform to its square donor window.
    /// </summary>
    internal static void TransformDonorTileCoordinate(
        MacroRegion region, int devTileX, int devTileY, out int donorTileX, out int donorTileY)
    {
        ArgumentNullException.ThrowIfNull(region);
        int size = Math.Max(1, region.WindowTiles);
        MacroMinimapMatcher.MirrorCoordinate(
            devTileX - region.DevTileMinX, devTileY - region.DevTileMinY, size, region.Mirror,
            out int localX, out int localY);
        donorTileX = region.DonorTileMinX + localX;
        donorTileY = region.DonorTileMinY + localY;
    }

    /// <summary>
    /// Applies a reflection to a packed RGB minimap tile (used for MCCV painting and mirrored
    /// minimap output), consistent with the feature/validity reflection used by the matcher.
    /// </summary>
    internal static byte[] ApplyMirrorToRgb(byte[] rgb, int width, int height, MirrorMode mirror)
    {
        ArgumentNullException.ThrowIfNull(rgb);
        if (width <= 0 || height <= 0 || rgb.Length < width * height * 3)
            throw new ArgumentException("Invalid RGB minimap dimensions.", nameof(rgb));
        if (mirror == MirrorMode.None)
            return rgb;

        byte[] result = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            int srcY = mirror is MirrorMode.FlipY or MirrorMode.Rotate180 ? (height - 1) - y : y;
            for (int x = 0; x < width; x++)
            {
                int srcX = mirror is MirrorMode.FlipX or MirrorMode.Rotate180 ? (width - 1) - x : x;
                int src = ((srcY * width) + srcX) * 3;
                int dst = ((y * width) + x) * 3;
                result[dst + 0] = rgb[src + 0];
                result[dst + 1] = rgb[src + 1];
                result[dst + 2] = rgb[src + 2];
            }
        }
        return result;
    }

    private static void WriteRgbMinimapPng(string path, byte[] rgb)
    {
        using Image<Rgba32> image = new(MinimapTilePixels, MinimapTilePixels);
        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < MinimapTilePixels; y++)
            {
                Span<Rgba32> row = accessor.GetRowSpan(y);
                int src = y * MinimapTilePixels * 3;
                for (int x = 0; x < MinimapTilePixels; x++)
                {
                    row[x] = new Rgba32(rgb[src + (x * 3)], rgb[src + (x * 3) + 1], rgb[src + (x * 3) + 2], 255);
                }
            }
        });
        image.SaveAsPng(path);
    }

    internal static bool TryParseDevelopmentAdtTile(string fileName, out int x, out int y)
    {
        x = y = 0;
        if (!fileName.StartsWith("development_", StringComparison.OrdinalIgnoreCase) ||
            !fileName.EndsWith(".adt", StringComparison.OrdinalIgnoreCase))
            return false;
        string stem = fileName[..^4];
        string[] parts = stem.Split('_');
        return parts.Length == 3 &&
            int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out x) &&
            int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out y) &&
            x is >= 0 and < 64 && y is >= 0 and < 64;
    }

    private static bool TryResolveDonorAdtFamily(
        IReadOnlyList<string> roots,
        IReadOnlyList<ViewerClientSession> clientSessions,
        string map, int x, int y,
        out byte[]? rootBytes, out byte[]? tex0Bytes, out byte[]? obj0Bytes)
    {
        rootBytes = tex0Bytes = obj0Bytes = null;
        foreach (string rawRoot in roots)
        {
            string root = Path.GetFullPath(rawRoot);
            string? mapDir = Directory.Exists(Path.Combine(root, map))
                ? Path.Combine(root, map)
                : (Path.GetFileName(root).Equals(map, StringComparison.OrdinalIgnoreCase) ? root : null);
            if (mapDir is null)
                continue;

            string stem = Path.Combine(mapDir, $"{map}_{x}_{y}");
            if (File.Exists(stem + ".adt"))
            {
                rootBytes = File.ReadAllBytes(stem + ".adt");
                tex0Bytes = File.Exists(stem + "_tex0.adt") ? File.ReadAllBytes(stem + "_tex0.adt") : null;
                obj0Bytes = File.Exists(stem + "_obj0.adt") ? File.ReadAllBytes(stem + "_obj0.adt") : null;
                return true;
            }
        }

        foreach (ViewerClientSession session in clientSessions)
        {
            if (TryReadClientAdtFamily(session, map, x, y, out rootBytes, out tex0Bytes, out obj0Bytes))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Reads one donor ADT family from a client root via <see cref="ViewerClientSession"/>
    /// (<see cref="MpqArchiveCatalog"/> + <see cref="LayeredMd5TranslateIndex"/>). Standard LK
    /// clients expose root/<c>_tex0</c>/<c>_obj0</c> ADTs; Alpha 0.5.3 clients store tile payloads
    /// inside the map WDT, which are converted to an LK ADT byte payload on read.
    /// </summary>
    public static bool TryReadClientAdtFamily(
        ViewerClientSession session, string map, int x, int y,
        out byte[]? rootBytes, out byte[]? tex0Bytes, out byte[]? obj0Bytes)
    {
        ArgumentNullException.ThrowIfNull(session);
        rootBytes = tex0Bytes = obj0Bytes = null;
        string mapDir = $@"World\Maps\{map}";
        string stem = $@"{mapDir}\{map}_{x}_{y}";

        byte[]? root = ReadClientMapFile(session, mapDir, stem + ".adt");
        if (root is not null)
        {
            rootBytes = root;
            tex0Bytes = ReadClientMapFile(session, mapDir, stem + "_tex0.adt");
            obj0Bytes = ReadClientMapFile(session, mapDir, stem + "_obj0.adt");
            return true;
        }

        string wdtVirtual = $@"{mapDir}\{map}.wdt";
        byte[]? wdtBytes = session.ReadFile(wdtVirtual);
        if (wdtBytes is { Length: > 0 } && AlphaWdtReader.IsAlphaWdt(wdtBytes) &&
            AlphaWdtReader.TryReadTile(wdtBytes, x, y, wdtVirtual, out AlphaTileData? alphaTile) &&
            alphaTile is not null)
        {
            rootBytes = LkAdtWriter.Build(AlphaToLkConverter.ConvertTile(alphaTile, x, y));
            return true;
        }

        return false;
    }

    private static byte[]? ReadClientMapFile(ViewerClientSession session, string mapDir, string virtualPath)
    {
        byte[]? direct = session.ReadFile(virtualPath);
        if (direct is { Length: > 0 })
            return direct;

        // Hashed ADT paths from layered md5translate.txt / .trs (same pattern as
        // DonorAdtHeightProbe.ResolveAdt, backed by ViewerClientSession's layered index).
        string plain = virtualPath.Replace('\\', '/');
        foreach (string hash in session.LayeredMd5Index.GetHashCandidates(plain))
        {
            foreach (string candidate in new[] { hash, $@"{mapDir}\{hash}", $"{hash}.adt" })
            {
                byte[]? bytes = session.ReadFile(candidate);
                if (bytes is { Length: > 0 })
                    return bytes;
            }
        }
        return null;
    }

    private static string? TryResolveDonorMinimapPath(IReadOnlyList<string> roots, string map, int x, int y)
    {
        foreach (string rawRoot in roots)
        {
            string root = Path.GetFullPath(rawRoot);
            string? mapDir = Directory.Exists(Path.Combine(root, map))
                ? Path.Combine(root, map)
                : (Path.GetFileName(root).Equals(map, StringComparison.OrdinalIgnoreCase) ? root : null);
            if (mapDir is null)
                continue;
            string path = Path.Combine(mapDir, $"{map}_{x}_{y}.png");
            if (File.Exists(path))
                return path;
        }
        return null;
    }

    private static byte[]? TryLoadDonorMinimapRgb(IReadOnlyList<string> roots, string map, int x, int y)
    {
        string? path = TryResolveDonorMinimapPath(roots, map, x, y);
        if (path is null)
            return null;

        using Image<Rgba32> image = Image.Load<Rgba32>(path);
        if (image.Width != MinimapTilePixels || image.Height != MinimapTilePixels)
            image.Mutate(ctx => ctx.Resize(MinimapTilePixels, MinimapTilePixels, KnownResamplers.Bicubic));

        byte[] rgb = new byte[MinimapTilePixels * MinimapTilePixels * 3];
        image.ProcessPixelRows(accessor =>
        {
            for (int row = 0; row < MinimapTilePixels; row++)
            {
                Span<Rgba32> span = accessor.GetRowSpan(row);
                int dst = row * MinimapTilePixels * 3;
                for (int col = 0; col < MinimapTilePixels; col++)
                {
                    Rgba32 px = span[col];
                    rgb[dst + (col * 3) + 0] = px.R;
                    rgb[dst + (col * 3) + 1] = px.G;
                    rgb[dst + (col * 3) + 2] = px.B;
                }
            }
        });
        return rgb;
    }

    /// <summary>
    /// Paints a 145-vertex (580-byte BGRA) MCCV payload for one 8x8 chunk by bilinearly
    /// sampling the 256x256 donor minimap at the canonical 145-vertex MCVT lattice.
    /// </summary>
    internal static byte[] PaintMccvFromMinimap(byte[] minimapRgb, int chunkX, int chunkY)
    {
        if (minimapRgb.Length < MinimapTilePixels * MinimapTilePixels * 3)
            throw new ArgumentException("Expected 256x256 RGB minimap data.", nameof(minimapRgb));

        byte[] mccv = new byte[MccvByteCount];
        const float minimapScale = (MinimapTilePixels - 1) / 256f;
        for (int i = 0; i < MccvVertexCount; i++)
        {
            TerrainVertexLattice.ResolveDenseCoordinates(chunkX, chunkY, i, out int sampleX, out int sampleY);
            SampleBilinear(minimapRgb, sampleX * minimapScale, sampleY * minimapScale, out float r, out float g, out float b);
            int off = i * 4;
            // MCCV is BGRA with ~127.5 neutral (shader multiplies by 2.0).
            mccv[off + 0] = EncodeMccvChannel(b);
            mccv[off + 1] = EncodeMccvChannel(g);
            mccv[off + 2] = EncodeMccvChannel(r);
            mccv[off + 3] = 255;
        }
        return mccv;
    }

    private static void SampleBilinear(byte[] rgb, float x, float y, out float r, out float g, out float b)
    {
        int x0 = Math.Clamp((int)MathF.Floor(x), 0, MinimapTilePixels - 1);
        int y0 = Math.Clamp((int)MathF.Floor(y), 0, MinimapTilePixels - 1);
        int x1 = Math.Min(x0 + 1, MinimapTilePixels - 1);
        int y1 = Math.Min(y0 + 1, MinimapTilePixels - 1);
        float fx = Math.Clamp(x - x0, 0f, 1f);
        float fy = Math.Clamp(y - y0, 0f, 1f);
        float w00 = (1f - fx) * (1f - fy), w10 = fx * (1f - fy);
        float w01 = (1f - fx) * fy, w11 = fx * fy;

        int i00 = ((y0 * MinimapTilePixels) + x0) * 3;
        int i10 = ((y0 * MinimapTilePixels) + x1) * 3;
        int i01 = ((y1 * MinimapTilePixels) + x0) * 3;
        int i11 = ((y1 * MinimapTilePixels) + x1) * 3;

        r = (rgb[i00] * w00) + (rgb[i10] * w10) + (rgb[i01] * w01) + (rgb[i11] * w11);
        g = (rgb[i00 + 1] * w00) + (rgb[i10 + 1] * w10) + (rgb[i01 + 1] * w01) + (rgb[i11 + 1] * w11);
        b = (rgb[i00 + 2] * w00) + (rgb[i10 + 2] * w10) + (rgb[i01 + 2] * w01) + (rgb[i11 + 2] * w11);
    }

    private static byte EncodeMccvChannel(float value) =>
        (byte)Math.Clamp((int)MathF.Round(Math.Clamp(value / 255f, 0f, 1f) * 127.5f), 0, 255);

    private static void DrawRect(Image<Rgba32> image, int x0, int y0, int x1, int y1, Rgba32 color, int thickness)
    {
        for (int t = 0; t < thickness; t++)
        {
            for (int x = x0; x <= x1; x++)
            {
                SetPixel(image, x, y0 + t, color);
                SetPixel(image, x, y1 - t, color);
            }
            for (int y = y0; y <= y1; y++)
            {
                SetPixel(image, x0 + t, y, color);
                SetPixel(image, x1 - t, y, color);
            }
        }
    }

    private static void SetPixel(Image<Rgba32> image, int x, int y, Rgba32 color)
    {
        if (x >= 0 && x < image.Width && y >= 0 && y < image.Height)
            image[x, y] = color;
    }

    private static readonly byte[,] DigitFont = new byte[,]
    {
        { 7, 5, 5, 5, 7 }, // 0
        { 2, 6, 2, 2, 7 }, // 1
        { 7, 1, 7, 4, 7 }, // 2
        { 7, 1, 7, 1, 7 }, // 3
        { 5, 5, 7, 1, 1 }, // 4
        { 7, 4, 7, 1, 7 }, // 5
        { 7, 4, 7, 5, 7 }, // 6
        { 7, 1, 2, 2, 2 }, // 7
        { 7, 5, 7, 5, 7 }, // 8
        { 7, 5, 7, 1, 7 }, // 9
    };

    private static void DrawIndex(Image<Rgba32> image, int x, int y, int index, Rgba32 color)
    {
        foreach (char ch in index.ToString(CultureInfo.InvariantCulture))
        {
            int digit = ch - '0';
            for (int row = 0; row < 5; row++)
            {
                for (int col = 0; col < 3; col++)
                {
                    if ((DigitFont[digit, row] & (1 << (2 - col))) != 0)
                        SetPixel(image, x + col, y + row, color);
                }
            }
            x += 4;
        }
    }

    private static readonly Dictionary<char, string[]> Font5x7 = new()
    {
        ['A'] = [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        ['B'] = ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
        ['C'] = [".####", "#....", "#....", "#....", "#....", "#....", ".####"],
        ['D'] = ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
        ['E'] = ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
        ['F'] = ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
        ['G'] = [".####", "#....", "#....", "#.###", "#...#", "#...#", ".###."],
        ['H'] = ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        ['I'] = ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
        ['J'] = ["..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."],
        ['K'] = ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
        ['L'] = ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
        ['M'] = ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
        ['N'] = ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
        ['O'] = [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        ['P'] = ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
        ['Q'] = [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
        ['R'] = ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
        ['S'] = [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
        ['T'] = ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
        ['U'] = ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        ['V'] = ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
        ['W'] = ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
        ['X'] = ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
        ['Y'] = ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
        ['Z'] = ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
        ['0'] = [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
        ['1'] = ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
        ['2'] = [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
        ['3'] = ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
        ['4'] = ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
        ['5'] = ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
        ['6'] = [".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."],
        ['7'] = ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
        ['8'] = [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
        ['9'] = [".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."],
        [' '] = [".....", ".....", ".....", ".....", ".....", ".....", "....."],
        ['.'] = [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
        [','] = [".....", ".....", ".....", ".....", ".##..", ".##..", ".#..."],
        ['-'] = [".....", ".....", ".....", "#####", ".....", ".....", "....."],
        ['+'] = [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
        ['='] = [".....", ".....", "#####", ".....", "#####", ".....", "....."],
        ['('] = ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
        [')'] = [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
        ['['] = [".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."],
        [']'] = [".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."],
        ['#'] = [".#.#.", "#####", ".#.#.", ".#.#.", "#####", ".#.#.", "....."],
        ['|'] = ["..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
        ['/'] = ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
        [':'] = [".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."],
    };

    private static void DrawText(Image<Rgba32> image, int x, int y, string text, Rgba32 color, int scale)
    {
        foreach (char raw in text)
        {
            char ch = char.ToUpperInvariant(raw);
            if (!Font5x7.TryGetValue(ch, out string[]? glyph))
                glyph = Font5x7[' '];
            for (int row = 0; row < 7; row++)
            {
                for (int col = 0; col < 5; col++)
                {
                    if (glyph[row][col] != '#')
                        continue;
                    for (int sy = 0; sy < scale; sy++)
                    {
                        for (int sx = 0; sx < scale; sx++)
                            SetPixel(image, x + (col * scale) + sx, y + (row * scale) + sy, color);
                    }
                }
            }
            x += 6 * scale;
        }
    }

    private static string? GetOption(string[] args, string name)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                return args[i + 1];
        }
        return null;
    }

    private static IReadOnlyList<string> GetOptions(string[] args, string name)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                values.Add(args[++i]);
        }
        return values;
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));
}
