using System.Globalization;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 317 T042 support: renders one whole-map atlas image for a directory of rebuilt LK ADTs so
/// the output can be inspected at a glance. Three modes, all read-only:
/// <list type="bullet">
/// <item><c>colour</c> — each tile's MCCV vertex colours (the minimap bake) drawn on a 64x64 grid;
/// dark cells are tiles with no MCCV (the preserved base carries none).</item>
/// <item><c>height</c> — each tile's 257x257 lattice as a hillshaded colour ramp on the same grid,
/// normalised over the whole map so tile brightness is comparable.</item>
/// <item><c>minimap</c> — the real minimap PNGs for the same tiles, the source the rebuild used.</item>
/// </list>
/// A sidecar JSON records the tile counts and ranges. Every path is a runtime argument.
/// </summary>
internal static class DevelopmentAtlasSupport
{
    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out Options? options, out string? error))
        {
            Console.Error.WriteLine(error);
            return 1;
        }

        string outDir = Path.GetDirectoryName(Path.GetFullPath(options!.OutPath))!;
        Directory.CreateDirectory(outDir);
        return options.Mode switch
        {
            "colour" => BuildAdtAtlas(options, colour: true),
            "height" => BuildAdtAtlas(options, colour: false),
            "minimap" => BuildMinimapAtlas(options),
            _ => Fail($"unknown mode: {options.Mode}"),
        };
    }

    private static int BuildAdtAtlas(Options options, bool colour)
    {
        var tiles = new List<(int X, int Y, string Path)>();
        foreach (string path in Directory.EnumerateFiles(options.InputDir!, "development_*.adt"))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            if (stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            if (!TryParseTile(stem, out int tx, out int ty))
                continue;
            if (tx < 0 || ty < 0 || tx >= options.Grid || ty >= options.Grid)
                continue;
            tiles.Add((tx, ty, path));
        }
        tiles.Sort(static (a, b) => a.X != b.X ? a.X.CompareTo(b.X) : a.Y.CompareTo(b.Y));

        int size = options.Grid * options.CellSize;
        using var atlas = new Image<Rgba32>(size, size, new Rgba32(10, 10, 10));
        int drawn = 0;
        int missingData = 0;
        float globalMin = float.MaxValue, globalMax = float.MinValue;
        var lattices = new Dictionary<(int X, int Y), float[,]>();

        if (!colour)
        {
            foreach ((int x, int y, string path) in tiles)
            {
                float[,] lattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(path);
                lattices[(x, y)] = lattice;
                for (int j = 0; j < 257; j++)
                for (int i = 0; i < 257; i++)
                {
                    float v = lattice[j, i];
                    if (v < globalMin) globalMin = v;
                    if (v > globalMax) globalMax = v;
                }
            }
        }

        foreach ((int x, int y, string path) in tiles)
        {
            using Image<Rgba32>? cellImage = colour
                ? BuildColourCell(path, options.CellSize)
                : BuildHeightCell(lattices[(x, y)], options.CellSize, globalMin, globalMax);
            if (cellImage is null)
            {
                missingData++;
                continue;
            }
            atlas.Mutate(ctx => ctx.DrawImage(cellImage, new Point(x * options.CellSize, y * options.CellSize), 1f));
            drawn++;
        }

        atlas.SaveAsPng(options.OutPath);
        WriteSidecar(options, new Dictionary<string, object?>
        {
            ["mode"] = colour ? "colour" : "height",
            ["grid"] = options.Grid,
            ["cell_size"] = options.CellSize,
            ["tiles_seen"] = tiles.Count,
            ["tiles_drawn"] = drawn,
            ["tiles_without_mccv"] = colour ? missingData : 0,
            ["height_min_yd"] = colour ? null : MathF.Round(globalMin, 2),
            ["height_max_yd"] = colour ? null : MathF.Round(globalMax, 2),
        });
        Console.WriteLine(
            $"development-atlas: mode={(colour ? "colour" : "height")} tiles={tiles.Count} drawn={drawn} " +
            $"missing={(colour ? missingData : 0)} grid={options.Grid} cell={options.CellSize} -> {options.OutPath}");
        return 0;
    }

    private static Image<Rgba32>? BuildColourCell(string path, int cellSize)
    {
        IReadOnlyDictionary<int, byte[]> colors = AdtMccvTileImageBuilder.ReadChunkColors(path);
        if (colors.Count == 0)
            return null;

        // MCCV is stored BGRA; the image builder samples the raw bytes as R,G,B, so swap the
        // channels in a copy first.
        var rgb = new Dictionary<int, byte[]>(colors.Count);
        foreach (KeyValuePair<int, byte[]> kvp in colors)
        {
            byte[] source = kvp.Value;
            byte[] swapped = (byte[])source.Clone();
            for (int i = 0; i + 3 < swapped.Length; i += 4)
            {
                (swapped[i], swapped[i + 2]) = (swapped[i + 2], swapped[i]);
            }
            rgb[kvp.Key] = swapped;
        }

        byte[] rgba = AdtMccvTileImageBuilder.RenderTileImageRgba(rgb);
        const int builderSize = AdtMccvTileImageBuilder.TileImageSize;
        using var image = Image.LoadPixelData<Rgba32>(rgba, builderSize, builderSize);
        image.Mutate(ctx => ctx.Resize(cellSize, cellSize));
        return image.Clone();
    }

    private static Image<Rgba32> BuildHeightCell(float[,] lattice, int cellSize, float min, float max)
    {
        const int source = 257;
        float span = Math.Max(1e-3f, max - min);
        using var image = new Image<Rgba32>(source, source);
        for (int y = 0; y < source; y++)
        for (int x = 0; x < source; x++)
        {
            float t = (lattice[y, x] - min) / span;
            Rgba32 color = t < 0.33f
                ? LerpColor(new Rgba32(20, 40, 120), new Rgba32(40, 140, 60), t / 0.33f)
                : t < 0.66f
                    ? LerpColor(new Rgba32(40, 140, 60), new Rgba32(140, 110, 60), (t - 0.33f) / 0.33f)
                    : LerpColor(new Rgba32(140, 110, 60), new Rgba32(245, 245, 245), (t - 0.66f) / 0.34f);
            int x0 = Math.Max(0, x - 1), x1 = Math.Min(source - 1, x + 1);
            int y0 = Math.Max(0, y - 1), y1 = Math.Min(source - 1, y + 1);
            float dzdx = (lattice[y, x1] - lattice[y, x0]) / Math.Max(1, x1 - x0);
            float dzdy = (lattice[y1, x] - lattice[y0, x]) / Math.Max(1, y1 - y0);
            float shade = Math.Clamp(0.65f + ((dzdx + dzdy) * 0.35f), 0.25f, 1.25f);
            image[x, y] = new Rgba32(
                (byte)Math.Clamp((int)(color.R * shade), 0, 255),
                (byte)Math.Clamp((int)(color.G * shade), 0, 255),
                (byte)Math.Clamp((int)(color.B * shade), 0, 255));
        }
        image.Mutate(ctx => ctx.Resize(cellSize, cellSize));
        return image.Clone();
    }

    private static int BuildMinimapAtlas(Options options)
    {
        if (string.IsNullOrWhiteSpace(options.MinimapDir))
            return Fail("minimap mode requires --minimap-dir");
        int size = options.Grid * options.CellSize;
        using var atlas = new Image<Rgba32>(size, size, new Rgba32(10, 10, 10));
        int drawn = 0;
        int seen = 0;
        foreach (string path in Directory.EnumerateFiles(options.MinimapDir, "development_*.png"))
        {
            if (!TryParseTile(Path.GetFileNameWithoutExtension(path), out int tx, out int ty))
                continue;
            seen++;
            if (tx < 0 || ty < 0 || tx >= options.Grid || ty >= options.Grid)
                continue;
            using Image<Rgba32> tile = Image.Load<Rgba32>(path);
            tile.Mutate(ctx => ctx.Resize(options.CellSize, options.CellSize));
            using Image<Rgba32> copy = tile.Clone();
            atlas.Mutate(ctx => ctx.DrawImage(copy, new Point(tx * options.CellSize, ty * options.CellSize), 1f));
            drawn++;
        }
        atlas.SaveAsPng(options.OutPath);
        WriteSidecar(options, new Dictionary<string, object?>
        {
            ["mode"] = "minimap",
            ["grid"] = options.Grid,
            ["cell_size"] = options.CellSize,
            ["minimaps_seen"] = seen,
            ["minimaps_drawn"] = drawn,
        });
        Console.WriteLine(
            $"development-atlas: mode=minimap minimaps={seen} drawn={drawn} grid={options.Grid} " +
            $"cell={options.CellSize} -> {options.OutPath}");
        return 0;
    }

    private static void WriteSidecar(Options options, Dictionary<string, object?> summary)
    {
        string sidecar = Path.ChangeExtension(options.OutPath, ".json");
        File.WriteAllText(sidecar, JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static Rgba32 LerpColor(Rgba32 a, Rgba32 b, float t) => new(
        (byte)(a.R + ((b.R - a.R) * t)),
        (byte)(a.G + ((b.G - a.G) * t)),
        (byte)(a.B + ((b.B - a.B) * t)));

    private static bool TryParseTile(string stem, out int tileX, out int tileY)
    {
        tileX = 0;
        tileY = 0;
        string[] parts = stem.Split('_');
        if (parts.Length != 3)
            return false;
        return int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX)
            && int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
    }

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? inputDir = null;
        string? minimapDir = null;
        string? outPath = null;
        string mode = "colour";
        int cellSize = 64;
        int grid = 64;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--input":
                    inputDir = Next(args, ref i);
                    break;
                case "--minimap-dir":
                    minimapDir = Next(args, ref i);
                    break;
                case "--out":
                    outPath = Next(args, ref i);
                    break;
                case "--mode":
                    mode = (Next(args, ref i) ?? mode).Trim().ToLowerInvariant();
                    break;
                case "--cell-size":
                    if (!int.TryParse(Next(args, ref i), NumberStyles.Integer, CultureInfo.InvariantCulture, out cellSize) || cellSize < 4)
                    {
                        error = "--cell-size must be an integer >= 4";
                        return false;
                    }
                    break;
                case "--grid":
                    if (!int.TryParse(Next(args, ref i), NumberStyles.Integer, CultureInfo.InvariantCulture, out grid) || grid < 1)
                    {
                        error = "--grid must be an integer >= 1";
                        return false;
                    }
                    break;
                default:
                    error = $"unknown argument: {arg}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(outPath))
        {
            error = "missing required argument (--out)";
            return false;
        }
        if (mode != "minimap" && string.IsNullOrWhiteSpace(inputDir))
        {
            error = "missing required argument (--input)";
            return false;
        }
        if (string.IsNullOrWhiteSpace(inputDir) && string.IsNullOrWhiteSpace(minimapDir))
        {
            error = "nothing to read (--input or --minimap-dir)";
            return false;
        }

        options = new Options(inputDir ?? "", minimapDir, outPath!, mode, cellSize, grid);
        return true;
    }

    private static string? Next(string[] args, ref int index)
    {
        if (index + 1 >= args.Length)
            return null;
        index++;
        return args[index];
    }

    private static int Fail(string message)
    {
        Console.Error.WriteLine(message);
        return 1;
    }

    private sealed record Options(
        string? InputDir,
        string? MinimapDir,
        string OutPath,
        string Mode,
        int CellSize,
        int Grid);
}
