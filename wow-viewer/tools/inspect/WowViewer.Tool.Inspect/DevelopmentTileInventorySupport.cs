using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect development-tile-inventory</c>: Spec 317 T012. Reads every development ADT with the
/// frozen reader, measures its terrain span, hashes it, and joins the development WDL's 545 anchors.
/// The Python pairing ledger consumes this JSON so no ADT/WDL format code is duplicated in Python.
/// </summary>
internal static class DevelopmentTileInventorySupport
{
    private const string Usage =
        "development-tile-inventory --base-dir <development-adt-dir> --wdl <development.wdl> " +
        "--out <tile-inventory.json>";

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
    };

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out string? baseDir, out string? wdlPath, out string? outPath, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            WdlSummary wdl = WdlSummaryReader.Read(wdlPath!);
            var tiles = new List<TileInventoryRow>();
            var seen = new HashSet<(int X, int Y)>();
            foreach (string path in Directory.EnumerateFiles(baseDir!, "development_*_*.adt", SearchOption.TopDirectoryOnly))
            {
                if (!TryParseTile(Path.GetFileNameWithoutExtension(path), out int tileX, out int tileY))
                    continue;

                float[,] height = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(path);
                float min = float.MaxValue;
                float max = float.MinValue;
                foreach (float value in height)
                {
                    if (value < min) min = value;
                    if (value > max) max = value;
                }

                float[]? outer = null;
                float[]? inner = null;
                if (wdl.TryGetTile(tileX, tileY, out WdlTileSummary? summary) && summary is not null)
                {
                    outer = summary.OuterHeights.Select(static value => (float)value).ToArray();
                    inner = summary.InnerHeights.Select(static value => (float)value).ToArray();
                }

                seen.Add((tileX, tileY));
                tiles.Add(new TileInventoryRow(
                    tileX,
                    tileY,
                    Path.GetFileName(path),
                    FileSha256(path),
                    max - min,
                    outer,
                    inner));
            }

            // Every WDL tile without a base ADT is still rebuildable from its minimap: emit it with
            // null ADT fields and its WDL anchors so the estimator can process the whole map.
            foreach (WdlTileSummary summary in wdl.Tiles)
            {
                if (seen.Contains((summary.TileX, summary.TileY)))
                    continue;
                tiles.Add(new TileInventoryRow(
                    summary.TileX,
                    summary.TileY,
                    null,
                    null,
                    0f,
                    summary.OuterHeights.Select(static value => (float)value).ToArray(),
                    summary.InnerHeights.Select(static value => (float)value).ToArray()));
            }

            tiles.Sort(static (left, right) =>
                left.TileY != right.TileY ? left.TileY.CompareTo(right.TileY) : left.TileX.CompareTo(right.TileX));

            var payload = new InventoryPayload(tiles.Count, tiles);
            string? directory = Path.GetDirectoryName(Path.GetFullPath(outPath!));
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);
            File.WriteAllText(outPath!, JsonSerializer.Serialize(payload, Json));

            int withWdl = tiles.Count(tile => tile.WdlOuter17 is not null);
            int realTerrain = tiles.Count(tile => tile.TerrainSpanYd >= 1f);
            Console.WriteLine(
                $"development-tile-inventory: tiles={tiles.Count} with_wdl={withWdl} " +
                $"real_terrain={realTerrain} out={outPath}");
            return 0;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-tile-inventory: {ex.Message}");
            Console.Error.WriteLine(ex.StackTrace);
            return 3;
        }
    }

    private static bool TryParseArgs(
        string[] args,
        out string? baseDir,
        out string? wdlPath,
        out string? outPath,
        out string? error)
    {
        baseDir = null;
        wdlPath = null;
        outPath = null;
        error = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--base-dir":
                    baseDir = Next(args, ref i);
                    break;
                case "--wdl":
                    wdlPath = Next(args, ref i);
                    break;
                case "--out":
                    outPath = Next(args, ref i);
                    break;
                default:
                    error = $"unknown argument: {args[i]}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(wdlPath) || string.IsNullOrWhiteSpace(outPath))
        {
            error = "missing required argument (--base-dir, --wdl, --out)";
            return false;
        }
        return true;
    }

    private static string? Next(string[] args, ref int index)
    {
        if (index + 1 >= args.Length)
            return null;
        index++;
        return args[index];
    }

    private static bool TryParseTile(string name, out int tileX, out int tileY)
    {
        tileX = 0;
        tileY = 0;
        string[] parts = name.Split('_');
        if (parts.Length != 3 || !string.Equals(parts[0], "development", StringComparison.OrdinalIgnoreCase))
            return false;
        return int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX)
            && int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
    }

    private static string FileSha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }

    private sealed record TileInventoryRow(
        int TileX,
        int TileY,
        string? AdtPath,
        string? AdtSha256,
        float TerrainSpanYd,
        float[]? WdlOuter17,
        float[]? WdlInner16);

    private sealed record InventoryPayload(int TileCount, IReadOnlyList<TileInventoryRow> Tiles);
}
